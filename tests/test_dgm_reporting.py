"""DGM progress and lineage are derived from actual offline search decisions."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from PIL import Image
from test_dgm import search

from scripts._dgm_reporting import attach_progress, print_settings, write_evolution
from flashrsi.core import Trajectory


def test_progress_and_graph_preserve_regression_lineage_and_selected_ancestor(
    monkeypatch, tmp_path, capsys
):
    algo, calls = search(monkeypatch, tmp_path, ["regression", "improvement", "last"])
    monkeypatch.setattr(algo, "_select_parent", lambda archive, rng: archive[-1])
    print_settings(algo)
    attach_progress(algo)
    best = asyncio.run(algo.evolve())
    write_evolution(algo._run_dir)

    output = capsys.readouterr().out
    assert "[第 1/3 轮]" in output and "[第 3/3 轮]" in output
    assert "baseline 1/3:" in output and "candidate 3/3:" in output
    assert "[诊断完成]" in output and "[自修改完成]" in output
    assert "[变更文件] 修改 skills/main.md" in output
    assert "[最终选择]" in output and "[演化树]" in output
    assert "V2" in output and best.id[:12] in output
    assert len(calls["evaluate"]) == 12
    assert [marker for marker, _ in calls["edit"]] == [
        "seed", "regression", "improvement"
    ]
    text = (algo._run_dir / "evolution.md").read_text()
    assert "V0 --> V1" in text and "V1 --> V2" in text and "V2 --> V3" in text
    assert "style V2 " in text and best.id in text
    with Image.open(algo._run_dir / "evolution.png") as image:
        assert image.format == "PNG" and image.width > image.height


def test_modified_added_and_deleted_files_are_reported_from_snapshots(
    monkeypatch, tmp_path, capsys
):
    algo, _ = search(monkeypatch, tmp_path, ["improvement"])
    parent = algo._candidate(algo.target.snapshot, {"skills/existing.md": "before"})
    with parent.check_out() as directory:
        (directory / "skills/main.md").unlink()
        (directory / "skills/existing.md").write_text("after")
        (directory / "skills/new.md").write_text("new")
        child = parent.commit(directory)
    monkeypatch.setattr(algo, "_modify", AsyncMock(return_value=(child, None)))
    attach_progress(algo)
    assert asyncio.run(algo._modify(parent, "one change")) == (child, None)
    output = capsys.readouterr().out
    assert "[变更文件] 修改 skills/existing.md" in output
    assert "[变更文件] 删除 skills/main.md" in output
    assert "[变更文件] 新增 skills/new.md" in output
    record = next((algo._run_dir / "trajectories").glob("*-changes.json"))
    changes = json.loads(record.read_text())
    assert changes["parent_id"] == parent.id
    assert changes["candidate_id"] == child.id
    assert len(changes["files"]) == 3


@pytest.mark.parametrize("concurrency", [1, 2])
def test_parallel_evaluation_bounds_concurrency_and_preserves_task_order(
    monkeypatch, tmp_path, capsys, concurrency
):
    algo, _ = search(monkeypatch, tmp_path, ["improvement"])
    child = algo._candidate(algo.target.snapshot, {"skills/main.md": "child"})
    active = peak = 0
    finished = []

    async def rollout(tasks, *, snapshot=None):
        nonlocal active, peak
        assert snapshot.id == child.id and len(tasks) == 1
        task = tasks[0]
        active += 1
        peak = max(peak, active)
        try:
            index = int(task.task_id[-1])
            await asyncio.sleep(0.01 * (3 - index))
            finished.append(task.task_id)
            return (Trajectory(task=task, output="wrong" if index == 1 else "right"),)
        finally:
            active -= 1

    monkeypatch.setattr(algo.target, "rollout", rollout)
    attach_progress(algo, concurrency=concurrency)
    results = asyncio.run(algo._evaluate(child, algo.benchmark.dev, label="candidate"))
    assert peak == concurrency and active == 0
    assert tuple(row.task for row in results) == algo.benchmark.dev
    assert results.score == pytest.approx(2 / 3)
    assert len(finished) == 3
    if concurrency == 2:
        assert finished[0] == "dev-1"
    output = capsys.readouterr().out
    assert all(f"candidate {index}/3:" in output for index in range(1, 4))


def test_failed_parallel_evaluation_cancels_other_tasks(monkeypatch, tmp_path):
    algo, _ = search(monkeypatch, tmp_path, ["improvement"])
    active = 0

    async def rollout(tasks, *, snapshot=None):
        nonlocal active
        active += 1
        try:
            if tasks[0].task_id == "dev-1":
                await asyncio.sleep(0)
                raise RuntimeError("target failed")
            await asyncio.sleep(10)
        finally:
            active -= 1

    monkeypatch.setattr(algo.target, "rollout", rollout)
    attach_progress(algo, concurrency=2)
    with pytest.raises(RuntimeError, match="target failed"):
        asyncio.run(algo._evaluate(algo.target.snapshot, algo.benchmark.dev))
    assert active == 0


@pytest.mark.parametrize(("code", "attempts"), [(502, 3), (401, 1)])
def test_ungraded_api_errors_are_saved_and_never_scored(
    monkeypatch, tmp_path, capsys, code, attempts
):
    algo, _ = search(monkeypatch, tmp_path, ["improvement"])
    task = algo.benchmark.dev[0]
    error = Trajectory(task=task, status="error", error_message=f"llm_error: Error code: {code}")
    rollout = AsyncMock(return_value=(error,))
    sleep = AsyncMock()
    monkeypatch.setattr(algo.target, "rollout", rollout)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    attach_progress(algo, concurrency=1, verdicts_only=True, gateway_attempts=3)
    with pytest.raises(RuntimeError, match=f"未评分，运行出错：llm_error: Error code: {code}"):
        asyncio.run(algo._evaluate(algo.target.snapshot, (task,), label="baseline"))
    assert rollout.await_count == attempts
    assert sleep.await_count == attempts - 1
    assert len(list(algo._run_dir.glob("evaluations/*/errors/*.json"))) == attempts
    assert not list(algo._run_dir.glob("evaluations/*/tasks/*.json"))
    assert capsys.readouterr().out == ""


def test_graph_has_branching_and_records_failed_attempts(tmp_path, capsys):
    records = tmp_path / "trajectories"
    records.mkdir()
    rows = [
        ("scores", {"snapshot_id": "seed", "score": 0.5}),
        ("decision", {"kind": "admit", "parent_id": "seed",
                      "candidate_id": "left", "step": 0, "score": 0.4}),
        ("decision", {"kind": "admit", "parent_id": "seed",
                      "candidate_id": "right", "step": 1, "score": 0.8}),
        ("decision", {"kind": "decline", "parent_id": "left",
                      "step": 2, "reason": "diagnosis failed"}),
        ("decision", {"kind": "promote", "parent_id": "seed",
                      "candidate_id": "right"}),
    ]
    for index, (label, row) in enumerate(rows):
        (records / f"{index:05d}-{label}.json").write_text(json.dumps(row))
    write_evolution(tmp_path)
    text = (tmp_path / "evolution.md").read_text()
    assert "V0 --> V1" in text and "V0 --> V2" in text
    assert "V1 --> V2" not in text
    assert "diagnosis failed" in text and "style V2 " in text
    output = capsys.readouterr().out
    assert "├── V1" in output and "└── V2" in output


def test_seed_only_graph_when_no_candidate_is_admitted(tmp_path):
    records = tmp_path / "trajectories"
    records.mkdir()
    (records / "00001-scores.json").write_text(json.dumps({
        "snapshot_id": "seed", "score": 0.5
    }))
    (records / "00002-decision.json").write_text(json.dumps({
        "kind": "promote", "parent_id": "seed", "candidate_id": "seed"
    }))
    write_evolution(tmp_path)
    text = (tmp_path / "evolution.md").read_text()
    assert "style V0 " in text and "-->" not in text
