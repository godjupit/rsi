"""Per-case durability and whole-search continuation without repeating paid stages."""

import asyncio
import json

import pytest
import yaml
from test_dgm import search

from flashrsi._records import _config_record
from scripts._dgm_reporting import attach_progress
from scripts._dgm_resume import attach_replay


def settings(algo):
    return _config_record({
        "agent": algo.target.config,
        "benchmark": {"name": "memory"},
        "algorithm": algo.config,
    })


def test_partial_candidate_resumes_cases_and_skips_completed_worker_stages(
    monkeypatch, tmp_path, capsys
):
    old_root = tmp_path / "old"
    old_root.mkdir()
    old, calls = search(monkeypatch, old_root, ["improvement"])
    (old._run_dir / "config.yaml").write_text(yaml.safe_dump(settings(old)))
    rollout = old.target.rollout

    async def interrupted(tasks, *, snapshot=None):
        if snapshot.files["skills/main.md"].content == b"improvement":
            if tasks[0].task_id == "dev-1":
                raise RuntimeError("interrupted candidate batch")
            if tasks[0].task_id == "dev-2":
                await asyncio.sleep(10)
        return await rollout(tasks, snapshot=snapshot)

    monkeypatch.setattr(old.target, "rollout", interrupted)
    attach_progress(old, concurrency=1)
    with pytest.raises(RuntimeError, match="interrupted candidate"):
        asyncio.run(old.evolve())
    folder = next((old._run_dir / "evaluations").glob("candidate-*"))
    assert len(list((folder / "tasks").glob("*.json"))) == 1
    assert len(list((folder / "raw").glob("*.json"))) == 1
    saved = json.loads(next((folder / "tasks").glob("*.json")).read_text())
    assert saved["trajectory"]["task"]["task_id"] == "dev-0"
    assert saved["trajectory"]["metrics"]["accuracy"] == 1
    child_id = saved["snapshot_id"]
    assert len(calls["edit"]) == len(calls["diagnose"]) == len(calls["probe"]) == 1

    new_root = tmp_path / "new"
    new_root.mkdir()
    new, fresh = search(monkeypatch, new_root, ["must-not-be-used"])
    new.target.config["source_dir"] = old.target.config["source_dir"]
    sources = attach_replay(new, old._run_dir, settings(new))
    attach_progress(new, concurrency=2, reuse_dirs=sources)
    selected = asyncio.run(new.evolve())
    assert selected.id == child_id
    assert fresh["diagnose"] == fresh["edit"] == fresh["probe"] == []
    assert sorted(fresh["evaluate"]) == [
        ("improvement", "dev-1"), ("improvement", "dev-2")
    ]
    output = capsys.readouterr().out
    assert "复用已评分结果" in output and "复用已修改候选" in output


def test_raw_outputs_survive_grading_failure_without_repeating_model_calls(
    monkeypatch, tmp_path
):
    algo, calls = search(monkeypatch, tmp_path, ["improvement"])
    grade = algo.benchmark.grade
    fail = True

    def grading(rows):
        if fail:
            raise RuntimeError("grading failed after model completion")
        return grade(rows)

    monkeypatch.setattr(algo.benchmark, "grade", grading)
    attach_progress(algo, concurrency=1)

    async def evaluate_twice():
        nonlocal fail
        with pytest.raises(RuntimeError, match="grading failed"):
            await algo._evaluate(algo.target.snapshot, algo.benchmark.dev)
        raw = list((algo._run_dir / "evaluations").glob("*/raw/*.json"))
        assert raw
        completed = {json.loads(p.read_text())["trajectory"]["task"]["task_id"] for p in raw}
        before = list(calls["evaluate"])
        fail = False
        results = await algo._evaluate(algo.target.snapshot, algo.benchmark.dev)
        new_calls = calls["evaluate"][len(before):]
        assert all(task_id not in completed for _, task_id in new_calls)
        assert results.score == pytest.approx(1 / 3)
        assert len(list((algo._run_dir / "evaluations").glob("*/tasks/*.json"))) == 3

    asyncio.run(evaluate_twice())


def test_resume_rejects_changed_model_settings_before_requests(monkeypatch, tmp_path):
    algo, calls = search(monkeypatch, tmp_path, ["improvement"])
    (algo._run_dir / "config.yaml").write_text(yaml.safe_dump(settings(algo)))
    changed = settings(algo)
    changed["agent"]["llm"]["model_name"] = "another-model"
    with pytest.raises(ValueError, match="matching benchmark"):
        attach_replay(algo, algo._run_dir, changed)
    assert not calls["evaluate"] and not calls["edit"]


def test_finished_wrong_answers_are_reused(monkeypatch, tmp_path, capsys):
    algo, calls = search(monkeypatch, tmp_path, ["improvement"])
    attach_progress(algo, concurrency=2)

    async def evaluate_twice():
        first = await algo._evaluate(algo.target.snapshot, algo.benchmark.dev)
        second = await algo._evaluate(algo.target.snapshot, algo.benchmark.dev)
        assert first.per_task == second.per_task
        assert second.per_task["dev-1"] == 0

    asyncio.run(evaluate_twice())
    assert len(calls["evaluate"]) == 3
    assert capsys.readouterr().out.count("复用已评分结果") == 3


def test_resume_rejects_changed_container_image(monkeypatch, tmp_path):
    algo, _ = search(monkeypatch, tmp_path, ["improvement"])
    (algo._run_dir / "config.yaml").write_text(yaml.safe_dump(settings(algo)))
    path = algo._run_dir / "trajectories/00001-evaluation_settings.json"
    path.write_text(json.dumps({"label": "baseline", "container_image_id": "old-image"}))
    with pytest.raises(ValueError, match="container image"):
        attach_replay(algo, algo._run_dir, settings(algo), container_image_id="new-image")
