"""Offline coverage for the editable parents and archive in DGM."""

import asyncio
import json
import math
import random
import shutil
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock

import pytest
from algorithm_helpers import MemoryBenchmark

from flashrsi.agents import MiniAgent
from flashrsi.algorithms import DGM
from flashrsi.algorithms.dgm import _Entry
from flashrsi.core import Results, Task, Trajectory


class ThreeQuestions(MemoryBenchmark):
    def load(self):
        splits = super().load()
        splits["dev"] = tuple(Task(f"dev-{i}", f"dev-{i}", "right") for i in range(3))
        return splits


def search(monkeypatch, tmp_path, proposals, *, broken_probe=False):
    source = tmp_path / "source"
    source.mkdir()
    (source / "skills").mkdir()
    (source / "skills/main.md").write_text("seed")
    (source / "components.yaml").write_text("skill: ['skills/**']")
    target = MiniAgent({"source_dir": str(source), "llm": {"model_name": "offline"}})
    worker = MiniAgent(
        {"type": "agent", "source_dir": str(source), "llm": {"model_name": "offline"}}
    )
    calls = {"evaluate": [], "diagnose": [], "edit": [], "probe": [], "directories": []}
    solved = {"seed": 1, "regression": 0, "improvement": 2, "last": 1}

    async def run(self, prompt, working_dir=None):
        marker = (self.files_dir / "skills/main.md").read_text()
        if self is target:
            assert working_dir is None and prompt in {"dev-0", "dev-1", "dev-2"}
            calls["evaluate"].append((marker, prompt))
            solved_question = int(prompt[-1]) < solved[marker]
            return Trajectory(output="right" if solved_question else "wrong")
        assert self is worker
        if prompt.startswith("[DGM: diagnose]"):
            assert working_dir is not None
            calls["diagnose"].append((marker, prompt))
            calls["directories"].append(working_dir)
            scores = json.loads((working_dir / "scores.json").read_text())
            assert len(scores["tasks"]) == 3
            assert {row["task_id"] for row in scores["tasks"]} == {
                "dev-0",
                "dev-1",
                "dev-2",
            }
            for row in scores["tasks"]:
                trace = json.loads((working_dir / row["trace"]).read_text())
                assert trace["task"]["task_id"] == row["task_id"]
                assert trace["metrics"]["accuracy"] == row["score"]
            return Trajectory(
                output=json.dumps(
                    {
                        "problem_description": "The parent misses a development question.",
                        "implementation_suggestion": "Revise the task-solving skill.",
                    }
                )
            )

        calls["directories"].append(working_dir)
        probe = working_dir / "probe.py"
        if probe.exists():
            calls["probe"].append(marker)
            if not broken_probe:
                probe.write_text("def add(a, b):\n    return a + b\n")
        else:
            skill = working_dir / "skills/main.md"
            # The code performing the edit must belong to the same parent whose
            # files the algorithm checked out for editing.
            assert marker == skill.read_text()
            next_marker = proposals[len(calls["edit"])]
            calls["edit"].append((marker, self.snapshot.id))
            skill.write_text(next_marker)
        return Trajectory(output="Done.")

    monkeypatch.setattr(MiniAgent, "_run", run)
    algo = DGM(
        {"max_steps": len(proposals), "seed": 42},
        target=target,
        worker=worker,
        benchmark=ThreeQuestions(),
    )
    algo._run_dir = tmp_path / "run"
    for name in ("snapshots", "trajectories", "working"):
        (algo._run_dir / name).mkdir(parents=True)
    return algo, calls


def decisions(algo):
    return [
        json.loads(path.read_text())
        for path in sorted((algo._run_dir / "trajectories").glob("*-decision.json"))
    ]


def test_parent_draw_weights_and_perfect_score_exclusion(monkeypatch, tmp_path):
    algo, _ = search(monkeypatch, tmp_path, ["improvement"])
    seed = algo.target.snapshot
    task = algo.benchmark.dev[0]

    def entry(score, children):
        trajectory = Trajectory(task=task, metrics={"accuracy": score})
        return _Entry(seed, Results([trajectory], metric="accuracy"), children)

    middling = entry(0.5, 0)
    explored = entry(0.8, 2)
    perfect = entry(1.0, 0)
    rng = Mock(spec=random.Random)
    rng.choices.return_value = [explored]
    assert DGM._select_parent([middling, explored, perfect], rng) is explored
    assert rng.choices.call_args.args[0] == [middling, explored]
    assert rng.choices.call_args.kwargs["weights"] == pytest.approx(
        [0.5, 1 / (1 + math.exp(-3)) / 3]
    )
    rng.reset_mock()
    assert DGM._select_parent([perfect], rng) is None
    rng.choices.assert_not_called()


def test_working_regression_can_parent_the_best_child(monkeypatch, tmp_path):
    algo, calls = search(monkeypatch, tmp_path, ["regression", "improvement", "last"])
    seed = algo.target.snapshot
    monkeypatch.setattr(DGM, "_select_parent", lambda self, archive, rng: archive[-1])
    best = asyncio.run(algo.evolve())

    assert best.files["skills/main.md"].content == b"improvement"
    rows = decisions(algo)
    admitted = [row for row in rows if row["kind"] == "admit"]
    assert [row["score"] for row in admitted] == pytest.approx([0, 2 / 3, 1 / 3])
    assert [row["parent_id"] for row in admitted] == [
        seed.id,
        admitted[0]["candidate_id"],
        admitted[1]["candidate_id"],
    ]
    assert best.id == admitted[1]["candidate_id"]
    assert rows[-1]["kind"] == "promote" and rows[-1]["candidate_id"] == best.id
    assert [marker for marker, _ in calls["edit"]] == [
        "seed",
        "regression",
        "improvement",
    ]
    assert [sid for _, sid in calls["edit"]] == [row["parent_id"] for row in admitted]
    assert calls["probe"] == ["regression", "improvement", "last"]
    assert all(s == "seed" for s, _ in calls["diagnose"])
    assert len(calls["diagnose"]) == 3
    assert len(calls["evaluate"]) == 12
    assert not any(directory.exists() for directory in calls["directories"])
    assert algo.worker.snapshot.id == seed.id


@pytest.mark.parametrize("no_edit", [True, False], ids=["unchanged", "failed-probe"])
def test_invalid_child_cannot_be_a_parent_or_winner(monkeypatch, tmp_path, no_edit):
    algo, calls = search(
        monkeypatch, tmp_path, ["seed" if no_edit else "improvement"], broken_probe=True
    )
    seed = algo.target.snapshot
    assert asyncio.run(algo.evolve()).id == seed.id
    assert [row["kind"] for row in decisions(algo)] == ["decline", "promote"]
    assert calls["probe"] == ([] if no_edit else ["improvement"])
    assert not any(directory.exists() for directory in calls["directories"])


@pytest.mark.parametrize("relocate", [False, True])
def test_diagnosis_has_full_parent_dev_feedback_and_fixed_worker(
    monkeypatch, tmp_path, relocate
):
    algo, _ = search(monkeypatch, tmp_path, ["improvement"])
    seed = algo.target.snapshot
    child = algo._candidate(seed, {"skills/main.md": "child-source"})
    tail = "large evidence " * 5000 + "TAIL_EVIDENCE diagnostic-secret"
    rows = [
        Trajectory(
            task=Task(f"dev/{i}", f"Question {i}? {tail}", "expected"),
            output="wrong" if i < 3 else "expected",
            messages=(
                {"role": "assistant", "content": tail},
                {"type": "RunConfig", "config": {"hidden": "runtime-only"}},
            ),
            metrics={"accuracy": float(i >= 3)},
        )
        for i in range(5)
    ]
    rows[0] = replace(
        rows[0], status="error", error_message="runtime error diagnostic-secret"
    )
    parent = _Entry(child, Results(rows, metric="accuracy"))
    monkeypatch.setattr(algo, "_runtime_secrets", lambda: ["diagnostic-secret"])
    seen = []

    def inspect(prompt, directory):
        seen.append(directory)
        scores = json.loads((directory / "scores.json").read_text())
        assert scores["snapshot_id"] == child.id
        assert scores["failed_dev_tasks"] == 3
        assert len(scores["tasks"]) == 5
        assert "Inspect at least 3 distinct failed trajectories" in prompt
        assert "successful cases" in prompt
        sources = list((directory / "source").glob("*/skills/main.md"))
        assert len(sources) == 1 and sources[0].read_text() == "child-source"
        for index, row in enumerate(scores["tasks"]):
            assert row["task_id"] == f"dev/{index}"
            text = (directory / row["trace"]).read_text()
            assert "TAIL_EVIDENCE [REDACTED]" in text
            assert "diagnostic-secret" not in text
            assert "runtime-only" not in text
            trace = json.loads(text)
            assert trace["task"]["ground_truth"] == "expected"
            assert trace["metrics"]["accuracy"] == row["score"]
            assert trace["status"] == row["status"]
        all_files = "".join(p.read_text() for p in directory.rglob("*.json"))
        assert "train-only" not in all_files and "test-only" not in all_files
        return Trajectory(
            output=json.dumps(
                {
                    "problem_description": "Failures dev/0, dev/1, dev/2 share a cause.",
                    "implementation_suggestion": "Add one reusable check.",
                }
            )
        )

    async def run(self, prompt, working_dir=None):
        assert self is algo.worker
        assert (self.files_dir / "skills/main.md").read_text() == "seed"
        if relocate:
            with TemporaryDirectory() as temporary:
                directory = Path(temporary) / "workspace"
                shutil.copytree(working_dir, directory)
                return inspect(prompt, directory)
        return inspect(prompt, working_dir)

    monkeypatch.setattr(MiniAgent, "_run", run)
    instruction = json.loads(asyncio.run(algo._diagnose(parent)))
    assert instruction["implementation_suggestion"] == "Add one reusable check."
    assert algo.worker.snapshot.id == seed.id
    assert child.files["skills/main.md"].content == b"child-source"
    assert all(not directory.exists() for directory in seen)
    assert not list((algo._run_dir / "working").iterdir())
    records = list((algo._run_dir / "trajectories").glob("*-diagnosis.json"))
    assert len(records) == 1
    record = json.loads(records[0].read_text())
    assert record["parent_id"] == child.id
    assert record["per_task"] == dict(parent.results.per_task)


@pytest.mark.parametrize("error", [None, RuntimeError("diagnosis timed out")])
def test_invalid_diagnosis_consumes_attempt_without_candidate(
    monkeypatch, tmp_path, error
):
    algo, calls = search(monkeypatch, tmp_path, ["improvement"])
    seed = algo.target.snapshot
    monkeypatch.setattr(
        algo.worker, "edit", AsyncMock(return_value="{}", side_effect=error)
    )
    assert asyncio.run(algo.evolve()).id == seed.id
    rows = decisions(algo)
    assert [row["kind"] for row in rows] == ["decline", "promote"]
    assert "diagnosis failed" in rows[0]["reason"]
    assert len(calls["evaluate"]) == 3
    assert calls["edit"] == calls["probe"] == []
    assert not list((algo._run_dir / "working").iterdir())
