"""Exercise GPQA partitioning, scoring and the verdict-only DGM entry point offline."""

import asyncio
import json
from argparse import Namespace
from collections import Counter
from types import SimpleNamespace
from unittest.mock import AsyncMock

from flashrsi.agents import MiniAgent
from flashrsi.benchmarks import gpqa
from flashrsi.core import Trajectory
from flashrsi.integrations import supplied_context
from scripts import run_dgm_gpqa as launcher


def test_train_selection_then_heldout_test(monkeypatch, tmp_path, capsys):
    rows = [
        {
            "Record ID": f"{field}{i}",
            "High-level domain": field,
            "Subdomain": field,
            "Question": f"Example {field}{i}?",
            "Correct Answer": "yes",
            **{f"Incorrect Answer {j}": f"no{j}" for j in (1, 2, 3)},
        }
        for field, size in (("Physics", 187), ("Chemistry", 183), ("Biology", 78))
        for i in range(size)
    ]
    monkeypatch.setattr(gpqa, "_main_rows", lambda _: rows)
    opts = Namespace(max_steps=1, concurrency=10, check_only=False, resume=None)
    monkeypatch.setattr(
        launcher,
        "mimo_overrides",
        lambda: {
            "agent": {"llm": {"api_key": "unused-key", "model_name": "flash"}},
            "algorithm": {
                "worker": {"llm": {"api_key": "unused-key", "model_name": "pro"}}
            },
        },
    )
    cfg = launcher.settings(opts)
    source = str(launcher.ROOT / "flashrsi/agents/miniagent")
    cfg.run.output_dir = str(tmp_path)
    cfg.agent.source_dir = cfg.algorithm.worker.source_dir = source
    bench = gpqa.GPQA(cfg.benchmark)
    bench.load()
    train, test, unused = (
        set(bench.partition_ids[s]) for s in ("train", "test", "unused")
    )
    assert len(train | test | unused) == 448
    for tasks in [bench.train, bench.test]:
        assert Counter(t.metadata["discipline"] for t in tasks) == {
            "Biology": 26,
            "Physics": 63,
            "Chemistry": 61,
        }
        for t in tasks:
            assert f"{t.ground_truth}. yes" in t.question
    seen = []
    retried_id = next(iter(bench.train)).task_id
    gateway_failures = []

    async def solve(agent, task):
        if task.task_id == retried_id and not gateway_failures:
            gateway_failures.append(task.task_id)
            return Trajectory(status="error", error_message="llm_error: Error code: 502")
        seen.append(task.task_id)
        answer = task.ground_truth if agent.snapshot.parent_id else "unparseable"
        return Trajectory(output=answer)

    async def edit(self, prompt, working_dir=None):
        if prompt.startswith("[DGM: diagnose]"):
            scores = json.loads((working_dir / "scores.json").read_text())
            assert scores["evaluated_train_tasks"] == 150
            assert {row["task_id"] for row in scores["tasks"]} == train
            return Trajectory(
                output=json.dumps(
                    {
                        "problem_description": "Mock evidence",
                        "implementation_suggestion": "Update skill",
                    }
                )
            )
        probe = working_dir / "probe.py"
        if probe.is_file():
            probe.write_text("def add(a, b):\n    return a + b\n")
        else:
            (working_dir / "skills/main.md").write_text("offline change")
        return Trajectory(output="Done")

    monkeypatch.setattr("flashrsi._startup._preflight", AsyncMock())
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    monkeypatch.setattr(
        supplied_context, "bind", lambda a: setattr(a, "_env_runner", solve)
    )
    monkeypatch.setattr(
        launcher, "_docker", AsyncMock(return_value=SimpleNamespace(stdout="image"))
    )
    monkeypatch.setattr(MiniAgent, "_run", edit)
    asyncio.run(launcher.run(cfg, opts))
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 450
    assert all(line.endswith("失败") for line in lines[:150])
    assert all(line.endswith("成功") for line in lines[150:])
    assert set(seen[:150]) == set(seen[150:300]) == train
    assert set(seen[300:]) == test
    run_dir = next(tmp_path.iterdir())
    assert gateway_failures == [retried_id]
    assert len(list(run_dir.glob("evaluations/*/errors/*.json"))) == 1
    assert json.loads((run_dir / "gpqa-splits.json").read_text())["counts"] == {
        "train": 150,
        "test": 150,
        "unused": 148,
    }
    assert json.loads((run_dir / "result.json").read_text())["test_score"] == 1
