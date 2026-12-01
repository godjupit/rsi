"""Offline checks for one generation of the staged SWE-style HotpotQA protocol."""

import asyncio
import random
from collections import defaultdict
from unittest.mock import AsyncMock

import pytest
from algorithm_helpers import MemoryBenchmark

from flashrsi.agents import MiniAgent
from flashrsi.algorithms import DGM
from flashrsi.core import Results, Task, Trajectory


class PaperDev(MemoryBenchmark):
    name = "hotpotqa"

    def load(self):
        splits = super().load()
        splits["dev"] = tuple(
            Task(f"dev-{i}", f"question {i}", "right") for i in range(300)
        )
        return splits


@pytest.mark.parametrize("confirmation_wins", [False, True])
def test_frozen_parents_staged_evaluation_and_matched_promotion(
    monkeypatch, tmp_path, confirmation_wins
):
    (tmp_path / "skills").mkdir()
    (tmp_path / "skills/main.md").write_text("seed")
    (tmp_path / "components.yaml").write_text("skill: ['skills/**']")
    role = {"source_dir": str(tmp_path), "llm": {"model_name": "offline"}}
    algo = DGM(
        {"protocol": "swe_paper", "generations": 1, "seed": 42},
        target=MiniAgent(role),
        worker=MiniAgent({**role, "type": "agent"}),
        benchmark=PaperDev(),
    )
    seed = algo.target.snapshot
    child_names = iter(("borderline", "contender"))
    parents = []
    records = []
    stages = defaultdict(dict)
    child_ids = {}

    # If the archive changes while choosing this generation's two parents,
    # always drawing the newest entry exposes the unwanted child dependency.
    def newest(self, population, weights=None, *, k=1):
        return [population[-1]] * k

    monkeypatch.setattr(random.Random, "choices", newest)
    monkeypatch.setattr(
        algo, "_record", lambda label, row: records.append((label, dict(row)))
    )
    monkeypatch.setattr(
        algo.worker,
        "ask",
        AsyncMock(
            return_value=(
                '{"problem_description":"Incomplete answers",'
                '"implementation_suggestion":"Revise the task-solving skill."}'
            )
        ),
    )
    monkeypatch.setattr(algo, "_can_edit", AsyncMock(return_value=True))

    async def modify(parent, instruction):
        parents.append(parent.id)
        name = next(child_names)
        child = algo._candidate(parent, {"skills/main.md": name})
        child_ids[name] = child.id
        return child, None

    async def score(snapshot, tasks, *, label="evaluation"):
        tasks = tuple(tasks)
        name = snapshot.files["skills/main.md"].content.decode()
        assert label not in stages[name]
        stages[name][label] = tuple(t.task_id for t in tasks)
        if name == "seed":
            assert label == "baseline" and len(tasks) == 300
            correct = [int(t.task_id.split("-")[1]) % 5 < 3 for t in tasks]
        else:
            # The first candidate reaches exactly 24/60. The second leads
            # after the first 200 and can still lose when all 300 are matched.
            solved = (
                {10: 4, 50: 20}
                if name == "borderline"
                else {10: 8, 50: 42, 140: 112, 100: 100 if confirmation_wins else 0}
            )
            correct = [i < solved[len(tasks)] for i in range(len(tasks))]
        return Results(
            (
                Trajectory(
                    task=t,
                    output="right" if ok else "wrong",
                    metrics={"accuracy": int(ok)},
                )
                for t, ok in zip(tasks, correct, strict=True)
            ),
            metric="accuracy",
        )

    monkeypatch.setattr(algo, "_modify", modify)
    monkeypatch.setattr(algo, "_evaluate", score)
    winner = asyncio.run(algo.evolve())

    assert parents == [seed.id, seed.id]
    borderline = stages["borderline"]
    contender = stages["contender"]
    assert list(map(len, borderline.values())) == [10, 50]
    assert list(map(len, contender.values())) == [10, 50, 140, 100]
    assert tuple(borderline.values()) == tuple(contender.values())[:2]
    all_ids = [task_id for stage in contender.values() for task_id in stage]
    assert len(all_ids) == len(set(all_ids)) == 300
    assert set(all_ids) == set(stages["seed"]["baseline"])
    promotions = [row for _, row in records if row.get("kind") == "promote"]
    assert len(promotions) == 1
    assert child_ids["borderline"] in promotions[0]["candidate_ids"]
    assert winner.id == (child_ids["contender"] if confirmation_wins else seed.id)
