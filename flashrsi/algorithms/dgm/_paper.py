"""DGM's SWE-bench search schedule applied to the shared HotpotQA dev split.

Section 4.2 of https://arxiv.org/html/2505.22954v1 describes the 200-task
stage. An edit probe substitutes for a coding task's nonempty patch. Only
after search do we compare the finalist and the seed on the full shared dev.
"""

import asyncio
import random

from flashrsi.core import Results

from . import _Entry
from ._diagnosis import choose_focus, diagnose


async def _propose(algo, parent, focus, example, trial, dev, previous_scores):
    def decline(reason):
        algo._record("decision", {**trial, "kind": "decline", "reason": reason})

    try:
        instruction = await diagnose(algo, parent, focus, example)
    except (ValueError, RuntimeError) as exc:
        decline(f"diagnosis failed: {exc}")
        return None
    child, problem = await algo._modify(parent.snapshot, instruction)
    if problem:
        decline(problem)
        return None
    trial["candidate_id"] = child.id
    if not await algo._can_edit(child):
        decline("child did not complete the independent file-editing probe")
        return None

    # Reuse previous stages so a given child answers each dev question once.
    first = await algo._evaluate(child, dev[:10], label="candidate_small")
    algo._check_scores(first)
    if not algo._has_response(first):
        decline("no finished, nonempty answer on the initial ten tasks")
        return None
    second = await algo._evaluate(child, dev[10:60], label="candidate_medium")
    metric = algo.benchmark.primary_metric
    results = Results(first + second, metric=metric)
    algo._check_scores(results)
    trial["dev_score_at_60"] = results.score
    # Compare like with like, using the same 60 tasks for all previous parents.
    # Both siblings see the archive as it was at the start of the generation.
    if results.score > 0.4 and sum(s > results.score for s in previous_scores) < 2:
        third = await algo._evaluate(child, dev[60:200], label="candidate_large")
        algo._check_scores(third)
        results = Results(results + third, metric=metric)
    return _Entry(child, results)


async def evolve_paper(algo):
    seed = algo.target.snapshot
    dev = tuple(algo.benchmark.dev)
    baseline = await algo._evaluate(seed, dev, label="baseline")
    algo._check_scores(baseline)
    if not algo._has_response(baseline[:10]):
        raise RuntimeError(
            "DGM seed produced no usable answer on its initial dev stage"
        )
    archive = [_Entry(seed, baseline[:200])]
    admitted = {seed.id}
    algo._record("scores", {"snapshot_id": seed.id, "score": baseline.score})
    rng = random.Random(algo.config.seed)
    for generation in range(1, algo.config.generations + 1):
        # Independent draws with replacement, before either child can enter.
        parents = [algo._select_parent(archive, rng) for _ in range(2)]
        if parents[0] is None:
            break
        previous_scores = [entry.results[:60].score for entry in archive]
        batch = []
        for slot, parent in enumerate(parents, 1):
            focus, example = choose_focus(parent, rng)
            trial = {
                "generation": generation,
                "slot": slot,
                "step": 2 * (generation - 1) + slot - 1,
                "parent_id": parent.snapshot.id,
                "parent_score": parent.results.score,
                "parent_children": parent.children,
                "diagnostic_focus": focus,
                "diagnostic_task_id": example.task.task_id if example else None,
            }
            algo._record("select", trial)
            batch.append((parent, focus, example, trial))
        async with asyncio.TaskGroup() as group:
            jobs = [
                group.create_task(_propose(algo, *proposal, dev, previous_scores))
                for proposal in batch
            ]
        # Commit the generation in draw order, independent of model latencies.
        for (parent, _, _, trial), job in zip(batch, jobs, strict=True):
            child = job.result()
            if child is None:
                continue
            if child.snapshot.id in admitted:
                algo._record(
                    "decision",
                    {
                        **trial,
                        "kind": "decline",
                        "reason": "snapshot already in archive",
                    },
                )
                continue
            admitted.add(child.snapshot.id)
            archive.append(child)
            parent.children += 1
            algo._record(
                "decision",
                {
                    **trial,
                    "kind": "admit",
                    "score": child.results.score,
                    "dev_tasks": len(child.results),
                },
            )

    # Compare the best fully staged child with the seed on the identical full
    # dev split used by Meta-Harness. Held-out test is only read by the runner.
    finalists = [entry for entry in archive[1:] if len(entry.results) == 200]
    winner, winning_score = seed, baseline.score
    if finalists:
        best = max(finalists, key=lambda entry: entry.results.score)
        confirmed = best.results
        if len(dev) > 200:
            rest = await algo._evaluate(
                best.snapshot, dev[200:], label="candidate_confirm"
            )
            algo._check_scores(rest)
            confirmed = Results(confirmed + rest, metric=algo.benchmark.primary_metric)
        algo._record(
            "finalist",
            {
                "candidate_id": best.snapshot.id,
                "dev_tasks": len(confirmed),
                "score": confirmed.score,
            },
        )
        if confirmed.score > baseline.score:
            winner, winning_score = best.snapshot, confirmed.score
    return algo._promote(
        seed,
        winner,
        score=winning_score,
        baseline_score=baseline.score,
        candidate_ids=[entry.snapshot.id for entry in archive],
    )
