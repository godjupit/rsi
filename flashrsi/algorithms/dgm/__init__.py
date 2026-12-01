"""Darwin Gödel Machine adapted to FlashRSI's dev/test evaluation protocol.

The original coding benchmarks check for a nonempty task patch as evidence of
editing ability. For QA we exercise the child's editor on an independent file.
Reference: https://arxiv.org/abs/2505.22954, Appendix C.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from flashrsi.core import Algorithm, Results, Snapshot
from flashrsi.core.snapshot import discard_runtime_files


@dataclass
class _Entry:
    snapshot: Snapshot
    results: Results
    children: int = 0

    @property
    def weight(self) -> float:
        fitness = 1 / (1 + math.exp(-10 * (self.results.score - 0.5)))
        return fitness / (1 + self.children)


class DGM(Algorithm):
    """Select archived parents by fitness and child count; let each edit itself."""

    name = "dgm"
    description = "Evolve self-editing agents with DGM archive-based parent sampling."
    evolve_scope = {"*"}
    _defaults = {"max_steps": 5, "seed": 42, "max_evidence_chars": 30000}
    _ranges = {
        "max_steps": (int, 1),
        "seed": int,
        "max_evidence_chars": (int, 1),
    }

    def _normalize(self) -> None:
        if self.config.get("protocol") == "swe_paper":
            generations = self.config.setdefault("generations", 40)
            if type(generations) is not int or generations < 1:
                raise ValueError("DGM paper generations must be a positive integer")
            self.config.max_steps = 2 * generations

    def _check(self) -> None:
        protocol = self.config.get("protocol", "matched")
        if protocol not in ("matched", "swe_paper"):
            raise ValueError(f"Unsupported DGM protocol: {protocol}")
        selection = self.config.get("selection_split", "dev")
        if selection not in ("dev", "train") or (
            selection == "train" and protocol != "matched"
        ):
            raise ValueError("Training-set selection requires the matched DGM protocol")
        if protocol == "swe_paper" and len(self.benchmark.dev) < 200:
            raise ValueError("DGM SWE paper stages require at least 200 dev tasks")
        if not getattr(self.benchmark, selection):
            raise ValueError(f"DGM requires a non-empty {selection} split")
        if self.worker.config.get("type", "agent") != "agent":
            raise ValueError("DGM requires algorithm.worker.type: agent")
        if self.worker.snapshot.root_id != self.target.snapshot.root_id:
            raise ValueError(
                "DGM self-editing requires the same target and worker harness. "
                "Use the same name and source_dir for agent and algorithm.worker."
            )

    @staticmethod
    def _select_parent(archive: list[_Entry], rng: random.Random) -> _Entry | None:
        eligible = [entry for entry in archive if entry.results.score < 1]
        if not eligible:
            return None
        return rng.choices(eligible, weights=[entry.weight for entry in eligible])[0]

    async def evolve(self) -> Snapshot:
        if self.config.get("protocol") == "swe_paper":
            from ._paper import evolve_paper

            return await evolve_paper(self)
        selection = self.config.get("selection_split", "dev")
        seed, tasks = self.target.snapshot, getattr(self.benchmark, selection)
        baseline = await self._evaluate(seed, tasks, label="baseline")
        self._check_scores(baseline)
        if not self._has_response(baseline):
            raise RuntimeError(f"DGM seed produced no finished, nonempty {selection} output")
        archive = [_Entry(seed, baseline)]
        admitted = {seed.id}
        best = archive[0]
        rng = random.Random(self.config.seed)
        self._record("scores", {"snapshot_id": seed.id, "score": baseline.score})

        for step in range(self.config.max_steps):
            parent = self._select_parent(archive, rng)
            if parent is None:
                break
            trial = {
                "step": step,
                "parent_id": parent.snapshot.id,
                "parent_score": parent.results.score,
                "parent_children": parent.children,
                "diagnostic_scope": f"parent_{selection}",
                "diagnostic_tasks": len(parent.results),
            }
            self._record("select", trial)
            try:
                instruction = await self._diagnose(parent)
            except (ValueError, RuntimeError) as exc:
                self._record(
                    "decision",
                    {**trial, "kind": "decline", "reason": f"diagnosis failed: {exc}"},
                )
                continue
            candidate, problem = await self._modify(parent.snapshot, instruction)
            if candidate is not None:
                trial["candidate_id"] = candidate.id
                if candidate.id in admitted:
                    problem = "snapshot already in archive"
                elif not await self._can_edit(candidate):
                    problem = "child did not complete the file-editing probe"
            if problem:
                self._record(
                    "decision", {**trial, "kind": "decline", "reason": problem}
                )
                continue

            results = await self._evaluate(candidate, tasks, label="candidate")
            self._check_scores(results)
            if not self._has_response(results):
                self._record(
                    "decision",
                    {
                        **trial,
                        "kind": "decline",
                        "reason": f"no finished, nonempty {selection} output",
                    },
                )
                continue
            child = _Entry(candidate, results)
            improved = results.score > best.results.score
            archive.append(child)
            admitted.add(candidate.id)
            parent.children += 1
            if improved:
                best = child
            self._record(
                "decision",
                {
                    **trial,
                    "kind": "admit",
                    "score": results.score,
                    "improved_best": improved,
                },
            )

        return self._promote(
            seed,
            best.snapshot,
            score=best.results.score,
            baseline_score=baseline.score,
            candidate_ids=[entry.snapshot.id for entry in archive],
        )

    @staticmethod
    def _check_scores(results: Results) -> None:
        if any(not 0 <= score <= 1 for score in results.per_task.values()):
            raise ValueError("DGM requires primary metric scores in [0, 1]")

    @staticmethod
    def _has_response(results: Results) -> bool:
        return any(t.status == "finished" and t.output.strip() for t in results)

    async def _diagnose(self, parent: _Entry) -> str:
        from ._feedback import diagnose

        return await diagnose(self, parent)

    async def _modify(
        self, parent: Snapshot, instruction: str
    ) -> tuple[Snapshot | None, str | None]:
        prompt = (
            "[DGM: self-modify]\nYou are the selected parent agent. Edit the copy "
            "of your own harness in the working directory to implement this "
            "improvement. Preserve your ability to use tools and edit code in "
            "future generations. Return a brief account of the actual edits.\n"
            f"Editable components: {json.dumps(dict(parent.component_rules))}\n"
            f"Modification instruction:\n{instruction}"
        )
        working = self._run_dir / "working" if self._run_dir else None
        with parent.check_out(working_dir=working) as directory:
            try:
                await self.worker.edit(directory, prompt, snapshot=parent)
            except RuntimeError as exc:
                return None, f"parent self-edit failed: {exc}"
            discard_runtime_files(directory)
            try:
                child = self._commit(parent, directory)
            except ValueError as exc:
                return None, str(exc)
        if not parent.changed_paths(child):
            return None, "the parent harness was left unchanged"
        return child, None

    async def _can_edit(self, child: Snapshot) -> bool:
        before = "def add(a, b):\n    return a - b\n"
        after = before.replace("a - b", "a + b")
        with TemporaryDirectory(prefix="dgm-edit-check-") as scratch:
            directory = Path(scratch)
            source = directory / "probe.py"
            source.write_text(before, encoding="utf-8")
            try:
                await self.worker.edit(
                    directory,
                    "[DGM: edit check]\nIn probe.py replace 'a - b' with 'a + b'. "
                    "Preserve the rest of the file and save the edit.",
                    snapshot=child,
                )
            except RuntimeError as exc:
                self._record(
                    "edit_check_error", {"snapshot_id": child.id, "error": str(exc)}
                )
                return False
            return (
                not source.is_symlink()
                and source.is_file()
                and source.read_bytes().strip() == after.strip().encode()
            )
