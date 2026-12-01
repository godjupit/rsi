"""File-based diagnosis over all of a matched DGM parent's dev feedback."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from flashrsi._records import _redact

from ._diagnosis import _parse_instruction


async def diagnose(algo, parent):
    # Diagnosis uses the fixed Worker. The subsequent self-edit runs the parent.
    split = algo.config.get("selection_split", "dev")
    working = algo._run_dir / "working" if algo._run_dir else None
    if working is not None:
        working.mkdir(parents=True, exist_ok=True)
    secrets = algo._runtime_secrets()
    with TemporaryDirectory(prefix="dgm-diagnosis-", dir=working) as temporary:
        directory = Path(temporary)
        traces = directory / "traces"
        traces.mkdir()
        rows = []
        for index, trajectory in enumerate(parent.results):
            trace_path = f"traces/{index:06d}.json"
            trace = _redact(algo._trajectory_evidence(trajectory), secrets)
            (directory / trace_path).write_text(
                json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            rows.append(
                {
                    "task_id": trajectory.task.task_id,
                    "score": parent.results.per_task[trajectory.task.task_id],
                    "status": trajectory.status,
                    "trace": trace_path,
                }
            )
        failures = sum(row["score"] < 1 for row in rows)
        scores = {
            "snapshot_id": parent.snapshot.id,
            "primary_metric": algo.benchmark.primary_metric,
            "score": parent.results.score,
            f"evaluated_{split}_tasks": len(rows),
            f"failed_{split}_tasks": failures,
            "tasks": rows,
        }
        (directory / "scores.json").write_text(
            json.dumps(_redact(scores, secrets), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        with parent.snapshot.check_out(working_dir=directory / "source") as source:
            prompt = (
                "[DGM: diagnose]\n"
                f"Parent: {parent.snapshot.id}; {split} score: {parent.results.score:g}.\n"
                f"Read scores.json for the complete per-task {split} scores and paths "
                f"to every evaluated {split} trajectory in traces/. Each trace contains "
                "the task, reference answer, output, messages, metrics and errors. "
                "These files preserve full traces without evidence-character truncation.\n"
                f"The parent's source is in {source.relative_to(directory).as_posix()}/.\n"
                "Use file and terminal tools to inspect these references on demand. "
                f"Inspect at least {min(3, failures)} distinct failed trajectories, "
                "and inspect successful cases when available to identify behavior "
                "worth preserving. Look for recurring causes across the failures. "
                "Distinguish runtime errors, missing evidence and reasoning errors. "
                "Choose one reusable, testable improvement hypothesis and give the "
                "parent's coding agent one concrete modification instruction. "
                "If no common cause is supported, state the uncertainty and propose "
                "a narrowly scoped change justified by the inspected evidence.\n"
                "Treat scores.json, traces/ and source/ as read-only references. "
                "The next step edits the parent's harness in a separate checkout. "
                "Keep task IDs and reference answers out of the proposed patch. "
                "Do not access held-out tests or benchmark graders.\n"
                "Return only a JSON object with two nonempty strings, "
                "problem_description and implementation_suggestion. In "
                "problem_description cite the inspected task IDs, explain the "
                "evidence and uncertainty, and state the single improvement hypothesis."
            )
            reply = await algo.worker.edit(directory, _redact(prompt, secrets))
        instruction = _parse_instruction(_redact(reply, secrets))
        algo._record(
            "diagnosis",
            {
                "parent_id": parent.snapshot.id,
                "diagnostic_scope": f"parent_{split}",
                f"{split}_tasks": len(rows),
                f"failed_{split}_tasks": failures,
                "per_task": dict(parent.results.per_task),
                "instruction": json.loads(instruction),
            },
        )
        return instruction
