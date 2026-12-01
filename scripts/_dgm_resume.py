"""Replay saved DGM stages and let the existing task cache finish partial batches."""

import json
from dataclasses import replace
from pathlib import Path

import yaml

from flashrsi._records import _config_record, _trajectory_record
from flashrsi.core import Results, Snapshot, Trajectory
from scripts._experiment_runtime import _digest, _restore


def _settings(config):
    values = _config_record(config)
    values.pop("run", None)
    # Search can be extended and source checkouts can be relocated.
    values["algorithm"].pop("max_steps", None)
    values["agent"].pop("source_dir", None)
    values["algorithm"].get("worker", {}).pop("source_dir", None)
    return values


def attach_replay(algo, directory, config, *, container_image_id=None, quiet=False):
    directory = Path(directory).expanduser().resolve()
    saved = yaml.safe_load((directory / "config.yaml").read_text())
    if _settings(saved) != _settings(config):
        raise ValueError("Resume requires matching benchmark, agent and search settings")
    steps, evaluations = {}, {}
    roots = [directory]
    current = None
    for path in sorted((directory / "trajectories").glob("*.json")):
        row = json.loads(path.read_text())
        label = path.stem.split("-", 1)[1]
        if (
            label == "evaluation_settings"
            and container_image_id is not None
            and row.get("container_image_id") not in (None, container_image_id)
        ):
            raise ValueError("Resume container image differs from the saved evaluation")
        if label == "resume":
            roots.extend(Path(root) for root in row["source_directories"])
        elif label == "select":
            current = steps.setdefault(row["step"], {})
            current["selection"] = row
        elif label in {"baseline", "candidate", "test"}:
            evaluations[(row["snapshot_id"], label)] = path
        if current is not None:
            if label == "diagnosis":
                current["diagnosis"] = row
            elif label == "changes" or (
                label == "evaluation_settings" and row["label"] == "candidate"
            ):
                current["candidate_id"] = row.get("candidate_id", row.get("snapshot_id"))
            elif label == "decision" and row["kind"] != "promote":
                current["decision"] = row
                if row.get("candidate_id"):
                    current["candidate_id"] = row["candidate_id"]
            if label == "candidate" or (
                label == "evaluation_settings" and row["label"] == "candidate"
            ):
                current["passed_edit_check"] = True
    roots = list(dict.fromkeys(roots))
    record, evaluate = algo._record, algo._evaluate
    diagnose, modify, can_edit = algo._diagnose, algo._modify, algo._can_edit
    active = {}
    announced = False

    def replay_record(label, payload):
        nonlocal active
        if label == "select":
            active = steps.get(payload["step"], {})
            previous = active.get("selection")
            if previous and previous["parent_id"] != payload["parent_id"]:
                raise ValueError("Resumed DGM parent selection differs from saved history")
        record(label, payload)

    async def replay_evaluate(snapshot, tasks, *, label="evaluation"):
        nonlocal announced
        if not announced:
            record("resume", {"source_directories": [str(root) for root in roots]})
            if not quiet:
                print(f"[续跑] 读取历史阶段和逐题缓存 {directory}", flush=True)
            announced = True
        tasks = tuple(tasks)
        path = evaluations.get((snapshot.id, label))
        if path is not None:
            row = json.loads(path.read_text())
            seen = {path.resolve()}
            while "trajectories" not in row and row.get("reused_from"):
                linked = Path(row["reused_from"])
                if not linked.is_file() or linked.resolve() in seen:
                    break
                seen.add(linked.resolve())
                row = json.loads(linked.read_text())
            if "trajectories" in row:
                rows = row["trajectories"]
                if len(rows) != len(tasks):
                    raise ValueError("Saved evaluation has a different task count")
                restored = []
                for task, trace in zip(tasks, rows, strict=True):
                    expected = _trajectory_record(Trajectory(task=task))["task"]
                    if _digest(trace["task"]) != _digest(expected):
                        raise ValueError("Saved evaluation has a different task")
                    restored.append(replace(_restore(trace, task), metrics={}))
                results = Results(algo.benchmark.grade(tuple(restored)),
                                  metric=algo.benchmark.primary_metric)
                if any(dict(t.metrics) != r["metrics"] for t, r in zip(results, rows)):
                    raise ValueError("Saved evaluation scores differ from the current grader")
                algo._save_snapshot(snapshot)
                record(label, {"snapshot_id": snapshot.id, "reused_from": str(path),
                               "task_count": len(results), "score": results.score})
                if not quiet:
                    print(f"[续跑] 复用 {label} 的 {len(results)} 道已评分题", flush=True)
                return results
        return await evaluate(snapshot, tasks, label=label)

    async def replay_diagnose(parent):
        if "diagnosis" in active:
            row = {**active["diagnosis"], "reused_from": str(directory)}
            algo._record("diagnosis", row)
            return json.dumps(row["instruction"], ensure_ascii=False)
        decision = active.get("decision", {})
        reason = decision.get("reason", "")
        if decision.get("kind") == "decline" and reason.startswith("diagnosis failed: "):
            raise ValueError(reason.removeprefix("diagnosis failed: "))
        return await diagnose(parent)

    async def replay_modify(parent, instruction):
        sid = active.get("candidate_id")
        if sid:
            child = Snapshot.load(directory / "snapshots" / f"{sid}.json")
            if child.parent_id != parent.id:
                raise ValueError("Saved candidate has a different parent")
            parent.changed_paths(child)
            algo._save_snapshot(child)
            if not quiet:
                print(f"[续跑] 复用已修改候选 {child.id[:12]}", flush=True)
            return child, None
        decision = active.get("decision", {})
        if decision.get("kind") == "decline":
            return None, decision["reason"]
        return await modify(parent, instruction)

    async def replay_can_edit(child):
        if active.get("candidate_id") == child.id:
            if active.get("passed_edit_check"):
                return True
            if "edit" in active.get("decision", {}).get("reason", ""):
                return False
        return await can_edit(child)

    algo._record, algo._evaluate = replay_record, replay_evaluate
    algo._diagnose, algo._modify, algo._can_edit = (
        replay_diagnose, replay_modify, replay_can_edit
    )
    return roots
