"""Console progress and lineage diagrams for the HotpotQA DGM runner."""

import asyncio
import json
import random
import re
from collections import defaultdict
from contextvars import ContextVar
from time import perf_counter
from time import time_ns

from PIL import Image, ImageDraw, ImageFont

from flashrsi._records import _config_record, _redact, _trajectory_record
from flashrsi.core import Trajectory
from scripts._experiment_runtime import _CACHE_VERSION, _digest, _read_cache, _save_cache


def attach_progress(algo, *, concurrency=8, reuse_dirs=(), container_image_id=None,
                    verdicts_only=False, gateway_attempts=1):
    """Observe the existing evaluation and editing operations without selecting."""
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("Evaluation concurrency must be a positive integer")
    if type(gateway_attempts) is not int or gateway_attempts < 1:
        raise ValueError("Evaluation gateway attempts must be a positive integer")
    evaluate = algo._evaluate
    rollout = algo.target.rollout
    record = algo._record
    modify = algo._modify
    can_edit = algo._can_edit
    batch = ContextVar("dgm_progress_batch", default=None)
    secrets = algo._runtime_secrets()
    semaphore = asyncio.Semaphore(concurrency)

    async def measured(snapshot, tasks, *, label="evaluation"):
        tasks = tuple(tasks)
        agent_settings = _config_record(algo.target.config)
        agent_settings.pop("source_dir", None)
        signature = _digest({
            "snapshot": snapshot.id,
            "tasks": [_trajectory_record(Trajectory(task=t))["task"] for t in tasks],
            "agent": agent_settings,
            "benchmark": _config_record(algo.benchmark.config)
            if hasattr(algo.benchmark, "config") else dict(algo.benchmark.metadata),
            "benchmark_metadata": _config_record(algo.benchmark.metadata),
            "label": label,
            "container_image_id": container_image_id,
        })
        token = batch.set({
            "label": label, "total": len(tasks), "correct": 0.0, "completed": 0,
            "directory": f"evaluations/{label}-{snapshot.id}", "signature": signature,
        })
        record("evaluation_settings", {
            "snapshot_id": snapshot.id, "label": label, "concurrency": concurrency,
            "container_image_id": container_image_id, "gateway_attempts": gateway_attempts,
        })
        if not verdicts_only:
            print(f"[{label}] 开始评估 {len(tasks)} 题；快照={snapshot.id[:12]}", flush=True)
        try:
            results = await evaluate(snapshot, tasks, label=label)
        finally:
            batch.reset(token)
        if not verdicts_only:
            print(f"[{label}] EM={results.score:.4f}；题数={len(results)}", flush=True)
        return results

    async def progress_rollout(tasks, *, snapshot=None):
        state = batch.get()
        if state is None:
            return await rollout(tasks, snapshot=snapshot)

        async def run_uncached(task, index, name, key, output):
            for attempt in range(1, gateway_attempts + 1):
                result = (await rollout((task,), snapshot=snapshot))[0]
                path = output / "raw" / name
                if result.status != "finished":
                    path = output / "errors" / f"{index + 1:03d}-{time_ns()}.json"
                _save_cache(path, {
                    "version": _CACHE_VERSION, "key": key,
                    "snapshot_id": snapshot.id, "trajectory": _trajectory_record(result),
                }, {"target": algo.target.config, "worker": algo.worker.config})
                if result.status == "finished" or attempt == gateway_attempts:
                    return result
                if not re.match(r"llm_error:\s*Error code:\s*(502|503|504)\b",
                                result.error_message or "", re.I):
                    return result
                await asyncio.sleep(2 ** attempt + random.random())

        async def one(index, task):
            task_record = _trajectory_record(Trajectory(task=task))["task"]
            key = _digest({"signature": state["signature"], "task": task_record})
            name = f"{index + 1:03d}-{key}.json"
            output = algo._run_dir / state["directory"]
            paths = [output, *(root / state["directory"] for root in reuse_dirs)]
            started = perf_counter()
            graded = None
            for folder in paths:
                graded = _read_cache(folder / "tasks" / name, key, task)
                if graded is not None:
                    break
            source = "复用已评分结果" if graded is not None else "完成"
            async with semaphore:
                if graded is None:
                    result = None
                    for folder in paths:
                        result = _read_cache(folder / "raw" / name, key, task)
                        if result is not None:
                            source = "复用模型输出并评分"
                            break
                    if result is None:
                        result = await run_uncached(task, index, name, key, output)
                    if verdicts_only and result.status != "finished":
                        raise RuntimeError(f"{state['label']} {task.task_id} 未评分，"
                                           f"运行出错：{_redact(result.error_message, secrets)}")
                    graded = algo.benchmark.grade((result,))[0]
                    if graded.status == "finished":
                        _save_cache(output / "tasks" / name, {
                            "version": _CACHE_VERSION, "key": key,
                            "snapshot_id": snapshot.id,
                            "trajectory": _trajectory_record(graded),
                        }, {"target": algo.target.config, "worker": algo.worker.config})
                score = graded.metrics[algo.benchmark.primary_metric]
                state["correct"] += score
                state["completed"] += 1
                if verdicts_only:
                    pool = "训练" if algo.config.get("selection_split") == "train" else "验证"
                    phase = {"baseline": f"{pool}·初始", "candidate": f"{pool}·候选",
                             "test": "测试"}[state["label"]]
                    print(f"{phase} {task.task_id} {'成功' if score == 1 else '失败'}",
                          flush=True)
                    return graded
                print(
                    _redact(
                        f"{state['label']} {state['completed']}/{state['total']}: "
                        f"{source} {task.task_id} status={graded.status} EM={score:g} "
                        f"F1={graded.metrics.get('f1', 0):.4f} "
                        f"累计EM={state['correct'] / state['completed']:.4f} "
                        f"耗时={perf_counter() - started:.1f}s",
                        secrets,
                    ),
                    flush=True,
                )
                return graded

        pending = [asyncio.create_task(one(index, task)) for index, task in enumerate(tasks)]
        try:
            return tuple(await asyncio.gather(*pending))
        except BaseException:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            raise

    algo._evaluate = measured
    algo.target.rollout = progress_rollout
    if verdicts_only:
        return

    def progress_record(label, payload):
        record(label, payload)
        if label == "select":
            print(
                f"[第 {payload['step'] + 1}/{algo.config.max_steps} 轮] "
                f"父版本={payload['parent_id'][:12]}；"
                f"dev EM={payload['parent_score']:.4f}；开始诊断",
                flush=True,
            )
        elif label == "diagnosis":
            print(
                f"[诊断完成] 可查阅 {payload['dev_tasks']} 题；"
                f"错题={payload['failed_dev_tasks']}；提出一个修改假设",
                flush=True,
            )
        elif label == "decision":
            kind = payload["kind"]
            if kind == "admit":
                print(
                    f"[本轮结果] {payload['parent_id'][:12]} → "
                    f"{payload['candidate_id'][:12]}；"
                    f"dev EM={payload['score']:.4f}；入档",
                    flush=True,
                )
            elif kind == "decline":
                print(_redact(f"[本轮结果] 未入档；{payload['reason']}", secrets), flush=True)
            elif kind == "promote":
                print(
                    f"[最终选择] {payload['candidate_id'][:12]}；"
                    f"dev EM={payload['score']:.4f}",
                    flush=True,
                )

    async def progress_modify(parent, *args, **kwargs):
        print("[自修改] 父版本正在编辑自身 harness", flush=True)
        candidate, problem = await modify(parent, *args, **kwargs)
        if candidate is not None and not problem:
            print(f"[自修改完成] 候选={candidate.id[:12]}", flush=True)
            changes = []
            for path in parent.changed_paths(candidate):
                if path not in parent.files:
                    kind = "新增"
                elif path not in candidate.files:
                    kind = "删除"
                else:
                    kind = "修改"
                changes.append({"path": path, "kind": kind})
                print(_redact(f"[变更文件] {kind} {path}", secrets), flush=True)
            algo._record("changes", {
                "parent_id": parent.id,
                "candidate_id": candidate.id,
                "files": changes,
            })
        return candidate, problem

    async def progress_can_edit(child):
        print("[编辑能力检查] 子版本正在修改独立测试文件", flush=True)
        passed = await can_edit(child)
        print(f"[编辑能力检查] {'通过' if passed else '失败'}", flush=True)
        return passed

    algo._record = progress_record
    algo._modify = progress_modify
    algo._can_edit = progress_can_edit


def print_settings(algo, *, concurrency=8):
    target, worker = algo.target.config, algo.worker.config
    print(
        f"[运行参数] 算法={algo.name}；协议={algo.config.get('protocol', 'matched')}；"
        f"修改尝试={algo.config.max_steps}；搜索seed={algo.config.seed}",
        flush=True,
    )
    print(
        f"[运行参数] HotpotQA；dev={len(algo.benchmark.dev)}；"
        f"test={len(algo.benchmark.test)}；主指标={algo.benchmark.primary_metric}；"
        f"评测并发={concurrency}",
        flush=True,
    )
    for name, config in (("Target", target), ("Worker", worker)):
        llm = config["llm"]
        print(
            f"[运行参数] {name}={llm['model_name']}；"
            f"推理={llm.get('reasoning_effort')}；max_tokens={llm.get('max_tokens')}；"
            f"max_turns={config.get('max_turns')}；timeout={config.get('timeout')}s",
            flush=True,
        )


def write_evolution(run_dir):
    """Build lineage from recorded admission decisions, including regressions."""
    nodes = {}
    children = defaultdict(list)
    selected = None
    declined = []
    for path in sorted((run_dir / "trajectories").glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        label = path.stem.split("-", 1)[1]
        if label == "scores":
            nodes.setdefault(row["snapshot_id"], {"score": row["score"], "step": 0})
        elif label == "decision":
            if row["kind"] == "admit":
                sid = row["candidate_id"]
                nodes[sid] = {"score": row["score"], "step": row["step"] + 1}
                children[row["parent_id"]].append(sid)
            elif row["kind"] == "promote":
                selected = row["candidate_id"]
            elif row["kind"] == "decline":
                declined.append(row)
    if not nodes:
        return
    ids = {sid: f"V{index}" for index, sid in enumerate(nodes)}
    lines = ["# DGM 演化图", "", "```mermaid", "flowchart TD"]
    console = []
    positions = {}
    leaf = 0

    def visit(sid, depth, prefix="", connector=""):
        nonlocal leaf
        node = nodes[sid]
        marker = " [最终选中]" if sid == selected else ""
        console.append(
            f"{prefix}{connector}{ids[sid]} {sid[:12]} "
            f"dev EM={node['score']:.4f}{marker}"
        )
        rows = children[sid]
        next_prefix = prefix + ("    " if connector == "└── " else "│   ")
        if depth == 0:
            next_prefix = ""
        for index, child in enumerate(rows):
            child_connector = "└── " if index == len(rows) - 1 else "├── "
            visit(child, depth + 1, next_prefix, child_connector)
        if rows:
            y = sum(positions[child][1] for child in rows) / len(rows)
        else:
            y = 95 + leaf * 110
            leaf += 1
        positions[sid] = (35 + depth * 285, y)

    root = next(iter(nodes))
    visit(root, 0)
    for sid, node in nodes.items():
        title = "Seed" if node["step"] == 0 else f"Round {node['step']}"
        lines.append(
            f'  {ids[sid]}["{title} · {sid[:12]} · EM {node["score"]:.4f}"]'
        )
        for child in children[sid]:
            lines.append(f"  {ids[sid]} --> {ids[child]}")
    if selected is not None:
        lines.append(
            f"  style {ids[selected]} fill:#dcfce7,stroke:#15803d,stroke-width:3px"
        )
    lines.extend([
        "```", "", "| 版本 | 轮次 | 完整快照 ID | dev EM |", "|---|---:|---|---:|"
    ])
    for sid, node in nodes.items():
        lines.append(f"| {ids[sid]} | {node['step']} | {sid} | {node['score']:.4f} |")
    for row in declined:
        reason = row["reason"].replace("\n", " ")
        lines.extend(["", f"第 {row['step'] + 1} 轮未入档，原因 {reason}"])
    (run_dir / "evolution.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    width = max(x for x, y in positions.values()) + 290
    height = max(y for x, y in positions.values()) + 90
    image = Image.new("RGB", (int(width), int(height)), "#f8fafc")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=16)
    draw.text(
        (35, 25), "DGM evolution | green = selected | scores = dev EM",
        fill="#0f172a", font=font,
    )
    for parent, rows in children.items():
        x, y = positions[parent]
        for child in rows:
            cx, cy = positions[child]
            draw.line(
                [(x + 235, y), (x + 260, y), (x + 260, cy), (cx - 8, cy)],
                fill="#64748b", width=2,
            )
            draw.polygon([(cx, cy), (cx - 9, cy - 5), (cx - 9, cy + 5)], fill="#64748b")
    for sid, (x, y) in positions.items():
        node = nodes[sid]
        fill, outline = (
            ("#dcfce7", "#15803d") if sid == selected else ("#ffffff", "#94a3b8")
        )
        draw.rounded_rectangle(
            (x, y - 35, x + 235, y + 35), radius=8,
            fill=fill, outline=outline, width=2,
        )
        title = "Seed" if node["step"] == 0 else f"Round {node['step']}"
        draw.text(
            (x + 12, y - 24), f"{ids[sid]}  {title}  {sid[:12]}",
            fill="#0f172a", font=font,
        )
        draw.text(
            (x + 12, y + 4), f"dev EM {node['score']:.4f}",
            fill="#334155", font=font,
        )
    image.save(run_dir / "evolution.png")
    print("\n[演化树]\n" + "\n".join(console), flush=True)
    print(f"[演化图] {run_dir / 'evolution.png'}", flush=True)
    print(f"[演化记录] {run_dir / 'evolution.md'}", flush=True)
