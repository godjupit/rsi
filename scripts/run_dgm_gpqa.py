"""Run matched DGM on the fixed GPQA Main training and test partitions."""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flashrsi._records import _redact, _secrets  # noqa: E402
from flashrsi.config import load_config  # noqa: E402
from flashrsi.integrations._docker import _docker  # noqa: E402
from flashrsi.runner import _prepare, _run_prepared  # noqa: E402
from scripts._dgm_reporting import attach_progress  # noqa: E402
from scripts._dgm_resume import attach_replay  # noqa: E402
from scripts._mimo_profile import mimo_overrides  # noqa: E402


def settings(args):
    # Inherit the same seed MiniAgent, DGM protocol, budgets and timeouts.
    cfg = load_config(
        ROOT / "examples/quickstarts/dgm_hotpotqa_flash_low.yaml",
        overrides=mimo_overrides(),
    )
    cfg.run.output_dir = str(ROOT / "runs/dgm-gpqa-mimo")
    cfg.benchmark = {"name": "gpqa", "split": "auto", "seed": 42}
    cfg.algorithm.selection_split = "train"
    cfg.algorithm.max_steps = args.max_steps
    return load_config(overrides=cfg)


async def run(cfg, args):
    algorithm = await _prepare(cfg)
    bench = algorithm.benchmark
    counts = {name: len(ids) for name, ids in bench.partition_ids.items()}
    ids = [rid for group in bench.partition_ids.values() for rid in group]
    if (
        counts != {"train": 150, "test": 150, "unused": 148}
        or len(set(ids)) != 448
        or bench.dev
    ):
        raise ValueError("Unexpected GPQA split membership")
    image = await _docker(
        "image", "inspect", "-f", "{{.Id}}", cfg.agent.container_image, timeout=15
    )
    image_id = image.stdout.strip()
    roots = (
        attach_replay(
            algorithm, args.resume, cfg, container_image_id=image_id, quiet=True
        )
        if args.resume
        else []
    )
    if args.check_only:
        print(
            f"GPQA Main  训练=150  测试=150  留存=148  并发={args.concurrency}  "
            f"轮数={cfg.algorithm.max_steps}"
        )
        return
    attach_progress(
        algorithm,
        concurrency=args.concurrency,
        reuse_dirs=roots,
        container_image_id=image_id,
        verdicts_only=True,
        gateway_attempts=3,
    )
    try:
        await _run_prepared(cfg, algorithm, emit_summary=False)
    finally:
        if algorithm._run_dir is not None:
            manifest = {
                "source": dict(bench.metadata),
                "seed": cfg.benchmark.seed,
                "counts": counts,
                "ids": bench.partition_ids,
            }
            (algorithm._run_dir / "gpqa-splits.json").write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument(
        "--concurrency", type=int, default=2,
        help="Maximum number of tasks evaluated at once (default: %(default)s)",
    )
    parser.add_argument("--resume", type=Path, help="Resume a GPQA run directory")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if min(args.max_steps, args.concurrency) < 1:
        parser.error("--max-steps and --concurrency must be positive")
    if args.resume:
        args.resume = args.resume.resolve()
    os.chdir(ROOT)
    cfg = settings(args)
    try:
        asyncio.run(run(cfg, args))
    except Exception as exc:
        secrets = [cfg.agent.llm.base_url, *_secrets(cfg), *_secrets(os.environ)]
        parser.exit(1, _redact(str(exc) or type(exc).__name__, secrets) + "\n")


if __name__ == "__main__":
    main()
