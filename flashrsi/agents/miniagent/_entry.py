"""Private process bridge. This adapter is deliberately outside Snapshot rules."""

import asyncio
import inspect
import json
import os
import signal
import sys


async def _run_snapshot(run, request):
    if request.get("system_prompt_append"):
        try:
            inspect.signature(run).bind_partial(system_prompt_append="")
        except TypeError:
            # Older snapshots load their active bundle but lack this run keyword.
            # Add the Worker instructions to that bundle in memory, once. The
            # snapshot's own loader, skills, editor and tools still execute.
            from runtime import workspace

            instructions = request.pop("system_prompt_append")
            load = workspace.load

            def load_worker_bundle(*args, **kwargs):
                workspace.load = load
                bundle = load(*args, **kwargs)
                bundle.system_prompt += "\n\n" + instructions
                return bundle

            workspace.load = load_worker_bundle
            try:
                return await run(**request)
            finally:
                workspace.load = load
    return await run(**request)


async def _main():
    # The adapter gives native tools a chance to reap their own subprocesses.
    if os.name == "posix":
        asyncio.get_running_loop().add_signal_handler(
            signal.SIGTERM, asyncio.current_task().cancel
        )
    request = json.load(sys.stdin)
    # Reserve stdout for the result; harness/tool output goes to stderr.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as result_stream:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        # -I excludes cwd/PYTHONPATH. Only the selected version provides runtime.
        sys.path.insert(0, request["workspace_dir"])
        from runtime.agent import run

        result = await _run_snapshot(run, request)
        print(json.dumps(result, ensure_ascii=False), file=result_stream)


if __name__ == "__main__":
    asyncio.run(_main())
