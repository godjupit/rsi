"""Worker role instructions survive activation of archived MiniAgent runtimes."""

import asyncio
import sys
from types import SimpleNamespace

from flashrsi.agents.miniagent._entry import _run_snapshot


def test_old_runtime_uses_selected_harness_for_worker_once(monkeypatch):
    def load(path):
        return SimpleNamespace(system_prompt=f"{path} skill", tools=["parent_tool"])

    workspace = SimpleNamespace(load=load)
    monkeypatch.setitem(sys.modules, "runtime", SimpleNamespace(workspace=workspace))

    async def legacy_run(workspace_dir):
        bundle = workspace.load(workspace_dir)
        nested = workspace.load("nested")
        return bundle.system_prompt, bundle.tools, nested.system_prompt

    request = {"workspace_dir": "parent", "system_prompt_append": "Worker role"}
    result = asyncio.run(_run_snapshot(legacy_run, request))
    assert result == ("parent skill\n\nWorker role", ["parent_tool"], "nested skill")
    assert workspace.load is load


def test_extensible_runtime_receives_worker_instructions_natively():
    async def current_run(**kwargs):
        return kwargs["system_prompt_append"]

    request = {"system_prompt_append": "Worker role"}
    assert asyncio.run(_run_snapshot(current_run, request)) == "Worker role"
