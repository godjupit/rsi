import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from flashrsi.algorithms.dgm._diagnosis import choose_focus, diagnose
from flashrsi.core import Results, Task, Trajectory


def trajectory(i, output="wrong", *, messages=(), error=None):
    return Trajectory(
        task=Task(str(i), f"Question {i}?", "expected"),
        output=output,
        status="error" if error else "finished",
        messages=messages,
        error_message=error,
        metrics={"em": float(output == "expected")},
    )


def parent(*rows):
    return SimpleNamespace(
        snapshot=SimpleNamespace(id="historical-parent"),
        results=Results(rows, metric="em"),
    )


def draw(*numbers):
    return Mock(
        random=Mock(side_effect=numbers), choice=Mock(side_effect=lambda xs: xs[0])
    )


def test_conditional_sampling_order_and_threshold():
    rows = [trajectory(0, ""), *(trajectory(i) for i in range(1, 10))]
    assert choose_focus(parent(*rows), draw(0.24)) == ("empty_outputs", None)
    assert choose_focus(parent(*rows), draw(0.25, 0.24)) == ("stochasticity", None)
    assert choose_focus(parent(*rows), draw(0.25, 0.25)) == ("issue", rows[1])
    assert choose_focus(parent(*rows, trajectory(10)), draw(0.24)) == (
        "stochasticity",
        None,
    )
    assert choose_focus(parent(rows[0]), draw(0.8, 0.8)) == ("issue", rows[0])


def test_context_focus_needs_repeated_errors_in_one_failed_trajectory():
    err = "maximum context length exceeded"
    trace = trajectory(0, messages=({"role": "tool", "content": err},), error=err)
    # One failed event copied into final status doesn't count twice.
    assert choose_focus(parent(trace, trajectory(1, error=err)), draw(0.8)) == (
        "issue",
        trace,
    )
    repeated = trajectory(0, messages=({"error": err}, {"error": err}))
    assert choose_focus(parent(repeated), draw(0.8, 0.24)) == ("context_length", None)
    assert choose_focus(parent(repeated), draw(0.8, 0.25)) == ("issue", repeated)


def test_diagnosis_uses_parent_source_and_passes_parsed_fields_only():
    example = trajectory(1)
    candidate = parent(example)
    fields = {
        "problem_description": "Diagnose answers",
        "implementation_suggestion": "Add a check",
    }
    ask = AsyncMock(
        side_effect=[
            "non-JSON",
            "```json\n" + json.dumps({**fields, "private_notes": "unused"}) + "\n```",
        ]
    )
    algo = Mock(config=SimpleNamespace(max_evidence_chars=1000), worker=Mock(ask=ask))
    algo._runtime_secrets.return_value = ["MY_SECRET"]
    algo._read_text.return_value = {
        "tools/answer.py": "TOOL MY_SECRET",
        "runtime/agent.py": "PARENT_CODE",
    }
    algo._trajectory_evidence.return_value = {
        "error_message": None,
        "messages": [{"role": "assistant", "content": "dev trace"}],
        "output": "wrong",
    }
    reply = asyncio.run(diagnose(algo, candidate, "issue", example))
    assert json.loads(reply) == fields
    prompt = ask.await_args_list[0].args[0]
    assert all(
        text in prompt
        for text in ("PARENT_CODE", "TOOL [REDACTED]", "Question 1?", "dev trace")
    )
    algo._read_text.assert_called_once_with(candidate.snapshot)
    assert ask.await_count == 2

    ask.reset_mock(side_effect=True)
    ask.return_value = "{}"
    with pytest.raises(ValueError, match="invalid JSON"):
        asyncio.run(diagnose(algo, candidate, "stochasticity", None))
    assert ask.await_count == 4
