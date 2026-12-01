"""SWE-bench DGM diagnosis choices, expressed for a short-answer QA agent."""

from __future__ import annotations

import json
import re

from flashrsi._records import _redact

_OVERFLOW = re.compile(
    r"input is too long for (?:the )?requested model|maximum context length|"
    r"context_length_exceeded|context window exceeded|context length exceeded",
    re.IGNORECASE,
)
_FOCUS = {
    "empty_outputs": "Make the QA agent reliably deliver a nonempty final answer.",
    "stochasticity": (
        "Design a way to make answers more reliable across stochastic model runs. "
        "Single-run dev scores do not measure run-to-run variance."
    ),
    "context_length": (
        "Prevent repeated context-window errors while preserving the evidence "
        "needed to answer a question."
    ),
    "issue": "Diagnose the scored QA attempt and identify a reusable improvement.",
}


def _repeated_overflow(trace):
    # Only count runtime-reported errors. The question, assistant speculation,
    # or a second spelling of the same API error is not a second failed request.
    events = []
    for message in trace.messages:
        error = message.get("error") or message.get("error_message")
        if not error and message.get("role") in {"tool", "error"}:
            error = message.get("content")
        if isinstance(error, str):
            events.extend(error.splitlines())
    summary = (trace.error_message or "").splitlines()
    # The final status can repeat an event already present in the trace.
    return any(
        sum(bool(_OVERFLOW.search(line)) for line in lines) >= 2
        for lines in (events, summary)
    )


def choose_focus(parent, rng):
    """Use the author's conditional draws in order; each proposal has one focus."""
    results = parent.results
    failures = [t for t in results if results.per_task[t.task.task_id] < 1]
    if not failures:
        raise ValueError("A DGM diagnosis requires a parent with unsolved dev tasks")
    empty = sum(not t.output.strip() for t in results)
    if empty * 10 >= len(results) and rng.random() < 0.25:
        return "empty_outputs", None
    if rng.random() < 0.25:
        return "stochasticity", None
    if any(_repeated_overflow(t) for t in failures) and rng.random() < 0.25:
        return "context_length", None

    # An empty QA answer corresponds to an empty patch in the SWE implementation.
    # When every failed QA answer is empty, still supply an actual failure trace.
    unresolved = [t for t in failures if t.output.strip()]
    return "issue", rng.choice(unresolved or failures)


def _excerpt(text, limit):
    if len(text) <= limit:
        return text
    marker = "\n[…]\n"
    if limit <= len(marker):
        return text[:limit]
    kept = limit - len(marker)
    tail = kept // 2
    return text[: kept - tail] + marker + (text[-tail:] if tail else "")


def _source_excerpt(files, limit):
    # Give each file space, including the runtime and tools. Short files release
    # their unused space to the longer ones.
    sections = []
    ordered = sorted(files, key=lambda name: (len(files[name]), name))
    remaining = limit
    for index, name in enumerate(ordered):
        share = remaining // (len(ordered) - index)
        heading = f"\n--- {name} ---\n"
        section = heading[:share] + _excerpt(files[name], max(0, share - len(heading)))
        sections.append(section)
        remaining -= len(section)
    return "".join(sections)


def _diagnostic_evidence(algo, parent, example, budget):
    results = parent.results
    stats = (
        f"Evaluated {len(results)} dev tasks; score {results.score:g}; "
        f"empty answers {sum(not t.output.strip() for t in results)}."
    )
    if example is None:
        return stats
    trace = algo._trajectory_evidence(example)
    fields = [
        (
            "Result",
            json.dumps(
                {
                    "score": results.per_task[example.task.task_id],
                    "output": trace["output"],
                    "reference": example.task.ground_truth,
                    "error": trace["error_message"],
                },
                ensure_ascii=False,
            ),
        ),
        ("Question and supplied context", example.task.question),
        ("Agent log", json.dumps(trace["messages"], ensure_ascii=False)),
    ]
    share = max(0, (budget - len(stats)) // len(fields))
    return stats + "".join(
        _excerpt(f"\n{key}: {value}", share) for key, value in fields
    )


def _parse_instruction(text):
    text = text.strip()
    if text.startswith("```"):
        header, _, body = text.partition("\n")
        if header.strip().lower() in {"```", "```json"} and body.endswith("```"):
            text = body[:-3].strip()
    obj = json.loads(text)
    keys = ("problem_description", "implementation_suggestion")
    if not isinstance(obj, dict) or not all(
        isinstance(obj.get(k), str) and obj[k].strip() for k in keys
    ):
        raise ValueError("Incomplete diagnosis")
    return json.dumps({k: obj[k].strip() for k in keys}, ensure_ascii=False)


async def diagnose(algo, parent, kind, example):
    """Ask the fixed diagnosis worker about the chosen parent's actual source."""
    if kind not in _FOCUS or (kind == "issue") != (example is not None):
        raise ValueError("Invalid DGM diagnosis focus or example")
    limit = algo.config.max_evidence_chars
    evidence = _diagnostic_evidence(algo, parent, example, limit // 2)[:limit]
    source = _source_excerpt(algo._read_text(parent.snapshot), limit - len(evidence))
    prompt = _redact(
        f"[DGM: diagnose]\n{_FOCUS[kind]}\n"
        "Propose a single implementable change to the parent agent that can generalize "
        "to other tasks. Treat the source and dev logs as evidence. Keep references "
        "and task-specific answers out of the proposed patch. Return a JSON object "
        "with potential_improvements, improvement_proposal, and the two nonempty "
        "strings problem_description and implementation_suggestion.\n"
        f"Parent {parent.snapshot.id}\nDev evidence:\n{evidence}\n"
        f"Parent source and tools:{source}",
        algo._runtime_secrets(),
    )
    # The upstream default allows three retries following the initial answer.
    for attempt in range(4):
        reply = await algo.worker.ask(prompt)
        try:
            return _parse_instruction(reply)
        except ValueError:
            if attempt == 0:
                prompt += (
                    "\nReturn a valid JSON object with both required nonempty strings."
                )
    raise ValueError("DGM diagnosis returned invalid JSON in four attempts")
