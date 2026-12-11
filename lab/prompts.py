"""Concise prompts for thinker, tooler, and coder.

No forced JSON on the thinker, no knob-hint templates, no outside model references.
"""

from __future__ import annotations

import json
from typing import Any

from lab.data_cache import DEFAULT_MIX
from lab.tools import tool_catalog


def _clip(value: Any, limit: int = 800) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def format_transcript(turns: list[dict[str, Any]], max_turns: int = 8) -> str:
    if not turns:
        return "(no turns yet)"
    lines: list[str] = []
    for t in turns[-max_turns:]:
        role = t.get("role", "?")
        rnd = t.get("round", 0)
        if role == "thinker":
            reasoning = str(t.get("reasoning") or "").strip()
            act = str(t.get("action") or "").strip()
            body = _clip(reasoning, 400)
            if act:
                body = f"{body}\nACTION: {act}".strip()
            if t.get("error"):
                body = f"{body}\nERROR: {t['error']}".strip()
            lines.append(f"[round {rnd}] thinker:\n{body}")
        else:
            label = t.get("tool") or role
            body = _clip(t.get("error") or t.get("output"), 700)
            lines.append(f"[round {rnd}] OBSERVATION [{label}]: {body}")
    return "\n".join(lines)


def thinker_prompt(context: dict[str, Any], turns: list[dict[str, Any]]) -> str:
    return (
        "You are the THINKER in a local RSI research harness.\n"
        "Goal: lower frozen holdout confirm_ppl on the TinyGPT byte trainer (`lab`).\n"
        "Reason freely in plain text, then end your reply with EXACTLY ONE action line:\n"
        "  ACTION: tool <request>\n"
        "  ACTION: code <request>\n"
        '  ACTION: train {"hypothesis": "...", "config": {"lr": 0.001, "steps": 64, "hidden": 32, '
        '"layers": 1, "heads": 1, "seq_len": 32, "batch": 8}, "sources": ["hf:roneneldan/TinyStories:train:10000"]}\n'
        "  ACTION: done\n\n"
        "Guidelines:\n"
        "- Use `ACTION: tool <request>` to search the research corpus (`search_corpus`), read a full past record "
        "(`read_record`), inspect train logs/checkpoints, or check cached data.\n"
        "- Use `ACTION: code <request>` whenever Python analysis helps: inspect loss curves, compare parameter counts "
        "or FLOPs for candidate architectures, analyze cached data statistics, or probe the latest checkpoint.\n"
        "- When ready to train, emit `ACTION: train {...}` with ALL 7 config keys (`lr`, `steps`, `hidden`, "
        "`layers`, `heads`, `seq_len`, `batch`, plus optional `seed`) and `hidden % heads == 0`. "
        "Never leave placeholders; put the complete JSON on one line.\n"
        "- Keeping `hidden`, `layers`, `heads`, `seq_len` identical to the parent checkpoint resumes weights; "
        "changing them trains from scratch.\n"
        "- Do not repeat a tool or code call you already ran this cycle.\n\n"
        f"State:\n{json.dumps(context, indent=2, sort_keys=True, default=str)}\n\n"
        f"Default sources: {list(DEFAULT_MIX)}\n\n"
        f"Current research transcript:\n{format_transcript(turns)}\n"
    )


def tooler_prompt(request: str, context: dict[str, Any], turns: list[dict[str, Any]]) -> str:
    return (
        "You are the TOOLER. Turn the thinker's request into ONE JSON tool call and nothing else:\n"
        '{"tool": "<name>", "args": {...}}\n\n'
        f"Request: {request}\n\n"
        f"Available tools:\n{tool_catalog()}\n\n"
        f"State summary:\n{_clip(context, 1200)}\n\n"
        f"Recent transcript:\n{format_transcript(turns, max_turns=4)}\n"
    )


def coder_prompt(
    request: str,
    context: dict[str, Any],
    turns: list[dict[str, Any]],
    *,
    default_path: str,
) -> str:
    return (
        "You are the CODER. Write ONE self-contained Python script to satisfy the request.\n"
        f"Request: {request}\n"
        f'Reply with a ```python code block (saved as {default_path} and executed) '
        'or JSON {"path": "<rel>.py", "content": "<source>", "run": true, "args": []}.\n'
        "Rules:\n"
        "- Print a concise final JSON summary line to stdout.\n"
        "- `lab.train.loop` (`build_model`, `load_checkpoint`) and `torch` are importable.\n"
        "- `os.environ['LAB_RUN_DIR']` points to the run directory for read-only inspection of logs/checkpoints/corpus.\n"
        "- Never read `frozen_eval` or `lm_confirm`.\n"
        "- Keep scripts short and fast (CPU by default, respect `LAB_TRAIN_DEVICE`).\n\n"
        f"State summary:\n{_clip(context, 1200)}\n\n"
        f"Recent transcript:\n{format_transcript(turns, max_turns=4)}\n"
    )
