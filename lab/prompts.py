"""Prompts for thinker, tooler, and coder.

Role models were SFT'd on these exact prompt layouts (thinker_sft / tooler_sft);
keep them byte-compatible. No outside model references.
"""

from __future__ import annotations

import json
from typing import Any

from lab.data_cache import DEFAULT_MIX


def _clip(value: Any, limit: int = 800) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)
    return text if len(text) <= limit else text[: limit - 3] + "..."


_CFG_KEYS = ("lr", "steps", "hidden", "layers", "heads", "seq_len")
_BASE_CFG = {"lr": 0.001, "steps": 64, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32}

# Only tools that exist in this harness AND in the tooler's training catalog are listed.
_TOOLER_CATALOG = (
    "list_episodes {n?: int, query?: str} — past train+eval episodes (id, confirm_ppl, title)\n"
    "list_files {path?: str} — list sandbox files\n"
    "read_episode {id: str} — full episode card: config, metrics, verdict\n"
    "read_file {path: str} — read a sandbox file\n"
    "read_record {id: str} — full episode record: reasoning, config, curve, eval, verdict\n"
    "read_train_log {job_id?: str, tail?: int} — job dict + train.log tail\n"
    "run_python {path: str, args?: list[str], timeout_s?: number} — run an existing sandbox script\n"
    "search_corpus {query: str, k?: int} — BM25 search over all past episode records\n"
    "write_and_run {path: str, content: str, args?: list[str], timeout_s?: number} — write a python script and run it\n"
    "write_file {path: str, content: str} — write a sandbox file"
)


def _fmt_cfg(cfg: dict[str, Any] | None) -> str:
    cfg = cfg or {}
    return " ".join(f"{k}={cfg[k]}" for k in _CFG_KEYS if k in cfg) or "-"


def _observation(ctx: dict[str, Any]) -> str:
    recent = list(ctx.get("recent_cycles") or [])
    best = ctx.get("best_holdout") or {}
    last_ev = ctx.get("last_eval") or {}
    last_ppl = last_ev.get("confirm_ppl") if last_ev.get("confirm_ppl") is not None else best.get("confirm_ppl")
    last_src = last_ev.get("confirm_source") or "frozen_holdout"
    lines = [
        f"cycle={ctx.get('cycle')} phase=research trial=0/1",
        f"last_eval.confirm_ppl={last_ppl} source={last_src}",
        f"subject_checkpoint={ctx.get('subject_checkpoint')}",
        f"last_checkpoint={ctx.get('last_checkpoint')}",
    ]
    if best.get("confirm_ppl") is not None:
        lines.append(f"best_episode={best.get('id')} confirm_ppl={best.get('confirm_ppl')}")
    else:
        scored = [r for r in recent if r.get("confirm_ppl") is not None]
        if scored:
            b = min(scored, key=lambda r: float(r["confirm_ppl"]))
            lines.append(f"best_episode={b.get('id')} confirm_ppl={b.get('confirm_ppl')}")
    if recent:
        lines.append("episodes (last 6):")
        for r in recent[-6:]:
            cfg = r.get("config") or {}
            bits = "".join(f" {k}={cfg[k]}" for k in (*_CFG_KEYS, "batch") if k in cfg)
            lines.append(f"  - {r.get('id')} confirm_ppl={r.get('confirm_ppl')} status={r.get('verdict')}{bits} :: {_clip(r.get('hypothesis') or '', 100)}")
    else:
        lines.append("episodes: none yet")
    lines.append(f"data_cache={list(ctx.get('cached_data_files') or [])[:8]} default_mix={list(DEFAULT_MIX)}")
    lines.append(f"research_budget: tool_calls={ctx.get('tool_calls', 0)}/{ctx.get('max_tool_calls')} seconds_left=None")
    return "\n".join(lines)[:900]


def format_transcript(turns: list[dict[str, Any]], max_turns: int = 6) -> str:
    if not turns:
        return "(no turns yet)"
    out = []
    for t in turns[-max_turns:]:
        role, rnd = t.get("role", "?"), t.get("round", 0)
        if role == "thinker":
            body = (str(t.get("reasoning") or "")[:160] + (" ACTION: " + t["action"] if t.get("action") else "")).strip()
            if t.get("error"):
                body += f" ERROR: {t['error']}"
            out.append(f"[round {rnd}] thinker: {body[:300]}")
        else:
            body = json.dumps(t.get("error") or t.get("output"), sort_keys=True, default=str)
            out.append(f"[round {rnd}] {role}{' -> ' + t['tool'] if t.get('tool') else ''}: {body[:300]}")
    return "\n".join(out)


def thinker_prompt(context: dict[str, Any], turns: list[dict[str, Any]]) -> str:
    parent = context.get("parent_config") or (context.get("best_holdout") or {}).get("config") or _BASE_CFG
    return (
        "You are the THINKER of a small ML research lab. Each experiment trains a tiny byte-level GPT with the lab "
        "trainer from the parent checkpoint and scores it by confirm_ppl on a frozen holdout (lower is better).\n"
        "Reason in plain text first: what past episodes show, what you believe, what to try and why. "
        "Then end with exactly ONE action line:\n"
        "ACTION: tool <what to look up>   (e.g. search past episodes, read a record, read a train log)\n"
        "ACTION: code <what a python script should compute>\n"
        'ACTION: train {"hypothesis": "<what changes and why confirm_ppl should drop>", "config": {<keys to change>}}\n'
        "ACTION: done\n"
        f"Config keys: lr steps hidden layers heads seq_len batch; omitted keys keep the parent's ({_fmt_cfg(parent)}). "
        "Changing hidden/layers/heads/seq_len trains from scratch. Do not repeat a config already in the corpus.\n\n"
        f"observation:\n{_observation(context)}\n\n"
        f"corpus:\n{context.get('corpus_seeds') or 'best overall: none yet'}\n\n"
        f"transcript:\n{format_transcript(turns)}\n\n"
    )


def tooler_prompt(request: str, context: dict[str, Any], turns: list[dict[str, Any]]) -> str:
    return (
        "You are the TOOLER. Fulfil this request with exactly one tool call.\n"
        f"request: {request}\n"
        'Reply with ONE JSON object and nothing else: {"tool": "<name>", "args": {...}}\n'
        "Prefer read tools; use write_and_run for scripts.\n"
        f"tools:\n{_TOOLER_CATALOG}\n\n"
        f"observation:\n{_observation(context)}\n\n"
        f"transcript (last 6 turns):\n{format_transcript(turns)}\n\n\n"
    )


def coder_prompt(request: str, context: dict[str, Any], turns: list[dict[str, Any]], *, default_path: str) -> str:
    return (
        "You are the CODER. Write ONE python script to satisfy the request.\n"
        f"request: {request}\n"
        'Reply with {"path": "<name>.py", "content": "<source>", "run": true, "args": []} '
        f"or a single ```python fence (then the script is saved as {default_path} and run).\n"
        "The script must print a final JSON line with its findings. No network. <= 200 lines. "
        "Use os.environ.get('LAB_TRAIN_DEVICE', 'cpu') for any torch device. "
        "stdout is clipped to 32k chars.\n\n"
        f"observation:\n{_observation(context)}\n\n"
        f"transcript (last 6 turns):\n{format_transcript(turns)}\n\n\n"
    )
