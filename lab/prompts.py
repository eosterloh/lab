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


def _clip_lines(lines: list[str], limit: int) -> str:
    """Join lines up to `limit` chars, cutting only at line boundaries (never mid-line/mid-JSON)."""
    kept: list[str] = []
    used = 0
    for ln in lines:
        add = len(ln) + (1 if kept else 0)
        if kept and used + add > limit:
            break
        kept.append(ln if len(ln) <= limit else ln[: limit - 3] + "...")
        used += len(kept[-1]) + (1 if len(kept) > 1 else 0)
    return "\n".join(kept)


def _last_error_line(stderr: str) -> str:
    lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
    return lines[-1] if lines else "script failed"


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


def _summarize_output(role: str, tool: str | None, turn: dict[str, Any], limit: int = 360) -> str:
    """Compact, line/record-bounded summary of a tool, coder, or harness turn (never cut mid-JSON)."""
    if turn.get("error"):
        return _clip_lines(str(turn["error"]).splitlines() or [str(turn["error"])], limit)
    out = turn.get("output")
    if not isinstance(out, dict):
        return _clip_lines(str(out).splitlines() or [str(out)], limit)
    if out.get("ok") is False and out.get("error"):
        err_lines = [f"error: {out['error']}"]
        if isinstance(out.get("episodes"), list) and out["episodes"]:
            err_lines.extend(
                f"{r.get('id')} ppl={r.get('confirm_ppl')} {_fmt_cfg(r.get('config'))}" for r in out["episodes"]
            )
        return _clip_lines(err_lines, limit)

    # list_episodes / list_recent -> one line per episode: id ppl config
    rows = out.get("episodes") if isinstance(out.get("episodes"), list) else out.get("records")
    if isinstance(rows, list):
        if not rows:
            return "episodes: none"
        ep_lines = [f"{r.get('id')} ppl={r.get('confirm_ppl')} {_fmt_cfg(r.get('config'))}" for r in rows]
        return _clip_lines(ep_lines, limit)

    # search_corpus -> one line per hit
    if isinstance(out.get("hits"), list):
        hits = out["hits"]
        if not hits:
            return "hits: none"
        if tool == "grep_files":
            return _clip_lines([f"{h.get('path')}:{h.get('line')}: {h.get('text')}" for h in hits], limit)
        hit_lines = [
            f"{h.get('id')} ppl={h.get('confirm_ppl')} {_fmt_cfg(h.get('config'))} :: {str(h.get('hypothesis') or h.get('snippet') or '')[:80]}"
            for h in hits
        ]
        return _clip_lines(hit_lines, limit)

    # coder / write_and_run / run_python -> stdout tail on success, last error line on crash
    if role == "coder" or tool in {"write_and_run", "run_python"} or "returncode" in out:
        rc = out.get("returncode")
        path = out.get("path") or ""
        if rc is None:
            return f"ok ({path})" if path else "ok"
        if int(rc) != 0:
            err_line = _last_error_line(str(out.get("stderr") or out.get("stdout") or ""))
            return _clip_lines([f"error rc={rc} ({path}): {err_line}"], limit)
        stdout_lines = [ln.strip() for ln in str(out.get("stdout") or "").splitlines() if ln.strip()]
        if not stdout_lines:
            return f"ok ({path}): (no output)"
        return _clip_lines([f"ok ({path}): {stdout_lines[-1]}"], limit)

    # read_record / read_episode
    if tool in {"read_record", "read_episode"} or ("card" in out or ("text" in out and "config" in out)):
        ev = out.get("eval") or {}
        head = f"{out.get('id')} ppl={ev.get('confirm_ppl')} {_fmt_cfg(out.get('config'))} verdict={out.get('verdict')}"
        body_lines = [head]
        if out.get("hypothesis"):
            body_lines.append(f"hypothesis: {out['hypothesis']}")
        raw_text = str(out.get("card") or out.get("text") or "")
        for ln in raw_text.splitlines():
            s = ln.strip()
            if s and not s.startswith(("#", "config:", "hypothesis:")):
                body_lines.append(s)
        return _clip_lines(body_lines, limit)

    # read_train_log
    if tool == "read_train_log" or ("job" in out and "lines" in out):
        job = out.get("job") or {}
        tail = [ln.strip() for ln in (out.get("lines") or [])[-4:] if ln.strip()]
        return _clip_lines([f"{out.get('job_id')} status={job.get('status')}", *tail], limit)

    # list_files / read_file / fallback key=value lines
    if isinstance(out.get("files"), list):
        return _clip_lines([f"files: {f}" for f in out["files"]] or ["files: none"], limit)
    if isinstance(out.get("content"), str):
        return _clip_lines([f"file {out.get('path')}:", *out["content"].splitlines()], limit)
    kv_lines = [f"{k}={out[k]}" for k in sorted(out) if k != "ok"]
    return _clip_lines(kv_lines or ["ok"], limit)


def _observation(ctx: dict[str, Any]) -> str:
    recent = list(ctx.get("recent_cycles") or [])
    best = ctx.get("best_holdout") or {}
    last_ev = ctx.get("last_eval") or {}
    last_ppl = last_ev.get("confirm_ppl") if last_ev.get("confirm_ppl") is not None else best.get("confirm_ppl")
    last_src = last_ev.get("confirm_source") or "frozen_holdout"
    lines = [
        f"cycle={ctx.get('cycle')} phase=research trial=0/1",
        f"last_eval.confirm_ppl={last_ppl} source={last_src}",
    ]
    if best.get("confirm_ppl") is not None:
        lines.append(f"best_episode={best.get('id')} confirm_ppl={best.get('confirm_ppl')}")
    else:
        scored = [r for r in recent if r.get("confirm_ppl") is not None]
        if scored:
            b = min(scored, key=lambda r: float(r["confirm_ppl"]))
            lines.append(f"best_episode={b.get('id')} confirm_ppl={b.get('confirm_ppl')}")
    if recent:
        lines.append("this run's trained configs (last 6):")
        for r in recent[-6:]:
            cfg = r.get("config") or {}
            bits = "".join(f" {k}={cfg[k]}" for k in (*_CFG_KEYS, "batch") if k in cfg)
            status = r.get("status") or r.get("verdict")
            lines.append(f"  - {r.get('id')} confirm_ppl={r.get('confirm_ppl')} status={status}{bits} :: {_clip(r.get('hypothesis') or '', 60)}")
    else:
        lines.append("this run's trained configs: none yet")
    for w in list(ctx.get("last_warnings") or [])[:2]:
        lines.append(f"warning: {w}")
    lines.append(f"subject_checkpoint={ctx.get('subject_checkpoint')}")
    lines.append(f"last_checkpoint={ctx.get('last_checkpoint')}")
    lines.append(f"data_cache={list(ctx.get('cached_data_files') or [])[:8]} default_mix={list(DEFAULT_MIX)}")
    lines.append(f"research_budget: tool_calls={ctx.get('tool_calls', 0)}/{ctx.get('max_tool_calls')} seconds_left=None")
    return _clip_lines(lines, 1200)


def format_transcript(turns: list[dict[str, Any]], max_turns: int = 6) -> str:
    if not turns:
        return "(no turns yet)"
    out = []
    for t in turns[-max_turns:]:
        role, rnd = t.get("role", "?"), t.get("round", 0)
        if role == "thinker":
            tag = f" ({t['event']})" if t.get("event") else ""
            body = (str(t.get("reasoning") or "")[:160] + (" ACTION: " + t["action"] if t.get("action") else "")).strip()
            if t.get("error"):
                body += f" ERROR: {t['error']}"
            out.append(f"[round {rnd}] thinker{tag}: {body[:300]}")
        else:
            tool = t.get("tool")
            summary = _summarize_output(role, tool, t)
            prefix = f"[round {rnd}] {role}{' -> ' + tool if tool else ''}:"
            if "\n" in summary:
                out.append(prefix + "\n" + "\n".join("  " + ln for ln in summary.splitlines()))
            else:
                out.append(f"{prefix} {summary}")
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
