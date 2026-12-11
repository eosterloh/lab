"""Action grammar for the thinker, tooler, and coder roles.

Thinker replies are free-text reasoning ending with one action line:
  ACTION: tool <request>
  ACTION: code <request>
  ACTION: train {"hypothesis": "...", "config": {...}, "sources": [...]}
  ACTION: done

Never silently default a train config: truncated JSON, missing keys, or bad
values return a specific ParseError that is fed back to the thinker.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import json
import re
from typing import Any

from lab.data_cache import DEFAULT_MIX
from lab.pack import LAB_REQUIRED_CONFIG_KEYS, validate_lab_config

_SPECIAL_TOKENS = ("<|im_end|>", "<|im_start|>", "<|endoftext|>", "</s>")
_ACTION_LINE = re.compile(r"(?mi)^[ \t]*ACTION[ \t]*:[ \t]*(.*)$")
_TEXT_PLACEHOLDER = re.compile(r"<[A-Za-z_][A-Za-z0-9_ ]{0,24}>")
_PY_FENCE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL)
_ANY_FENCE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", re.DOTALL)


def _strip_special(text: str) -> str:
    for tok in _SPECIAL_TOKENS:
        text = text.replace(tok, "")
    return text


def _extract_balanced_json(blob: str) -> tuple[dict[str, Any] | None, str | None]:
    """Extract the first complete JSON object, reporting truncation explicitly."""
    cleaned = _strip_special(blob).strip()
    fenced = re.search(r"```(?:json|JSON)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fenced:
        cleaned = fenced.group(1).strip()
    start = cleaned.find("{")
    if start < 0:
        return None, "missing JSON object (expected '{...}')"
    tail = cleaned[start:]
    depth = 0
    in_str = False
    esc = False
    end_idx: int | None = None
    for i, ch in enumerate(tail):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_idx = i
                break
    if end_idx is None:
        return None, "truncated JSON (unclosed braces or string — emit the full JSON object)"
    raw_obj = tail[: end_idx + 1]
    try:
        data = json.loads(raw_obj)
    except json.JSONDecodeError as e:
        return None, f"invalid JSON ({e.msg} at col {e.colno})"
    if not isinstance(data, dict):
        return None, "expected a JSON object"
    return data, None


@dataclass
class ParseError:
    kind: str
    message: str
    reasoning: str = ""


@dataclass
class ThinkerAction:
    kind: str  # "tool" | "code" | "train" | "done"
    reasoning: str
    request: str = ""
    hypothesis: str = ""
    config: dict[str, Any] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)
    repairs: dict[str, str] = field(default_factory=dict)
    raw_action: str = ""


def _parse_train_payload(payload: str, reasoning: str) -> ThinkerAction | ParseError:
    data, err = _extract_balanced_json(payload)
    if err is not None or data is None:
        return ParseError(
            kind="truncated_json" if err and "truncated" in err else "invalid_json",
            message=(
                f"parse error in ACTION: train: {err}. "
                'Emit valid JSON: ACTION: train {"hypothesis": "...", "config": '
                '{"lr": ..., "steps": ..., "hidden": ..., "layers": ..., "heads": ..., "seq_len": ..., "batch": ...}, '
                '"sources": [...]}'
            ),
            reasoning=reasoning,
        )

    errors: list[str] = []
    repairs: dict[str, str] = {}

    hypothesis = str(data.get("hypothesis") or "").strip()
    if not hypothesis:
        errors.append("hypothesis is required and must be non-empty")
    else:
        slot = _TEXT_PLACEHOLDER.search(hypothesis)
        if slot:
            errors.append(f"hypothesis contains unfilled placeholder {slot.group(0)}")

    raw_cfg = data.get("config")
    config: dict[str, Any] = {}
    try:
        config, cfg_repairs = validate_lab_config(raw_cfg)
        repairs.update(cfg_repairs)
    except ValueError as e:
        errors.append(str(e))

    raw_sources = data.get("sources")
    if raw_sources is None and isinstance(data.get("data_manifest"), dict):
        raw_sources = data["data_manifest"].get("sources")
    sources: list[str] = []
    if raw_sources is None:
        sources = list(DEFAULT_MIX)
        repairs["sources"] = f"defaulted omitted sources -> {sources}"
    elif isinstance(raw_sources, str) and raw_sources.strip():
        sources = [raw_sources.strip()]
        repairs["sources"] = f"wrapped string source -> {sources}"
    elif isinstance(raw_sources, list) and raw_sources and all(isinstance(s, str) and s.strip() for s in raw_sources):
        sources = [s.strip() for s in raw_sources]
    else:
        errors.append("sources must be a non-empty list of source strings")

    for src in sources:
        if "frozen_eval" in src:
            errors.append(f"frozen_eval is forbidden as a train source ({src!r})")

    if errors:
        return ParseError(
            kind="invalid_train_action",
            message="ACTION: train rejected: " + "; ".join(errors),
            reasoning=reasoning,
        )

    return ThinkerAction(
        kind="train",
        reasoning=reasoning,
        hypothesis=hypothesis,
        config=config,
        sources=sources,
        repairs=repairs,
        raw_action=f"train {json.dumps({'hypothesis': hypothesis, 'config': config, 'sources': sources}, sort_keys=True)}",
    )


def parse_thinker_turn(raw: str) -> ThinkerAction | ParseError:
    """Parse free-text reasoning plus final ACTION line."""
    if not isinstance(raw, str) or not raw.strip():
        return ParseError(
            kind="empty",
            message="empty reply; reason briefly and end with ACTION: tool|code|train|done",
        )
    cleaned = _strip_special(raw).strip()
    matches = list(_ACTION_LINE.finditer(cleaned))
    if not matches:
        return ParseError(
            kind="missing_action",
            message=(
                "missing ACTION line. End your reply with one of: "
                "ACTION: tool <request> | ACTION: code <request> | "
                'ACTION: train {"hypothesis","config","sources"} | ACTION: done'
            ),
            reasoning=cleaned,
        )
    last = matches[-1]
    reasoning = cleaned[: last.start()].strip()
    rest_from_action = cleaned[last.start() :]
    after_colon = rest_from_action.split(":", 1)[1].strip()
    if not after_colon:
        return ParseError(
            kind="empty_action",
            message="empty ACTION line; use tool, code, train, or done",
            reasoning=reasoning,
        )

    first_line = after_colon.splitlines()[0].strip()
    parts = first_line.split(None, 1)
    verb = parts[0].lower()
    line_arg = parts[1].strip() if len(parts) > 1 else ""

    if verb == "tool":
        if not line_arg:
            return ParseError("empty_tool_request", "ACTION: tool requires a request", reasoning=reasoning)
        return ThinkerAction(kind="tool", reasoning=reasoning, request=line_arg, raw_action=f"tool {line_arg}")

    if verb == "code":
        if not line_arg:
            return ParseError("empty_code_request", "ACTION: code requires a request", reasoning=reasoning)
        return ThinkerAction(kind="code", reasoning=reasoning, request=line_arg, raw_action=f"code {line_arg}")

    if verb == "done":
        return ThinkerAction(kind="done", reasoning=reasoning, request=line_arg, raw_action="done")

    if verb == "train":
        # Allow both single-line and multi-line JSON after `ACTION: train`.
        payload = after_colon[len(parts[0]) :].strip()
        return _parse_train_payload(payload, reasoning)

    return ParseError(
        kind="unknown_action",
        message=f"unknown ACTION verb {verb!r}; expected one of: tool, code, train, done",
        reasoning=reasoning,
    )


def parse_tool_call(raw: str) -> tuple[str, dict[str, Any]] | None:
    """Parse tooler output into (tool_name, args)."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    cleaned = _strip_special(raw).strip()
    data, err = _extract_balanced_json(cleaned)
    if err is None and isinstance(data, dict):
        name = data.get("tool") or data.get("name")
        if isinstance(name, str) and name.strip():
            args = data.get("args") if "args" in data else data.get("arguments", {})
            return name.strip(), dict(args) if isinstance(args, dict) else {}
    # Fallback: compact single-line `tool_name {"arg": ...}`
    m = re.match(r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*(\{.*\})\s*$", cleaned, re.DOTALL)
    if m:
        obj, obj_err = _extract_balanced_json(m.group(2))
        if obj_err is None and isinstance(obj, dict):
            return m.group(1), obj
    return None


@dataclass
class CodeAction:
    path: str
    content: str
    run: bool = True
    args: list[str] = field(default_factory=list)
    timeout_s: float | None = None

    @classmethod
    def parse(cls, raw: str, default_path: str) -> CodeAction | None:
        if not isinstance(raw, str) or not raw.strip():
            return None
        cleaned = _strip_special(raw).strip()
        data, err = _extract_balanced_json(cleaned)
        if err is None and isinstance(data, dict) and isinstance(data.get("content"), str) and data["content"].strip():
            args_raw = data.get("args") or []
            args = [str(x) for x in args_raw] if isinstance(args_raw, list) else []
            timeout_raw = data.get("timeout_s")
            timeout = (
                float(timeout_raw)
                if isinstance(timeout_raw, (int, float)) and not isinstance(timeout_raw, bool) and timeout_raw > 0
                else None
            )
            path = str(data.get("path") or "").strip() or default_path
            run_raw = data.get("run", True)
            run = run_raw if isinstance(run_raw, bool) else str(run_raw).strip().lower() not in {"false", "0", "no"}
            return cls(path=path, content=data["content"], run=run, args=args, timeout_s=timeout)

        fence = _PY_FENCE.search(cleaned) or _ANY_FENCE.search(cleaned)
        if fence and fence.group(1).strip():
            return cls(path=default_path, content=fence.group(1), run=True)

        # Accept raw valid Python source when the coder skips markdown fences.
        try:
            tree = ast.parse(cleaned)
            if tree.body:
                return cls(path=default_path, content=cleaned + "\n", run=True)
        except SyntaxError:
            pass
        return None


__all__ = [
    "CodeAction",
    "LAB_REQUIRED_CONFIG_KEYS",
    "ParseError",
    "ThinkerAction",
    "parse_thinker_turn",
    "parse_tool_call",
]
