"""Action grammar for the thinker, tooler, and coder roles.

Thinker replies are free-text reasoning ending with one action line:
  ACTION: tool <request>
  ACTION: code <request>
  ACTION: train {"hypothesis": "...", "config": {...}, "sources": [...]}
  ACTION: done

Truncated JSON, unknown keys, or invalid values return a ParseError back to the
thinker. Partial train configs inherit omitted keys visibly from parent_config.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import json
import re
from typing import Any

from lab.data_cache import DEFAULT_MIX
from lab.pack import LAB_REQUIRED_CONFIG_KEYS, resolve_lab_config

_SPECIAL_TOKENS = ("<|im_end|>", "<|im_start|>", "<|endoftext|>", "</s>")
_ACTION_LINE = re.compile(r"(?mi)^[ \t]*ACTION[ \t]*:[ \t]*(.*)$")
_TEXT_PLACEHOLDER = re.compile(r"<[A-Za-z_][A-Za-z0-9_ ]{0,24}>")
_PY_FENCE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL)
_ANY_FENCE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", re.DOTALL)

_NUM = r"([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"
_KEY_ALIASES: dict[str, str] = {
    "lr": r"(?:config\.)?(?:lr|learning[_\s]+rate)",
    "steps": r"(?:config\.)?steps",
    "hidden": r"(?:config\.)?hidden(?:_size)?",
    "layers": r"(?:config\.)?layers",
    "heads": r"(?:config\.)?heads",
    "seq_len": r"(?:config\.)?seq[_\s]?len",
    "batch": r"(?:config\.)?batch(?:[_\s]+size)?",
}


def _strip_special(text: str) -> str:
    for tok in _SPECIAL_TOKENS:
        text = text.replace(tok, "")
    return text


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    dups: list[str] = []
    for k, v in pairs:
        if k in out:
            dups.append(k)
        out[k] = v
    if dups:
        raise ValueError(f"duplicate JSON key(s): {', '.join(dict.fromkeys(dups))}")
    return out


def _extract_balanced_json(blob: str, *, reject_duplicate_keys: bool = False) -> tuple[dict[str, Any] | None, str | None]:
    """Extract the first complete JSON object, reporting truncation and optional duplicate keys explicitly."""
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
        hook = _no_duplicate_keys if reject_duplicate_keys else None
        data = json.loads(raw_obj, object_pairs_hook=hook)
    except json.JSONDecodeError as e:
        return None, f"invalid JSON ({e.msg} at col {e.colno})"
    except ValueError as e:
        return None, str(e)
    if not isinstance(data, dict):
        return None, "expected a JSON object"
    return data, None


_ARCH_KEYS = ("hidden", "layers", "heads", "seq_len")


def _approx_params(cfg: dict[str, Any]) -> int:
    h, layers, seq = int(cfg["hidden"]), int(cfg["layers"]), int(cfg["seq_len"])
    return 512 * h + seq * h + layers * 12 * h * h


def check_from_scratch_regression(
    config: dict[str, Any],
    parent_config: dict[str, Any] | None,
    best_config: dict[str, Any] | None,
) -> list[str]:
    """Warn (never block) when a from-scratch proposal shrinks the model or uses far fewer steps than the run's best."""
    if not parent_config or not best_config:
        return []
    if not all(k in parent_config and k in best_config and k in config for k in (*_ARCH_KEYS, "steps")):
        return []
    from_scratch = any(int(config[k]) != int(parent_config[k]) for k in _ARCH_KEYS)
    if not from_scratch:
        return []
    warnings: list[str] = []
    if _approx_params(config) < _approx_params(best_config):
        warnings.append(
            f"from-scratch proposal shrinks model vs run best "
            f"(hidden={config['hidden']} layers={config['layers']} seq_len={config['seq_len']} "
            f"vs best hidden={best_config['hidden']} layers={best_config['layers']} seq_len={best_config['seq_len']})"
        )
    best_steps = int(best_config["steps"])
    if int(config["steps"]) < max(1, best_steps // 2):
        warnings.append(
            f"from-scratch proposal uses far fewer steps ({config['steps']}) than run best ({best_steps})"
        )
    return warnings


def check_hypothesis_config_mismatch(hypothesis: str, config: dict[str, Any]) -> list[str]:
    """Return warnings when the hypothesis names a target config value that config does not set."""
    if not hypothesis or not config:
        return []
    warnings: list[str] = []
    for key, alias in _KEY_ALIASES.items():
        if key not in config or not isinstance(config[key], (int, float)):
            continue
        actual = float(config[key])
        target: float | None = None

        # 1. Explicit transition arrow(s), e.g. "lr 0.001->0.0005" or "config.lr -> 0.001 -> 0.0005".
        m_arrow = re.search(
            rf"\b{alias}\b[^,;\n]{{0,24}}?(?:\s*(?:->|→)\s*{_NUM})+",
            hypothesis,
            re.IGNORECASE,
        )
        if m_arrow:
            nums = re.findall(rf"(?:->|→)\s*{_NUM}", m_arrow.group(0))
            if nums:
                target = float(nums[-1])

        # 2. Phrase "from <old> to <new>" or "<key> to <new>".
        if target is None:
            m_to = re.search(
                rf"\b{alias}\b(?:\s+from\s+{_NUM})?\s+to\s+{_NUM}\b",
                hypothesis,
                re.IGNORECASE,
            )
            if m_to:
                target = float(m_to.group(2))

        # 3. Direct assignment "<key>=<num>" or "<key>: <num>" or "<key> <num>".
        if target is None:
            m_eq = re.search(rf"\b{alias}\s*(?:=|:|\s)\s*{_NUM}\b", hypothesis, re.IGNORECASE)
            if m_eq:
                target = float(m_eq.group(1))

        if target is not None and abs(actual - target) > max(1e-9, 1e-6 * abs(target)):
            warnings.append(f"hypothesis names {key}={target:g}, but config.{key}={actual:g}")
    return warnings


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
    inherited: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    raw_action: str = ""


_CFG_OPEN_RE = re.compile(r'"config"\s*:\s*\{')


def _close_after_first_config(blob: str) -> str | None:
    """Close the outer `{` right after the first balanced `"config": {...}` when trailing keys repeat or truncate."""
    cleaned = _strip_special(blob).strip()
    start = cleaned.find("{")
    if start < 0:
        return None
    tail = cleaned[start:]
    m = _CFG_OPEN_RE.search(tail)
    if not m:
        return None
    depth, in_str, esc = 0, False, False
    cfg_end: int | None = None
    for i in range(m.end() - 1, len(tail)):
        ch = tail[i]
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
                cfg_end = i
                break
    if cfg_end is None:
        return None
    after = tail[cfg_end + 1 :].lstrip()
    if after.startswith("}") or (after and not after.startswith(",")):
        return None
    return tail[: cfg_end + 1] + "}"


def _parse_train_payload(
    payload: str, reasoning: str, parent_config: dict[str, Any] | None = None
) -> ThinkerAction | ParseError:
    data, err = _extract_balanced_json(payload, reject_duplicate_keys=True)
    recovered_first = False
    if err is not None or data is None:
        candidate = _close_after_first_config(payload)
        if candidate is not None:
            rec_data, rec_err = _extract_balanced_json(candidate, reject_duplicate_keys=True)
            if rec_err is None and rec_data is not None:
                data, err, recovered_first = rec_data, None, True
            elif rec_err and "duplicate JSON" in rec_err:
                err = rec_err
    if err is not None or data is None:
        kind = "truncated_json" if err and "truncated" in err else ("duplicate_key" if err and "duplicate JSON" in err else "invalid_json")
        return ParseError(
            kind=kind,
            message=(
                f"parse error in ACTION: train: {err}. "
                'Emit valid JSON: ACTION: train {"hypothesis": "...", "config": {...}}'
            ),
            reasoning=reasoning,
        )

    errors: list[str] = []
    repairs: dict[str, str] = {}
    if recovered_first:
        repairs["json"] = "closed after first complete config object"
    inherited: dict[str, Any] = {}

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
        config, cfg_repairs, inherited = resolve_lab_config(raw_cfg, parent_config)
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

    warnings = check_hypothesis_config_mismatch(hypothesis, config)
    return ThinkerAction(
        kind="train",
        reasoning=reasoning,
        hypothesis=hypothesis,
        config=config,
        sources=sources,
        repairs=repairs,
        inherited=inherited,
        warnings=warnings,
        raw_action=f"train {json.dumps({'hypothesis': hypothesis, 'config': config, 'sources': sources}, sort_keys=True)}",
    )


def parse_thinker_turn(raw: str, *, parent_config: dict[str, Any] | None = None) -> ThinkerAction | ParseError:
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
        payload = after_colon[len(parts[0]) :].strip()
        return _parse_train_payload(payload, reasoning, parent_config=parent_config)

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
            if "args" in data or "arguments" in data:
                args = data.get("args") if "args" in data else data.get("arguments", {})
                return name.strip(), dict(args) if isinstance(args, dict) else {}
            extra = {k: v for k, v in data.items() if k not in {"tool", "name"}}
            return name.strip(), extra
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
    "check_from_scratch_regression",
    "check_hypothesis_config_mismatch",
    "parse_thinker_turn",
    "parse_tool_call",
]
