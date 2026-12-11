"""Export thinker SFT prompt/completion JSONL from run corpora.

Matches ~/pt/lean/thinker_sft.jsonl shape ({"prompt", "completion", ...}).
Keeps only thinker turns that produced a valid action and labels train turns
with whether frozen-holdout confirm_ppl improved over the parent cycle.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

_VALID_ACTIONS = frozenset({"tool", "code", "train", "done"})


def _iter_jsonl_paths(inputs: list[Path]) -> list[Path]:
    paths: list[Path] = []
    for raw in inputs:
        p = raw.expanduser()
        if p.is_dir():
            cand = p / "corpus.jsonl"
            if cand.is_file():
                paths.append(cand)
        elif p.is_file():
            paths.append(p)
    return paths


def _improved_on_parent(rec: dict[str, Any], prev_ppl: float | None) -> tuple[bool | None, float | None, float | None]:
    ev = rec.get("eval") or {}
    train = rec.get("train") or {}
    ppl_raw = ev.get("confirm_ppl")
    ppl = float(ppl_raw) if isinstance(ppl_raw, (int, float)) else None
    parent_raw = rec.get("parent_confirm_ppl")
    parent = float(parent_raw) if isinstance(parent_raw, (int, float)) else prev_ppl
    if train.get("status") not in {None, "succeeded"}:
        return False, ppl, parent
    if ev.get("confirm_source") != "frozen_holdout" or ppl is None or parent is None:
        return None, ppl, parent
    return ppl < parent, ppl, parent


def _followed_by_block(turns: list[dict[str, Any]], idx: int) -> bool:
    """True when the next turn in the same round is a harness error or a failed/blocked tooler turn."""
    if idx + 1 >= len(turns):
        return False
    nxt = turns[idx + 1]
    if nxt.get("round") != turns[idx].get("round"):
        return False
    if nxt.get("role") == "harness" and nxt.get("error"):
        return True
    if nxt.get("role") == "tooler":
        if nxt.get("ok") is False or nxt.get("error"):
            return True
        out = nxt.get("output")
        if isinstance(out, dict) and out.get("error"):
            return True
    return False


def export_sft(inputs: list[Path], dst: Path, *, only_improved: bool = False) -> dict[str, int]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    seen: set[tuple[str, str]] = set()
    prev_ppl_by_run: dict[str, float] = {}
    counts = {"exported": 0, "train": 0, "improved": 0, "regressed": 0, "baseline": 0}

    with dst.open("w", encoding="utf-8") as fout:
        for path in _iter_jsonl_paths(inputs):
            with path.open("r", encoding="utf-8") as fin:
                for line in fin:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    run_id = str(rec.get("run_id") or "")
                    improved, ppl, parent_ppl = _improved_on_parent(rec, prev_ppl_by_run.get(run_id))
                    turns = rec.get("turns") or []
                    if not (only_improved and improved is not True):
                        for idx, turn in enumerate(turns):
                            if turn.get("role") != "thinker" or turn.get("event") == "forced_fallback":
                                continue
                            action = turn.get("parsed_action")
                            if action not in _VALID_ACTIONS or turn.get("error") or turn.get("error_kind"):
                                continue
                            if _followed_by_block(turns, idx):
                                continue
                            prompt = str(turn.get("sft_prompt") or turn.get("prompt") or "")
                            completion = str(turn.get("sft_completion") or turn.get("raw") or "")
                            if not prompt or not completion:
                                continue
                            key = (prompt, completion)
                            if key in seen:
                                continue
                            seen.add(key)
                            row: dict[str, Any] = {
                                "role": "thinker",
                                "prompt": prompt,
                                "completion": completion,
                                "action": action,
                                "run_id": run_id,
                                "cycle": rec.get("cycle", 0),
                                "record_id": rec.get("id"),
                            }
                            if action == "train":
                                row["improved_on_parent"] = improved
                                row["confirm_ppl"] = ppl
                                row["parent_confirm_ppl"] = parent_ppl
                                counts["train"] += 1
                                if improved is True:
                                    counts["improved"] += 1
                                elif improved is False:
                                    counts["regressed"] += 1
                                else:
                                    counts["baseline"] += 1
                            fout.write(json.dumps(row, sort_keys=True) + "\n")
                            counts["exported"] += 1
                    if ppl is not None and (rec.get("eval") or {}).get("confirm_source") == "frozen_holdout":
                        prev_ppl_by_run[run_id] = ppl
    return counts


def main() -> int:
    p = argparse.ArgumentParser(description="Export thinker prompt/completion SFT JSONL from run corpora")
    p.add_argument("inputs", nargs="+", type=Path, help="corpus.jsonl files or run directories")
    p.add_argument("--dst", type=Path, required=True, help="output SFT JSONL path")
    p.add_argument("--only-improved", action="store_true", help="keep only turns from cycles where confirm_ppl beat parent")
    args = p.parse_args()
    counts = export_sft(args.inputs, args.dst.expanduser(), only_improved=args.only_improved)
    print(json.dumps(counts, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
