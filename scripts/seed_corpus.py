"""Convert legacy lab-corpus records.jsonl into lab's Corpus JSONL + SQLite FTS5 index."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lab.corpus import Corpus


def convert(src: Path, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            r = json.loads(line)
            m = r.get("meta") or {}
            ev = m.get("eval") or {}
            metrics = m.get("metrics") or {}
            text = str(r.get("text") or "")
            verdict = text.split("verdict=")[1].split()[0] if "verdict=" in text else ""
            rec = {
                "id": r["id"],
                "run_id": r["run"],
                "cycle": 0,
                "ts": r.get("ts") or "",
                "kind": "cycle",
                "hypothesis": m.get("hypothesis") or "",
                "config": m.get("config") or {},
                "sources": m.get("sources") or [],
                "reasoning": m.get("reasoning") or r.get("completion") or "",
                "turns": [],
                "train": {
                    "status": m.get("status"),
                    "val_ppl": metrics.get("val_ppl"),
                    "train_loss": metrics.get("train_loss"),
                },
                "eval": {
                    "confirm_ppl": ev.get("confirm_ppl"),
                    "confirm_source": ev.get("confirm_source"),
                },
                "verdict": verdict,
                "text": text,
                "seeded_from": src.name,
            }
            fout.write(json.dumps(rec, sort_keys=True) + "\n")
            n += 1
    Corpus(dst)  # build/sync SQLite FTS5 index
    return n


def main() -> int:
    p = argparse.ArgumentParser(description="Seed lab corpus.jsonl from legacy lab-corpus records.jsonl")
    p.add_argument("--src", type=Path, default=Path("~/Projects/lab-corpus/records.jsonl").expanduser())
    p.add_argument("--dst", type=Path, default=Path("~/data/lab/corpus.jsonl").expanduser())
    args = p.parse_args()
    print(convert(args.src.expanduser(), args.dst.expanduser()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
