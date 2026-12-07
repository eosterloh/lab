"""Searchable JSONL + SQLite FTS5/BM25 corpus: thinker format, ranking, and per-run caps."""

from __future__ import annotations

import json
from pathlib import Path

from lab.corpus import Corpus


def _record(
    *,
    run_id: str,
    cycle: int,
    hypothesis: str,
    reasoning: str = "",
    confirm_ppl: float | None = None,
    confirm_source: str | None = None,
    config: dict | None = None,
) -> dict:
    return {
        "run_id": run_id,
        "cycle": cycle,
        "hypothesis": hypothesis,
        "reasoning": reasoning,
        "config": config or {"lr": 0.001, "steps": 64, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 8},
        "sources": ["hf:roneneldan/TinyStories:train:10000"],
        "train": {"status": "succeeded", "train_loss": 2.1, "val_ppl": 8.5},
        "eval": {"confirm_ppl": confirm_ppl, "confirm_source": confirm_source} if confirm_ppl is not None else {},
        "verdict": f"confirm_ppl={confirm_ppl}" if confirm_ppl is not None else "no eval",
    }


def test_corpus_stores_thinker_format_and_syncs_external_jsonl(tmp_path: Path) -> None:
    jsonl = tmp_path / "corpus.jsonl"
    corpus = Corpus(jsonl)
    rec = corpus.append(
        {
            "run_id": "run-1",
            "cycle": 1,
            "hypothesis": "lower lr to 0.0005",
            "reasoning": "Previous lr oscillated, so halving lr should stabilize loss.",
            "config": {"lr": 0.0005, "steps": 64, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 8},
            "sources": ["builtin:tiny"],
            "turns": [
                {"role": "thinker", "round": 1, "reasoning": "Check recent runs.", "action": "tool list recent"},
                {"role": "tooler", "round": 1, "tool": "list_recent", "output": {"records": []}},
                {"role": "thinker", "round": 2, "reasoning": "Halving lr.", "action": 'train {"hypothesis": "lower lr"}'},
            ],
            "train": {"status": "succeeded", "train_loss": 1.9, "val_ppl": 7.1},
            "eval": {"confirm_ppl": 12.34, "confirm_source": "frozen_holdout"},
            "verdict": "baseline confirm_ppl=12.3400 (frozen_holdout)",
        }
    )
    assert rec["has_reasoning"] is True
    assert rec["has_holdout_eval"] is True
    assert "ACTION: tool list recent" in rec["text"]
    assert "OBSERVATION [list_recent]:" in rec["text"]
    assert "RESULT: status=succeeded" in rec["text"]

    # External append to JSONL is picked up automatically by SQLite sync.
    with jsonl.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                _record(
                    run_id="run-ext",
                    cycle=2,
                    hypothesis="external imported record on learning rate",
                    reasoning="Imported reasoning.",
                    confirm_ppl=11.0,
                    confirm_source="frozen_holdout",
                )
            )
            + "\n"
        )
    assert corpus.count() == 2
    assert corpus.best_holdout()["run_id"] == "run-ext"


def test_search_ranks_reasoning_and_holdout_higher_and_caps_per_run(tmp_path: Path) -> None:
    corpus = Corpus(tmp_path / "corpus.jsonl")

    # 20 bulk records from one run with no reasoning and no holdout eval.
    for i in range(1, 21):
        corpus.append(
            _record(
                run_id="bulk-run",
                cycle=i,
                hypothesis=f"learning rate sweep {i} learning rate learning rate",
                reasoning="",
                confirm_ppl=None,
                confirm_source=None,
            )
        )

    # Reasoning only (proxy eval).
    corpus.append(
        _record(
            run_id="run-proxy",
            cycle=1,
            hypothesis="learning rate proxy test",
            reasoning="Analyzed training loss curve for learning rate stability.",
            confirm_ppl=9.0,
            confirm_source="trainer_val_proxy",
        )
    )

    # Holdout eval only (no reasoning).
    corpus.append(
        _record(
            run_id="run-holdout-only",
            cycle=1,
            hypothesis="learning rate holdout no notes",
            reasoning="",
            confirm_ppl=14.0,
            confirm_source="frozen_holdout",
        )
    )

    # Full quality: reasoning + frozen holdout eval across two distinct runs.
    corpus.append(
        _record(
            run_id="run-gold-a",
            cycle=1,
            hypothesis="learning rate 0.0008 improves holdout",
            reasoning="Measured learning rate sensitivity and confirmed smoother convergence.",
            confirm_ppl=11.5,
            confirm_source="frozen_holdout",
        )
    )
    corpus.append(
        _record(
            run_id="run-gold-b",
            cycle=1,
            hypothesis="learning rate 0.0005 with 128 steps",
            reasoning="Doubled steps at lower learning rate after reading run-gold-a.",
            confirm_ppl=10.2,
            confirm_source="frozen_holdout",
        )
    )

    hits = corpus.search("learning rate", limit=6, max_per_run=2)
    assert len(hits) == 6
    # Top 2 must be the records with BOTH reasoning and frozen-holdout eval.
    assert {hits[0]["run_id"], hits[1]["run_id"]} == {"run-gold-a", "run-gold-b"}
    assert hits[0]["has_reasoning"] and hits[0]["has_holdout_eval"]
    # Holdout-only and reasoning-only beat bare bulk records.
    top4_runs = {h["run_id"] for h in hits[:4]}
    assert top4_runs == {"run-gold-a", "run-gold-b", "run-holdout-only", "run-proxy"}
    # Bulk run is capped at max_per_run=2 despite having 20 matching records.
    bulk_hits = [h for h in hits if h["run_id"] == "bulk-run"]
    assert len(bulk_hits) <= 2

    # Punctuation-heavy query never triggers FTS5 syntax error.
    punct_hits = corpus.search('lr=0.0005 "learning-rate" (test)', limit=4)
    assert isinstance(punct_hits, list) and len(punct_hits) >= 1
