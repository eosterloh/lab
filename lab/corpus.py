"""Searchable research corpus: append-only JSONL + SQLite FTS5/BM25 index.

Records are stored in the exact free-text + ACTION/OBSERVATION/RESULT format
the thinker is trained on, alongside structured config/train/eval metadata.
Search ranks records with reasoning and frozen-holdout evals higher and caps
results per run so bulk records from one run never crowd out other runs.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import json
import re
import sqlite3

_TOKEN_RE = re.compile(r"[A-Za-z0-9_.\-]+")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def format_thinker_record(record: dict[str, Any]) -> str:
    """Render a cycle record in the thinker's free-text + ACTION format."""
    cycle = record.get("cycle", 0)
    run_id = record.get("run_id", "run")
    ev = record.get("eval") or {}
    train = record.get("train") or {}
    cfg = record.get("config") or {}
    sources = record.get("sources") or []
    lines = [
        f"# cycle {cycle} (run {run_id})",
        f"hypothesis: {record.get('hypothesis') or '(none)'}",
    ]
    if cfg:
        lines.append(f"config: {json.dumps(cfg, sort_keys=True)}")
    if record.get("inherited_config"):
        lines.append(f"inherited: {json.dumps(record['inherited_config'], sort_keys=True)}")
    if sources:
        lines.append(f"sources: {json.dumps(sources)}")
    for warn in record.get("warnings") or []:
        lines.append(f"WARNING: {warn}")
    lines.append("")

    turns = record.get("turns") or []
    if turns:
        for turn in turns:
            role = turn.get("role")
            if role == "thinker":
                reasoning = str(turn.get("reasoning") or "").strip()
                if reasoning:
                    lines.append(reasoning)
                act = str(turn.get("action") or "").strip()
                if act:
                    lines.append(f"ACTION: {act}")
                if turn.get("error"):
                    lines.append(f"OBSERVATION [error]: {turn['error']}")
            elif role in {"tooler", "coder"}:
                label = turn.get("tool") or role
                out = turn.get("output")
                text = out if isinstance(out, str) else json.dumps(out, sort_keys=True, default=str)
                lines.append(f"OBSERVATION [{label}]: {text[:1200]}")
            elif role == "harness" and turn.get("error"):
                lines.append(f"OBSERVATION [harness]: {turn['error']}")
    else:
        reasoning = str(record.get("reasoning") or "").strip()
        if reasoning:
            lines.append(reasoning)

    if train or ev:
        parts = []
        if train.get("status"):
            parts.append(f"status={train['status']}")
        if train.get("train_loss") is not None:
            parts.append(f"train_loss={train['train_loss']}")
        if train.get("val_ppl") is not None:
            parts.append(f"val_ppl={train['val_ppl']}")
        if ev.get("confirm_ppl") is not None:
            parts.append(f"confirm_ppl={ev['confirm_ppl']} ({ev.get('confirm_source')})")
        if train.get("error"):
            parts.append(f"error={train['error']}")
        lines.append("RESULT: " + " ".join(parts))
    if record.get("verdict"):
        lines.append(f"VERDICT: {record['verdict']}")
    return "\n".join(lines).strip() + "\n"


def _has_holdout(record: dict[str, Any]) -> bool:
    ev = record.get("eval") or {}
    return ev.get("confirm_source") == "frozen_holdout" and ev.get("confirm_ppl") is not None


def _has_reasoning(record: dict[str, Any]) -> bool:
    if str(record.get("reasoning") or "").strip():
        return True
    for t in record.get("turns") or []:
        if t.get("role") == "thinker" and str(t.get("reasoning") or "").strip():
            return True
    return False


def _fts_query(query: str) -> str | None:
    """Turn arbitrary model text into a safe FTS5 MATCH expression."""
    tokens = [t for t in _TOKEN_RE.findall(query or "") if len(t) >= 1]
    if not tokens:
        return None
    # Quote every token so punctuation like `0.001` or `ep-0001` never breaks FTS5 syntax.
    quoted = [f'"{t.replace(chr(34), "")}"' for t in tokens[:24]]
    return " OR ".join(quoted)


def _rank_score(raw_bm25: float, has_reasoning: bool, has_holdout: bool) -> float:
    """Combine FTS5 BM25 (negative = better) with quality boosts for reasoning + holdout evals."""
    rel = max(0.0, -float(raw_bm25))
    mult = 1.0 + (1.5 if has_holdout else 0.0) + (1.0 if has_reasoning else 0.0)
    bonus = (2.0 if has_holdout else 0.0) + (1.5 if has_reasoning else 0.0)
    return round((rel + 0.5) * mult + bonus, 4)


class Corpus:
    """Append-only JSONL corpus backed by a synchronized SQLite FTS5/BM25 index."""

    def __init__(self, jsonl_path: Path, sqlite_path: Path | None = None) -> None:
        self.jsonl_path = Path(jsonl_path).expanduser().resolve()
        self.sqlite_path = (
            Path(sqlite_path).expanduser().resolve()
            if sqlite_path is not None
            else self.jsonl_path.with_suffix(".sqlite")
        )
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.jsonl_path.exists():
            self.jsonl_path.write_text("", encoding="utf-8")
        self._init_db()
        self.sync()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.sqlite_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS records (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    id TEXT UNIQUE NOT NULL,
                    run_id TEXT NOT NULL,
                    cycle INTEGER NOT NULL,
                    ts TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    hypothesis TEXT NOT NULL,
                    confirm_ppl REAL,
                    confirm_source TEXT,
                    has_reasoning INTEGER NOT NULL,
                    has_holdout_eval INTEGER NOT NULL,
                    verdict TEXT NOT NULL,
                    json TEXT NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS records_fts USING fts5(
                    id UNINDEXED,
                    hypothesis,
                    reasoning,
                    text,
                    config_text,
                    verdict,
                    tokenize='porter unicode61'
                );
                """
            )

    def _normalize_record(self, raw: dict[str, Any], seq_hint: int) -> dict[str, Any]:
        rec = dict(raw)
        rec.setdefault("run_id", "unknown")
        rec.setdefault("cycle", 0)
        rec.setdefault("ts", _now())
        rec.setdefault("kind", "cycle")
        rec.setdefault("hypothesis", "")
        rec.setdefault("config", {})
        rec.setdefault("sources", [])
        rec.setdefault("reasoning", "")
        rec.setdefault("turns", [])
        rec.setdefault("train", {})
        rec.setdefault("eval", {})
        rec.setdefault("verdict", "")
        if not rec.get("id"):
            rec["id"] = f"{rec['run_id']}:c{int(rec['cycle']):04d}:{seq_hint:04d}"
        rec["has_reasoning"] = bool(rec.get("has_reasoning")) if "has_reasoning" in raw else _has_reasoning(rec)
        rec["has_holdout_eval"] = bool(rec.get("has_holdout_eval")) if "has_holdout_eval" in raw else _has_holdout(rec)
        if not rec.get("text"):
            rec["text"] = format_thinker_record(rec)
        return rec

    def _index_one(self, conn: sqlite3.Connection, rec: dict[str, Any]) -> None:
        ev = rec.get("eval") or {}
        ppl = ev.get("confirm_ppl")
        ppl_val = float(ppl) if isinstance(ppl, (int, float)) else None
        conn.execute(
            """
            INSERT OR REPLACE INTO records
                (id, run_id, cycle, ts, kind, hypothesis, confirm_ppl, confirm_source,
                 has_reasoning, has_holdout_eval, verdict, json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(rec["id"]),
                str(rec["run_id"]),
                int(rec.get("cycle") or 0),
                str(rec.get("ts") or ""),
                str(rec.get("kind") or "cycle"),
                str(rec.get("hypothesis") or ""),
                ppl_val,
                ev.get("confirm_source"),
                1 if rec["has_reasoning"] else 0,
                1 if rec["has_holdout_eval"] else 0,
                str(rec.get("verdict") or ""),
                json.dumps(rec, sort_keys=True),
            ),
        )
        conn.execute("DELETE FROM records_fts WHERE id = ?", (str(rec["id"]),))
        conn.execute(
            """
            INSERT INTO records_fts (id, hypothesis, reasoning, text, config_text, verdict)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                str(rec["id"]),
                str(rec.get("hypothesis") or ""),
                str(rec.get("reasoning") or ""),
                str(rec.get("text") or ""),
                json.dumps(rec.get("config") or {}, sort_keys=True),
                str(rec.get("verdict") or ""),
            ),
        )

    def sync(self) -> int:
        """Keep SQLite FTS5 synchronized with corpus.jsonl (incremental when appended)."""
        stat = self.jsonl_path.stat()
        with self._connect() as conn:
            meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
            prev_bytes = int(meta.get("synced_bytes", "0"))
            prev_mtime = int(meta.get("synced_mtime_ns", "0"))
            if stat.st_size == prev_bytes and stat.st_mtime_ns == prev_mtime:
                return 0
            rebuild = stat.st_size < prev_bytes
            if rebuild:
                conn.execute("DELETE FROM records")
                conn.execute("DELETE FROM records_fts")
                offset = 0
                seq = 0
            else:
                offset = prev_bytes
                seq = int(conn.execute("SELECT COUNT(*) FROM records").fetchone()[0])

            added = 0
            with self.jsonl_path.open("rb") as f:
                f.seek(offset)
                for raw_line in f:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        parsed = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(parsed, dict):
                        continue
                    seq += 1
                    rec = self._normalize_record(parsed, seq)
                    self._index_one(conn, rec)
                    added += 1

            conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('synced_bytes', ?)", (str(stat.st_size),))
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('synced_mtime_ns', ?)",
                (str(stat.st_mtime_ns),),
            )
            return added

    def append(self, raw_record: dict[str, Any]) -> dict[str, Any]:
        """Append one record to JSONL and index it in SQLite FTS5."""
        self.sync()
        with self._connect() as conn:
            seq = int(conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]) + 1
        rec = self._normalize_record(raw_record, seq)
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
            f.flush()
        stat = self.jsonl_path.stat()
        with self._connect() as conn:
            self._index_one(conn, rec)
            conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('synced_bytes', ?)", (str(stat.st_size),))
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('synced_mtime_ns', ?)",
                (str(stat.st_mtime_ns),),
            )
        return rec

    def get(self, record_id: str) -> dict[str, Any] | None:
        self.sync()
        with self._connect() as conn:
            row = conn.execute("SELECT json FROM records WHERE id = ?", (record_id,)).fetchone()
        return json.loads(row["json"]) if row else None

    def count(self) -> int:
        self.sync()
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM records").fetchone()[0])

    def recent(self, n: int = 10, *, run_id: str | None = None) -> list[dict[str, Any]]:
        self.sync()
        with self._connect() as conn:
            if run_id is not None:
                rows = conn.execute(
                    "SELECT json FROM records WHERE run_id = ? ORDER BY seq DESC LIMIT ?",
                    (run_id, max(1, int(n))),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT json FROM records ORDER BY seq DESC LIMIT ?",
                    (max(1, int(n)),),
                ).fetchall()
        return [json.loads(r["json"]) for r in rows]

    def best_holdout(
        self,
        *,
        run_id: str | None = None,
        suite_id: str | None = None,
        suite_version: int | None = None,
    ) -> dict[str, Any] | None:
        self.sync()
        with self._connect() as conn:
            if run_id is not None:
                rows = conn.execute(
                    """
                    SELECT json FROM records
                    WHERE run_id = ? AND has_holdout_eval = 1 AND confirm_ppl IS NOT NULL
                    ORDER BY confirm_ppl ASC
                    """,
                    (run_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT json FROM records
                    WHERE has_holdout_eval = 1 AND confirm_ppl IS NOT NULL
                    ORDER BY confirm_ppl ASC
                    """
                ).fetchall()
        for row in rows:
            rec = json.loads(row["json"])
            if suite_id is not None or suite_version is not None:
                ev = rec.get("eval") or {}
                if suite_id is not None and ev.get("suite_id") != suite_id:
                    continue
                if suite_version is not None and ev.get("suite_version") != suite_version:
                    continue
            return rec
        return None

    def search(
        self,
        query: str,
        *,
        limit: int = 8,
        max_per_run: int = 2,
        only_holdout: bool = False,
    ) -> list[dict[str, Any]]:
        """BM25 search with reasoning/holdout ranking boost and per-run cap."""
        self.sync()
        limit = max(1, min(int(limit), 50))
        max_per_run = max(0, int(max_per_run))
        fts_expr = _fts_query(query)
        pool_limit = max(limit * 12, 120)

        with self._connect() as conn:
            if fts_expr is None:
                where = "WHERE has_holdout_eval = 1" if only_holdout else ""
                rows = conn.execute(
                    f"""
                    SELECT id, run_id, cycle, hypothesis, confirm_ppl, confirm_source,
                           has_reasoning, has_holdout_eval, verdict, json, 0.0 AS raw_bm25
                    FROM records
                    {where}
                    ORDER BY has_holdout_eval DESC, has_reasoning DESC, seq DESC
                    LIMIT ?
                    """,
                    (pool_limit,),
                ).fetchall()
            else:
                holdout_clause = "AND r.has_holdout_eval = 1" if only_holdout else ""
                rows = conn.execute(
                    f"""
                    SELECT r.id, r.run_id, r.cycle, r.hypothesis, r.confirm_ppl, r.confirm_source,
                           r.has_reasoning, r.has_holdout_eval, r.verdict, r.json,
                           bm25(records_fts, 0.0, 3.0, 2.0, 1.0, 1.5, 1.5) AS raw_bm25
                    FROM records_fts
                    JOIN records r ON r.id = records_fts.id
                    WHERE records_fts MATCH ? {holdout_clause}
                    ORDER BY raw_bm25 ASC
                    LIMIT ?
                    """,
                    (fts_expr, pool_limit),
                ).fetchall()

        scored: list[tuple[float, int, dict[str, Any]]] = []
        for idx, r in enumerate(rows):
            rec = json.loads(r["json"])
            has_r = bool(r["has_reasoning"])
            has_h = bool(r["has_holdout_eval"])
            score = _rank_score(float(r["raw_bm25"]), has_r, has_h)
            snippet = str(rec.get("reasoning") or rec.get("text") or "").strip().replace("\n", " ")[:240]
            ev = rec.get("eval") or {}
            scored.append(
                (
                    score,
                    -idx,
                    {
                        "id": r["id"],
                        "run_id": r["run_id"],
                        "cycle": r["cycle"],
                        "score": score,
                        "hypothesis": r["hypothesis"],
                        "config": rec.get("config") or {},
                        "confirm_ppl": r["confirm_ppl"],
                        "confirm_source": r["confirm_source"],
                        "eval_suite_id": ev.get("suite_id"),
                        "eval_suite_version": ev.get("suite_version"),
                        "has_reasoning": has_r,
                        "has_holdout_eval": has_h,
                        "verdict": r["verdict"],
                        "snippet": snippet,
                    },
                )
            )
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

        per_run: dict[str, int] = {}
        results: list[dict[str, Any]] = []
        for _score, _tie, hit in scored:
            rid = str(hit["run_id"])
            if max_per_run > 0 and per_run.get(rid, 0) >= max_per_run:
                continue
            per_run[rid] = per_run.get(rid, 0) + 1
            results.append(hit)
            if len(results) >= limit:
                break
        return results
