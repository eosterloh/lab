"""Lean research tool catalog for the tooler role.

Every tool returns ``{"ok": bool, ...}`` and never raises on bad inputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import json

from lab.data_cache import cache_file, compose_hf_source, ensure_hf_text, list_cache, parse_hf_source
from lab.train import BUILTIN_CORPUS

Args = dict[str, Any]
Handler = Callable[[Any, Args], dict[str, Any]]

MUTATING_TOOLS = frozenset({"write_file", "run_python", "write_and_run", "prefetch_data"})

TOOL_SPECS: dict[str, tuple[str, str]] = {
    "search_corpus": (
        "{query: str, k?: int, limit?: int, max_per_run?: int, only_holdout?: bool}",
        "BM25 search over past reasoning, training results, and holdout evals",
    ),
    "read_record": ("{id: str}", "read a full corpus record in thinker format"),
    "list_episodes": ("{n?: int, query?: str}", "past train+eval episodes (id, confirm_ppl, title)"),
    "read_episode": ("{id: str}", "full episode card: config, metrics, verdict"),
    "list_recent": ("{n?: int}", "recent cycle records + best confirm_ppl"),
    "read_train_log": ("{job_id?: str, tail?: int}", "job metrics + train.log tail"),
    "read_checkpoint_meta": ("{path?: str}", "config, param count, tensor keys of a .pt under run_dir"),
    "data_stats": ("{source: str}", "bytes, lines, sample of a cached data source"),
    "prefetch_data": ("{source: str, split?: str, n?: int}", "cache an allowlisted HF text slice"),
    "list_files": ("{path?: str}", "list files in the research sandbox"),
    "read_file": ("{path: str}", "read a file in the research sandbox"),
    "write_file": ("{path: str, content: str}", "write a file in the research sandbox"),
    "grep_files": ("{pattern: str, path?: str}", "regex search sandbox files"),
    "run_python": ("{path: str, args?: list[str], timeout_s?: number}", "run an existing sandbox Python script"),
    "write_and_run": (
        "{path: str, content: str, args?: list[str], timeout_s?: number}",
        "write and run a Python script in the sandbox",
    ),
}


def _ok(**data: Any) -> dict[str, Any]:
    return {"ok": True, **data}


def _err(msg: str, **data: Any) -> dict[str, Any]:
    return {"ok": False, "error": msg, **data}


def _is_under(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except (ValueError, OSError):
        return False


def _int_arg(args: Args, key: str, default: int, lo: int = 1, hi: int = 200) -> int:
    raw = args.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool):
        raise ValueError(f"{key} must be an int")
    return max(lo, min(int(raw), hi))


def tool_catalog() -> str:
    return "\n".join(f"- {name} {sig} — {desc}" for name, (sig, desc) in TOOL_SPECS.items())


def _search_corpus(h: Any, args: Args) -> dict[str, Any]:
    query = str(args.get("query") or "")
    limit = _int_arg(args, "limit" if "limit" in args else "k", 8, lo=1, hi=30)
    max_per_run = _int_arg(args, "max_per_run", 2, lo=1, hi=20)
    only_holdout = bool(args.get("only_holdout", False))
    hits = h.corpus.search(query, limit=limit, max_per_run=max_per_run, only_holdout=only_holdout)
    return _ok(query=query, hits=hits, total_corpus=h.corpus.count())


def _read_record(h: Any, args: Args) -> dict[str, Any]:
    rec_id = str(args.get("id") or "").strip()
    if not rec_id:
        return _err("id is required")
    rec = h.corpus.get(rec_id)
    if rec is None:
        avail = [r["id"] for r in h.corpus.recent(6)]
        return _err(f"unknown record {rec_id!r}; recent valid ids: {avail}")
    return _ok(
        id=rec["id"],
        run_id=rec["run_id"],
        cycle=rec["cycle"],
        hypothesis=rec.get("hypothesis"),
        config=rec.get("config"),
        inherited_config=rec.get("inherited_config"),
        warnings=rec.get("warnings"),
        train=rec.get("train"),
        eval=rec.get("eval"),
        verdict=rec.get("verdict"),
        text=rec.get("text", "")[:6000],
    )


def _recent_episode_rows(h: Any, n: int) -> list[dict[str, Any]]:
    return [
        {
            "id": r["id"],
            "run_id": r["run_id"],
            "cycle": r["cycle"],
            "title": r.get("hypothesis") or r.get("verdict") or "",
            "config": r.get("config"),
            "confirm_ppl": (r.get("eval") or {}).get("confirm_ppl"),
            "confirm_source": (r.get("eval") or {}).get("confirm_source"),
            "status": (r.get("train") or {}).get("status"),
            "verdict": r.get("verdict"),
        }
        for r in h.corpus.recent(n)
    ]


def _list_episodes(h: Any, args: Args) -> dict[str, Any]:
    n = _int_arg(args, "n", 12, lo=1, hi=50)
    query = str(args.get("query") or "").strip()
    if query:
        hits = h.corpus.search(query, limit=n)
        episodes = [
            {
                "id": r["id"],
                "run_id": r["run_id"],
                "cycle": r["cycle"],
                "title": r.get("hypothesis") or r.get("verdict") or "",
                "config": r.get("config"),
                "confirm_ppl": r.get("confirm_ppl"),
                "confirm_source": r.get("confirm_source"),
                "verdict": r.get("verdict"),
            }
            for r in hits
        ]
    else:
        episodes = _recent_episode_rows(h, n)
    best = h.corpus.best_holdout(run_id=h.run_id) or h.corpus.best_holdout()
    best_summary = (
        {
            "id": best["id"],
            "run_id": best["run_id"],
            "cycle": best["cycle"],
            "confirm_ppl": (best.get("eval") or {}).get("confirm_ppl"),
            "config": best.get("config"),
        }
        if best is not None
        else None
    )
    return _ok(episodes=episodes, best=best_summary, total=h.corpus.count())


def _read_episode(h: Any, args: Args) -> dict[str, Any]:
    ep_id = str(args.get("id") or "").strip()
    if not ep_id:
        return _err("id is required", episodes=_recent_episode_rows(h, 6))
    rec = h.corpus.get(ep_id)
    if rec is None:
        return _err(f"unknown episode {ep_id!r}", episodes=_recent_episode_rows(h, 6))
    return _ok(
        id=rec["id"],
        run_id=rec["run_id"],
        cycle=rec["cycle"],
        hypothesis=rec.get("hypothesis"),
        config=rec.get("config"),
        inherited_config=rec.get("inherited_config"),
        warnings=rec.get("warnings"),
        train=rec.get("train"),
        eval=rec.get("eval"),
        verdict=rec.get("verdict"),
        card=rec.get("text", "")[:6000],
    )


def _list_recent(h: Any, args: Args) -> dict[str, Any]:
    n = _int_arg(args, "n", 10, lo=1, hi=50)
    rows = h.corpus.recent(n)
    best = h.corpus.best_holdout()
    compact = [
        {
            "id": r["id"],
            "run_id": r["run_id"],
            "cycle": r["cycle"],
            "hypothesis": r.get("hypothesis"),
            "config": r.get("config"),
            "confirm_ppl": (r.get("eval") or {}).get("confirm_ppl"),
            "confirm_source": (r.get("eval") or {}).get("confirm_source"),
            "status": (r.get("train") or {}).get("status"),
            "verdict": r.get("verdict"),
        }
        for r in rows
    ]
    best_summary = None
    if best is not None:
        best_summary = {
            "id": best["id"],
            "cycle": best["cycle"],
            "confirm_ppl": (best.get("eval") or {}).get("confirm_ppl"),
            "config": best.get("config"),
        }
    return _ok(records=compact, best=best_summary, total=h.corpus.count())


def _read_train_log(h: Any, args: Args) -> dict[str, Any]:
    job_id = str(args.get("job_id") or h.last_job_id or "").strip()
    if not job_id:
        return _err("no train job yet")
    tail = _int_arg(args, "tail", 80, lo=1, hi=500)
    job_dir = h.jobs.store.root / job_id
    if not _is_under(job_dir, h.jobs.store.root) or not (job_dir / "job.json").is_file():
        return _err(f"unknown job {job_id!r}")
    job = h.jobs.store.load(job_id).to_dict()
    log_path = job_dir / "train.log"
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-tail:] if log_path.is_file() else []
    return _ok(job_id=job_id, job=job, lines=[x[:300] for x in lines])


def _read_checkpoint_meta(h: Any, args: Args) -> dict[str, Any]:
    raw = str(args.get("path") or h.last_checkpoint() or "").strip()
    if not raw:
        return _err("no checkpoint available")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = h.cfg.run_dir / path
    if not _is_under(path, h.cfg.run_dir):
        return _err(f"path must be inside run_dir ({h.cfg.run_dir})")
    if not path.is_file():
        return _err(f"checkpoint not found: {raw}")
    import torch

    blob = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(blob, dict):
        return _err(f"unexpected checkpoint type: {type(blob).__name__}")
    state = blob.get("model") or {}
    n_params = sum(int(v.numel()) for v in state.values() if hasattr(v, "numel")) if isinstance(state, dict) else 0
    return _ok(
        path=str(path),
        bytes=path.stat().st_size,
        config=blob.get("config"),
        seed=blob.get("seed"),
        n_params=n_params,
        keys=list(state.keys())[:20] if isinstance(state, dict) else [],
    )


def _data_stats(h: Any, args: Args) -> dict[str, Any]:
    src = str(args.get("source") or "").strip()
    if not src:
        return _err("source is required")
    if src == "builtin:tiny":
        path = Path(BUILTIN_CORPUS)
        canonical = "builtin:tiny"
    else:
        canonical = compose_hf_source({"source": src})
        spec, split, n = parse_hf_source(canonical)
        path = cache_file(Path(h.cfg.data_cache_dir), spec, split, n)
    if not path.is_file():
        return _err(f"source {canonical!r} is not cached; call prefetch_data first")
    data = path.read_bytes()
    return _ok(
        source=canonical,
        path=str(path),
        bytes=len(data),
        lines=data.count(b"\n"),
        unique_bytes=len(set(data)),
        sample=data[:300].decode("utf-8", errors="replace"),
    )


def _prefetch_data(h: Any, args: Args) -> dict[str, Any]:
    source = compose_hf_source(args)
    path = ensure_hf_text(source, h.cfg.data_cache_dir, allow_network=h.cfg.allow_network)
    return _ok(source=source, path=str(path), bytes=path.stat().st_size, cache=list_cache(h.cfg.data_cache_dir))


def _list_files(h: Any, args: Args) -> dict[str, Any]:
    return _ok(files=h.sandbox.list_files(str(args.get("path") or ".")))


def _read_file(h: Any, args: Args) -> dict[str, Any]:
    rel = str(args.get("path") or "").strip()
    if not rel:
        return _err("path is required")
    return _ok(path=rel, content=h.sandbox.read_file(rel))


def _write_file(h: Any, args: Args) -> dict[str, Any]:
    rel = str(args.get("path") or "").strip()
    if not rel:
        return _err("path is required")
    content = args.get("content")
    if not isinstance(content, str):
        return _err("content must be a string")
    return _ok(path=h.sandbox.write_file(rel, content))


def _grep_files(h: Any, args: Args) -> dict[str, Any]:
    pattern = str(args.get("pattern") or "").strip()
    if not pattern:
        return _err("pattern is required")
    rel = str(args.get("path") or ".")
    max_hits = _int_arg(args, "max_hits", 50, lo=1, hi=200)
    hits = h.sandbox.grep_files(pattern, rel=rel, max_hits=max_hits)
    return _ok(pattern=pattern, hits=hits, n_hits=len(hits))


def _run_python(h: Any, args: Args) -> dict[str, Any]:
    rel = str(args.get("path") or "").strip()
    if not rel:
        return _err("path is required")
    argv = args.get("args") or []
    timeout_s = float(args["timeout_s"]) if args.get("timeout_s") is not None else None
    return _ok(**h.sandbox.run_python(rel, [str(x) for x in argv], timeout_s=timeout_s))


def _write_and_run(h: Any, args: Args) -> dict[str, Any]:
    rel = str(args.get("path") or "").strip()
    content = args.get("content")
    if not rel or not isinstance(content, str):
        return _err("path and content are required")
    if "frozen_eval" in content or "lm_confirm" in content:
        return _err("scripts must not read frozen_eval or lm_confirm")
    argv = args.get("args") or []
    timeout_s = float(args["timeout_s"]) if args.get("timeout_s") is not None else None
    return _ok(**h.sandbox.write_and_run(rel, content, [str(x) for x in argv], timeout_s=timeout_s))


TOOLS: dict[str, Handler] = {
    "search_corpus": _search_corpus,
    "read_record": _read_record,
    "list_episodes": _list_episodes,
    "read_episode": _read_episode,
    "list_recent": _list_recent,
    "read_train_log": _read_train_log,
    "read_checkpoint_meta": _read_checkpoint_meta,
    "data_stats": _data_stats,
    "prefetch_data": _prefetch_data,
    "list_files": _list_files,
    "read_file": _read_file,
    "write_file": _write_file,
    "grep_files": _grep_files,
    "run_python": _run_python,
    "write_and_run": _write_and_run,
}


def call_tool(harness: Any, name: str, args: Args) -> dict[str, Any]:
    fn = TOOLS.get(name)
    if fn is None:
        return _err(f"unknown tool {name!r}; available: {', '.join(sorted(TOOLS))}")
    try:
        return fn(harness, args)
    except Exception as e:
        return _err(f"{name}: {e}")


def canonical_call_key(name: str, args: Args) -> tuple[str, str]:
    return (name, json.dumps(args, sort_keys=True, default=str))
