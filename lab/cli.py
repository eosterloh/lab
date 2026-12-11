from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Sequence

from lab.config import ROLES, LabConfig
from lab.corpus import Corpus
from lab.harness import Harness
from lab.promote import promote
from lab.roles import Roles


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _load_scripted_roles(path: Path) -> Roles:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise SystemExit(f"{path}: expected a JSON object with thinker/tooler/coder lists")
    scripts: dict[str, list[str]] = {}
    for role in ROLES:
        replies = raw.get(role) or []
        if not isinstance(replies, list):
            raise SystemExit(f"{path}: {role} must be a list of replies")
        scripts[role] = [r if isinstance(r, str) else json.dumps(r) for r in replies]
    return Roles.scripted(scripts["thinker"], scripts["tooler"], scripts["coder"])


def cmd_run(args: argparse.Namespace) -> int:
    run_dir = args.run_dir or (Path("runs") / _timestamp())
    cfg = LabConfig.from_env(
        run_dir,
        thinker_ckpt=args.thinker,
        tooler_ckpt=args.tooler,
        coder_ckpt=args.coder,
        corpus_path=args.corpus,
        max_rounds=args.max_rounds,
        max_tool_calls=args.max_tool_calls,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        subject_checkpoint=args.subject_checkpoint,
        allow_network=False if args.offline else None,
    )
    roles = _load_scripted_roles(args.scripted_roles) if args.scripted_roles else Roles.from_config(cfg)
    desc = roles.describe()
    print("roles: " + " ".join(f"{r}={desc[r]}" for r in ROLES), flush=True)
    harness = Harness(cfg, roles)
    result = harness.run(max_cycles=args.cycles)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


def cmd_status(run_dir: Path) -> int:
    state_path = run_dir / "state.json"
    if not state_path.is_file():
        print(f"no state.json under {run_dir}")
        return 1
    print(state_path.read_text(encoding="utf-8"))
    return 0


def cmd_promote(run_dir: Path, min_delta: float) -> int:
    result = promote(run_dir, min_delta=min_delta)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("promoted") else 1


def cmd_search(args: argparse.Namespace) -> int:
    corpus_path = args.corpus or (args.run_dir / "corpus.jsonl" if args.run_dir else None)
    if corpus_path is None:
        raise SystemExit("pass --corpus PATH or --run-dir PATH")
    corpus = Corpus(corpus_path)
    hits = corpus.search(
        args.query,
        limit=args.limit,
        max_per_run=args.max_per_run,
        only_holdout=args.only_holdout,
    )
    print(json.dumps({"query": args.query, "total": corpus.count(), "hits": hits}, indent=2, sort_keys=True))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="lab", description="RSI research harness: research -> train -> eval -> research")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="run research -> train -> eval cycles")
    p_run.add_argument("--run-dir", type=Path, default=None, help="run directory (default: ./runs/<timestamp>)")
    p_run.add_argument("--cycles", type=int, default=1, help="number of research->train->eval cycles")
    p_run.add_argument("--corpus", type=Path, default=None, help="JSONL corpus path (default: <run-dir>/corpus.jsonl)")
    p_run.add_argument("--thinker", type=Path, default=None, help="thinker checkpoint path (default: ~/pt/roles/thinker/best.pt)")
    p_run.add_argument("--tooler", type=Path, default=None, help="tooler checkpoint path (default: ~/pt/roles/tooler/best.pt)")
    p_run.add_argument("--coder", type=Path, default=None, help="coder checkpoint path (default: ~/pt/roles/coder/best.pt)")
    p_run.add_argument("--scripted-roles", type=Path, default=None, help='JSON {"thinker": [...], "tooler": [...], "coder": [...]} for offline tests')
    p_run.add_argument("--max-rounds", type=int, default=None, help="max thinker turns per research phase (default: 12)")
    p_run.add_argument("--max-tool-calls", type=int, default=None, help="max tooler calls per research phase (default: 10)")
    p_run.add_argument("--max-new-tokens", type=int, default=None, help="max thinker tokens per turn (default: 1024)")
    p_run.add_argument("--device", default=None, help="role inference device (cpu|cuda)")
    p_run.add_argument("--subject-checkpoint", default=None, help="initial subject checkpoint path")
    p_run.add_argument("--offline", action="store_true", help="disable network access (also LAB_ALLOW_NETWORK=0)")

    p_status = sub.add_parser("status", help="print run state")
    p_status.add_argument("--run-dir", type=Path, required=True)

    p_promote = sub.add_parser("promote", help="promote latest frozen holdout eval if it beats champion")
    p_promote.add_argument("--run-dir", type=Path, required=True)
    p_promote.add_argument("--min-delta", type=float, default=0.0)

    p_search = sub.add_parser("search", help="BM25 search the research corpus")
    p_search.add_argument("--corpus", type=Path, default=None)
    p_search.add_argument("--run-dir", type=Path, default=None)
    p_search.add_argument("--query", default="")
    p_search.add_argument("--limit", type=int, default=8)
    p_search.add_argument("--max-per-run", type=int, default=2)
    p_search.add_argument("--only-holdout", action="store_true")

    args = p.parse_args(argv)
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "status":
        return cmd_status(args.run_dir)
    if args.cmd == "promote":
        return cmd_promote(args.run_dir, args.min_delta)
    if args.cmd == "search":
        return cmd_search(args)
    raise SystemExit("unknown command")
