"""Deterministic thinker SFT dataset builder using the harness's own prompt builders.

Produces JSONL rows matching scripts/export_thinker_sft.py (role="thinker",
prompt, completion, action, run_id, cycle, record_id, plus train outcome keys).
No external LLM calls; every generated completion is validated with
lab.protocol.parse_thinker_turn and lab.pack.validate_lab_config.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from lab.harness import _KNOB_GRID, suggest_untried_config  # noqa: E402
from lab.pack import BASE_LAB_CONFIG, config_signature, validate_lab_config  # noqa: E402
from lab.prompts import _clip_lines, _fmt_cfg, thinker_prompt  # noqa: E402
from lab.protocol import ThinkerAction, parse_thinker_turn  # noqa: E402

_BASELINE_CONFIGS: tuple[dict[str, Any], ...] = (
    {"lr": 0.001, "steps": 64, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 8},
    {"lr": 0.002, "steps": 64, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 8},
    {"lr": 0.001, "steps": 96, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 8},
    {"lr": 0.001, "steps": 64, "hidden": 64, "layers": 1, "heads": 2, "seq_len": 32, "batch": 8},
    {"lr": 0.0015, "steps": 48, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 8},
)

_KNOB_WHY: dict[str, tuple[str, str]] = {
    "lr": ("a lower learning rate should reduce gradient noise and improve holdout stability", "a higher learning rate should speed up convergence within the step budget"),
    "steps": ("fewer steps test whether the current run is already near convergence", "more training steps give the resumed weights extra budget to lower holdout perplexity"),
    "hidden": ("a smaller width tests capacity efficiency", "widening hidden dimension adds representation capacity for byte-level modeling"),
    "layers": ("fewer layers test whether a shallower stack optimizes faster", "adding a transformer layer increases depth for longer-range dependencies"),
    "seq_len": ("shorter context packs more updates per step", "longer sequence length exposes more context per byte prediction"),
    "batch": ("a smaller batch adds mild regularization noise", "a larger batch stabilizes AdamW updates"),
}


def _pick_untried(
    rng: random.Random,
    anchor: dict[str, Any],
    tried: set[tuple[tuple[str, Any], ...]],
    *,
    prefer_resumable: bool = False,
) -> tuple[dict[str, Any], str, Any, Any]:
    knobs = list(_KNOB_GRID[:2] if prefer_resumable else _KNOB_GRID)
    rng.shuffle(knobs)
    for knob, vals in knobs:
        candidates = [v for v in vals if v != anchor[knob]]
        rng.shuffle(candidates)
        for val in candidates:
            cand = dict(anchor, **{knob: val})
            if knob == "hidden" and int(val) % int(cand["heads"]) != 0:
                continue
            try:
                norm, _ = validate_lab_config(cand)
            except ValueError:
                continue
            if config_signature(norm) not in tried:
                return norm, knob, anchor[knob], norm[knob]
    return suggest_untried_config(anchor, tried)


def _synth_history(
    rng: random.Random, run_id: str, n_prior: int
) -> tuple[list[dict[str, Any]], set[tuple[tuple[str, Any], ...]]]:
    """Generate 0..5 realistic prior cycles with improvements, regressions, and distinct configs."""
    if n_prior <= 0:
        return [], set()
    rows: list[dict[str, Any]] = []
    tried: set[tuple[tuple[str, Any], ...]] = set()
    cfg = dict(rng.choice(_BASELINE_CONFIGS))
    ppl = round(rng.uniform(19.0, 42.0), 4)
    tried.add(config_signature(cfg))
    rows.append(
        {
            "id": f"{run_id}:c0001:0001",
            "cycle": 1,
            "hypothesis": f"baseline lr={cfg['lr']} steps={cfg['steps']} hidden={cfg['hidden']}",
            "config": cfg,
            "confirm_ppl": ppl,
            "confirm_source": "frozen_holdout",
            "status": "succeeded",
            "verdict": f"baseline confirm_ppl={ppl:.4f} (frozen_holdout)",
        }
    )
    best_ppl = ppl
    best_cfg = dict(cfg)

    for c in range(2, n_prior + 1):
        cand, knob, old, new = _pick_untried(rng, best_cfg, tried, prefer_resumable=rng.random() < 0.7)
        tried.add(config_signature(cand))
        improved = rng.random() < 0.55
        if improved:
            next_ppl = round(max(6.5, best_ppl - rng.uniform(0.6, min(5.5, best_ppl * 0.25))), 4)
            verdict = f"improved confirm_ppl {best_ppl:.4f} -> {next_ppl:.4f} ({next_ppl - best_ppl:+.4f})"
            best_ppl = next_ppl
            best_cfg = dict(cand)
        else:
            bump = rng.uniform(1.0, 18.0) if knob in {"hidden", "layers", "seq_len"} else rng.uniform(0.3, 6.0)
            next_ppl = round(best_ppl + bump, 4)
            verdict = f"did not beat best {best_ppl:.4f} (got {next_ppl:.4f}, {next_ppl - best_ppl:+.4f})"
        rows.append(
            {
                "id": f"{run_id}:c{c:04d}:{c:04d}",
                "cycle": c,
                "hypothesis": f"vary {knob} {old:g}->{new:g}",
                "config": cand,
                "confirm_ppl": next_ppl,
                "confirm_source": "frozen_holdout",
                "status": "succeeded",
                "verdict": verdict,
            }
        )
    return rows, tried


def _build_ctx(
    rng: random.Random,
    run_id: str,
    recent: list[dict[str, Any]],
    tried: set[tuple[tuple[str, Any], ...]],
    tool_calls: int = 0,
) -> tuple[dict[str, Any], set[tuple[tuple[str, Any], ...]]]:
    cycle = len(recent) + 1
    best = min(recent, key=lambda r: float(r["confirm_ppl"])) if recent else None
    last = recent[-1] if recent else None

    seed_lines: list[str] = []
    if best and rng.random() < 0.7:
        seed_lines.append(f"best overall: {best['id']} confirm_ppl={best['confirm_ppl']}")
        seed_lines.append(f"- {best['id']} ppl={best['confirm_ppl']} {_fmt_cfg(best['config'])} :: {best['hypothesis'][:70]}")
    elif not recent and rng.random() < 0.5:
        leg_cfg = dict(rng.choice(_BASELINE_CONFIGS))
        tried.add(config_signature(leg_cfg))
        seed_lines.append("best overall: none yet (legacy seeds; different eval scale)")
        seed_lines.append(f"- [legacy] prev-run {_fmt_cfg(leg_cfg)} :: baseline lr sweep")
    else:
        seed_lines.append("best overall: none yet")

    warnings: list[str] = []
    if last and best and last["id"] != best["id"] and int(last["config"]["hidden"]) < int(best["config"]["hidden"]):
        warnings.append(
            f"from-scratch proposal shrinks model vs run best "
            f"(hidden={last['config']['hidden']} layers={last['config']['layers']} seq_len={last['config']['seq_len']} "
            f"vs best hidden={best['config']['hidden']} layers={best['config']['layers']} seq_len={best['config']['seq_len']})"
        )

    ctx: dict[str, Any] = {
        "run_id": run_id,
        "cycle": cycle,
        "subject_checkpoint": "subjects/tinytrain-8m",
        "last_checkpoint": f"runs/{run_id}/checkpoints/job-{len(recent):04d}.pt" if recent else None,
        "parent_config": dict(last["config"]) if last else None,
        "last_eval": {"confirm_ppl": last["confirm_ppl"], "confirm_source": "frozen_holdout"} if last else None,
        "best_holdout": (
            {
                "id": best["id"],
                "cycle": best["cycle"],
                "confirm_ppl": best["confirm_ppl"],
                "confirm_source": "frozen_holdout",
                "config": dict(best["config"]),
                "hypothesis": best["hypothesis"],
            }
            if best
            else None
        ),
        "recent_cycles": recent,
        "last_warnings": warnings,
        "cached_data_files": ["roneneldan_TinyStories__train__10000__seed.txt"],
        "corpus_seeds": _clip_lines(seed_lines, 360),
        "tool_calls": tool_calls,
        "max_tool_calls": 10,
    }
    return ctx, tried


def _maybe_tool_turns(
    rng: random.Random, recent: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], int]:
    """Optionally prepend one compact list_episodes or read_episode follow-up turn."""
    if not recent or rng.random() >= 0.35:
        return [], 0
    if rng.random() < 0.55:
        turns = [
            {"role": "thinker", "round": 1, "reasoning": "Let me review this run's episodes first.", "action": "tool list episodes"},
            {"role": "tooler", "round": 1, "tool": "list_episodes", "ok": True, "output": {"ok": True, "episodes": list(reversed(recent))}},
        ]
    else:
        target = min(recent, key=lambda r: float(r["confirm_ppl"]))
        turns = [
            {"role": "thinker", "round": 1, "reasoning": f"Inspect best episode {target['id']}.", "action": f"tool read episode {target['id']}"},
            {
                "role": "tooler",
                "round": 1,
                "tool": "read_episode",
                "ok": True,
                "output": {
                    "ok": True,
                    "id": target["id"],
                    "hypothesis": target["hypothesis"],
                    "config": target["config"],
                    "eval": {"confirm_ppl": target["confirm_ppl"], "confirm_source": "frozen_holdout"},
                    "verdict": target["verdict"],
                    "card": f"RESULT: confirm_ppl={target['confirm_ppl']} (frozen_holdout)",
                },
            },
        ]
    return turns, 1


def _make_train_example(rng: random.Random, idx: int) -> dict[str, Any]:
    run_id = f"sft-r{idx:04d}"
    n_prior = 0 if rng.random() < 0.15 else rng.randint(1, 5)
    recent, tried = _synth_history(rng, run_id, n_prior)
    turns, tool_calls = _maybe_tool_turns(rng, recent)
    ctx, tried = _build_ctx(rng, run_id, recent, tried, tool_calls=tool_calls)
    prompt = thinker_prompt(ctx, turns)

    parent_cfg = ctx["parent_config"] or BASE_LAB_CONFIG
    best = ctx["best_holdout"]
    if not recent:
        choices = [c for c in _BASELINE_CONFIGS if config_signature(c) not in tried] or list(_BASELINE_CONFIGS)
        cand = dict(rng.choice(choices))
        hyp = f"baseline lr={cand['lr']} steps={cand['steps']} hidden={cand['hidden']} to establish holdout confirm_ppl"
        reasoning = (
            "No episodes have run in this session yet, so I will start with a clean baseline configuration "
            f"({_fmt_cfg(cand)}) to measure initial frozen-holdout confirm_ppl."
        )
        cfg_payload = cand
    else:
        assert best is not None
        anchor = dict(best["config"])
        cand, knob, old, new = _pick_untried(rng, anchor, tried, prefer_resumable=rng.random() < 0.65)
        low_why, high_why = _KNOB_WHY[knob]
        why = high_why if float(new) > float(old) else low_why
        hyp = f"vary {knob} {old:g}->{new:g} from {best['id']} (confirm_ppl={best['confirm_ppl']})"
        if config_signature(parent_cfg) == config_signature(anchor) and rng.random() < 0.6:
            # Partial config changing just the single knob on top of parent_cfg.
            cfg_payload = {knob: new}
        else:
            # Full config so returning to best + perturbing knob is explicit even after a regressed parent.
            cfg_payload = cand
        prefix = "After reviewing the episode history, " if turns else ""
        reasoning = (
            f"{prefix}the best episode in this run is {best['id']} with confirm_ppl={best['confirm_ppl']} "
            f"({_fmt_cfg(anchor)}). Varying {knob} from {old:g} to {new:g} has not been tried yet, and {why}."
        )

    completion = f"{reasoning}\nACTION: train {json.dumps({'hypothesis': hyp, 'config': cfg_payload}, sort_keys=True)}"
    parsed = parse_thinker_turn(completion, parent_config=parent_cfg)
    assert isinstance(parsed, ThinkerAction) and parsed.kind == "train", f"invalid synthetic train: {parsed}"
    assert not parsed.warnings, f"unexpected warning: {parsed.warnings}"
    assert config_signature(parsed.config) not in tried, "synthetic train repeated a tried config"
    validate_lab_config(parsed.config)

    return {
        "role": "thinker",
        "prompt": prompt,
        "completion": completion,
        "action": "train",
        "run_id": run_id,
        "cycle": ctx["cycle"],
        "record_id": f"{run_id}:c{ctx['cycle']:04d}",
        "improved_on_parent": None if not recent else True,
        "confirm_ppl": None,
        "parent_confirm_ppl": (ctx["last_eval"] or {}).get("confirm_ppl"),
    }


def _make_tool_example(rng: random.Random, idx: int) -> dict[str, Any]:
    run_id = f"sft-r{idx:04d}"
    n_prior = rng.randint(1, 5)
    recent, tried = _synth_history(rng, run_id, n_prior)
    ctx, _ = _build_ctx(rng, run_id, recent, tried, tool_calls=0)
    prompt = thinker_prompt(ctx, [])

    best = ctx["best_holdout"]
    assert best is not None
    if rng.random() < 0.5:
        reasoning = (
            f"We have {len(recent)} completed episode(s) in this run (best confirm_ppl={best['confirm_ppl']}). "
            "Before picking the next config, I will list recent episodes to verify every config already tried."
        )
        completion = f"{reasoning}\nACTION: tool list episodes"
    else:
        reasoning = (
            f"Episode {best['id']} achieved the lowest confirm_ppl={best['confirm_ppl']} so far. "
            "I will read its full record to inspect its training curve and verdict before deciding the next knob."
        )
        completion = f"{reasoning}\nACTION: tool read episode {best['id']}"

    parsed = parse_thinker_turn(completion)
    assert isinstance(parsed, ThinkerAction) and parsed.kind == "tool", f"invalid synthetic tool: {parsed}"
    return {
        "role": "thinker",
        "prompt": prompt,
        "completion": completion,
        "action": "tool",
        "run_id": run_id,
        "cycle": ctx["cycle"],
        "record_id": f"{run_id}:c{ctx['cycle']:04d}",
    }


def _make_done_example(rng: random.Random, idx: int) -> dict[str, Any]:
    run_id = f"sft-r{idx:04d}"
    n_prior = rng.randint(3, 5)
    recent, tried = _synth_history(rng, run_id, n_prior)
    ctx, _ = _build_ctx(rng, run_id, recent, tried, tool_calls=0)
    prompt = thinker_prompt(ctx, [])

    best = ctx["best_holdout"]
    assert best is not None
    reasoning = (
        f"After {len(recent)} trained cycles in this run, {best['id']} remains best at confirm_ppl={best['confirm_ppl']} "
        f"({_fmt_cfg(best['config'])}) and recent perturbations have plateaued. Stopping this research session here."
    )
    completion = f"{reasoning}\nACTION: done"
    parsed = parse_thinker_turn(completion)
    assert isinstance(parsed, ThinkerAction) and parsed.kind == "done", f"invalid synthetic done: {parsed}"
    return {
        "role": "thinker",
        "prompt": prompt,
        "completion": completion,
        "action": "done",
        "run_id": run_id,
        "cycle": ctx["cycle"],
        "record_id": f"{run_id}:c{ctx['cycle']:04d}",
    }


def build_dataset(out_path: Path, *, count: int = 500, seed: int = 42) -> dict[str, int]:
    """Build `count` deterministic thinker SFT rows and write JSONL to `out_path`."""
    count = max(1, int(count))
    rng = random.Random(seed)
    n_tool = round(count * 0.10)
    n_done = round(count * 0.05)
    n_train = max(0, count - n_tool - n_done)
    plan = ["train"] * n_train + ["tool"] * n_tool + ["done"] * n_done
    rng.shuffle(plan)

    out_path = Path(out_path).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {"total": 0, "train": 0, "tool": 0, "done": 0}
    with out_path.open("w", encoding="utf-8") as fh:
        for i, kind in enumerate(plan, start=1):
            if kind == "train":
                row = _make_train_example(rng, i)
            elif kind == "tool":
                row = _make_tool_example(rng, i)
            else:
                row = _make_done_example(rng, i)
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            counts["total"] += 1
            counts[kind] += 1
    return counts


def main() -> int:
    p = argparse.ArgumentParser(description="Build deterministic thinker SFT JSONL using harness prompt builders")
    p.add_argument("--out", type=Path, required=True, help="output SFT JSONL path")
    p.add_argument("--count", type=int, default=500, help="number of examples to generate (default: 500)")
    p.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42)")
    args = p.parse_args()
    counts = build_dataset(args.out, count=args.count, seed=args.seed)
    print(json.dumps(counts, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
