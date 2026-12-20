"""Core RSI loop: research (thinker + tooler + coder) -> train -> evaluate -> corpus -> research."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json
import re
from typing import Any

from lab.config import LabConfig
from lab.corpus import Corpus
from lab.data_cache import DEFAULT_MIX, list_cache
from lab.evals import install_frozen_eval, run_eval
from lab.gpu import GpuLock
from lab.jobs import Job, JobManager
from lab.pack import (
    ArtifactPack,
    BASE_LAB_CONFIG,
    Budgets,
    LAB_REQUIRED_CONFIG_KEYS,
    PackStore,
    config_signature,
    validate_lab_config,
)
from lab.promote import promote_eval
from lab.prompts import _clip_lines, _fmt_cfg, coder_prompt, thinker_prompt, tooler_prompt
from lab.protocol import (
    CodeAction,
    ParseError,
    ThinkerAction,
    check_from_scratch_regression,
    parse_thinker_turn,
    parse_tool_call,
)
from lab.roles import Roles
from lab.sandbox import Sandbox
from lab.scorer import Scorer
from lab.tools import MUTATING_TOOLS, call_tool, canonical_call_key

_SANDBOX_READ_TOOLS = frozenset({"list_files", "read_file", "grep_files", "data_stats"})
_ACTION_PREFILL = "ACTION: "
_TRAIN_PREFILL = 'ACTION: train {"hypothesis": "'
_CONFIG_PREFILL = 'ACTION: train {"hypothesis": "explore new training config", "config": {'
_CORPUS_SEED_MAX_CHARS = 360
_EVAL_SUITE_ID = "core"
_EVAL_SUITE_VERSION = 1
_LEGACY_EP_RE = re.compile(r"\b(?:vs\.?\s+|resume\s+|from\s+)?ep-\d+(?:-[a-z0-9-]+)?\b", re.IGNORECASE)

_KNOB_GRID: tuple[tuple[str, tuple[int | float, ...]], ...] = (
    ("lr", (0.0005, 0.002, 0.0003, 0.003, 0.001, 0.0008, 0.0015, 0.0002, 0.005)),
    ("steps", (128, 96, 192, 64, 256, 48, 32)),
    ("hidden", (64, 48, 96, 32, 128, 16)),
    ("layers", (2, 3, 1, 4)),
    ("seq_len", (64, 48, 128, 32, 16)),
    ("batch", (16, 4, 32, 8)),
)


def suggest_untried_config(
    base_cfg: dict[str, Any],
    prior_configs: set[tuple[tuple[str, Any], ...]],
) -> tuple[dict[str, Any], str, Any, Any]:
    """Deterministically perturb one knob of base_cfg to yield a valid config not in prior_configs."""
    anchor = {k: base_cfg.get(k, BASE_LAB_CONFIG[k]) for k in LAB_REQUIRED_CONFIG_KEYS}
    anchor, _ = validate_lab_config(anchor)
    for knob, values in _KNOB_GRID:
        old = anchor[knob]
        for val in values:
            if val == old:
                continue
            cand = dict(anchor)
            cand[knob] = val
            if knob == "hidden" and int(val) % int(cand["heads"]) != 0:
                continue
            try:
                norm, _ = validate_lab_config(cand)
            except ValueError:
                continue
            if config_signature(norm) not in prior_configs:
                return norm, knob, old, norm[knob]
    # Exhausted single-knob grid: combine (lr, steps) deterministically.
    for lr in _KNOB_GRID[0][1]:
        for steps in _KNOB_GRID[1][1]:
            cand = dict(anchor, lr=lr, steps=steps)
            norm, _ = validate_lab_config(cand)
            if config_signature(norm) not in prior_configs:
                return norm, "lr", anchor["lr"], norm["lr"]
    # Final safety net: bump steps beyond all tried values.
    max_steps = max((dict(sig).get("steps", 64) for sig in prior_configs), default=64)
    cand = dict(anchor, steps=int(max_steps) + 16)
    norm, _ = validate_lab_config(cand)
    return norm, "steps", anchor["steps"], norm["steps"]


def _strip_legacy_ep_ids(text: str) -> str:
    return re.sub(r"\s{2,}", " ", _LEGACY_EP_RE.sub("", text)).strip(" ,;:-")


def _seed_tier(hit: dict[str, Any]) -> str | None:
    """Classify a corpus hit: 'current' (core v1), 'legacy' (untagged), or None (different suite / proxy)."""
    if hit.get("confirm_source") != "frozen_holdout":
        return None
    sid, sver = hit.get("eval_suite_id"), hit.get("eval_suite_version")
    if sid == _EVAL_SUITE_ID and sver == _EVAL_SUITE_VERSION:
        return "current"
    if sid is None and sver is None:
        return "legacy"
    return None


@dataclass
class ResearchOutcome:
    train: ThinkerAction | None = None
    done: bool = False
    forced_fallback: bool = False
    turns: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: int = 0
    code_runs: int = 0
    parse_errors: int = 0
    error: str | None = None

    @property
    def reasoning(self) -> str:
        parts = [str(t.get("reasoning") or "").strip() for t in self.turns if t.get("role") == "thinker"]
        return "\n\n".join(p for p in parts if p)


class Harness:
    """Lean RSI research loop driven by Erick's three role checkpoints."""

    def __init__(
        self,
        cfg: LabConfig,
        roles: Roles,
        *,
        scorer: Scorer | None = None,
    ) -> None:
        self.cfg = cfg
        self.roles = roles
        self.scorer = scorer
        cfg.run_dir.mkdir(parents=True, exist_ok=True)
        install_frozen_eval(cfg.frozen_eval_dir)
        self.corpus = Corpus(cfg.corpus_path)
        self.packs = PackStore(cfg.packs_dir)
        self.jobs = JobManager(cfg)
        self.sandbox = Sandbox(cfg)
        self.gpu = GpuLock(cfg.gpu_lock_path)
        self.run_id = cfg.run_dir.name
        self.last_job_id: str | None = None
        self.last_pack_hash: str | None = None
        self.last_eval: dict[str, Any] | None = None
        self.last_metrics: dict[str, Any] | None = None
        self.completed_cycles: int = 0
        self._load_state()

    # ------------------------------------------------------------------ state

    def _load_state(self) -> None:
        if not self.cfg.state_path.is_file():
            return
        raw = json.loads(self.cfg.state_path.read_text(encoding="utf-8"))
        self.last_job_id = raw.get("last_job_id")
        self.last_pack_hash = raw.get("last_pack_hash")
        self.last_eval = raw.get("last_eval")
        self.last_metrics = raw.get("last_metrics")
        self.completed_cycles = int(raw.get("completed_cycles") or 0)

    def _save_state(self, cycle: int, history: list[dict[str, Any]]) -> None:
        best = self.corpus.best_holdout(run_id=self.run_id)
        payload = {
            "run_id": self.run_id,
            "cycle": cycle,
            "completed_cycles": self.completed_cycles,
            "roles": self.roles.describe(),
            "corpus_path": str(self.corpus.jsonl_path),
            "corpus_records": self.corpus.count(),
            "last_job_id": self.last_job_id,
            "last_pack_hash": self.last_pack_hash,
            "last_checkpoint": self.last_checkpoint(),
            "last_metrics": self.last_metrics,
            "last_eval": self.last_eval,
            "best_confirm_ppl": (best.get("eval") or {}).get("confirm_ppl") if best else None,
            "history": history[-20:],
        }
        tmp = self.cfg.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
        tmp.replace(self.cfg.state_path)

    def last_checkpoint(self) -> str | None:
        ckpts = sorted(p for p in self.cfg.checkpoints_dir.glob("job-*.pt") if p.is_file())
        if ckpts:
            return str(ckpts[-1])
        metrics = self.last_metrics or {}
        for key in ("run_checkpoint", "checkpoint"):
            raw = metrics.get(key)
            if raw and Path(str(raw)).is_file():
                return str(raw)
        return None

    def _run_trained_records(self) -> list[dict[str, Any]]:
        rows = self.corpus.recent(500, run_id=self.run_id)
        return [r for r in rows if r.get("kind") == "cycle" and isinstance(r.get("config"), dict) and r["config"]]

    def _parent_config(self) -> dict[str, Any] | None:
        trained = self._run_trained_records()
        if trained:
            return dict(trained[0]["config"])
        return None

    def _prior_config_keys(self) -> set[tuple[tuple[str, Any], ...]]:
        keys: set[tuple[tuple[str, Any], ...]] = set()
        for r in self._run_trained_records():
            sig = config_signature(r["config"])
            if sig:
                keys.add(sig)
        return keys

    def context(self, cycle: int) -> dict[str, Any]:
        trained = self._run_trained_records()
        best = self.corpus.best_holdout(run_id=self.run_id)
        recent = list(reversed(trained[:6]))
        if best and all(r["id"] != best["id"] for r in recent):
            recent = [best, *recent[-5:]]
        best_all = self.corpus.best_holdout(suite_id=_EVAL_SUITE_ID, suite_version=_EVAL_SUITE_VERSION)
        parent_cfg = dict(trained[0]["config"]) if trained else None
        last_warnings = list(trained[0].get("warnings") or []) if trained else []
        cache = list_cache(self.cfg.data_cache_dir)
        ctx: dict[str, Any] = {
            "run_id": self.run_id,
            "cycle": cycle,
            "last_checkpoint": self.last_checkpoint(),
            "subject_checkpoint": self.cfg.subject_checkpoint,
            "corpus_total_records": self.corpus.count(),
            "parent_config": parent_cfg,
            "last_eval": self.last_eval,
            "last_warnings": last_warnings,
            "best_holdout": (
                {
                    "id": best["id"],
                    "cycle": best["cycle"],
                    "confirm_ppl": (best.get("eval") or {}).get("confirm_ppl"),
                    "confirm_source": (best.get("eval") or {}).get("confirm_source"),
                    "config": best.get("config"),
                    "hypothesis": best.get("hypothesis"),
                }
                if best
                else None
            ),
            "recent_cycles": [
                {
                    "id": r["id"],
                    "cycle": r["cycle"],
                    "hypothesis": r.get("hypothesis"),
                    "config": r.get("config"),
                    "confirm_ppl": (r.get("eval") or {}).get("confirm_ppl"),
                    "confirm_source": (r.get("eval") or {}).get("confirm_source"),
                    "status": (r.get("train") or {}).get("status") or r.get("verdict"),
                    "verdict": r.get("verdict"),
                }
                for r in recent
            ],
            "cached_data_files": [Path(f["path"]).name for f in cache.get("files", [])][:8],
            "sandbox_files": self.sandbox.list_files()[:12],
        }
        if best_all and (not best or best_all["id"] != best["id"]):
            ctx["best_overall_holdout"] = {
                "id": best_all["id"],
                "run_id": best_all["run_id"],
                "cycle": best_all["cycle"],
                "confirm_ppl": (best_all.get("eval") or {}).get("confirm_ppl"),
                "config": best_all.get("config"),
            }
        seed_cfg = parent_cfg or (best or {}).get("config") or {}
        query = " ".join(
            [str((best or {}).get("hypothesis") or ""), " ".join(f"{k}={v}" for k, v in seed_cfg.items()), "improved lr steps"]
        )
        hits = self.corpus.search(query, limit=12)
        current_hits = [h for h in hits if _seed_tier(h) == "current"]
        legacy_hits = [h for h in hits if _seed_tier(h) == "legacy"]
        use_legacy = not current_hits and bool(legacy_hits)
        if best_all:
            header = f"best overall: {best_all['id']} confirm_ppl={(best_all.get('eval') or {}).get('confirm_ppl')}"
        elif use_legacy:
            header = "best overall: none yet (legacy seeds; different eval scale)"
        else:
            header = "best overall: none yet"
        lines = [header]
        if current_hits:
            for h in current_hits[:3]:
                lines.append(f"- {h['id']} ppl={h['confirm_ppl']} {_fmt_cfg(h.get('config'))} :: {str(h.get('hypothesis') or '')[:70]}")
        else:
            for h in legacy_hits[:3]:
                lid = _strip_legacy_ep_ids(str(h.get("id") or ""))
                hyp = _strip_legacy_ep_ids(str(h.get("hypothesis") or ""))[:70]
                prefix = f"- [legacy] {lid} " if lid else "- [legacy] "
                lines.append(f"{prefix}{_fmt_cfg(h.get('config'))} :: {hyp}")
        ctx["corpus_seeds"] = _clip_lines(lines, _CORPUS_SEED_MAX_CHARS)
        ctx["max_tool_calls"] = self.cfg.max_tool_calls
        return ctx

    # ---------------------------------------------------------------- research

    @staticmethod
    def _thinker_turn(
        rnd: int,
        reasoning: str,
        raw: str,
        *,
        prompt: str = "",
        action: str = "",
        parsed_action: str | None = None,
        error_kind: str | None = None,
        error: str | None = None,
        event: str | None = None,
        prefill: str | None = None,
        trigger: str | None = None,
        sft_prompt: str | None = None,
        sft_completion: str | None = None,
    ) -> dict[str, Any]:
        t: dict[str, Any] = {
            "role": "thinker",
            "round": rnd,
            "prompt": prompt,
            "raw": raw,
            "reasoning": reasoning,
            "action": action,
            "parsed_action": parsed_action,
            "error_kind": error_kind,
        }
        for k, v in (
            ("error", error),
            ("event", event),
            ("prefill", prefill),
            ("trigger", trigger),
            ("sft_prompt", sft_prompt),
            ("sft_completion", sft_completion),
        ):
            if v is not None:
                t[k] = v
        return t

    def _ask_thinker(
        self, prompt: str, *, cycle: int, rnd: int, parent_cfg: dict[str, Any], turns: list[dict[str, Any]]
    ) -> tuple[ThinkerAction | ParseError, str, str, dict[str, Any]]:
        raw = self.roles.generate("thinker", prompt, max_new_tokens=self.cfg.max_new_tokens)
        parsed = parse_thinker_turn(raw, parent_config=parent_cfg)
        if isinstance(parsed, ParseError) and parsed.kind in {"missing_action", "empty", "empty_action"}:
            turns.append(
                self._thinker_turn(
                    rnd, parsed.reasoning, raw, prompt=prompt, error_kind=parsed.kind, error=parsed.message, event="missing_action"
                )
            )
            cont_prompt = f"{prompt}{parsed.reasoning}\n" if parsed.reasoning else prompt
            raw2 = self.roles.generate(
                "thinker", cont_prompt, max_new_tokens=min(256, self.cfg.max_new_tokens), prefill=_ACTION_PREFILL
            )
            parsed2 = parse_thinker_turn(raw2, parent_config=parent_cfg)
            label = parsed2.kind if isinstance(parsed2, ThinkerAction) else f"error:{parsed2.kind}"
            print(f"[c{cycle} r{rnd}] prefill ({parsed.kind}, {_ACTION_PREFILL!r}) -> {label}", flush=True)
            sft_comp = f"{parsed.reasoning}\n{raw2}".strip() if parsed.reasoning else raw2
            meta = {"event": "prefill", "prefill": _ACTION_PREFILL, "sft_prompt": prompt, "sft_completion": sft_comp}
            return parsed2, cont_prompt, raw2, meta
        return parsed, prompt, raw, {}

    def _accept_train(
        self, action: ThinkerAction, *, cycle: int, rnd: int, real_parent_cfg: dict[str, Any] | None, best_cfg: dict[str, Any] | None
    ) -> ThinkerAction:
        action.warnings.extend(check_from_scratch_regression(action.config, real_parent_cfg, best_cfg))
        if action.inherited:
            print(f"[c{cycle} r{rnd}] inherited from parent: {action.inherited}", flush=True)
        if action.repairs:
            print(f"[c{cycle} r{rnd}] visible repairs: {action.repairs}", flush=True)
        for w in action.warnings:
            print(f"[c{cycle} r{rnd}] WARNING: {w}", flush=True)
        print(f"[c{cycle} r{rnd}] thinker -> train config={action.config}", flush=True)
        return action

    def _force_train_or_done(
        self,
        ctx: dict[str, Any],
        outcome: ResearchOutcome,
        *,
        cycle: int,
        rnd: int,
        seed_reasoning: str,
        parent_cfg: dict[str, Any],
        real_parent_cfg: dict[str, Any] | None,
        best_cfg: dict[str, Any] | None,
        prior_configs: set[tuple[tuple[str, Any], ...]],
        trigger: str,
    ) -> bool:
        """Try literal train prefill, steer toward an untried neighbor if configs were tried, else fall back cleanly."""
        base_prompt = thinker_prompt(ctx, outcome.turns)
        cont_prompt = f"{base_prompt}{seed_reasoning}\n" if seed_reasoning else base_prompt

        suggestion: tuple[dict[str, Any], str, Any, Any] | None = None
        if prior_configs:
            suggestion = suggest_untried_config(best_cfg or parent_cfg, prior_configs)
            cand_cfg, knob, old_val, new_val = suggestion
            hyp = f"vary {knob} {old_val:g}->{new_val:g} from best config"
            steered = f'ACTION: train {{"hypothesis": "{hyp}", "config": {{"{knob}": {json.dumps(new_val)}'
            prefills = (_TRAIN_PREFILL, steered)
            merge_base = cand_cfg
        else:
            prefills = (_TRAIN_PREFILL, _CONFIG_PREFILL)
            merge_base = parent_cfg

        for idx, prefill in enumerate(prefills):
            raw = self.roles.generate(
                "thinker", cont_prompt, max_new_tokens=min(256, self.cfg.max_new_tokens), prefill=prefill
            )
            parsed = parse_thinker_turn(raw, parent_config=merge_base if idx == 1 else parent_cfg)

            err_msg: str | None = None
            err_kind: str | None = None
            resolved = False
            if isinstance(parsed, ParseError):
                err_msg, err_kind, label = parsed.message, parsed.kind, f"error:{parsed.kind}"
            elif parsed.kind != "train":
                err_msg, err_kind, label = f"forced train prefill yielded {parsed.kind}", f"unexpected_{parsed.kind}", f"rejected:{parsed.kind}"
            elif config_signature(parsed.config) in prior_configs:
                err_msg = f"config repeats the parent or an earlier config in this run ({json.dumps(parsed.config, sort_keys=True)})."
                err_kind, label = "repeat_config", "rejected:repeat_config"
            else:
                resolved, label = True, "train"

            sft_comp = f"{seed_reasoning}\n{raw}".strip() if seed_reasoning else raw
            outcome.turns.append(
                self._thinker_turn(
                    rnd,
                    parsed.reasoning,
                    raw,
                    prompt=cont_prompt,
                    action=parsed.raw_action if isinstance(parsed, ThinkerAction) else "",
                    parsed_action=parsed.kind if resolved and isinstance(parsed, ThinkerAction) else None,
                    error_kind=err_kind,
                    error=err_msg,
                    event="forced_prefill",
                    prefill=prefill,
                    trigger=trigger,
                    sft_prompt=base_prompt,
                    sft_completion=sft_comp,
                )
            )
            print(f"[c{cycle} r{rnd}] prefill forced ({trigger}, {prefill!r}) -> {label}", flush=True)
            if resolved and isinstance(parsed, ThinkerAction):
                outcome.train = self._accept_train(parsed, cycle=cycle, rnd=rnd, real_parent_cfg=real_parent_cfg, best_cfg=best_cfg)
                return True

        if suggestion is not None:
            cand_cfg, knob, old_val, new_val = suggestion
            hyp = f"vary {knob} {old_val:g}->{new_val:g} from best config"
            raw_act = f"train {json.dumps({'hypothesis': hyp, 'config': cand_cfg, 'sources': list(DEFAULT_MIX)}, sort_keys=True)}"
            fallback_action = ThinkerAction(
                kind="train",
                reasoning=seed_reasoning,
                hypothesis=hyp,
                config=cand_cfg,
                sources=list(DEFAULT_MIX),
                raw_action=raw_act,
            )
            outcome.turns.append(
                self._thinker_turn(
                    rnd, "", f"ACTION: {raw_act}", prompt=base_prompt, action=raw_act, parsed_action="train", event="forced_fallback", trigger=trigger
                )
            )
            print(f"[c{cycle} r{rnd}] prefill forced ({trigger}) -> fallback untried config={cand_cfg}", flush=True)
            outcome.forced_fallback = True
            outcome.train = self._accept_train(fallback_action, cycle=cycle, rnd=rnd, real_parent_cfg=real_parent_cfg, best_cfg=best_cfg)
            return True

        outcome.turns.append(
            self._thinker_turn(
                rnd, "", "ACTION: done", prompt=base_prompt, action="done", parsed_action="done", event="forced_fallback", trigger=trigger
            )
        )
        print(f"[c{cycle} r{rnd}] prefill forced ({trigger}) -> fallback ACTION: done", flush=True)
        outcome.done = True
        outcome.forced_fallback = True
        return True

    def research(self, cycle: int) -> ResearchOutcome:
        ctx = self.context(cycle)
        real_parent_cfg = ctx.get("parent_config")
        parent_cfg = real_parent_cfg or BASE_LAB_CONFIG
        best_cfg = (ctx.get("best_holdout") or {}).get("config")
        prior_configs = self._prior_config_keys()
        outcome = ResearchOutcome()
        seen_calls: set[tuple[str, str]] = set()
        last_req_sig: tuple[str, str] | None = None
        consecutive_parse_errors = 0
        consecutive_repeat_blocks = 0
        forced_on_errors = False
        force_kw = dict(parent_cfg=parent_cfg, real_parent_cfg=real_parent_cfg, best_cfg=best_cfg, prior_configs=prior_configs)

        for rnd in range(1, self.cfg.max_rounds + 1):
            ctx["tool_calls"] = outcome.tool_calls
            final_round = rnd == self.cfg.max_rounds
            prompt = thinker_prompt(ctx, outcome.turns)
            parsed, used_prompt, raw, meta = self._ask_thinker(
                prompt, cycle=cycle, rnd=rnd, parent_cfg=parent_cfg, turns=outcome.turns
            )

            if final_round and isinstance(parsed, ThinkerAction) and parsed.kind in {"tool", "code"}:
                outcome.turns.append(
                    self._thinker_turn(rnd, parsed.reasoning, raw, prompt=used_prompt, action=parsed.raw_action, parsed_action=parsed.kind, **meta)
                )
                outcome.turns.append({"role": "harness", "round": rnd, "error": "final round: tool/code closed"})
                self._force_train_or_done(ctx, outcome, cycle=cycle, rnd=rnd, seed_reasoning=parsed.reasoning, trigger="final_round", **force_kw)
                break

            if isinstance(parsed, ParseError):
                outcome.parse_errors += 1
                consecutive_parse_errors += 1
                consecutive_repeat_blocks = 0
                outcome.turns.append(
                    self._thinker_turn(rnd, parsed.reasoning, raw, prompt=used_prompt, error_kind=parsed.kind, error=parsed.message, **meta)
                )
                print(f"[c{cycle} r{rnd}] thinker parse error ({parsed.kind}): {parsed.message}", flush=True)
                if not forced_on_errors and consecutive_parse_errors >= min(2, self.cfg.max_parse_errors):
                    forced_on_errors = True
                    seed_r = next((str(t.get("reasoning") or "") for t in reversed(outcome.turns) if t.get("role") == "thinker" and t.get("reasoning")), "")
                    self._force_train_or_done(
                        ctx, outcome, cycle=cycle, rnd=rnd, seed_reasoning=seed_r, trigger=f"parse_errors={consecutive_parse_errors}", **force_kw
                    )
                    break
                if consecutive_parse_errors >= self.cfg.max_parse_errors:
                    outcome.error = f"thinker exceeded {self.cfg.max_parse_errors} consecutive parse errors: {parsed.message}"
                    break
                continue

            consecutive_parse_errors = 0

            if parsed.kind == "train" and config_signature(parsed.config) in prior_configs:
                consecutive_repeat_blocks = 0
                err_msg = (
                    f"config repeats the parent or an earlier config in this run ({json.dumps(parsed.config, sort_keys=True)}). "
                    "Change at least one config key (lr, steps, hidden, layers, heads, seq_len, or batch) and emit ACTION: train again."
                )
                outcome.turns.append(
                    self._thinker_turn(
                        rnd, parsed.reasoning, raw, prompt=used_prompt, action=parsed.raw_action,
                        parsed_action="train", error_kind="repeat_config", error=err_msg, **meta,
                    )
                )
                print(f"[c{cycle} r{rnd}] rejected repeat config: {parsed.config}", flush=True)
                if final_round:
                    self._force_train_or_done(ctx, outcome, cycle=cycle, rnd=rnd, seed_reasoning=parsed.reasoning, trigger="final_round_repeat", **force_kw)
                    break
                continue

            outcome.turns.append(
                self._thinker_turn(rnd, parsed.reasoning, raw, prompt=used_prompt, action=parsed.raw_action, parsed_action=parsed.kind, **meta)
            )

            if parsed.kind == "done":
                outcome.done = True
                print(f"[c{cycle} r{rnd}] thinker -> done", flush=True)
                break

            if parsed.kind == "train":
                outcome.train = self._accept_train(parsed, cycle=cycle, rnd=rnd, real_parent_cfg=real_parent_cfg, best_cfg=best_cfg)
                break

            # Consecutive identical tool/code request guard.
            req_sig = (parsed.kind, " ".join(parsed.request.lower().split()))
            if req_sig == last_req_sig:
                consecutive_repeat_blocks += 1
                outcome.turns.append(
                    {
                        "role": "harness",
                        "round": rnd,
                        "error": f"repeated {parsed.kind} request; use the earlier result or choose a different action",
                    }
                )
                if consecutive_repeat_blocks >= 2:
                    self._force_train_or_done(
                        ctx, outcome, cycle=cycle, rnd=rnd, seed_reasoning=parsed.reasoning, trigger=f"repeat_blocks={consecutive_repeat_blocks}", **force_kw
                    )
                    break
                continue
            last_req_sig = req_sig

            if parsed.kind == "tool":
                if outcome.tool_calls >= self.cfg.max_tool_calls:
                    outcome.turns.append(
                        {
                            "role": "harness",
                            "round": rnd,
                            "error": "tool call budget reached; emit ACTION: train {...} or ACTION: done",
                        }
                    )
                    continue
                blocked = self._run_tool_turn(cycle, rnd, parsed.request, ctx, outcome, seen_calls)
                if blocked:
                    consecutive_repeat_blocks += 1
                    if consecutive_repeat_blocks >= 2:
                        self._force_train_or_done(
                            ctx, outcome, cycle=cycle, rnd=rnd, seed_reasoning=parsed.reasoning, trigger=f"repeat_blocks={consecutive_repeat_blocks}", **force_kw
                        )
                        break
                else:
                    consecutive_repeat_blocks = 0
                continue

            if parsed.kind == "code":
                consecutive_repeat_blocks = 0
                self._run_code_turn(cycle, rnd, parsed.request, ctx, outcome, seen_calls)
                continue

        return outcome

    def _run_tool_turn(
        self,
        cycle: int,
        rnd: int,
        request: str,
        ctx: dict[str, Any],
        outcome: ResearchOutcome,
        seen_calls: set[tuple[str, str]],
    ) -> bool:
        prompt = tooler_prompt(request, ctx, outcome.turns)
        raw = self.roles.generate("tooler", prompt, max_new_tokens=384)
        parsed = parse_tool_call(raw)
        if parsed is None:
            outcome.turns.append(
                {
                    "role": "tooler",
                    "round": rnd,
                    "raw": raw,
                    "ok": False,
                    "error": "tooler reply was not a valid tool call JSON; rephrase request or try another action",
                }
            )
            return False

        name, args = parsed
        call_key = canonical_call_key(name, args)
        if name not in MUTATING_TOOLS and call_key in seen_calls:
            outcome.turns.append(
                {
                    "role": "tooler",
                    "round": rnd,
                    "tool": name,
                    "args": args,
                    "ok": False,
                    "error": f"repeated tool call {name}({json.dumps(args, sort_keys=True)}); use the earlier result",
                }
            )
            print(f"[c{cycle} r{rnd}] tooler -> {name} blocked (repeat guard)", flush=True)
            return True

        result = call_tool(self, name, args)
        outcome.tool_calls += 1
        if name in MUTATING_TOOLS:
            seen_calls.difference_update({k for k in seen_calls if k[0] in _SANDBOX_READ_TOOLS})
        else:
            seen_calls.add(call_key)
        outcome.turns.append(
            {
                "role": "tooler",
                "round": rnd,
                "tool": name,
                "args": args,
                "ok": bool(result.get("ok")),
                "output": result,
            }
        )
        print(f"[c{cycle} r{rnd}] tooler -> {name} ok={result.get('ok')}", flush=True)
        return False

    def _run_code_turn(
        self,
        cycle: int,
        rnd: int,
        request: str,
        ctx: dict[str, Any],
        outcome: ResearchOutcome,
        seen_calls: set[tuple[str, str]],
    ) -> None:
        default_path = f"c{cycle}_r{rnd}.py"
        prompt = coder_prompt(request, ctx, outcome.turns, default_path=default_path)
        raw = self.roles.generate("coder", prompt, max_new_tokens=1536)
        action = CodeAction.parse(raw, default_path)
        if action is None:
            outcome.turns.append(
                {
                    "role": "coder",
                    "round": rnd,
                    "raw": raw,
                    "ok": False,
                    "error": "coder reply was unparseable; expected a ```python fence or JSON action",
                }
            )
            return

        if "frozen_eval" in action.content or "lm_confirm" in action.content:
            outcome.turns.append(
                {
                    "role": "coder",
                    "round": rnd,
                    "tool": "write_and_run",
                    "ok": False,
                    "error": "coder script rejected: must not access frozen_eval or lm_confirm",
                }
            )
            return

        path = action.path if action.path.endswith(".py") else f"{action.path}.py"
        try:
            if action.run:
                res = self.sandbox.write_and_run(path, action.content, args=action.args, timeout_s=action.timeout_s)
                ok_flag = res.get("returncode") == 0
                if not ok_flag and res.get("stderr"):
                    res = dict(res, stderr=res["stderr"][-600:])
                tool_name = "write_and_run"
            else:
                written = self.sandbox.write_file(path, action.content)
                res = {"path": written, "written": True}
                ok_flag = True
                tool_name = "write_file"
        except Exception as e:
            res = {"error": str(e)}
            ok_flag = False
            tool_name = "write_and_run"

        outcome.code_runs += 1
        seen_calls.difference_update({k for k in seen_calls if k[0] in _SANDBOX_READ_TOOLS})
        outcome.turns.append(
            {
                "role": "coder",
                "round": rnd,
                "tool": tool_name,
                "path": path,
                "ok": ok_flag,
                "output": res,
            }
        )
        print(f"[c{cycle} r{rnd}] coder -> {tool_name} {path} ok={ok_flag}", flush=True)

    # ------------------------------------------------------------ train + eval

    def _build_pack(self, action: ThinkerAction, cycle: int) -> ArtifactPack:
        parent = self.last_checkpoint() or self.cfg.subject_checkpoint
        sources = list(action.sources) or list(DEFAULT_MIX)
        return ArtifactPack(
            hypothesis=action.hypothesis,
            trainer="lab",
            config=dict(action.config),
            data_manifest={"sources": sources},
            eval_suite_id="core",
            eval_suite_version=1,
            parent_checkpoint=parent,
            budgets=Budgets(max_hours=min(0.5, self.cfg.train_max_hours), max_steps=int(action.config["steps"])),
            cycle=cycle,
        )

    def _train_and_eval(self, pack: ArtifactPack) -> tuple[str, Job, dict[str, Any]]:
        pack.validate()
        pack_hash = self.packs.save(pack)
        if not self.gpu.acquire(blocking=False):
            raise RuntimeError(f"gpu lock held: {self.cfg.gpu_lock_path}")
        try:
            job = self.jobs.submit(pack, pack_hash)
        finally:
            self.gpu.release()
        ev = run_eval(self.cfg, pack, job.metrics or None, scorer=self.scorer)
        self.last_pack_hash = pack_hash
        self.last_job_id = job.id
        self.last_metrics = job.metrics or None
        self.last_eval = ev
        return pack_hash, job, ev

    def _verdict(self, job: Job, ev: dict[str, Any], prev_best: float | None) -> str:
        if job.status != "succeeded":
            return f"train {job.status}: {job.error or 'unknown error'}"
        ppl = ev.get("confirm_ppl")
        src = ev.get("confirm_source")
        if src != "frozen_holdout" or ppl is None:
            return f"non-holdout confirm_ppl={ppl} ({src})"
        if prev_best is None:
            return f"baseline confirm_ppl={ppl:.4f} (frozen_holdout)"
        delta = float(ppl) - prev_best
        if delta < 0:
            return f"improved confirm_ppl {prev_best:.4f} -> {ppl:.4f} ({delta:+.4f})"
        return f"did not beat best {prev_best:.4f} (got {ppl:.4f}, {delta:+.4f})"

    # -------------------------------------------------------------------- loop

    def run(self, max_cycles: int = 1) -> dict[str, Any]:
        """Run up to `max_cycles` cycles of research -> train -> eval -> corpus."""
        history: list[dict[str, Any]] = []
        start_cycle = self.completed_cycles + 1
        end_cycle = start_cycle + max(1, int(max_cycles)) - 1

        for cycle in range(start_cycle, end_cycle + 1):
            print(f"=== cycle {cycle} ===", flush=True)
            res = self.research(cycle)

            if res.train is None:
                if res.forced_fallback:
                    verdict = "forced fallback done (no valid train action)"
                elif res.done:
                    verdict = "done without training"
                else:
                    verdict = res.error or "no valid train action"
                rec = self.corpus.append(
                    {
                        "run_id": self.run_id,
                        "cycle": cycle,
                        "kind": "research_only",
                        "hypothesis": "",
                        "config": {},
                        "sources": [],
                        "reasoning": res.reasoning,
                        "turns": res.turns,
                        "train": {"status": "skipped", "error": res.error},
                        "eval": {},
                        "verdict": verdict,
                    }
                )
                history.append(
                    {
                        "cycle": cycle,
                        "record_id": rec["id"],
                        "trained": False,
                        "forced_fallback": res.forced_fallback,
                        "tool_calls": res.tool_calls,
                        "code_runs": res.code_runs,
                        "verdict": verdict,
                    }
                )
                self._save_state(cycle, history)
                if res.done and not res.forced_fallback:
                    break
                continue

            prev_best_rec = self.corpus.best_holdout(run_id=self.run_id)
            prev_best = (
                float(prev_best_rec["eval"]["confirm_ppl"])
                if prev_best_rec and (prev_best_rec.get("eval") or {}).get("confirm_ppl") is not None
                else None
            )
            parent_ppl = (
                float(self.last_eval["confirm_ppl"])
                if self.last_eval and self.last_eval.get("confirm_ppl") is not None
                else None
            )

            pack = self._build_pack(res.train, cycle)
            pack_hash, job, ev = self._train_and_eval(pack)
            verdict = self._verdict(job, ev, prev_best)
            promo = promote_eval(
                self.cfg.run_dir,
                ev,
                pack_hash=pack_hash,
                job_id=job.id,
                metrics=job.metrics,
            )

            rec = self.corpus.append(
                {
                    "run_id": self.run_id,
                    "cycle": cycle,
                    "kind": "cycle",
                    "hypothesis": res.train.hypothesis,
                    "config": dict(pack.config),
                    "inherited_config": dict(res.train.inherited),
                    "sources": list(pack.data_manifest["sources"]),
                    "repairs": dict(res.train.repairs),
                    "warnings": list(res.train.warnings),
                    "reasoning": res.reasoning,
                    "turns": res.turns,
                    "parent_confirm_ppl": parent_ppl,
                    "train": {
                        "job_id": job.id,
                        "pack_hash": pack_hash,
                        "status": job.status,
                        "error": job.error,
                        **(job.metrics or {}),
                    },
                    "eval": ev,
                    "verdict": verdict,
                    "promoted": bool(promo.get("promoted")),
                    "forced_fallback": res.forced_fallback,
                }
            )
            self.completed_cycles += 1
            entry = {
                "cycle": cycle,
                "record_id": rec["id"],
                "trained": True,
                "forced_fallback": res.forced_fallback,
                "job_id": job.id,
                "job_status": job.status,
                "config": dict(pack.config),
                "inherited_config": dict(res.train.inherited),
                "warnings": list(res.train.warnings),
                "confirm_ppl": ev.get("confirm_ppl"),
                "confirm_source": ev.get("confirm_source"),
                "promoted": bool(promo.get("promoted")),
                "tool_calls": res.tool_calls,
                "code_runs": res.code_runs,
                "verdict": verdict,
            }
            history.append(entry)
            self._save_state(cycle, history)
            print(f"[c{cycle}] {verdict} (promoted={entry['promoted']})", flush=True)

        best = self.corpus.best_holdout(run_id=self.run_id)
        return {
            "run_id": self.run_id,
            "run_dir": str(self.cfg.run_dir),
            "corpus_path": str(self.corpus.jsonl_path),
            "completed_cycles": self.completed_cycles,
            "best_confirm_ppl": (best.get("eval") or {}).get("confirm_ppl") if best else None,
            "last_checkpoint": self.last_checkpoint(),
            "last_eval": self.last_eval,
            "cycles": history,
        }
