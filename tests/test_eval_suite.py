"""core v1 eval: holdout PPL + MC benchmarks with a scorer, and promotion rules."""

from __future__ import annotations

from lab.config import LabConfig
from lab.data_cache import DEFAULT_MIX
from lab.evals import run_eval
from lab.pack import ArtifactPack, Budgets
from lab.promote import promote_eval
from lab.scorer import mean_nll, ppl


class ConstScorer:
    """Deterministic NLL=1 per token so holdout PPL is exp(1)."""

    def sequence_nll(self, text: str) -> tuple[float, int]:
        n = max(len(text.split()), 1)
        return 1.0 * n, n

    def continuation_nll(self, context: str, ending: str) -> tuple[float, int]:
        n = max(len(ending.split()), 1)
        cheap = ending.strip().lower()
        good = cheap.startswith(("drank", "sunlight", "put it in a sealed", "bridge", "coat"))
        return (0.1 * n, n) if good else (2.0 * n, n)


def _pack(suite_id: str = "core", suite_version: int = 1) -> ArtifactPack:
    return ArtifactPack(
        hypothesis="eval suite test",
        trainer="lab",
        config={"lr": 0.001, "steps": 4, "hidden": 16, "layers": 1, "heads": 1, "seq_len": 16, "batch": 2},
        data_manifest={"sources": list(DEFAULT_MIX)},
        eval_suite_id=suite_id,
        eval_suite_version=suite_version,
        parent_checkpoint="subjects/tinytrain-8m",
        budgets=Budgets(max_hours=0.05, max_steps=4),
    )


def test_injected_scorer_fills_tune_confirm_ood_and_mc_benches(cfg: LabConfig) -> None:
    result = run_eval(cfg, _pack(), {"val_loss": 1.2, "val_ppl": 3.32}, scorer=ConstScorer())
    assert result["backend"] == "model"
    assert result["confirm_source"] == "frozen_holdout"
    assert result["loss"]["holdout"]["confirm"]["ppl"] == round(ppl(1.0), 4)
    assert result["loss"]["holdout"]["tune"]["n"] == 20
    assert result["loss"]["holdout"]["ood"]["n"] == 15
    assert result["benchmarks"]["hellaswag"]["n"] == 16
    assert result["benchmarks"]["arc_easy"]["n"] == 16
    assert result["benchmarks"]["piqa"]["n"] == 16
    assert result["confirm_ppl"] == result["loss"]["holdout"]["confirm"]["ppl"]


def test_mean_nll_is_token_weighted_and_ppl_is_exp() -> None:
    assert mean_nll([(2.0, 2), (4.0, 2)]) == 1.5
    assert round(ppl(0.0), 4) == 1.0
    assert mean_nll([]) is None


def test_unknown_eval_suite_and_proxy_eval_cannot_promote(cfg: LabConfig) -> None:
    unknown = run_eval(cfg, _pack(suite_id="nope", suite_version=9), {"val_loss": 1.0, "val_ppl": 2.718})
    assert unknown["suite_known"] is False
    assert promote_eval(cfg.run_dir, unknown)["promoted"] is False

    proxy = run_eval(cfg, _pack(), {"val_loss": 1.0, "val_ppl": 2.718})
    assert proxy["confirm_source"] == "trainer_val_proxy"
    assert promote_eval(cfg.run_dir, proxy)["promoted"] is False

    holdout = run_eval(cfg, _pack(), {"val_loss": 1.0, "val_ppl": 2.718}, scorer=ConstScorer())
    assert promote_eval(cfg.run_dir, holdout, job_id="job-0001")["promoted"] is True
    # Tie does not re-promote.
    assert promote_eval(cfg.run_dir, holdout, job_id="job-0002")["promoted"] is False
