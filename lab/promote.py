from __future__ import annotations

from pathlib import Path
from typing import Any
import json


def promote_eval(
    run_dir: Path,
    ev: dict[str, Any],
    *,
    pack_hash: str | None = None,
    job_id: str | None = None,
    metrics: dict[str, Any] | None = None,
    min_delta: float = 0.0,
) -> dict[str, Any]:
    """Promote on frozen holdout confirmation metric. Lower confirm_ppl wins; ties do not."""
    run_dir = Path(run_dir)
    if ev.get("confirm_score") is None:
        return {"promoted": False, "reason": "no confirmation eval"}
    if ev.get("suite_known") is False:
        return {"promoted": False, "reason": "unknown eval suite version"}
    if ev.get("confirm_source") != "frozen_holdout":
        return {"promoted": False, "reason": f"not frozen_holdout ({ev.get('confirm_source')})"}

    higher = bool(ev.get("higher_is_better", False))
    champ_path = run_dir / "champion.json"
    if champ_path.is_file():
        champ = json.loads(champ_path.read_text(encoding="utf-8"))
        if champ.get("suite_id") != ev.get("suite_id") or champ.get("suite_version") != ev.get("suite_version"):
            return {"promoted": False, "reason": "eval suite changed; not comparable"}
        confirm = float(ev["confirm_score"])
        best = float(champ["confirm_score"])
        beat = (confirm > best and confirm >= best + min_delta) if higher else (confirm < best and confirm <= best - min_delta)
        if not beat:
            return {
                "promoted": False,
                "reason": "confirm_score did not beat champion",
                "confirm_score": confirm,
                "champion": best,
            }

    record = {
        "pack_hash": pack_hash,
        "job_id": job_id,
        "confirm_score": ev["confirm_score"],
        "confirm_ppl": ev.get("confirm_ppl"),
        "score": ev.get("score"),
        "suite_id": ev.get("suite_id"),
        "suite_version": ev.get("suite_version"),
        "higher_is_better": higher,
        "metrics": metrics,
        "loss": ev.get("loss"),
        "benchmarks": ev.get("benchmarks"),
        "checkpoint": ev.get("checkpoint"),
    }
    champ_path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    return {"promoted": True, **record}


def promote(run_dir: Path, min_delta: float = 0.0) -> dict[str, Any]:
    """CLI entry: promote the latest eval stored in state.json."""
    run_dir = Path(run_dir)
    state_path = run_dir / "state.json"
    if not state_path.is_file():
        return {"promoted": False, "reason": "no state.json in run_dir"}
    state = json.loads(state_path.read_text(encoding="utf-8"))
    return promote_eval(
        run_dir,
        state.get("last_eval") or {},
        pack_hash=state.get("last_pack_hash"),
        job_id=state.get("last_job_id"),
        metrics=state.get("last_metrics"),
        min_delta=min_delta,
    )
