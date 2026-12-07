"""In-repo lab trainer: strict config validation, deterministic seeding, and checkpoint resume."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lab.config import LabConfig
from lab.data_cache import DEFAULT_MIX
from lab.jobs import JobManager
from lab.pack import ArtifactPack, Budgets
from lab.train import sandbox_env
from lab.train.loop import derive_seed, train


def _valid_cfg(**overrides) -> dict:
    base = {
        "lr": 0.002,
        "steps": 4,
        "hidden": 16,
        "layers": 1,
        "heads": 2,
        "seq_len": 16,
        "batch": 2,
    }
    base.update(overrides)
    return base


def _make_pack(cfg: dict | None = None, parent: str = "subjects/tinytrain-8m") -> ArtifactPack:
    c = _valid_cfg(**(cfg or {}))
    return ArtifactPack(
        hypothesis="deterministic TinyGPT train test",
        trainer="lab",
        config=c,
        data_manifest={"sources": list(DEFAULT_MIX)},
        eval_suite_id="core",
        eval_suite_version=1,
        parent_checkpoint=parent,
        budgets=Budgets(max_hours=0.05, max_steps=c["steps"]),
    )


def test_lab_pack_strict_config_validation() -> None:
    pack = _make_pack()
    assert pack.config["lr"] == 0.002
    assert pack.config["hidden"] == 16

    with pytest.raises(ValueError, match="divisible"):
        _make_pack({"hidden": 16, "heads": 3}).validate()

    with pytest.raises(ValueError, match="missing required config key"):
        ArtifactPack.from_dict(
            {
                "hypothesis": "incomplete",
                "trainer": "lab",
                "config": {"lr": 0.001},
                "data_manifest": {"sources": ["builtin:tiny"]},
                "eval_suite_id": "core",
                "eval_suite_version": 1,
                "parent_checkpoint": "subjects/x",
            }
        )

    with pytest.raises(ValueError, match="unknown config key"):
        _make_pack({"learning_rate": 0.001}).validate()


def test_train_sandbox_env_is_stripped_and_homes_in_job_dir(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "job-0001"
    job_dir.mkdir(parents=True)
    env = sandbox_env(job_dir)
    assert env["HOME"] == str(job_dir)
    assert env["LAB_JOB_DIR"] == str(job_dir)
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["LAB_TRAIN_DEVICE"] == "cpu"
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert "OPENAI_API_KEY" not in env
    assert (job_dir / "tmp").is_dir()


def test_trainer_is_seeded_and_bitwise_deterministic_for_same_config(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pack = _make_pack({"lr": 0.0015, "steps": 4, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2})
    pack_dict = pack.canonical()
    pack_dict["data_manifest"] = {"sources": ["builtin:tiny"]}

    results = []
    ckpts = []
    for name in ("run_a", "run_b"):
        job_dir = tmp_path / name
        job_dir.mkdir()
        (job_dir / "pack.json").write_text(json.dumps(pack_dict), encoding="utf-8")
        results.append(train(job_dir))
        ckpts.append(torch.load(job_dir / "checkpoint.pt", map_location="cpu", weights_only=False))

    assert results[0]["seed"] == results[1]["seed"] == derive_seed(pack.config, ["builtin:tiny"])
    assert results[0]["train_loss"] == results[1]["train_loss"]
    assert results[0]["val_loss"] == results[1]["val_loss"]
    assert results[0]["val_ppl"] == results[1]["val_ppl"]
    for key, tensor in ckpts[0]["model"].items():
        assert torch.equal(tensor, ckpts[1]["model"][key]), f"weight mismatch on {key}"

    # Different config produces a different deterministic seed.
    assert derive_seed(_valid_cfg(lr=0.0005), ["builtin:tiny"]) != derive_seed(_valid_cfg(lr=0.002), ["builtin:tiny"])


def test_trainer_never_silently_defaults_missing_config(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    job_dir = tmp_path / "bad_job"
    job_dir.mkdir()
    (job_dir / "pack.json").write_text(
        json.dumps({"hypothesis": "broken", "trainer": "lab", "config": {}, "data_manifest": {"sources": ["builtin:tiny"]}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-empty JSON object"):
        train(job_dir)


def test_resume_from_parent_applies_new_lr(cfg: LabConfig) -> None:
    torch = pytest.importorskip("torch")
    jm = JobManager(cfg)

    p1 = _make_pack({"lr": 0.005, "steps": 3})
    j1 = jm.submit(p1, p1.digest())
    assert j1.status == "succeeded", j1.error
    assert j1.metrics["lr"] == 0.005
    assert j1.metrics["resumed"] is False

    p2 = _make_pack({"lr": 0.0004, "steps": 3}, parent=j1.metrics["run_checkpoint"])
    j2 = jm.submit(p2, p2.digest())
    assert j2.status == "succeeded", j2.error
    assert j2.metrics["resumed"] is True
    assert j2.metrics["lr"] == 0.0004
    blob = torch.load(cfg.jobs_dir / j2.id / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert blob["optim"]["param_groups"][0]["lr"] == pytest.approx(0.0004)
