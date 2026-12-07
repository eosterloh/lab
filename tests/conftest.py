"""Shared fixtures for harness tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from lab.config import LabConfig
from lab.data_cache import seed_default_mix
from lab.evals import install_frozen_eval
from lab.sandbox import Sandbox


@pytest.fixture
def cfg(tmp_path: Path) -> LabConfig:
    cache = tmp_path / "hf_cache"
    seed_default_mix(cache)
    c = LabConfig(
        run_dir=tmp_path / "run",
        data_cache_dir=cache,
        allow_network=False,
    )
    c.run_dir.mkdir(parents=True, exist_ok=True)
    install_frozen_eval(c.frozen_eval_dir)
    return c


@pytest.fixture
def sandbox(cfg: LabConfig) -> Sandbox:
    return Sandbox(cfg)
