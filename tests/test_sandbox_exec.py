"""Sandbox exec timeouts, run_python, grep, and path jail."""

from __future__ import annotations

import sys

import pytest

from lab.sandbox import Sandbox

SLEEP = [sys.executable, "-c", "import time; time.sleep(5)"]


def test_exec_timeout_returns_timed_out_dict(sandbox: Sandbox) -> None:
    out = sandbox.exec(SLEEP, timeout_s=0.4)
    assert out["timed_out"] is True
    assert out["returncode"] == -1
    assert "timeout after" in out["stderr"]


def test_exec_timeout_is_capped_by_env(sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAB_EXEC_MAX_TIMEOUT_S", "0.4")
    out = sandbox.exec(SLEEP, timeout_s=60)
    assert out["timed_out"] is True
    assert "0.4" in out["stderr"]


def test_exec_rejects_forbidden_commands_and_strips_secrets(sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError):
        sandbox.exec(["rm", "-rf", "."])
    monkeypatch.setenv("LAB_TRAIN_DEVICE", "cpu")
    monkeypatch.setenv("SECRET_TOKEN", "leak")
    out = sandbox.exec(
        [sys.executable, "-c", "import os; print(os.environ.get('LAB_TRAIN_DEVICE'), 'SECRET_TOKEN' in os.environ)"]
    )
    assert out["returncode"] == 0
    assert out["stdout"].strip() == "cpu False"


def test_write_and_run_imports_lab_and_exposes_run_dir(sandbox: Sandbox) -> None:
    out = sandbox.write_and_run(
        "scripts/probe.py",
        "import os, sys\nfrom lab.pack import LAB_REQUIRED_CONFIG_KEYS\n"
        "print(len(LAB_REQUIRED_CONFIG_KEYS), os.environ['LAB_RUN_DIR'], sys.argv[1:])\n",
        ["a", "b"],
    )
    assert out["returncode"] == 0, out["stderr"]
    assert f"7 {sandbox.cfg.run_dir} ['a', 'b']" == out["stdout"].strip()
    assert not (sandbox.root / "scripts" / "__pycache__").exists()


def test_path_escape_and_grep(sandbox: Sandbox) -> None:
    with pytest.raises(FileNotFoundError):
        sandbox.run_python("nope.py")
    with pytest.raises(ValueError):
        sandbox.run_python("../state.json")
    sandbox.write_file("notes.txt", "alpha\nlr=0.0005 worked\nomega\n")
    hits = sandbox.grep_files(r"lr=0\.0005")
    assert len(hits) == 1 and hits[0]["line"] == 2
