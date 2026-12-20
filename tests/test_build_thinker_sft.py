"""Tests for scripts/build_thinker_sft.py: schema, determinism, parser/validator checks, no repeats."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

from lab.pack import BASE_LAB_CONFIG, config_signature, validate_lab_config
from lab.protocol import ThinkerAction, parse_thinker_turn
from scripts.build_thinker_sft import build_dataset

_PARENT_RE = re.compile(r"omitted keys keep the parent's \(([^)]+)\)")
_EP_CFG_RE = re.compile(
    r"lr=([0-9eE.\-+]+)\s+steps=(\d+)\s+hidden=(\d+)\s+layers=(\d+)\s+heads=(\d+)\s+seq_len=(\d+)(?:\s+batch=(\d+))?"
)


def _extract_parent_from_prompt(prompt: str) -> dict:
    m = _PARENT_RE.search(prompt)
    assert m, "prompt missing parent config header"
    cfg = dict(BASE_LAB_CONFIG)
    for part in m.group(1).split():
        k, v = part.split("=", 1)
        cfg[k] = float(v) if k == "lr" else int(v)
    return cfg


def _extract_shown_configs(prompt: str) -> set[tuple[tuple[str, object], ...]]:
    obs_and_corpus = prompt.split("observation:\n", 1)[1].split("\ntranscript:\n", 1)[0]
    shown: set[tuple[tuple[str, object], ...]] = set()
    for m in _EP_CFG_RE.finditer(obs_and_corpus):
        cfg = {
            "lr": float(m.group(1)),
            "steps": int(m.group(2)),
            "hidden": int(m.group(3)),
            "layers": int(m.group(4)),
            "heads": int(m.group(5)),
            "seq_len": int(m.group(6)),
            "batch": int(m.group(7)) if m.group(7) else BASE_LAB_CONFIG["batch"],
        }
        shown.add(config_signature(cfg))
    return shown


def test_build_thinker_sft_schema_determinism_and_no_repeat_configs(tmp_path: Path) -> None:
    out_a = tmp_path / "a.jsonl"
    out_b = tmp_path / "b.jsonl"
    counts_a = build_dataset(out_a, count=100, seed=42)
    counts_b = build_dataset(out_b, count=100, seed=42)

    assert counts_a == counts_b == {"total": 100, "train": 85, "tool": 10, "done": 5}
    assert out_a.read_text(encoding="utf-8") == out_b.read_text(encoding="utf-8")

    rows = [json.loads(line) for line in out_a.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 100

    saw_empty = False
    saw_prior = False
    saw_tool_followup = False
    for row in rows:
        # Exact export_thinker_sft.py schema keys
        assert row["role"] == "thinker"
        assert {"role", "prompt", "completion", "action", "run_id", "cycle", "record_id"} <= set(row)
        prompt = row["prompt"]
        assert prompt.startswith("You are the THINKER of a small ML research lab.")
        assert "\nobservation:\n" in prompt and "\ncorpus:\n" in prompt and "\ntranscript:\n" in prompt

        if "this run's trained configs: none yet" in prompt:
            saw_empty = True
        if "this run's trained configs (last 6):" in prompt:
            saw_prior = True
        if "tooler -> list_episodes" in prompt or "tooler -> read_episode" in prompt:
            saw_tool_followup = True

        parent_cfg = _extract_parent_from_prompt(prompt)
        parsed = parse_thinker_turn(row["completion"], parent_config=parent_cfg)
        assert isinstance(parsed, ThinkerAction), f"unparseable completion: {parsed}"
        assert parsed.kind == row["action"]

        if row["action"] == "train":
            assert {"improved_on_parent", "confirm_ppl", "parent_confirm_ppl"} <= set(row)
            validate_lab_config(parsed.config)
            assert parsed.warnings == [], f"hypothesis/config mismatch: {parsed.warnings}"
            shown = _extract_shown_configs(prompt)
            assert config_signature(parsed.config) not in shown, "train config repeated a config shown in prompt"
        elif row["action"] == "tool":
            assert "transcript:\n(no turns yet)" in prompt
            if parsed.request.startswith("read episode "):
                ep_id = parsed.request.removeprefix("read episode ").strip()
                assert ep_id in prompt
        elif row["action"] == "done":
            assert row["cycle"] >= 4

    assert saw_empty and saw_prior and saw_tool_followup


def test_build_thinker_sft_cli_runs_standalone(tmp_path: Path) -> None:
    out = tmp_path / "cli_sft.jsonl"
    proc = subprocess.run(
        [sys.executable, "scripts/build_thinker_sft.py", "--out", str(out), "--count", "20", "--seed", "7"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout.strip())
    assert summary == {"total": 20, "train": 17, "tool": 2, "done": 1}
    assert len(out.read_text(encoding="utf-8").splitlines()) == 20
