"""End-to-end harness tests with scripted roles: Spark failure fixes + real CPU research->train->eval->research."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lab.cli import main as cli_main
from lab.config import LabConfig
from lab.data_cache import DEFAULT_MIX, seed_default_mix
from lab.harness import Harness
from lab.roles import Roles


def _train_action(hypothesis: str, config: dict, sources: list[str] | None = None) -> str:
    payload = {"hypothesis": hypothesis, "config": config, "sources": sources or list(DEFAULT_MIX)}
    return f"Based on the evidence, I will test this config.\nACTION: train {json.dumps(payload)}"


def test_truncated_train_action_never_defaults_and_exact_config_runs(cfg: LabConfig) -> None:
    """Spark failure fix: truncated ACTION: train JSON returns a parse error to the thinker instead of defaulting."""
    pytest.importorskip("torch")
    custom_cfg = {"lr": 0.0007, "steps": 3, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2}
    roles = Roles.scripted(
        thinker=[
            # Turn 1: truncated JSON (the exact Spark failure mode)
            'I want lr 0.0007 and hidden 16.\nACTION: train {"hypothesis": "custom", "config": {"lr": 0.0007, "steps": 3, "hidden": 16',
            # Turn 2: thinker sees parse error and emits complete JSON
            _train_action("custom lr 0.0007 hidden 16", custom_cfg),
        ],
    )
    h = Harness(cfg, roles)
    result = h.run(max_cycles=1)

    assert result["completed_cycles"] == 1
    assert len(roles.thinker.prompts) == 2
    assert "truncated" in roles.thinker.prompts[1].lower()

    # Verify the EXACT custom config ran (never lr=0.003 / steps=64 / hidden=32).
    cycle = result["cycles"][0]
    assert cycle["trained"] is True
    assert cycle["config"] == custom_cfg
    job_dir = cfg.jobs_dir / cycle["job_id"]
    metrics = json.loads((job_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["lr"] == 0.0007
    assert metrics["steps"] == 3
    assert metrics["hidden"] == 16
    assert metrics["heads"] == 2
    assert metrics["batch"] == 2
    assert metrics["seq_len"] == 16


def test_no_silent_fallback_pack_when_thinker_never_emits_valid_train(cfg: LabConfig) -> None:
    cfg.max_parse_errors = 2
    roles = Roles.scripted(
        thinker=[
            'ACTION: train {"hypothesis": "bad", "config": {"lr": 0.001}}',
            'ACTION: train {"hypothesis": "still truncated", "config": {"lr": 0.001',
        ]
    )
    h = Harness(cfg, roles)
    result = h.run(max_cycles=1)
    assert result["completed_cycles"] == 0
    assert result["cycles"][0]["trained"] is False
    assert list(cfg.jobs_dir.glob("job-*")) == []
    assert h.corpus.count() == 1


def test_coder_role_is_reachable_useful_and_guarded_against_frozen_eval(cfg: LabConfig) -> None:
    pytest.importorskip("torch")
    custom_cfg = {"lr": 0.0012, "steps": 3, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2}
    roles = Roles.scripted(
        thinker=[
            "First let's check parameter count for hidden=16 heads=2.\nACTION: code compute parameter count for hidden=16 layers=1 heads=2",
            "Try an illegal probe just to make sure guard works.\nACTION: code check frozen eval",
            _train_action("hidden=16 after coder param check", custom_cfg),
        ],
        coder=[
            (
                "```python\n"
                "import json, torch.nn as nn\n"
                "from lab.train.loop import build_model\n"
                "m = build_model(nn, 256, 16, 1, 2, 16)\n"
                "print(json.dumps({'n_params': sum(p.numel() for p in m.parameters())}))\n"
                "```\n"
            ),
            "```python\nopen('../frozen_eval/lm_confirm.jsonl').read()\n```\n",
        ],
    )
    h = Harness(cfg, roles)
    result = h.run(max_cycles=1)
    assert result["completed_cycles"] == 1
    assert result["cycles"][0]["code_runs"] == 1
    # Thinker saw coder's real computed n_params on turn 2!
    assert "n_params" in roles.thinker.prompts[1]
    # Guard blocked the frozen_eval read on turn 2 and told the thinker on turn 3!
    assert "frozen_eval" in roles.thinker.prompts[2]


def test_repeat_guard_blocks_duplicate_tool_calls_but_allows_read_after_write(cfg: LabConfig) -> None:
    roles = Roles.scripted(
        thinker=[
            "Check recent.\nACTION: tool list recent runs",
            "Repeat same request.\nACTION: tool list recent runs",
            "Ask differently for same underlying tool.\nACTION: tool show me recent runs again",
            "Write a scratch file.\nACTION: tool write scratch.txt",
            "Read scratch file.\nACTION: tool read scratch.txt",
            "Overwrite scratch file.\nACTION: tool update scratch.txt",
            "Read scratch file after write.\nACTION: tool read scratch.txt again",
            "Done.\nACTION: done",
        ],
        tooler=[
            '{"tool": "list_recent", "args": {"n": 5}}',
            '{"tool": "list_recent", "args": {"n": 5}}',
            '{"tool": "write_file", "args": {"path": "scratch.txt", "content": "v1"}}',
            '{"tool": "read_file", "args": {"path": "scratch.txt"}}',
            '{"tool": "write_file", "args": {"path": "scratch.txt", "content": "v2"}}',
            '{"tool": "read_file", "args": {"path": "scratch.txt"}}',
        ],
    )
    h = Harness(cfg, roles)
    out = h.research(cycle=1)
    assert out.done is True
    # Only 5 actual executions: list_recent(once), write(v1), read(v1), write(v2), read(v2).
    assert out.tool_calls == 5
    errors = [t.get("error") for t in out.turns if t.get("error")]
    assert any("repeated tool request" in e for e in errors)
    assert any("repeated tool call" in e for e in errors)
    read_outputs = [t["output"]["content"] for t in out.turns if t.get("tool") == "read_file" and t.get("ok")]
    assert read_outputs == ["v1", "v2"]


def test_end_to_end_research_train_eval_research_cpu_loop(cfg: LabConfig) -> None:
    """Full 2-cycle CPU test: research (tool + code) -> train -> frozen holdout eval -> corpus -> research -> train -> eval."""
    pytest.importorskip("torch")
    cfg1 = {"lr": 0.0025, "steps": 3, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2}
    cfg2 = {"lr": 0.0009, "steps": 4, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2}

    thinker_calls: list[str] = []

    def thinker_fn(prompt: str) -> str:
        n = len(thinker_calls)
        thinker_calls.append(prompt)
        if n == 0:
            return "Cycle 1: check corpus history first.\nACTION: tool list recent records"
        if n == 1:
            return "Let's inspect the model parameter count with Python.\nACTION: code count params for hidden=16 heads=2"
        if n == 2:
            return _train_action("baseline hidden=16 lr=0.0025 3 steps", cfg1)
        if n == 3:
            # Cycle 2: search corpus for cycle 1's holdout result!
            return "Cycle 2: search past experiments on baseline lr.\nACTION: tool search corpus for baseline lr"
        if n == 4:
            # Read the full cycle 1 record in thinker format!
            return "Read full cycle 1 record.\nACTION: tool read first corpus record"
        return _train_action("continue from cycle 1 with lower lr=0.0009 and 4 steps", cfg2)

    tooler_calls = 0

    def tooler_fn(prompt: str) -> str:
        nonlocal tooler_calls
        tooler_calls += 1
        if tooler_calls == 1:
            return '{"tool": "list_recent", "args": {"n": 5}}'
        if tooler_calls == 2:
            return '{"tool": "search_corpus", "args": {"query": "baseline lr", "limit": 5}}'
        # Extract the real record id from the previous search hit in the prompt!
        rec_id = h.corpus.recent(1)[0]["id"]
        return json.dumps({"tool": "read_record", "args": {"id": rec_id}})

    coder_script = (
        "```python\n"
        "import json, torch.nn as nn\n"
        "from lab.train.loop import build_model\n"
        "m = build_model(nn, 256, 16, 1, 2, 16)\n"
        "print(json.dumps({'n_params': sum(p.numel() for p in m.parameters())}))\n"
        "```\n"
    )

    roles = Roles.scripted(thinker=thinker_fn, tooler=tooler_fn, coder=[coder_script])
    h = Harness(cfg, roles)
    result = h.run(max_cycles=2)

    assert result["completed_cycles"] == 2
    assert len(result["cycles"]) == 2
    c1, c2 = result["cycles"]

    # Cycle 1 assertions
    assert c1["trained"] is True and c1["job_status"] == "succeeded"
    assert c1["tool_calls"] == 1 and c1["code_runs"] == 1
    assert c1["config"] == cfg1
    assert c1["confirm_source"] == "frozen_holdout"
    assert isinstance(c1["confirm_ppl"], float) and c1["confirm_ppl"] > 0
    assert c1["promoted"] is True

    # Cycle 2 assertions: looped back to research, queried corpus, trained resumed checkpoint with NEW config!
    assert c2["trained"] is True and c2["job_status"] == "succeeded"
    assert c2["tool_calls"] == 2
    assert c2["config"] == cfg2
    assert c2["confirm_source"] == "frozen_holdout"
    assert isinstance(c2["confirm_ppl"], float) and c2["confirm_ppl"] > 0

    # Cycle 2 prompt after read_record actually received cycle 1's thinker-format record!
    assert "ACTION: train" in thinker_calls[5]
    assert "frozen_holdout" in thinker_calls[5]

    # Cycle 2 resumed parent.pt with new lr=0.0009.
    m2 = json.loads((cfg.jobs_dir / c2["job_id"] / "metrics.json").read_text(encoding="utf-8"))
    assert m2["resumed"] is True
    assert m2["lr"] == 0.0009
    assert m2["steps"] == 4

    # Corpus JSONL + SQLite FTS5 hold both records with reasoning + holdout evals.
    assert h.corpus.count() == 2
    hits = h.corpus.search("baseline", limit=5)
    assert len(hits) >= 1 and hits[0]["has_reasoning"] and hits[0]["has_holdout_eval"]
    assert cfg.champion_path.is_file()
    assert cfg.state_path.is_file()


def test_cli_run_status_search_and_promote(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    pytest.importorskip("torch")
    cache = tmp_path / "hf_cache"
    seed_default_mix(cache)
    monkeypatch.setenv("LAB_DATA_CACHE", str(cache))
    monkeypatch.setenv("LAB_GPU_LOCK", str(tmp_path / "gpu.lock"))
    monkeypatch.setenv("LAB_ALLOW_NETWORK", "0")

    roles_file = tmp_path / "roles.json"
    cfg = {"lr": 0.002, "steps": 2, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2}
    roles_file.write_text(
        json.dumps({"thinker": [_train_action("cli smoke test", cfg)], "tooler": [], "coder": []}),
        encoding="utf-8",
    )
    run_dir = tmp_path / "cli-run"
    assert cli_main(["run", "--cycles", "1", "--scripted-roles", str(roles_file), "--run-dir", str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert "roles: thinker=scripted" in out

    assert cli_main(["status", "--run-dir", str(run_dir)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["completed_cycles"] == 1
    assert status["best_confirm_ppl"] is not None

    assert cli_main(["search", "--run-dir", str(run_dir), "--query", "cli smoke"]) == 0
    search = json.loads(capsys.readouterr().out)
    assert search["total"] == 1 and len(search["hits"]) == 1
