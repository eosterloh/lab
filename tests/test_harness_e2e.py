"""End-to-end harness tests with scripted roles: Spark fixes, new reliability improvements, and 2-cycle CPU E2E."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lab.cli import main as cli_main
from lab.config import LabConfig
from lab.data_cache import DEFAULT_MIX, seed_default_mix
from lab.harness import Harness
from lab.roles import Roles
from lab.tools import call_tool


def _train_action(hypothesis: str, config: dict, sources: list[str] | None = None) -> str:
    payload: dict = {"hypothesis": hypothesis, "config": config}
    if sources is not None:
        payload["sources"] = sources
    return f"Based on the evidence, I will test this config.\nACTION: train {json.dumps(payload)}"


def test_missing_action_prefills_action_prefix_and_recovers_in_same_round(cfg: LabConfig, capsys) -> None:
    pytest.importorskip("torch")
    custom_cfg = {"lr": 0.0007, "steps": 3, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2}
    roles = Roles.scripted(
        thinker=[
            # Forgot ACTION line entirely
            "Looking at the baseline, lowering lr to 0.0007 should stabilize training.",
            # Continuation directly after literal `ACTION: ` prefill
            f'train {json.dumps({"hypothesis": "lr 0.001->0.0007", "config": custom_cfg})}',
        ]
    )
    h = Harness(cfg, roles)
    result = h.run(max_cycles=1)
    out = capsys.readouterr().out

    assert result["completed_cycles"] == 1
    assert len(roles.thinker.prompts) == 2
    assert roles.thinker.prefills == [None, "ACTION: "]
    assert roles.thinker.prompts[1].endswith("Looking at the baseline, lowering lr to 0.0007 should stabilize training.\n")
    assert "prefill (missing_action, 'ACTION: ') -> train" in out
    assert result["cycles"][0]["config"] == custom_cfg
    # Reasoning + exact prompt/completion trace stored on the corpus record.
    rec = h.corpus.recent(1)[0]
    assert "lowering lr to 0.0007" in rec["reasoning"]
    prefill_turn = next(t for t in rec["turns"] if t.get("event") == "prefill")
    assert prefill_turn["prefill"] == "ACTION: " and prefill_turn["parsed_action"] == "train"
    assert prefill_turn["prompt"] == roles.thinker.prompts[1] and prefill_turn["raw"].startswith("ACTION: train")


def test_final_round_forces_train_prefill_when_thinker_requests_tool(cfg: LabConfig, capsys) -> None:
    pytest.importorskip("torch")
    cfg.max_rounds = 1
    custom_cfg = {"lr": 0.0015, "steps": 2, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2}
    roles = Roles.scripted(
        thinker=[
            "Let me check one more log.\nACTION: tool read train log",
            f'forced final decision lr=0.0015", "config": {json.dumps(custom_cfg)}}}',
        ]
    )
    h = Harness(cfg, roles)
    result = h.run(max_cycles=1)
    out = capsys.readouterr().out

    assert result["completed_cycles"] == 1
    assert roles.thinker.prefills == [None, 'ACTION: train {"hypothesis": "']
    assert roles.thinker.prompts[1].endswith("Let me check one more log.\n")
    assert 'prefill forced (final_round, \'ACTION: train {"hypothesis": "\') -> train' in out
    assert result["cycles"][0]["config"] == custom_cfg


def test_truncated_train_action_never_defaults_and_exact_config_runs(cfg: LabConfig) -> None:
    pytest.importorskip("torch")
    custom_cfg = {"lr": 0.0007, "steps": 3, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2}
    roles = Roles.scripted(
        thinker=[
            'I want lr 0.0007 and hidden 16.\nACTION: train {"hypothesis": "custom", "config": {"lr": 0.0007, "steps": 3, "hidden": 16',
            _train_action("custom lr 0.0007 hidden 16", custom_cfg, list(DEFAULT_MIX)),
        ],
    )
    h = Harness(cfg, roles)
    result = h.run(max_cycles=1)

    assert result["completed_cycles"] == 1
    assert len(roles.thinker.prompts) == 2 and "truncated" in roles.thinker.prompts[1].lower()
    cycle = result["cycles"][0]
    assert cycle["trained"] is True and cycle["config"] == custom_cfg
    metrics = json.loads((cfg.jobs_dir / cycle["job_id"] / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["lr"] == 0.0007 and metrics["steps"] == 3 and metrics["hidden"] == 16


def test_partial_config_inherits_from_parent_and_rejects_repeat_and_warns_mismatch(cfg: LabConfig) -> None:
    pytest.importorskip("torch")
    c1_cfg = {"lr": 0.002, "steps": 3, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2}
    roles = Roles.scripted(
        thinker=[
            # Cycle 1: baseline
            _train_action("baseline lr=0.002 steps=3", c1_cfg),
            # Cycle 2 turn 1: exact repeat of parent's config -> must be rejected!
            _train_action("repeat parent", {"lr": 0.002}),
            # Cycle 2 turn 2: partial config changing only lr (0.0008), while hypothesis mistakenly says 0.0005 -> inherits rest visibly + logs mismatch warning!
            _train_action("lr 0.002->0.0005 lowers confirm_ppl", {"lr": 0.0008}),
        ]
    )
    h = Harness(cfg, roles)
    result = h.run(max_cycles=2)
    assert result["completed_cycles"] == 2

    # Thinker saw repeat rejection on cycle 2 turn 2.
    assert "repeats the parent" in roles.thinker.prompts[2]
    # Cycle 2 prompt also showed cycle 1's real confirm_ppl in observation!
    c1_ppl = result["cycles"][0]["confirm_ppl"]
    assert f"last_eval.confirm_ppl={c1_ppl}" in roles.thinker.prompts[1]
    assert f"best_episode={result['cycles'][0]['record_id']} confirm_ppl={c1_ppl}" in roles.thinker.prompts[1]

    c2 = result["cycles"][1]
    assert c2["config"] == {**c1_cfg, "lr": 0.0008}
    assert c2["inherited_config"] == {"steps": 3, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2}
    assert any("lr=0.0005" in w and "config.lr=0.0008" in w for w in c2["warnings"])

    rec2 = h.corpus.get(c2["record_id"])
    assert rec2["inherited_config"] == c2["inherited_config"]
    assert rec2["warnings"] == c2["warnings"]
    assert "inherited:" in rec2["text"] and "WARNING:" in rec2["text"]


def test_no_silent_fallback_pack_when_thinker_never_emits_valid_train(cfg: LabConfig) -> None:
    cfg.max_parse_errors = 2
    roles = Roles.scripted(
        thinker=[
            'ACTION: train {"hypothesis": "bad", "config": {"lr": "fast"}}',
            'ACTION: train {"hypothesis": "still truncated", "config": {"lr": 0.001',
        ]
    )
    h = Harness(cfg, roles)
    result = h.run(max_cycles=1)
    assert result["completed_cycles"] == 0
    assert result["cycles"][0]["trained"] is False
    assert list(cfg.jobs_dir.glob("job-*")) == []


def test_coder_role_is_reachable_useful_and_guarded_against_frozen_eval(cfg: LabConfig) -> None:
    pytest.importorskip("torch")
    custom_cfg = {"lr": 0.0012, "steps": 3, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2}
    roles = Roles.scripted(
        thinker=[
            "First let's check parameter count.\nACTION: code compute parameter count for hidden=16 layers=1 heads=2",
            "Try an illegal probe.\nACTION: code check frozen eval",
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
    assert result["completed_cycles"] == 1 and result["cycles"][0]["code_runs"] == 1
    assert "n_params" in roles.thinker.prompts[1]
    assert "frozen_eval" in roles.thinker.prompts[2]


def test_repeat_guard_blocks_duplicate_tool_calls_but_allows_read_after_write(cfg: LabConfig) -> None:
    roles = Roles.scripted(
        thinker=[
            "Check episodes.\nACTION: tool list episodes",
            "Repeat same request.\nACTION: tool list episodes",
            "Write a scratch file.\nACTION: tool write scratch.txt",
            "Ask differently for same underlying tool.\nACTION: tool show me episodes again",
            "Read scratch file.\nACTION: tool read scratch.txt",
            "Overwrite scratch file.\nACTION: tool update scratch.txt",
            "Read scratch file after write.\nACTION: tool read scratch.txt again",
            "Done.\nACTION: done",
        ],
        tooler=[
            '{"tool": "list_episodes", "args": {"n": 5}}',
            '{"tool": "write_file", "args": {"path": "scratch.txt", "content": "v1"}}',
            '{"tool": "list_episodes", "args": {"n": 5}}',
            '{"tool": "read_file", "args": {"path": "scratch.txt"}}',
            '{"tool": "write_file", "args": {"path": "scratch.txt", "content": "v2"}}',
            '{"tool": "read_file", "args": {"path": "scratch.txt"}}',
        ],
    )
    h = Harness(cfg, roles)
    out = h.research(cycle=1)
    assert out.done is True and out.tool_calls == 5
    errors = [t.get("error") for t in out.turns if t.get("error")]
    assert any("repeated tool request" in e for e in errors)
    assert any("repeated tool call" in e for e in errors)
    read_outputs = [t["output"]["content"] for t in out.turns if t.get("tool") == "read_file" and t.get("ok")]
    assert read_outputs == ["v1", "v2"]


def test_list_episodes_read_episode_and_search_k(cfg: LabConfig) -> None:
    h = Harness(cfg, Roles.scripted([]))
    rec = h.corpus.append(
        {
            "run_id": h.run_id,
            "cycle": 1,
            "hypothesis": "lr 0.001 test",
            "reasoning": "Testing baseline lr.",
            "config": {"lr": 0.001, "steps": 4, "hidden": 16, "layers": 1, "heads": 1, "seq_len": 16, "batch": 2},
            "eval": {"confirm_ppl": 12.5, "confirm_source": "frozen_holdout"},
            "verdict": "baseline",
        }
    )
    listed = call_tool(h, "list_episodes", {"n": 5})
    assert listed["ok"] and len(listed["episodes"]) == 1 and listed["best"]["confirm_ppl"] == 12.5

    got = call_tool(h, "read_episode", {"id": rec["id"]})
    assert got["ok"] and got["id"] == rec["id"] and "lr 0.001 test" in got["card"]

    missing = call_tool(h, "read_episode", {"id": "ep-9999"})
    assert missing["ok"] is False and "ep-9999" in missing["error"]
    assert isinstance(missing.get("episodes"), list) and len(missing["episodes"]) == 1
    assert missing["episodes"][0]["id"] == rec["id"] and missing["episodes"][0]["confirm_ppl"] == 12.5

    searched = call_tool(h, "search_corpus", {"query": "lr", "k": 1})
    assert searched["ok"] and len(searched["hits"]) == 1


def test_end_to_end_research_train_eval_research_cpu_loop(cfg: LabConfig) -> None:
    pytest.importorskip("torch")
    cfg1 = {"lr": 0.0025, "steps": 3, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2}
    cfg2 = {"lr": 0.0009, "steps": 4}  # partial config inheriting hidden/layers/heads/seq_len/batch from cycle 1!

    thinker_calls: list[str] = []

    def thinker_fn(prompt: str) -> str:
        n = len(thinker_calls)
        thinker_calls.append(prompt)
        if n == 0:
            return "Cycle 1: check episodes first.\nACTION: tool list episodes"
        if n == 1:
            return "Inspect model parameter count.\nACTION: code count params for hidden=16 heads=2"
        if n == 2:
            return _train_action("baseline hidden=16 lr=0.0025 3 steps", cfg1, list(DEFAULT_MIX))
        if n == 3:
            return "Cycle 2: search past experiments on baseline lr.\nACTION: tool search corpus for baseline lr"
        if n == 4:
            return "Read full cycle 1 episode.\nACTION: tool read first episode"
        return _train_action("continue from cycle 1 with lower lr=0.0009 and steps=4", cfg2)

    tooler_calls = 0

    def tooler_fn(prompt: str) -> str:
        nonlocal tooler_calls
        tooler_calls += 1
        if tooler_calls == 1:
            return '{"tool": "list_episodes", "args": {"n": 5}}'
        if tooler_calls == 2:
            return '{"tool": "search_corpus", "args": {"query": "baseline lr", "k": 5}}'
        rec_id = h.corpus.recent(1)[0]["id"]
        return json.dumps({"tool": "read_episode", "args": {"id": rec_id}})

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
    c1, c2 = result["cycles"]
    assert c1["trained"] and c1["job_status"] == "succeeded" and c1["confirm_source"] == "frozen_holdout"
    assert c2["trained"] and c2["job_status"] == "succeeded" and c2["confirm_source"] == "frozen_holdout"
    assert c2["config"] == {**cfg1, **cfg2}
    assert c2["inherited_config"] == {"hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2}
    assert "corpus:" in thinker_calls[3] and "best overall:" in thinker_calls[3]

    m1 = json.loads((cfg.jobs_dir / c1["job_id"] / "metrics.json").read_text(encoding="utf-8"))
    m2 = json.loads((cfg.jobs_dir / c2["job_id"] / "metrics.json").read_text(encoding="utf-8"))
    assert m2["resumed"] is True and m2["lr"] == 0.0009 and m2["steps"] == 4 and m2["seed"] != m1["seed"]


def test_seed_corpus_script_and_cli_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    pytest.importorskip("torch")
    from scripts.seed_corpus import convert

    legacy = tmp_path / "legacy.jsonl"
    legacy.write_text(
        json.dumps(
            {
                "id": "old-1",
                "run": "spark-old",
                "ts": "2026-10-01T00:00:00Z",
                "completion": "Lowered lr from 0.003 to 0.001.",
                "text": "verdict=win confirm_ppl=13.5",
                "meta": {
                    "hypothesis": "lr 0.003->0.001",
                    "config": {"lr": 0.001, "steps": 64},
                    "status": "succeeded",
                    "metrics": {"val_ppl": 10.0, "train_loss": 2.0},
                    "eval": {"confirm_ppl": 13.5, "confirm_source": "frozen_holdout"},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    dst_corpus = tmp_path / "seeded.jsonl"
    assert convert(legacy, dst_corpus) == 1
    assert dst_corpus.with_suffix(".sqlite").is_file()

    cache = tmp_path / "hf_cache"
    seed_default_mix(cache)
    monkeypatch.setenv("LAB_DATA_CACHE", str(cache))
    monkeypatch.setenv("LAB_GPU_LOCK", str(tmp_path / "gpu.lock"))
    monkeypatch.setenv("LAB_ALLOW_NETWORK", "0")

    roles_file = tmp_path / "roles.json"
    c = {"lr": 0.002, "steps": 2, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2}
    roles_file.write_text(json.dumps({"thinker": [_train_action("cli smoke", c)], "tooler": [], "coder": []}), encoding="utf-8")
    run_dir = tmp_path / "cli-run"
    assert cli_main(["run", "--cycles", "1", "--corpus", str(dst_corpus), "--scripted-roles", str(roles_file), "--run-dir", str(run_dir)]) == 0
    capsys.readouterr()

    assert cli_main(["search", "--corpus", str(dst_corpus), "--query", "cli smoke"]) == 0
    search = json.loads(capsys.readouterr().out)
    assert search["total"] == 2 and len(search["hits"]) >= 1


def test_prefill_and_forced_train_at_two_parse_errors_are_logged_and_fallback_to_done(cfg: LabConfig, capsys) -> None:
    pytest.importorskip("torch")
    cfg.max_rounds = 12
    cfg.max_parse_errors = 4
    custom_cfg = {"lr": 0.0013, "steps": 2, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2}
    roles = Roles.scripted(
        thinker=[
            # Round 1: missing ACTION + prefill garbage -> consecutive_parse_errors=1
            "Rambling 1 without action.",
            "still_bad_verb",
            # Round 2: missing ACTION + prefill garbage -> consecutive_parse_errors=2 -> triggers forced train prefill!
            "Rambling 2 without action.",
            "still_bad_verb_2",
            # Forced train prefill continuation rescues the cycle!
            f'rescued by forced train prefill lr=0.0013", "config": {json.dumps(custom_cfg)}}}',
        ]
    )
    h = Harness(cfg, roles)
    result = h.run(max_cycles=1)
    out = capsys.readouterr().out

    assert result["completed_cycles"] == 1
    assert result["cycles"][0]["trained"] is True and result["cycles"][0]["config"] == custom_cfg
    assert "prefill (missing_action, 'ACTION: ') -> error:unknown_action" in out
    assert 'prefill forced (parse_errors=2, \'ACTION: train {"hypothesis": "\') -> train' in out
    assert roles.thinker.prefills == [None, "ACTION: ", None, "ACTION: ", 'ACTION: train {"hypothesis": "']

    rec = h.corpus.recent(1)[0]
    events = [t.get("event") for t in rec["turns"] if t.get("event")]
    assert "missing_action" in events and "prefill" in events and "forced_prefill" in events
    forced_turn = next(t for t in rec["turns"] if t.get("event") == "forced_prefill")
    assert forced_turn["trigger"] == "parse_errors=2" and forced_turn["parsed_action"] == "train"

    # Now verify fallback to ACTION: done when forced train prefill fails to parse.
    cfg2 = LabConfig(run_dir=cfg.run_dir.parent / "run_fallback", data_cache_dir=cfg.data_cache_dir, allow_network=False)
    roles2 = Roles.scripted(
        thinker=[
            "Ramble A",
            "bad_a",
            "Ramble B",
            "bad_b",
            "broken ``` not valid json",  # forced train prefill fails -> falls back to ACTION: done
        ]
    )
    h2 = Harness(cfg2, roles2)
    res2 = h2.run(max_cycles=1)
    out2 = capsys.readouterr().out
    assert res2["completed_cycles"] == 0 and res2["cycles"][0]["trained"] is False
    assert "fallback ACTION: done" in out2
    rec2 = h2.corpus.recent(1)[0]
    assert any(t.get("event") == "forced_fallback" and t.get("parsed_action") == "done" for t in rec2["turns"])


def test_corpus_seeds_drop_foreign_eval_and_export_thinker_sft_labels_improvement(cfg: LabConfig, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from scripts.export_thinker_sft import export_sft

    # Inject a stale legacy record (different/missing eval suite_id) with confirm_ppl=14.0067.
    h = Harness(cfg, Roles.scripted([]))
    h.corpus.append(
        {
            "run_id": "legacy-old",
            "cycle": 1,
            "hypothesis": "stale lr 0.001 improved steps",
            "reasoning": "Stale confirm_ppl 14.0067 from another eval.",
            "config": {"lr": 0.001, "steps": 64, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 8},
            "eval": {"confirm_ppl": 14.0067, "confirm_source": "frozen_holdout"},
            "verdict": "win",
        }
    )
    # Also inject a valid core v1 record from another run.
    h.corpus.append(
        {
            "run_id": "other-core-v1",
            "cycle": 1,
            "hypothesis": "core v1 improved lr steps",
            "reasoning": "Valid core v1 result.",
            "config": {"lr": 0.001, "steps": 64, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 8},
            "eval": {"confirm_ppl": 25.5, "confirm_source": "frozen_holdout", "suite_id": "core", "suite_version": 1},
            "verdict": "baseline",
        }
    )

    c1_cfg = {"lr": 0.002, "steps": 2, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2}
    c2_cfg = {"lr": 0.0009, "steps": 3, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2}
    roles = Roles.scripted(
        thinker=[
            "Check episodes.\nACTION: tool list episodes",
            'ACTION: train {"hypothesis": "bad", "config": {"lr": "fast"}}',  # error turn (must be excluded from SFT)
            _train_action("cycle 1 baseline", c1_cfg),
            _train_action("cycle 2 lower lr", c2_cfg),
        ],
        tooler=['{"tool": "list_episodes", "args": {"n": 5}}'],
    )
    h2 = Harness(cfg, roles)
    res = h2.run(max_cycles=2)
    assert res["completed_cycles"] == 2

    # Stale 14.0067 from legacy eval must NOT appear in corpus_seeds or thinker prompt; valid 25.5 core v1 does.
    assert "14.0067" not in roles.thinker.prompts[0]
    assert "25.5" in roles.thinker.prompts[0]
    assert len(h2.context(2)["corpus_seeds"]) <= 360

    # Export SFT JSONL: only valid action turns kept, exact {"prompt", "completion"} shape, train labeled with improved_on_parent.
    sft_out = tmp_path / "thinker_sft.jsonl"
    counts = export_sft([cfg.run_dir], sft_out)
    rows = [json.loads(line) for line in sft_out.read_text(encoding="utf-8").splitlines()]
    assert counts["exported"] == 3 and counts["train"] == 2 and counts["baseline"] == 1
    assert [r["action"] for r in rows] == ["tool", "train", "train"]
    for r in rows:
        assert r["prompt"] and r["completion"] and "ACTION:" in r["completion"]
    # Cycle 1 train has no parent -> improved_on_parent is None; cycle 2 has bool comparing against cycle 1 confirm_ppl.
    assert rows[1]["improved_on_parent"] is None
    c1_ppl, c2_ppl = res["cycles"][0]["confirm_ppl"], res["cycles"][1]["confirm_ppl"]
    assert rows[2]["parent_confirm_ppl"] == c1_ppl
    assert rows[2]["confirm_ppl"] == c2_ppl
    assert rows[2]["improved_on_parent"] is (c2_ppl < c1_ppl)


def test_duplicate_key_rejected_and_coder_crash_summarized_to_last_line(cfg: LabConfig) -> None:
    pytest.importorskip("torch")
    clean_cfg = {"lr": 0.0014, "steps": 2, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2}
    roles = Roles.scripted(
        thinker=[
            "Run quick probe.\nACTION: code inspect config",
            'Try duplicate heads.\nACTION: train {"hypothesis": "heads 2->4", "config": {"hidden": 16, "heads": 4, "heads": 2}}',
            _train_action("fixed heads=2 lr=0.0014", clean_cfg),
        ],
        coder=["```python\nprint(config['lr'])\n```\n"],
    )
    h = Harness(cfg, roles)
    result = h.run(max_cycles=1)

    assert result["completed_cycles"] == 1 and result["cycles"][0]["config"] == clean_cfg
    # Thinker saw crisp NameError line (not mid-JSON traceback).
    assert "error rc=1 (c1_r1.py): NameError: name 'config' is not defined" in roles.thinker.prompts[1]
    assert "Traceback (most recent call last)" not in roles.thinker.prompts[1]
    # Thinker saw duplicate JSON key ParseError on turn 3.
    assert "duplicate JSON key" in roles.thinker.prompts[2] and "heads" in roles.thinker.prompts[2]


def test_from_scratch_smaller_model_or_fewer_steps_warns_without_blocking(cfg: LabConfig, capsys) -> None:
    pytest.importorskip("torch")
    c1_cfg = {"lr": 0.002, "steps": 6, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 16, "batch": 2}
    c2_cfg = {"lr": 0.001, "steps": 2, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2}
    roles = Roles.scripted(
        thinker=[
            _train_action("baseline hidden=32 steps=6", c1_cfg),
            _train_action("from-scratch shrink hidden=16 steps=2", c2_cfg),
            "Done.\nACTION: done",
        ]
    )
    h = Harness(cfg, roles)
    result = h.run(max_cycles=3)
    out = capsys.readouterr().out

    assert result["completed_cycles"] == 2
    c2 = result["cycles"][1]
    assert c2["trained"] is True and c2["config"] == c2_cfg
    assert any("shrinks model" in w for w in c2["warnings"])
    assert any("far fewer steps" in w for w in c2["warnings"])
    assert "WARNING: from-scratch proposal shrinks model" in out

    # Cycle 3 observation lists both trained configs with their ppl and surfaces cycle 2's warnings.
    c3_prompt = roles.thinker.prompts[2]
    assert f"confirm_ppl={result['cycles'][0]['confirm_ppl']}" in c3_prompt and "hidden=32" in c3_prompt
    assert f"confirm_ppl={c2['confirm_ppl']}" in c3_prompt and "hidden=16" in c3_prompt
    assert "warning: from-scratch proposal shrinks model" in c3_prompt


def test_corpus_seeds_fall_back_to_legacy_and_drop_explicit_foreign_suite(cfg: LabConfig) -> None:
    h = Harness(cfg, Roles.scripted([]))
    # Untagged legacy seed (no eval_suite_id / eval_suite_version) + explicitly foreign suite.
    h.corpus.append(
        {
            "run_id": "legacy-seed",
            "cycle": 1,
            "hypothesis": "lower lr 0.0005 vs ep-0005 and resume ep-0035 improved steps",
            "reasoning": "Legacy run notes.",
            "config": {"lr": 0.0005, "steps": 64, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 8},
            "eval": {"confirm_ppl": 14.0067, "confirm_source": "frozen_holdout"},
            "verdict": "win",
        }
    )
    h.corpus.append(
        {
            "run_id": "foreign-suite",
            "cycle": 1,
            "hypothesis": "foreign suite improved lr steps",
            "reasoning": "Different eval suite.",
            "config": {"lr": 0.002, "steps": 64, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 8},
            "eval": {"confirm_ppl": 9.99, "confirm_source": "frozen_holdout", "suite_id": "other_v0", "suite_version": 0},
            "verdict": "win",
        }
    )
    ctx = h.context(1)
    seeds = ctx["corpus_seeds"]
    assert len(seeds) <= 360
    assert "[legacy] legacy-seed:" in seeds and "lr=0.0005" in seeds
    # Legacy ep-NNNN references and raw foreign ppl must not leak; explicit foreign suite is dropped.
    assert "ep-0005" not in seeds and "ep-0035" not in seeds
    assert "14.0067" not in seeds
    assert "foreign-suite" not in seeds and "9.99" not in seeds
    assert ctx["last_eval"] is None


def test_repeat_loop_triggers_open_config_prefill_and_forced_fallback_does_not_abort_run(cfg: LabConfig, capsys) -> None:
    pytest.importorskip("torch")
    cfg.max_rounds = 12
    c2_cfg = {"lr": 0.0015, "steps": 2, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2}
    roles = Roles.scripted(
        thinker=[
            # Cycle 1: 1 valid tool + 2 repeated blocked tool calls -> forces train on round 3 (not round 12!).
            "Check episodes.\nACTION: tool list episodes",
            "Again.\nACTION: tool list episodes",
            "Again.\nACTION: tool list episodes",
            # Attempt 1 (_TRAIN_PREFILL): closes JSON without "config" (Spark run e failure).
            'list_episodes"}',
            # Attempt 2 (_CONFIG_PREFILL): also broken -> falls back to ACTION: done (must NOT abort cycle 2!).
            "broken ```",
            # Cycle 2: repeats blocked tool twice -> attempt 1 closes without config, attempt 2 (_CONFIG_PREFILL) succeeds!
            "Check episodes c2.\nACTION: tool list episodes",
            "Again c2.\nACTION: tool list episodes",
            "Again c2.\nACTION: tool list episodes",
            'list_episodes"}',
            json.dumps(c2_cfg)[1:] + "}",
        ],
        tooler=['{"tool": "list_episodes", "args": {"n": 5}}'] * 2,
    )
    h = Harness(cfg, roles)
    result = h.run(max_cycles=2)
    out = capsys.readouterr().out

    assert len(result["cycles"]) == 2
    assert result["cycles"][0]["trained"] is False and result["cycles"][0]["forced_fallback"] is True
    assert result["cycles"][1]["trained"] is True and result["cycles"][1]["config"] == c2_cfg
    assert result["completed_cycles"] == 1
    assert "prefill forced (repeat_blocks=2" in out
    assert "fallback ACTION: done" in out
    assert 'ACTION: train {"hypothesis": "explore new training config", "config": {' in roles.thinker.prefills


def test_export_thinker_sft_excludes_blocked_turns_and_filters_only_improved(cfg: LabConfig, tmp_path: Path) -> None:
    from scripts.export_thinker_sft import export_sft

    h = Harness(cfg, Roles.scripted([]))
    # Cycle 1 (baseline, ppl=20.0): valid tool + repeat-blocked tool (harness error) + tooler repeat block + train.
    h.corpus.append(
        {
            "run_id": "r1",
            "cycle": 1,
            "hypothesis": "baseline",
            "config": {"lr": 0.002, "steps": 4, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2},
            "eval": {"confirm_ppl": 20.0, "confirm_source": "frozen_holdout", "suite_id": "core", "suite_version": 1},
            "train": {"status": "succeeded"},
            "turns": [
                {"role": "thinker", "round": 1, "prompt": "p1", "raw": "ok1\nACTION: tool list episodes", "parsed_action": "tool", "error_kind": None},
                {"role": "tooler", "round": 1, "tool": "list_episodes", "ok": True, "output": {"episodes": []}},
                {"role": "thinker", "round": 2, "prompt": "p2", "raw": "dup\nACTION: tool list episodes", "parsed_action": "tool", "error_kind": None},
                {"role": "harness", "round": 2, "error": "repeated tool request; use the earlier result"},
                {"role": "thinker", "round": 3, "prompt": "p3", "raw": "dup2\nACTION: tool show episodes", "parsed_action": "tool", "error_kind": None},
                {"role": "tooler", "round": 3, "tool": "list_episodes", "ok": False, "error": "repeated tool call list_episodes"},
                {"role": "thinker", "round": 4, "prompt": "p_err", "raw": "bad id\nACTION: tool read episode ep-0005", "parsed_action": "tool", "error_kind": None},
                {"role": "tooler", "round": 4, "tool": "read_episode", "ok": False, "output": {"ok": False, "error": "unknown episode 'ep-0005'", "episodes": []}},
                {"role": "thinker", "round": 5, "prompt": "p4", "raw": 'train\nACTION: train {"hypothesis":"base","config":{"lr":0.002}}', "parsed_action": "train", "error_kind": None},
            ],
        }
    )
    # Cycle 2 (improved over parent 20.0 -> 15.0): valid tool + train.
    h.corpus.append(
        {
            "run_id": "r1",
            "cycle": 2,
            "hypothesis": "improved",
            "parent_confirm_ppl": 20.0,
            "config": {"lr": 0.001, "steps": 4, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2},
            "eval": {"confirm_ppl": 15.0, "confirm_source": "frozen_holdout", "suite_id": "core", "suite_version": 1},
            "train": {"status": "succeeded"},
            "turns": [
                {"role": "thinker", "round": 1, "prompt": "p5", "raw": "ok2\nACTION: tool search corpus", "parsed_action": "tool", "error_kind": None},
                {"role": "tooler", "round": 1, "tool": "search_corpus", "ok": True, "output": {"hits": []}},
                {"role": "thinker", "round": 2, "prompt": "p6", "raw": 'train2\nACTION: train {"hypothesis":"imp","config":{"lr":0.001}}', "parsed_action": "train", "error_kind": None},
            ],
        }
    )
    # Cycle 3 (regressed 15.0 -> 25.0): valid tool + train.
    h.corpus.append(
        {
            "run_id": "r1",
            "cycle": 3,
            "hypothesis": "regressed",
            "parent_confirm_ppl": 15.0,
            "config": {"lr": 0.01, "steps": 4, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2},
            "eval": {"confirm_ppl": 25.0, "confirm_source": "frozen_holdout", "suite_id": "core", "suite_version": 1},
            "train": {"status": "succeeded"},
            "turns": [
                {"role": "thinker", "round": 1, "prompt": "p7", "raw": "ok3\nACTION: tool read log", "parsed_action": "tool", "error_kind": None},
                {"role": "tooler", "round": 1, "tool": "read_train_log", "ok": True, "output": {"lines": []}},
                {"role": "thinker", "round": 2, "prompt": "p8", "raw": 'train3\nACTION: train {"hypothesis":"reg","config":{"lr":0.01}}', "parsed_action": "train", "error_kind": None},
            ],
        }
    )

    all_out = tmp_path / "all.jsonl"
    counts_all = export_sft([cfg.corpus_path], all_out, only_improved=False)
    rows_all = [json.loads(line) for line in all_out.read_text(encoding="utf-8").splitlines()]
    # Blocked turns (p2, p3) AND failed tool turn (p_err) must be excluded; every row carries role="thinker".
    assert counts_all["exported"] == 6
    assert [r["prompt"] for r in rows_all] == ["p1", "p4", "p5", "p6", "p7", "p8"]
    assert all(r["role"] == "thinker" for r in rows_all)

    imp_out = tmp_path / "improved.jsonl"
    counts_imp = export_sft([cfg.corpus_path], imp_out, only_improved=True)
    rows_imp = [json.loads(line) for line in imp_out.read_text(encoding="utf-8").splitlines()]
    # Only cycle 2 (improved_on_parent=True) turns exported -> p5 and p6 only!
    assert counts_imp["exported"] == 2 and counts_imp["improved"] == 1
    assert [r["prompt"] for r in rows_imp] == ["p5", "p6"]
    assert all(r["role"] == "thinker" for r in rows_imp)


def test_forced_prefill_recovers_looping_train_json_and_trains_cycle(cfg: LabConfig) -> None:
    pytest.importorskip("torch")
    cfg.max_rounds = 1
    looping_cont = (
        'Test lr 0.0015", '
        '"config": {"batch": 2, "heads": 2, "hidden": 16, "layers": 1, "lr": 0.0015, "seq_len": 16, "steps": 2}, '
        '"hypothesis": "Test lr 0.0015", "config": {"lr": 0.0'
    )
    roles = Roles.scripted(
        thinker=[
            "Check episodes.\nACTION: tool list episodes",
            looping_cont,
        ]
    )
    h = Harness(cfg, roles)
    result = h.run(max_cycles=1)
    assert result["completed_cycles"] == 1
    c1 = result["cycles"][0]
    assert c1["trained"] is True and c1["config"]["lr"] == 0.0015 and c1["config"]["steps"] == 2


def test_suggest_untried_config_yields_valid_distinct_neighbors() -> None:
    from lab.harness import suggest_untried_config
    from lab.pack import BASE_LAB_CONFIG, config_signature, validate_lab_config

    tried = {config_signature(BASE_LAB_CONFIG)}
    seen = []
    for _ in range(25):
        cand, knob, old, new = suggest_untried_config(BASE_LAB_CONFIG, tried)
        norm, _ = validate_lab_config(cand)
        sig = config_signature(norm)
        assert sig not in tried
        assert old != new and knob in norm
        tried.add(sig)
        seen.append(sig)
    # Deterministic for identical inputs.
    cand_a = suggest_untried_config(BASE_LAB_CONFIG, {config_signature(BASE_LAB_CONFIG)})
    cand_b = suggest_untried_config(BASE_LAB_CONFIG, {config_signature(BASE_LAB_CONFIG)})
    assert cand_a == cand_b and len(set(seen)) == 25


def test_forced_train_fallback_steers_to_untried_configs_across_multiple_cycles(cfg: LabConfig, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from lab.pack import config_signature, validate_lab_config
    from scripts.export_thinker_sft import export_sft

    cfg.max_rounds = 1
    c1_cfg = {"lr": 0.001, "steps": 2, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2}
    repeat_c1 = f'repeat baseline", "config": {json.dumps(c1_cfg)}}}'
    roles = Roles.scripted(
        thinker=[
            # Cycle 1: trains baseline cleanly.
            _train_action("cycle 1 baseline", c1_cfg),
            # Cycle 2: asks for tool on final round -> forced attempt 1 repeats c1 -> attempt 2 (steered prefill) closes with `}}` -> trains steered untried lr!
            "Check episodes.\nACTION: tool list episodes",
            repeat_c1,
            "}}",
            # Cycle 3: asks for tool on final round -> attempt 1 repeats c1 -> attempt 2 emits garbage -> falls back to deterministic untried neighbor!
            "Check episodes c3.\nACTION: tool list episodes",
            repeat_c1,
            "broken ```",
            # Cycle 4: fails again -> falls back to YET ANOTHER distinct untried neighbor!
            "Check episodes c4.\nACTION: tool list episodes",
            repeat_c1,
            "still broken ```",
        ]
    )
    h = Harness(cfg, roles)
    result = h.run(max_cycles=4)

    assert result["completed_cycles"] == 4
    assert len(result["cycles"]) == 4
    assert all(c["trained"] is True and c["job_status"] == "succeeded" for c in result["cycles"])
    assert result["cycles"][0]["forced_fallback"] is False
    assert result["cycles"][1]["forced_fallback"] is False  # model completed the steered untried prefill
    assert result["cycles"][2]["forced_fallback"] is True   # deterministic untried neighbor fallback
    assert result["cycles"][3]["forced_fallback"] is True   # next deterministic untried neighbor fallback

    sigs = [config_signature(c["config"]) for c in result["cycles"]]
    assert len(set(sigs)) == 4
    for c in result["cycles"]:
        validate_lab_config(c["config"])

    # Verify steered prefills explicitly named the knob change in the hypothesis + config.
    steered_prefills = [p for p in roles.thinker.prefills if p and "vary " in p]
    assert len(steered_prefills) == 3

    # Verify corpus recorded forced_fallback=True on cycles 3 & 4 and SFT exporter skips synthetic forced_fallback turns.
    c3_rec = h.corpus.get(result["cycles"][2]["record_id"])
    assert c3_rec["forced_fallback"] is True
    sft_out = tmp_path / "sft.jsonl"
    export_sft([cfg.corpus_path], sft_out)
    exported = [json.loads(line) for line in sft_out.read_text(encoding="utf-8").splitlines()]
    assert all("forced_fallback" not in r["completion"] for r in exported)
    assert len(exported) == 2  # cycle 1 train + cycle 2 model-completed steered prefill (not synthetic c3/c4 fallbacks)

