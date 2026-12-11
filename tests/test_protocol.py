"""Thinker free-text + ACTION grammar, partial config inheritance, mismatch warnings, tooler & coder parsers."""

from __future__ import annotations

import json

from lab.data_cache import DEFAULT_MIX
from lab.pack import BASE_LAB_CONFIG
from lab.protocol import (
    CodeAction,
    ParseError,
    ThinkerAction,
    check_from_scratch_regression,
    check_hypothesis_config_mismatch,
    parse_thinker_turn,
    parse_tool_call,
)


def _good_train_json(**cfg_overrides) -> str:
    cfg = {"lr": 0.0007, "steps": 48, "hidden": 64, "layers": 2, "heads": 2, "seq_len": 32, "batch": 8}
    cfg.update(cfg_overrides)
    return json.dumps(
        {
            "hypothesis": "wider hidden=64 with lower lr=0.0007 reduces confirm_ppl",
            "config": cfg,
            "sources": ["hf:roneneldan/TinyStories:train:10000"],
        }
    )


def test_parse_thinker_free_text_tool_code_done() -> None:
    t = parse_thinker_turn("Cycle 1 baseline looks undertrained.\nLet's inspect past lr sweeps.\nACTION: tool search corpus for learning rate")
    assert isinstance(t, ThinkerAction)
    assert t.kind == "tool" and "undertrained" in t.reasoning and t.request == "search corpus for learning rate"

    c = parse_thinker_turn("Need to count parameters before changing hidden.\nACTION: code compute params for hidden 64 layers 2")
    assert isinstance(c, ThinkerAction) and c.kind == "code" and c.request == "compute params for hidden 64 layers 2"

    d = parse_thinker_turn("Nothing else to explore.\nACTION: done")
    assert isinstance(d, ThinkerAction) and d.kind == "done"


def test_parse_thinker_train_single_and_multiline_preserves_exact_config() -> None:
    raw = "Free text reasoning about lr 0.0007 and hidden 64.\nACTION: train " + _good_train_json()
    act = parse_thinker_turn(raw)
    assert isinstance(act, ThinkerAction)
    assert act.kind == "train"
    assert act.config == {"lr": 0.0007, "steps": 48, "hidden": 64, "layers": 2, "heads": 2, "seq_len": 32, "batch": 8}
    assert act.sources == ["hf:roneneldan/TinyStories:train:10000"]
    assert act.repairs == {} and act.inherited == {} and act.warnings == []

    multiline = (
        "Trying multi-line json.\n"
        "ACTION: train {\n"
        '  "hypothesis": "multiline test",\n'
        '  "config": {"lr": 0.001, "steps": 32, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 4},\n'
        '  "sources": ["builtin:tiny"]\n'
        "}\n"
    )
    act2 = parse_thinker_turn(multiline)
    assert isinstance(act2, ThinkerAction) and act2.config["steps"] == 32 and act2.sources == ["builtin:tiny"]


def test_partial_config_inherits_from_parent_visibly_while_rejecting_invalid_values() -> None:
    parent = {"lr": 0.001, "steps": 64, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 8}
    raw = 'Lowering lr.\nACTION: train {"hypothesis": "lr 0.001->0.0005", "config": {"lr": 0.0005}}'
    act = parse_thinker_turn(raw, parent_config=parent)
    assert isinstance(act, ThinkerAction)
    assert act.config == {**parent, "lr": 0.0005}
    assert act.inherited == {"steps": 64, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 8}
    assert "lr" not in act.inherited
    assert act.warnings == []

    # Invalid values STILL fail with ParseError (never silently replaced by parent).
    bad_val = 'ACTION: train {"hypothesis": "bad", "config": {"lr": "fast"}}'
    assert isinstance(parse_thinker_turn(bad_val, parent_config=parent), ParseError)

    null_val = 'ACTION: train {"hypothesis": "null", "config": {"lr": null}}'
    assert isinstance(parse_thinker_turn(null_val, parent_config=parent), ParseError)

    empty_cfg = 'ACTION: train {"hypothesis": "empty", "config": {}}'
    assert isinstance(parse_thinker_turn(empty_cfg, parent_config=parent), ParseError)

    bad_div = 'ACTION: train {"hypothesis": "bad heads", "config": {"heads": 3}}'
    err = parse_thinker_turn(bad_div, parent_config=parent)
    assert isinstance(err, ParseError) and "divisible" in err.message


def test_hypothesis_config_mismatch_warnings() -> None:
    cfg = dict(BASE_LAB_CONFIG)
    w = check_hypothesis_config_mismatch("lr 0.001->0.0005 lowers confirm_ppl", cfg)
    assert len(w) == 1 and "lr=0.0005" in w[0] and "config.lr=0.001" in w[0]

    assert check_hypothesis_config_mismatch("lr 0.001->0.0005 lowers confirm_ppl", {**cfg, "lr": 0.0005}) == []
    assert len(check_hypothesis_config_mismatch("increase steps to 128", cfg)) == 1
    assert check_hypothesis_config_mismatch("increase steps to 128", {**cfg, "steps": 128}) == []
    assert check_hypothesis_config_mismatch("continue training on more data", cfg) == []


def test_truncated_train_json_is_rejected_not_defaulted() -> None:
    truncated = (
        "Let's test lr 0.0005 with 128 steps and hidden 64.\n"
        'ACTION: train {"hypothesis": "lower lr", "config": {"lr": 0.0005, "steps": 128, "hidden": 64'
    )
    res = parse_thinker_turn(truncated, parent_config=BASE_LAB_CONFIG)
    assert isinstance(res, ParseError) and res.kind == "truncated_json" and "truncated" in res.message.lower()


def test_incomplete_or_invalid_train_config_is_rejected_without_parent() -> None:
    missing = parse_thinker_turn('Thinking...\nACTION: train {"hypothesis": "partial", "config": {"lr": 0.001}}')
    assert isinstance(missing, ParseError) and "missing required config key" in missing.message

    typo = parse_thinker_turn(
        'Thinking...\nACTION: train {"hypothesis": "typo", "config": {"learning_rate": 0.001, "steps": 32, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 8}}'
    )
    assert isinstance(typo, ParseError) and "learning_rate" in typo.message and "lr" in typo.message

    frozen = parse_thinker_turn(
        'Thinking...\nACTION: train {"hypothesis": "leak", "config": {"lr": 0.001, "steps": 8, "hidden": 16, "layers": 1, "heads": 1, "seq_len": 16, "batch": 2}, "sources": ["frozen_eval/lm_confirm.jsonl"]}'
    )
    assert isinstance(frozen, ParseError) and "frozen_eval" in frozen.message


def test_stringified_numbers_and_omitted_sources_are_repaired_visibly() -> None:
    raw = (
        "Reasoning...\n"
        'ACTION: train {"hypothesis": "string numbers", "config": '
        '{"lr": "0.0005", "steps": "96", "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 8}}'
    )
    act = parse_thinker_turn(raw)
    assert isinstance(act, ThinkerAction)
    assert act.config["lr"] == 0.0005 and act.config["steps"] == 96
    assert act.sources == list(DEFAULT_MIX)
    assert "lr" in act.repairs and "steps" in act.repairs and "sources" in act.repairs


def test_missing_action_line_returns_parse_error() -> None:
    res = parse_thinker_turn("Just rambling with no action line at all.")
    assert isinstance(res, ParseError) and res.kind == "missing_action"


def test_tooler_and_coder_parsers() -> None:
    assert parse_tool_call('```json\n{"tool": "search_corpus", "args": {"query": "lr"}}\n```') == (
        "search_corpus",
        {"query": "lr"},
    )
    assert parse_tool_call('{"tool": "read_episode", "id": "rec-1"}') == ("read_episode", {"id": "rec-1"})
    assert parse_tool_call('list_recent {"n": 5}') == ("list_recent", {"n": 5})
    assert parse_tool_call("not a tool call") is None

    c1 = CodeAction.parse('```python\nprint("hi")\n```', "default.py")
    assert c1 is not None and c1.path == "default.py" and c1.run is True
    c2 = CodeAction.parse(json.dumps({"path": "probe.py", "content": "x = 1\n", "run": False}), "default.py")
    assert c2 is not None and c2.path == "probe.py" and c2.run is False
    c3 = CodeAction.parse("import json\nprint(json.dumps({'ok': True}))", "raw.py")
    assert c3 is not None and c3.path == "raw.py" and c3.run is True
    assert CodeAction.parse("this is not valid python {{{", "x.py") is None


def test_duplicate_keys_in_train_json_are_rejected_with_parse_error() -> None:
    dup_cfg = 'ACTION: train {"hypothesis": "heads 1->16", "config": {"hidden": 64, "heads": 16, "heads": 1}}'
    res = parse_thinker_turn(dup_cfg, parent_config=BASE_LAB_CONFIG)
    assert isinstance(res, ParseError)
    assert res.kind == "duplicate_key"
    assert "duplicate JSON key" in res.message and "heads" in res.message

    dup_top = 'ACTION: train {"hypothesis": "a", "hypothesis": "b", "config": {"lr": 0.0005}}'
    res2 = parse_thinker_turn(dup_top, parent_config=BASE_LAB_CONFIG)
    assert isinstance(res2, ParseError) and res2.kind == "duplicate_key" and "hypothesis" in res2.message


def test_recovers_first_complete_train_json_when_model_repeats_keys_after_config() -> None:
    # Exact Spark run f pattern: valid hypothesis + balanced config, then repeating keys truncated at max_new_tokens.
    looped = (
        'ACTION: train {"hypothesis": "Test learning rate", '
        '"config": {"batch": 8, "heads": 1, "hidden": 32, "layers": 1, "lr": 0.0005, "seq_len": 32, "steps": 64}, '
        '"hypothesis": "Test learning rate", "config": {"lr": 0.0'
    )
    act = parse_thinker_turn(looped, parent_config=BASE_LAB_CONFIG)
    assert isinstance(act, ThinkerAction)
    assert act.kind == "train" and act.hypothesis == "Test learning rate"
    assert act.config["lr"] == 0.0005 and act.config["steps"] == 64
    assert "json" in act.repairs

    # Also recovers when outer brace eventually closed after repeating outer keys.
    looped_closed = (
        'ACTION: train {"hypothesis": "first", "config": {"lr": 0.0008, "steps": 32}, '
        '"hypothesis": "second", "config": {"lr": 0.002}}'
    )
    act2 = parse_thinker_turn(looped_closed, parent_config=BASE_LAB_CONFIG)
    assert isinstance(act2, ThinkerAction) and act2.hypothesis == "first" and act2.config["lr"] == 0.0008

    # Still rejects duplicate keys INSIDE config even when trailing keys repeat.
    dup_inside = (
        'ACTION: train {"hypothesis": "bad", "config": {"hidden": 64, "heads": 16, "heads": 1}, "hypothesis": "loop'
    )
    bad = parse_thinker_turn(dup_inside, parent_config=BASE_LAB_CONFIG)
    assert isinstance(bad, ParseError) and bad.kind == "duplicate_key" and "heads" in bad.message


def test_from_scratch_regression_warnings() -> None:
    best = {"lr": 0.001, "steps": 64, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 8}
    # Shrunk model + far fewer steps from scratch -> warns on both.
    shrunk = {**best, "hidden": 16, "steps": 4}
    w = check_from_scratch_regression(shrunk, best, best)
    assert any("shrinks model" in x for x in w) and any("far fewer steps" in x for x in w)

    # Resumed (same arch) with fewer steps -> no from-scratch warning.
    assert check_from_scratch_regression({**best, "steps": 8}, best, best) == []

    # Larger from-scratch model with full steps -> no warning.
    assert check_from_scratch_regression({**best, "hidden": 64, "steps": 64}, best, best) == []

