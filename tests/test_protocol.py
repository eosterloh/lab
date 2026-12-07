"""Thinker free-text + ACTION grammar, strict non-defaulting train parsing, tooler & coder parsers."""

from __future__ import annotations

import json

from lab.data_cache import DEFAULT_MIX
from lab.protocol import CodeAction, ParseError, ThinkerAction, parse_thinker_turn, parse_tool_call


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
    assert t.kind == "tool"
    assert "undertrained" in t.reasoning
    assert t.request == "search corpus for learning rate"

    c = parse_thinker_turn("Need to count parameters before changing hidden.\nACTION: code compute params for hidden 64 layers 2")
    assert isinstance(c, ThinkerAction)
    assert c.kind == "code"
    assert c.request == "compute params for hidden 64 layers 2"

    d = parse_thinker_turn("Nothing else to explore.\nACTION: done")
    assert isinstance(d, ThinkerAction)
    assert d.kind == "done"


def test_parse_thinker_train_single_and_multiline_preserves_exact_config() -> None:
    raw = "Free text reasoning about lr 0.0007 and hidden 64.\nACTION: train " + _good_train_json()
    act = parse_thinker_turn(raw)
    assert isinstance(act, ThinkerAction)
    assert act.kind == "train"
    assert act.config == {"lr": 0.0007, "steps": 48, "hidden": 64, "layers": 2, "heads": 2, "seq_len": 32, "batch": 8}
    assert act.sources == ["hf:roneneldan/TinyStories:train:10000"]
    assert act.repairs == {}

    multiline = (
        "Trying multi-line json.\n"
        "ACTION: train {\n"
        '  "hypothesis": "multiline test",\n'
        '  "config": {"lr": 0.001, "steps": 32, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 4},\n'
        '  "sources": ["builtin:tiny"]\n'
        "}\n"
    )
    act2 = parse_thinker_turn(multiline)
    assert isinstance(act2, ThinkerAction)
    assert act2.config["steps"] == 32 and act2.sources == ["builtin:tiny"]


def test_truncated_train_json_is_rejected_not_defaulted() -> None:
    truncated = (
        "Let's test lr 0.0005 with 128 steps and hidden 64.\n"
        'ACTION: train {"hypothesis": "lower lr", "config": {"lr": 0.0005, "steps": 128, "hidden": 64'
    )
    res = parse_thinker_turn(truncated)
    assert isinstance(res, ParseError)
    assert res.kind == "truncated_json"
    assert "truncated" in res.message.lower()


def test_incomplete_or_invalid_train_config_is_rejected_with_specific_errors() -> None:
    missing = parse_thinker_turn('Thinking...\nACTION: train {"hypothesis": "partial", "config": {"lr": 0.001}}')
    assert isinstance(missing, ParseError)
    assert "missing required config key" in missing.message
    for key in ("steps", "hidden", "layers", "heads", "seq_len", "batch"):
        assert key in missing.message

    typo = parse_thinker_turn(
        'Thinking...\nACTION: train {"hypothesis": "typo", "config": {"learning_rate": 0.001, "steps": 32, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 8}}'
    )
    assert isinstance(typo, ParseError)
    assert "learning_rate" in typo.message and "lr" in typo.message

    bad_div = parse_thinker_turn("Thinking...\nACTION: train " + _good_train_json(hidden=32, heads=3))
    assert isinstance(bad_div, ParseError)
    assert "divisible" in bad_div.message

    frozen = parse_thinker_turn(
        'Thinking...\nACTION: train {"hypothesis": "leak", "config": {"lr": 0.001, "steps": 8, "hidden": 16, "layers": 1, "heads": 1, "seq_len": 16, "batch": 2}, "sources": ["frozen_eval/lm_confirm.jsonl"]}'
    )
    assert isinstance(frozen, ParseError)
    assert "frozen_eval" in frozen.message


def test_stringified_numbers_and_omitted_sources_are_repaired_visibly() -> None:
    raw = (
        "Reasoning...\n"
        'ACTION: train {"hypothesis": "string numbers", "config": '
        '{"lr": "0.0005", "steps": "96", "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 8}}'
    )
    act = parse_thinker_turn(raw)
    assert isinstance(act, ThinkerAction)
    assert act.config["lr"] == 0.0005
    assert act.config["steps"] == 96
    assert act.sources == list(DEFAULT_MIX)
    assert "lr" in act.repairs and "steps" in act.repairs and "sources" in act.repairs


def test_missing_action_line_returns_parse_error() -> None:
    res = parse_thinker_turn("Just rambling with no action line at all.")
    assert isinstance(res, ParseError)
    assert res.kind == "missing_action"


def test_tooler_and_coder_parsers() -> None:
    assert parse_tool_call('```json\n{"tool": "search_corpus", "args": {"query": "lr"}}\n```') == (
        "search_corpus",
        {"query": "lr"},
    )
    assert parse_tool_call('list_recent {"n": 5}') == ("list_recent", {"n": 5})
    assert parse_tool_call("not a tool call") is None

    c1 = CodeAction.parse('```python\nprint("hi")\n```', "default.py")
    assert c1 is not None and c1.path == "default.py" and c1.run is True
    c2 = CodeAction.parse(json.dumps({"path": "probe.py", "content": "x = 1\n", "run": False}), "default.py")
    assert c2 is not None and c2.path == "probe.py" and c2.run is False
    c3 = CodeAction.parse("import json\nprint(json.dumps({'ok': True}))", "raw.py")
    assert c3 is not None and c3.path == "raw.py" and c3.run is True
    assert CodeAction.parse("this is not valid python {{{", "x.py") is None
