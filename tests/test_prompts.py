"""Pin byte-exact compatibility with the SFT'd slm270 role prompt layouts."""

from __future__ import annotations

from lab.data_cache import DEFAULT_MIX
from lab.prompts import _TOOLER_CATALOG, _observation, coder_prompt, format_transcript, thinker_prompt, tooler_prompt


def _sample_ctx() -> dict:
    return {
        "cycle": 2,
        "subject_checkpoint": "subjects/tinytrain-8m",
        "last_checkpoint": "/tmp/run/checkpoints/job-0001.pt",
        "parent_config": {"lr": 0.002, "steps": 32, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 8},
        "last_eval": {"confirm_ppl": 15.25, "confirm_source": "frozen_holdout"},
        "best_holdout": {
            "id": "run:c0001:0001",
            "cycle": 1,
            "confirm_ppl": 14.1,
            "config": {"lr": 0.002, "steps": 32, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 8},
        },
        "recent_cycles": [
            {
                "id": "run:c0001:0001",
                "cycle": 1,
                "confirm_ppl": 14.1,
                "verdict": "baseline",
                "config": {"lr": 0.002, "steps": 32, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 8},
                "hypothesis": "baseline run",
            }
        ],
        "cached_data_files": ["TinyStories.txt"],
        "tool_calls": 1,
        "max_tool_calls": 10,
        "corpus_seeds": "best overall: run:c0001:0001 confirm_ppl=14.1\n- run:c0001:0001 [baseline] ppl=14.1 :: test",
    }


def test_thinker_prompt_matches_sft_layout_byte_for_byte() -> None:
    ctx = _sample_ctx()
    prompt = thinker_prompt(ctx, [])
    expected_head = (
        "You are the THINKER of a small ML research lab. Each experiment trains a tiny byte-level GPT with the lab "
        "trainer from the parent checkpoint and scores it by confirm_ppl on a frozen holdout (lower is better).\n"
        "Reason in plain text first: what past episodes show, what you believe, what to try and why. "
        "Then end with exactly ONE action line:\n"
        "ACTION: tool <what to look up>   (e.g. search past episodes, read a record, read a train log)\n"
        "ACTION: code <what a python script should compute>\n"
        'ACTION: train {"hypothesis": "<what changes and why confirm_ppl should drop>", "config": {<keys to change>}}\n'
        "ACTION: done\n"
        "Config keys: lr steps hidden layers heads seq_len batch; omitted keys keep the parent's "
        "(lr=0.002 steps=32 hidden=32 layers=1 heads=1 seq_len=32). "
        "Changing hidden/layers/heads/seq_len trains from scratch. Do not repeat a config already in the corpus.\n\n"
        "observation:\n"
    )
    assert prompt.startswith(expected_head)
    assert "\n\ncorpus:\nbest overall: run:c0001:0001 confirm_ppl=14.1\n" in prompt
    assert prompt.endswith("\n\ntranscript:\n(no turns yet)\n\n")


def test_observation_surfaces_real_parent_and_best_confirm_ppl() -> None:
    obs = _observation(_sample_ctx())
    lines = obs.splitlines()
    assert lines[0] == "cycle=2 phase=research trial=0/1"
    assert lines[1] == "last_eval.confirm_ppl=15.25 source=frozen_holdout"
    assert lines[2] == "best_episode=run:c0001:0001 confirm_ppl=14.1"
    assert lines[3] == "this run's trained configs (last 6):"
    assert "lr=0.002 steps=32 hidden=32 layers=1 heads=1 seq_len=32 batch=8 :: baseline run" in lines[4]
    assert lines[5] == "subject_checkpoint=subjects/tinytrain-8m"
    assert lines[6] == "last_checkpoint=/tmp/run/checkpoints/job-0001.pt"
    assert f"data_cache=['TinyStories.txt'] default_mix={list(DEFAULT_MIX)}" in obs
    assert "research_budget: tool_calls=1/10 seconds_left=None" in obs


def test_tooler_and_coder_prompts_match_sft_layout_byte_for_byte() -> None:
    ctx = _sample_ctx()
    turns = [
        {"role": "thinker", "round": 1, "reasoning": "check episodes", "action": "tool list episodes"},
        {"role": "tooler", "round": 1, "tool": "list_episodes", "output": {"episodes": []}},
    ]
    tp = tooler_prompt("list recent episodes", ctx, turns)
    assert tp.startswith(
        "You are the TOOLER. Fulfil this request with exactly one tool call.\n"
        "request: list recent episodes\n"
        'Reply with ONE JSON object and nothing else: {"tool": "<name>", "args": {...}}\n'
        "Prefer read tools; use write_and_run for scripts.\n"
        f"tools:\n{_TOOLER_CATALOG}\n\n"
        "observation:\n"
    )
    assert "\nlist_episodes {n?: int, query?: str} — past train+eval episodes (id, confirm_ppl, title)\n" in f"\n{_TOOLER_CATALOG}\n"
    assert "\nread_episode {id: str} — full episode card: config, metrics, verdict\n" in f"\n{_TOOLER_CATALOG}\n"
    assert "\nsearch_corpus {query: str, k?: int} — BM25 search over all past episode records\n" in f"\n{_TOOLER_CATALOG}\n"
    assert tp.endswith(f"\n\ntranscript (last 6 turns):\n{format_transcript(turns)}\n\n\n")

    cp = coder_prompt("count params", ctx, turns, default_path="c2_r1.py")
    assert cp.startswith(
        "You are the CODER. Write ONE python script to satisfy the request.\n"
        "request: count params\n"
        'Reply with {"path": "<name>.py", "content": "<source>", "run": true, "args": []} '
        "or a single ```python fence (then the script is saved as c2_r1.py and run).\n"
        "The script must print a final JSON line with its findings. No network. <= 200 lines. "
        "Use os.environ.get('LAB_TRAIN_DEVICE', 'cpu') for any torch device. "
        "stdout is clipped to 32k chars.\n\n"
        "observation:\n"
    )
    assert cp.endswith(f"\n\ntranscript (last 6 turns):\n{format_transcript(turns)}\n\n\n")


def test_format_transcript_summarizes_list_episodes_at_record_boundaries_never_mid_json() -> None:
    episodes = [
        {
            "id": f"ep-{i:04d}",
            "confirm_ppl": round(10.0 + i * 0.5, 2),
            "config": {"lr": 0.001, "steps": 64 + i, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32, "batch": 8},
            "title": "very long hypothesis text " * 10,
        }
        for i in range(1, 20)
    ]
    text = format_transcript([{"role": "tooler", "round": 1, "tool": "list_episodes", "output": {"ok": True, "episodes": episodes}}])
    lines = text.splitlines()
    assert lines[0] == "[round 1] tooler -> list_episodes:"
    assert len(lines) >= 2
    assert "{" not in text and "}" not in text
    for ln in lines[1:]:
        assert "ep-" in ln and "ppl=" in ln and "seq_len=32" in ln


def test_format_transcript_condenses_coder_traceback_to_last_error_line() -> None:
    tb = (
        "Traceback (most recent call last):\n"
        '  File "/tmp/sandbox/c5_r1.py", line 12, in <module>\n'
        "    print(config['lr'])\n"
        "NameError: name 'config' is not defined\n"
    )
    text = format_transcript(
        [{"role": "coder", "round": 5, "tool": "write_and_run", "ok": False, "output": {"path": "c5_r1.py", "returncode": 1, "stdout": "", "stderr": tb}}]
    )
    assert text == "[round 5] coder -> write_and_run: error rc=1 (c5_r1.py): NameError: name 'config' is not defined"


def test_observation_includes_warnings_when_present() -> None:
    ctx = _sample_ctx()
    ctx["last_warnings"] = ["from-scratch proposal shrinks model vs run best"]
    obs = _observation(ctx)
    assert "warning: from-scratch proposal shrinks model vs run best" in obs


def test_format_transcript_surfaces_recent_episodes_on_read_episode_error() -> None:
    out = {
        "ok": False,
        "error": "unknown episode 'ep-0005'",
        "episodes": [
            {"id": "run:c0001:0001", "confirm_ppl": 22.13, "config": {"lr": 0.001, "steps": 64, "hidden": 32, "layers": 1, "heads": 1, "seq_len": 32}},
        ],
    }
    text = format_transcript([{"role": "tooler", "round": 1, "tool": "read_episode", "ok": False, "output": out}])
    assert "error: unknown episode 'ep-0005'" in text
    assert "run:c0001:0001 ppl=22.13 lr=0.001 steps=64" in text

