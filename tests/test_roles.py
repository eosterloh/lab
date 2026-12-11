"""Role checkpoint resolution (~/pt/roles/<role>/best.pt), slm270 default loader, and custom hooks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lab.config import LabConfig, resolve_role_ckpt
from lab.roles import CheckpointBackend, CheckpointNotFoundError, Roles, SENTINEL_REPLY


@pytest.fixture(autouse=True)
def _clean_role_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "LAB_ROLES_DIR",
        "LAB_THINKER_CKPT",
        "LAB_TOOLER_CKPT",
        "LAB_CODER_CKPT",
        "LAB_THINKER_MODEL",
        "LAB_TOOLER_MODEL",
        "LAB_CODER_MODEL",
        "LAB_ROLE_LOADER",
        "LAB_PT_ROOT",
        "LAB_TOKENIZER",
    ):
        monkeypatch.delenv(var, raising=False)


def _write_tiny_tokenizer(tok_path: Path, vocab_size: int = 64) -> None:
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = {"<|endoftext|>": 0, "<unk>": 1, "{": 2, "}": 3, "ACTION:": 4, "done": 5, "```python": 6, "```": 7}
    for i in range(len(vocab), vocab_size):
        vocab[f"tok{i}"] = i
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(tok_path))


def _write_slm270_ckpt(ckpt_path: Path, *, vocab: int = 64) -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    n_heads, n_kv_heads, head_dim, n_layers, max_seq = 4, 2, 8, 1, 32
    d_model = n_heads * head_dim
    mlp_dim = 48
    state = {
        "_orig_mod.embed.weight": torch.randn(vocab, d_model) * 0.05,
        "_orig_mod.norm.weight": torch.ones(d_model),
        "_orig_mod.blocks.0.attn_norm.weight": torch.ones(d_model),
        "_orig_mod.blocks.0.attn.q.weight": torch.randn(n_heads * head_dim, d_model) * 0.05,
        "_orig_mod.blocks.0.attn.k.weight": torch.randn(n_kv_heads * head_dim, d_model) * 0.05,
        "_orig_mod.blocks.0.attn.v.weight": torch.randn(n_kv_heads * head_dim, d_model) * 0.05,
        "_orig_mod.blocks.0.attn.q_norm.weight": torch.ones(head_dim),
        "_orig_mod.blocks.0.attn.k_norm.weight": torch.ones(head_dim),
        "_orig_mod.blocks.0.attn.o.weight": torch.randn(d_model, n_heads * head_dim) * 0.05,
        "_orig_mod.blocks.0.mlp_norm.weight": torch.ones(d_model),
        "_orig_mod.blocks.0.mlp.gate_up.weight": torch.randn(2 * mlp_dim, d_model) * 0.05,
        "_orig_mod.blocks.0.mlp.down.weight": torch.randn(d_model, mlp_dim) * 0.05,
    }
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": state,
            "config": {
                "model": {
                    "n_heads": n_heads,
                    "n_kv_heads": n_kv_heads,
                    "head_dim": head_dim,
                    "n_layers": n_layers,
                    "norm_eps": 1e-5,
                    "rope_theta": 10000.0,
                    "max_seq": max_seq,
                }
            },
        },
        ckpt_path,
    )
    _write_tiny_tokenizer(ckpt_path.parent / "tokenizer" / "tokenizer.json", vocab_size=vocab)


def test_role_checkpoint_resolution_defaults_env_and_explicit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_role_ckpt("thinker") == Path.home() / "pt" / "roles" / "thinker" / "best.pt"
    assert resolve_role_ckpt("tooler") == Path.home() / "pt" / "roles" / "tooler" / "best.pt"
    assert resolve_role_ckpt("coder") == Path.home() / "pt" / "roles" / "coder" / "best.pt"

    monkeypatch.setenv("LAB_ROLES_DIR", str(tmp_path / "custom_roles"))
    assert resolve_role_ckpt("coder") == tmp_path / "custom_roles" / "coder" / "best.pt"

    env_ckpt = tmp_path / "my_thinker.pt"
    monkeypatch.setenv("LAB_THINKER_CKPT", str(env_ckpt))
    cfg = LabConfig.from_env(tmp_path / "run")
    assert cfg.role_ckpt("thinker") == env_ckpt

    cli_ckpt = tmp_path / "cli_thinker.pt"
    cfg2 = LabConfig.from_env(tmp_path / "run2", thinker_ckpt=cli_ckpt)
    assert cfg2.role_ckpt("thinker") == cli_ckpt


def test_missing_checkpoint_raises_clear_error_without_fallback(tmp_path: Path) -> None:
    missing = tmp_path / "nope" / "best.pt"
    backend = CheckpointBackend("thinker", missing)
    with pytest.raises(CheckpointNotFoundError) as ei:
        backend.generate("hello")
    msg = str(ei.value)
    assert "thinker" in msg and str(missing) in msg and "--thinker" in msg and "LAB_THINKER_CKPT" in msg


def test_slm270_checkpoint_loads_by_default_and_kv_cache_matches_full_forward(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("tokenizers")
    from lab.slm_loader import SLMRole, _cut, _done

    ckpt = tmp_path / "roles" / "thinker" / "best.pt"
    _write_slm270_ckpt(ckpt)

    # Loads by default with NO LAB_ROLE_LOADER set.
    backend = CheckpointBackend("thinker", ckpt, device="cpu")
    out = backend.generate("tok8 tok9", max_new_tokens=4)
    assert isinstance(out, str) and backend.loaded is True
    assert isinstance(backend._runner, SLMRole)

    # Explicit generation prefill continues from literal prefix without prose re-ask.
    prefilled = backend.generate("tok8 tok9\n", max_new_tokens=4, prefill="ACTION: ")
    assert prefilled.startswith("ACTION:")
    train_prefilled = backend.generate("tok8 tok9\n", max_new_tokens=4, prefill='ACTION: train {"hypothesis": "')
    assert train_prefilled.startswith('ACTION: train {"hypothesis": "')

    # Verify KV-cached incremental forward matches single-shot full-sequence forward.
    runner = backend._runner
    full_ids = torch.tensor([[0, 8, 9, 10, 11]], dtype=torch.long)
    full_logits, _ = runner.forward(full_ids, None)
    _, kv = runner.forward(full_ids[:, :3], None)
    _, kv = runner.forward(full_ids[:, 3:4], kv)
    inc_logits, _ = runner.forward(full_ids[:, 4:5], kv)
    assert torch.allclose(full_logits, inc_logits, atol=1e-5)

    # Per-role stop & cut helpers.
    assert _done("tooler", '{"tool": "list_episodes", "args": {}} extra')
    assert _cut("tooler", '{"tool": "list_episodes", "args": {}} extra') == '{"tool": "list_episodes", "args": {}}'
    assert _done("coder", "```python\nprint(1)\n```trailing")
    assert _cut("coder", "```python\nprint(1)\n```trailing") == "```python\nprint(1)\n```"
    assert _done("thinker", 'reason\nACTION: train {"hypothesis": "x", "config": {"lr": 0.001}} trailing')
    assert _cut("thinker", 'reason\nACTION: train {"hypothesis": "x", "config": {"lr": 0.001}} trailing') == (
        'reason\nACTION: train {"hypothesis": "x", "config": {"lr": 0.001}}'
    )
    # Early stop and clean close when "config": {...} closes followed by ',' (key-repeat loop).
    looping = 'ACTION: train {"hypothesis": "x", "config": {"lr": 0.0005}, "hypothesis": "x"'
    assert _done("thinker", looping)
    assert _cut("thinker", looping) == 'ACTION: train {"hypothesis": "x", "config": {"lr": 0.0005}}'


def test_unsupported_checkpoint_format_raises_clearly(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    ckpt = tmp_path / "unknown.pt"
    torch.save({"weights": {}, "config": {"hidden": 16}}, ckpt)
    with pytest.raises(RuntimeError, match="unsupported role"):
        CheckpointBackend("thinker", ckpt, device="cpu").generate("hi")


def test_checkpoint_backend_loads_tinygpt_pt_and_generates(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from lab.train.loop import train

    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "pack.json").write_text(
        json.dumps(
            {
                "hypothesis": "tiny role smoke",
                "trainer": "lab",
                "config": {"lr": 0.002, "steps": 2, "hidden": 16, "layers": 1, "heads": 2, "seq_len": 16, "batch": 2},
                "data_manifest": {"sources": ["builtin:tiny"]},
            }
        ),
        encoding="utf-8",
    )
    train(job_dir)
    backend = CheckpointBackend("thinker", job_dir / "checkpoint.pt", device="cpu")
    assert backend.loaded is False
    out = backend.generate("Once upon a time", max_new_tokens=6)
    assert backend.loaded is True and isinstance(out, str)


def test_custom_role_loader_hook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"placeholder")
    mod_file = tmp_path / "my_pt_loader.py"
    mod_file.write_text(
        "def load_role(path, role='', device=None):\n"
        "    class R:\n"
        "        def generate(self, prompt, max_new_tokens=16):\n"
        "            return f'{role}:{path.name}:{len(prompt)}'\n"
        "    return R()\n",
    )
    monkeypatch.setenv("LAB_PT_ROOT", str(tmp_path))
    monkeypatch.setenv("LAB_ROLE_LOADER", "my_pt_loader:load_role")
    backend = CheckpointBackend("tooler", ckpt)
    assert backend.generate("hi") == "tooler:best.pt:2"


def test_scripted_roles_sentinel() -> None:
    roles = Roles.scripted(["turn1"], [], [])
    assert roles.generate("thinker", "p") == "turn1"
    assert roles.generate("thinker", "p") == SENTINEL_REPLY
