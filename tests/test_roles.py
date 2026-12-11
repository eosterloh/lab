"""Role checkpoint resolution (~/pt/roles/<role>/best.pt), CLI/env overrides, and local .pt loading."""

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
    ):
        monkeypatch.delenv(var, raising=False)


def test_role_checkpoint_resolution_defaults_env_and_explicit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Default resolves to ~/pt/roles/<role>/best.pt
    assert resolve_role_ckpt("thinker") == Path.home() / "pt" / "roles" / "thinker" / "best.pt"
    assert resolve_role_ckpt("tooler") == Path.home() / "pt" / "roles" / "tooler" / "best.pt"
    assert resolve_role_ckpt("coder") == Path.home() / "pt" / "roles" / "coder" / "best.pt"

    # LAB_ROLES_DIR overrides root
    monkeypatch.setenv("LAB_ROLES_DIR", str(tmp_path / "custom_roles"))
    assert resolve_role_ckpt("coder") == tmp_path / "custom_roles" / "coder" / "best.pt"

    # Per-role env var overrides LAB_ROLES_DIR
    env_ckpt = tmp_path / "my_thinker.pt"
    monkeypatch.setenv("LAB_THINKER_CKPT", str(env_ckpt))
    cfg = LabConfig.from_env(tmp_path / "run")
    assert cfg.role_ckpt("thinker") == env_ckpt

    # Explicit CLI override beats env var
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
    assert backend.loaded is True
    assert isinstance(out, str)


def test_checkpoint_backend_loads_dense_rope_swiglu_pt_with_orig_mod_prefix(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    hidden, inter, vocab, heads, kv_heads = 16, 32, 256, 4, 2
    head_dim = hidden // heads
    state = {
        "_orig_mod.tok_embeddings.weight": torch.randn(vocab, hidden) * 0.02,
        "_orig_mod.norm.weight": torch.ones(hidden),
        "_orig_mod.layers.0.attention_norm.weight": torch.ones(hidden),
        "_orig_mod.layers.0.ffn_norm.weight": torch.ones(hidden),
        "_orig_mod.layers.0.attention.wq.weight": torch.randn(hidden, hidden) * 0.02,
        "_orig_mod.layers.0.attention.wk.weight": torch.randn(kv_heads * head_dim, hidden) * 0.02,
        "_orig_mod.layers.0.attention.wv.weight": torch.randn(kv_heads * head_dim, hidden) * 0.02,
        "_orig_mod.layers.0.attention.wo.weight": torch.randn(hidden, hidden) * 0.02,
        "_orig_mod.layers.0.feed_forward.w1.weight": torch.randn(inter, hidden) * 0.02,
        "_orig_mod.layers.0.feed_forward.w2.weight": torch.randn(hidden, inter) * 0.02,
        "_orig_mod.layers.0.feed_forward.w3.weight": torch.randn(inter, hidden) * 0.02,
    }
    ckpt = tmp_path / "best.pt"
    torch.save(
        {
            "model": state,
            "config": {
                "hidden": hidden,
                "layers": 1,
                "heads": heads,
                "kv_heads": kv_heads,
                "intermediate": inter,
                "vocab": vocab,
                "seq_len": 32,
            },
        },
        ckpt,
    )
    backend = CheckpointBackend("coder", ckpt, device="cpu")
    out_kv = backend.generate("def f():", max_new_tokens=6)
    assert isinstance(out_kv, str) and backend.loaded is True
    # Verify KV-cached decode matches uncached full-sequence decode token-for-token.
    backend._runner.model.supports_kv_cache = False
    out_full = backend.generate("def f():", max_new_tokens=6)
    assert out_kv == out_full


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
        encoding="utf-8",
    )
    monkeypatch.setenv("LAB_PT_ROOT", str(tmp_path))
    monkeypatch.setenv("LAB_ROLE_LOADER", "my_pt_loader:load_role")
    backend = CheckpointBackend("tooler", ckpt)
    assert backend.generate("hi") == "tooler:best.pt:2"


def test_scripted_roles_sentinel() -> None:
    roles = Roles.scripted(["turn1"], [], [])
    assert roles.generate("thinker", "p") == "turn1"
    assert roles.generate("thinker", "p") == SENTINEL_REPLY
