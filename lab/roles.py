"""Role backends for Erick's trained ~270M checkpoints (thinker, tooler, coder).

Only local role checkpoints (default ``~/pt/roles/<role>/best.pt`` or an
explicit CLI/env path) and scripted test backends are supported. No outside or
hosted models are wired as roles, stand-ins, or fallbacks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol
import importlib
import os
import re
import sys
import threading

from lab.config import ROLES, LabConfig, role_env_vars

SENTINEL_REPLY = "No further actions.\nACTION: done"


class CheckpointNotFoundError(FileNotFoundError):
    def __init__(self, role: str, path: Path) -> None:
        self.role = role
        self.path = path
        env_a, env_b = role_env_vars(role)
        super().__init__(
            f"role '{role}' checkpoint not found at {path}; "
            f"pass --{role} /path/to/best.pt or set {env_a} (or {env_b})"
        )


class Backend(Protocol):
    def generate(self, prompt: str, *, max_new_tokens: int = 1024) -> str: ...


class ScriptedBackend:
    """Deterministic role backend for offline tests and dry runs."""

    def __init__(self, replies: list[str] | Callable[[str], str]) -> None:
        self.prompts: list[str] = []
        self._fn: Callable[[str], str] | None = replies if callable(replies) else None
        self._queue: list[str] = [] if callable(replies) else list(replies)

    def generate(self, prompt: str, *, max_new_tokens: int = 1024) -> str:
        self.prompts.append(prompt)
        if self._fn is not None:
            return self._fn(prompt)
        if self._queue:
            return self._queue.pop(0)
        return SENTINEL_REPLY

    @property
    def remaining(self) -> int:
        return len(self._queue)


def _strip_prefix(state: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in state.items():
        for prefix in ("_orig_mod.", "module."):
            if k.startswith(prefix):
                k = k[len(prefix) :]
        out[k] = v
    return out


def _find_tokenizer_file(ckpt_path: Path, cfg: dict[str, Any], blob: dict[str, Any]) -> Path | None:
    candidates: list[Path] = []
    for raw in (os.environ.get("LAB_TOKENIZER"), blob.get("tokenizer_path"), cfg.get("tokenizer_path"), cfg.get("tokenizer")):
        if isinstance(raw, (str, Path)) and str(raw).strip():
            candidates.append(Path(str(raw)).expanduser())
    parents = [ckpt_path.parent, ckpt_path.parent.parent]
    if len(ckpt_path.parents) >= 3:
        parents.append(ckpt_path.parents[2])
    for parent in parents:
        for name in ("tokenizer.json", "bpe.json", "tokenizer.model"):
            candidates.append(parent / name)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


class _ByteTokenizer:
    eos_id: int | None = None

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8", errors="replace"))

    def decode(self, ids: list[int]) -> str:
        return bytes(i & 0xFF for i in ids).decode("utf-8", errors="replace")


class _TokenizersWrapper:
    def __init__(self, tok: Any, eos_id: int | None = None) -> None:
        self._tok = tok
        if eos_id is None:
            for name in ("<|im_end|>", "<|endoftext|>", "</s>", "<eos>"):
                tid = tok.token_to_id(name)
                if tid is not None:
                    eos_id = int(tid)
                    break
        self.eos_id = eos_id

    def encode(self, text: str) -> list[int]:
        return list(self._tok.encode(text).ids)

    def decode(self, ids: list[int]) -> str:
        return str(self._tok.decode(ids, skip_special_tokens=True))


def _load_tokenizer(ckpt_path: Path, cfg: dict[str, Any], blob: dict[str, Any], vocab: int) -> Any:
    tok_obj = blob.get("tokenizer")
    if tok_obj is not None and hasattr(tok_obj, "encode") and hasattr(tok_obj, "decode"):
        return tok_obj
    if vocab == 256:
        return _ByteTokenizer()
    tok_file = _find_tokenizer_file(ckpt_path, cfg, blob)
    if tok_file is None:
        raise RuntimeError(
            f"cannot find tokenizer.json for {ckpt_path} (vocab={vocab}); "
            "place tokenizer.json beside best.pt or ~/pt/, or set LAB_TOKENIZER=/path/to/tokenizer.json"
        )
    try:
        from tokenizers import Tokenizer  # type: ignore

        return _TokenizersWrapper(Tokenizer.from_file(str(tok_file)), eos_id=cfg.get("eos_token_id"))
    except ImportError as e:
        raise RuntimeError(
            f"loading {tok_file} needs the `tokenizers` package (pip install tokenizers) "
            "or a custom LAB_ROLE_LOADER"
        ) from e


def _build_dense_lm(torch: Any, nn: Any, F: Any, cfg: dict[str, Any], state: dict[str, Any]) -> Any:
    """Minimal dense RoPE/RMSNorm/SwiGLU decoder with KV cache for Erick's ~270M .pt checkpoints."""
    del nn

    def _pick(prefix: str, *names: str) -> Any:
        for n in names:
            k = f"{prefix}{n}"
            if k in state:
                return state[k]
        raise KeyError(f"missing weight under {prefix!r}: tried {names}")

    emb_w = _pick("", "tok_embeddings.weight", "embed_tokens.weight", "model.embed_tokens.weight", "tok.weight", "wte.weight")
    norm_w = _pick("", "norm.weight", "model.norm.weight", "ln_f.weight", "ln.weight")
    head_w = next((state[k] for k in ("output.weight", "lm_head.weight", "head.weight") if k in state), emb_w)

    layer_prefix = next(
        (p for p in ("layers.", "model.layers.", "blocks.", "h.") if any(k.startswith(f"{p}0.") for k in state)),
        None,
    )
    if layer_prefix is None:
        raise KeyError("unrecognized transformer block prefix in state_dict")

    inferred_layers = max(
        (int(m.group(1)) for k in state if (m := re.match(re.escape(layer_prefix) + r"(\d+)\.", k))),
        default=-1,
    ) + 1
    vocab = int(cfg.get("vocab") or cfg.get("vocab_size") or emb_w.shape[0])
    hidden = int(cfg.get("hidden") or cfg.get("hidden_size") or cfg.get("d_model") or cfg.get("n_embd") or cfg.get("dim") or emb_w.shape[1])
    layers = int(cfg.get("layers") or cfg.get("num_hidden_layers") or cfg.get("n_layers") or cfg.get("n_layer") or inferred_layers)
    heads = int(cfg.get("heads") or cfg.get("num_attention_heads") or cfg.get("n_heads") or cfg.get("n_head"))
    seq_len = int(cfg.get("seq_len") or cfg.get("max_seq_len") or cfg.get("max_position_embeddings") or cfg.get("block_size") or cfg.get("context_length") or 2048)
    rope_theta = float(cfg.get("rope_theta") or cfg.get("rope_base") or 10000.0)
    rms_eps = float(cfg.get("rms_eps") or cfg.get("rms_norm_eps") or 1e-5)
    head_dim = hidden // heads

    block_weights = []
    for i in range(layers):
        p = f"{layer_prefix}{i}."
        attn_p = next((f"{p}{a}" for a in ("attention.", "self_attn.", "attn.", "") if any(k.startswith(f"{p}{a}") for k in state)), p)
        mlp_p = next((f"{p}{m}" for m in ("feed_forward.", "mlp.", "ffn.", "") if any(k.startswith(f"{p}{m}") for k in state)), p)
        block_weights.append(
            {
                "n1": _pick(p, "attention_norm.weight", "input_layernorm.weight", "norm1.weight", "ln1.weight"),
                "n2": _pick(p, "ffn_norm.weight", "post_attention_layernorm.weight", "norm2.weight", "ln2.weight"),
                "wq": _pick(attn_p, "wq.weight", "q_proj.weight"),
                "wk": _pick(attn_p, "wk.weight", "k_proj.weight"),
                "wv": _pick(attn_p, "wv.weight", "v_proj.weight"),
                "wo": _pick(attn_p, "wo.weight", "o_proj.weight"),
                "w1": _pick(mlp_p, "w1.weight", "gate_proj.weight"),
                "w2": _pick(mlp_p, "w2.weight", "down_proj.weight"),
                "w3": _pick(mlp_p, "w3.weight", "up_proj.weight"),
            }
        )

    kv_heads = int(
        cfg.get("kv_heads")
        or cfg.get("num_key_value_heads")
        or cfg.get("n_kv_heads")
        or (block_weights[0]["wk"].shape[0] // head_dim)
    )
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=emb_w.device) / head_dim))

    def rms_norm(x: Any, w: Any) -> Any:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + rms_eps)).to(x.dtype) * w

    def apply_rope(x: Any, offset: int) -> Any:
        t = x.shape[2]
        positions = torch.arange(offset, offset + t, device=x.device, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        cos = freqs.cos().to(x.dtype)[None, None, :, :]
        sin = freqs.sin().to(x.dtype)[None, None, :, :]
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)

    class DenseLM:
        supports_kv_cache = True

        def __init__(self) -> None:
            self.seq = seq_len
            self.vocab = vocab
            self.device = emb_w.device

        def forward_kv(self, idx: Any, kv: list[tuple[Any, Any]] | None = None) -> tuple[Any, list[tuple[Any, Any]]]:
            b, t = idx.shape
            offset = int(kv[0][0].shape[2]) if kv else 0
            x = F.embedding(idx, emb_w)
            rep = heads // kv_heads
            new_kv: list[tuple[Any, Any]] = []
            for i, bw in enumerate(block_weights):
                h = rms_norm(x, bw["n1"])
                q = F.linear(h, bw["wq"]).view(b, t, heads, head_dim).transpose(1, 2)
                k = F.linear(h, bw["wk"]).view(b, t, kv_heads, head_dim).transpose(1, 2)
                v = F.linear(h, bw["wv"]).view(b, t, kv_heads, head_dim).transpose(1, 2)
                q, k = apply_rope(q, offset), apply_rope(k, offset)
                if kv is not None:
                    k = torch.cat((kv[i][0], k), dim=2)
                    v = torch.cat((kv[i][1], v), dim=2)
                new_kv.append((k, v))
                k_eff = k.repeat_interleave(rep, dim=1) if rep > 1 else k
                v_eff = v.repeat_interleave(rep, dim=1) if rep > 1 else v
                attn = F.scaled_dot_product_attention(q, k_eff, v_eff, is_causal=(t > 1 and offset == 0))
                x = x + F.linear(attn.transpose(1, 2).contiguous().view(b, t, hidden), bw["wo"])
                h2 = rms_norm(x, bw["n2"])
                x = x + F.linear(F.silu(F.linear(h2, bw["w1"])) * F.linear(h2, bw["w3"]), bw["w2"])
            return F.linear(rms_norm(x, norm_w), head_w), new_kv

        def __call__(self, idx: Any) -> Any:
            logits, _ = self.forward_kv(idx, kv=None)
            return logits

    return DenseLM()


class _AutoregressiveRunner:
    def __init__(self, model: Any, tokenizer: Any, seq_len: int, device: Any) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.device = device

    def generate(self, prompt: str, *, max_new_tokens: int = 1024) -> str:
        import torch

        ids = list(self.tokenizer.encode(prompt)) or [0]
        eos_id = getattr(self.tokenizer, "eos_id", None)
        generated: list[int] = []
        use_kv = bool(getattr(self.model, "supports_kv_cache", False))
        kv: list[tuple[Any, Any]] | None = None
        with torch.inference_mode():
            if use_kv:
                ctx = ids[-max(1, self.seq_len - 1) :]
                logits, kv = self.model.forward_kv(torch.tensor([ctx], dtype=torch.long, device=self.device), kv=None)
            else:
                logits = None
            for _ in range(max_new_tokens):
                if use_kv:
                    nxt = int(logits[0, -1].argmax().item())
                else:
                    ctx = ids[-self.seq_len :]
                    logits = self.model(torch.tensor([ctx], dtype=torch.long, device=self.device))
                    nxt = int(logits[0, -1].argmax().item())
                if eos_id is not None and nxt == eos_id:
                    break
                generated.append(nxt)
                ids.append(nxt)
                if len(generated) >= 4:
                    tail = self.tokenizer.decode(generated[-8:])
                    if "<|im_end|>" in tail or "<|endoftext|>" in tail:
                        break
                if use_kv:
                    if kv is not None and int(kv[0][0].shape[2]) >= self.seq_len:
                        # Context full: fall back to sliding window prefill.
                        ctx = ids[-max(1, self.seq_len - 1) :]
                        logits, kv = self.model.forward_kv(torch.tensor([ctx], dtype=torch.long, device=self.device), kv=None)
                    else:
                        logits, kv = self.model.forward_kv(torch.tensor([[nxt]], dtype=torch.long, device=self.device), kv=kv)
        text = self.tokenizer.decode(generated)
        for stop in ("<|im_end|>", "<|endoftext|>"):
            if stop in text:
                text = text.split(stop, 1)[0]
        return text


def _try_custom_loader(ckpt_path: Path, role: str, device: str | None) -> Any | None:
    spec = os.environ.get("LAB_ROLE_LOADER", "").strip()
    pt_root = Path(os.environ.get("LAB_PT_ROOT", "~/pt")).expanduser()
    if pt_root.is_dir() and str(pt_root) not in sys.path:
        sys.path.insert(0, str(pt_root))
    if not spec:
        # Auto-discover ~/pt/role_loader.py or ~/pt/infer.py if it exports load_role.
        search_roots = [pt_root]
        if len(ckpt_path.parents) >= 3 and ckpt_path.parents[1].name == "roles":
            search_roots.insert(0, ckpt_path.parents[2])
        for root in search_roots:
            for mod_name in ("role_loader", "infer", "generate"):
                if (root / f"{mod_name}.py").is_file():
                    if str(root) not in sys.path:
                        sys.path.insert(0, str(root))
                    try:
                        mod = importlib.import_module(mod_name)
                    except Exception:
                        continue
                    fn = getattr(mod, "load_role", None)
                    if callable(fn):
                        return fn(ckpt_path, role=role, device=device)
        return None
    if ":" not in spec:
        raise ValueError(f"LAB_ROLE_LOADER must be 'module:function', got {spec!r}")
    mod_name, fn_name = spec.split(":", 1)
    fn = getattr(importlib.import_module(mod_name), fn_name)
    return fn(ckpt_path, role=role, device=device)


def load_pt_role(ckpt_path: Path, *, role: str, device: str | None = None, infer_root: Path | None = None) -> Any:
    """Load Erick's role checkpoint (.pt file or exported dir) into a generate()-capable object."""
    ckpt_path = Path(ckpt_path).expanduser()
    if not ckpt_path.exists():
        raise CheckpointNotFoundError(role, ckpt_path)

    custom = _try_custom_loader(ckpt_path, role, device)
    if custom is not None:
        return custom

    if ckpt_path.is_dir():
        root = infer_root or Path(os.environ.get("LAB_INFER_ROOT", "~/Projects/infer")).expanduser()
        if root.is_dir():
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            from engine.agent_api import load_engine  # type: ignore

            return load_engine(ckpt_path, device=device)
        raise RuntimeError(
            f"role '{role}' checkpoint {ckpt_path} is a directory; set LAB_INFER_ROOT or LAB_ROLE_LOADER"
        )

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    blob = torch.load(ckpt_path, map_location=dev, weights_only=False)
    if hasattr(blob, "generate") and callable(blob.generate):
        return blob
    if not isinstance(blob, dict):
        raise RuntimeError(f"{ckpt_path}: expected dict checkpoint, got {type(blob).__name__}")

    raw_state = blob.get("model") or blob.get("model_state_dict") or blob.get("state_dict")
    cfg = dict(blob.get("config") or blob.get("model_config") or blob.get("arch") or {})
    if not isinstance(raw_state, dict):
        raise RuntimeError(
            f"{ckpt_path}: checkpoint has no model state_dict (top-level keys: {sorted(blob)[:12]}). "
            "Set LAB_ROLE_LOADER=module:load_role for custom checkpoint layouts."
        )
    state = _strip_prefix(raw_state)

    # TinyGPT byte checkpoint (lab.train.loop format).
    if "tok.weight" in state and "pos.weight" in state and any(k.startswith("blocks.layers.") for k in state):
        from lab.train.loop import load_checkpoint

        model, arch, dev_loaded, _ = load_checkpoint(ckpt_path, device=dev)
        model.eval()
        return _AutoregressiveRunner(model, _ByteTokenizer(), int(arch["seq_len"]), dev_loaded)

    # Dense RoPE/RMSNorm/SwiGLU transformer checkpoint (~270M role checkpoints).
    try:
        model = _build_dense_lm(torch, nn, F, cfg, state)
        tok = _load_tokenizer(ckpt_path, cfg, blob, model.vocab)
        return _AutoregressiveRunner(model, tok, model.seq, model.device)
    except Exception as exc:
        sample_keys = sorted(state)[:10]
        raise RuntimeError(
            f"could not auto-load role '{role}' checkpoint {ckpt_path}: {exc}. "
            f"config keys={sorted(cfg)}, sample state_dict keys={sample_keys}. "
            "Export load_role(ckpt_path, role=..., device=...) via LAB_ROLE_LOADER=module:load_role."
        ) from exc


class CheckpointBackend:
    """Lazy loader around one of Erick's local role checkpoints."""

    def __init__(
        self,
        role: str,
        ckpt_path: Path,
        *,
        device: str | None = None,
        infer_root: Path | None = None,
    ) -> None:
        self.role = role
        self.ckpt_path = Path(ckpt_path).expanduser()
        self.device = device
        self.infer_root = infer_root
        self._runner: Any = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._runner is not None

    def generate(self, prompt: str, *, max_new_tokens: int = 1024) -> str:
        with self._lock:
            if self._runner is None:
                self._runner = load_pt_role(
                    self.ckpt_path,
                    role=self.role,
                    device=self.device,
                    infer_root=self.infer_root,
                )
            if callable(self._runner) and not hasattr(self._runner, "generate"):
                return str(self._runner(prompt, max_new_tokens=max_new_tokens))
            return str(self._runner.generate(prompt, max_new_tokens=max_new_tokens))


@dataclass
class Roles:
    """The three role models: thinker, tooler, coder."""

    thinker: Backend
    tooler: Backend
    coder: Backend

    def backend(self, role: str) -> Backend:
        if role not in ROLES:
            raise KeyError(f"unknown role {role!r}; expected one of {ROLES}")
        return getattr(self, role)

    def generate(self, role: str, prompt: str, *, max_new_tokens: int = 1024) -> str:
        return self.backend(role).generate(prompt, max_new_tokens=max_new_tokens)

    def describe(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for role in ROLES:
            b = self.backend(role)
            if isinstance(b, CheckpointBackend):
                out[role] = str(b.ckpt_path)
            elif isinstance(b, ScriptedBackend):
                out[role] = "scripted"
            else:
                out[role] = type(b).__name__
        return out

    @classmethod
    def from_config(cls, cfg: LabConfig) -> Roles:
        return cls(
            thinker=CheckpointBackend("thinker", cfg.role_ckpt("thinker"), device=cfg.device, infer_root=cfg.infer_root),
            tooler=CheckpointBackend("tooler", cfg.role_ckpt("tooler"), device=cfg.device, infer_root=cfg.infer_root),
            coder=CheckpointBackend("coder", cfg.role_ckpt("coder"), device=cfg.device, infer_root=cfg.infer_root),
        )

    @classmethod
    def scripted(
        cls,
        thinker: list[str] | Callable[[str], str],
        tooler: list[str] | Callable[[str], str] = (),
        coder: list[str] | Callable[[str], str] = (),
    ) -> Roles:
        return cls(
            thinker=ScriptedBackend(thinker if callable(thinker) else list(thinker)),
            tooler=ScriptedBackend(tooler if callable(tooler) else list(tooler)),
            coder=ScriptedBackend(coder if callable(coder) else list(coder)),
        )
