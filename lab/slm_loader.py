"""Loader for Erick's slm270 .pt role checkpoints.

Supports RoPE rotate-half, GQA, QK-norm, fused gate_up, tied head, KV-cache
greedy decode, BOS=<|endoftext|>, and per-role prefill/stop.
"""

from __future__ import annotations

from pathlib import Path
import os
import re
import threading
from typing import Any

import torch
import torch.nn.functional as F

_CACHE: dict[tuple[str, str], SLMRole] = {}
_LOCK = threading.Lock()
_CFG_OPEN = re.compile(r'"config"\s*:\s*\{')

PREFILL = {"tooler": "{", "coder": "```python\n"}


def is_slm_checkpoint(blob: Any) -> bool:
    return (
        isinstance(blob, dict)
        and isinstance(blob.get("config"), dict)
        and isinstance(blob["config"].get("model"), dict)
        and isinstance(blob.get("model"), dict)
    )


def _rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    h = x.float()
    return (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rot * sin


def _closed(text: str) -> int | None:
    depth, ins, esc = 0, False, False
    for i, ch in enumerate(text):
        if ins:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                ins = False
        elif ch == '"':
            ins = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return None


def _config_comma_end(rest: str, j: int) -> int | None:
    """Index right after the first balanced `"config": {...}` when followed by `,` (key-repeat loop)."""
    m = _CFG_OPEN.search(rest, j)
    if not m:
        return None
    ce = _closed(rest[m.end() - 1 :])
    if not ce:
        return None
    end = m.end() - 1 + ce
    return end if rest[end:].lstrip().startswith(",") else None


def _thinker_end(text: str) -> int | None:
    i = text.rfind("ACTION:")
    if i < 0:
        return None
    rest = text[i:]
    if rest[7:].strip().lower().startswith("train"):
        j = rest.find("{")
        if j < 0:
            return None
        e = _closed(rest[j:])
        if e:
            return i + j + e
        ce = _config_comma_end(rest, j)
        return i + ce if ce else None
    nl = rest.find("\n")
    return i + nl if nl >= 0 else None


def _done(role: str | None, text: str) -> bool:
    if role == "coder":
        return "\n```" in text[len(PREFILL["coder"]) :]
    if role == "tooler":
        return _closed(text) is not None
    return _thinker_end(text) is not None


def _cut(role: str | None, text: str) -> str:
    if role == "coder":
        body = text[len(PREFILL["coder"]) :]
        k = body.find("\n```")
        return PREFILL["coder"] + (body[:k] if k >= 0 else body) + "\n```"
    if role == "tooler":
        e = _closed(text)
        return text[:e] if e else text
    i = text.rfind("ACTION:")
    if i >= 0:
        rest = text[i:]
        if rest[7:].strip().lower().startswith("train"):
            j = rest.find("{")
            if j >= 0:
                e = _closed(rest[j:])
                if e:
                    return text[: i + j + e]
                ce = _config_comma_end(rest, j)
                if ce:
                    return text[: i + ce] + "}"
    e = _thinker_end(text)
    return text[:e] if e else text


def _find_tokenizer(ckpt: Path) -> Path:
    candidates: list[Path] = []
    env_tok = os.environ.get("LAB_TOKENIZER")
    if env_tok:
        candidates.append(Path(env_tok).expanduser())
    for base in (ckpt.resolve().parent, ckpt.parent):
        candidates.append(base / "tokenizer" / "tokenizer.json")
        candidates.append(base / "tokenizer.json")
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"tokenizer.json not found for {ckpt}; expected beside checkpoint in tokenizer/tokenizer.json or via LAB_TOKENIZER"
    )


class SLMRole:
    def __init__(self, ckpt: str | Path, device: str, role: str | None = None, *, blob: dict[str, Any] | None = None) -> None:
        from tokenizers import Tokenizer  # type: ignore

        self.role = role
        ckpt_path = Path(ckpt)
        if blob is None:
            blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        c = blob["config"]["model"]
        self.c = c
        dt = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.dev, self.dt = device, dt
        self.s = {
            k.replace("_orig_mod.", "").replace("module.", ""): v.to(device=device, dtype=dt)
            for k, v in blob["model"].items()
        }
        d = self.c["head_dim"]
        inv = 1.0 / (c["rope_theta"] ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
        ang = torch.outer(torch.arange(c["max_seq"], dtype=torch.float32), inv)
        ang = torch.cat([ang, ang], -1)
        self.cos, self.sin = ang.cos().to(device, dt), ang.sin().to(device, dt)
        self.tok = Tokenizer.from_file(str(_find_tokenizer(ckpt_path)))
        self.eos = self.tok.token_to_id("<|endoftext|>")
        self.bos = self.eos

    @torch.inference_mode()
    def forward(
        self, ids: torch.Tensor, kv: list[tuple[torch.Tensor, torch.Tensor]] | None
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        c, s = self.c, self.s
        H, KV, D, eps = c["n_heads"], c["n_kv_heads"], c["head_dim"], c["norm_eps"]
        off = kv[0][0].shape[2] if kv else 0
        b, t = ids.shape
        cos, sin = self.cos[off : off + t], self.sin[off : off + t]
        x = F.embedding(ids, s["embed.weight"])
        new: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i in range(c["n_layers"]):
            p = f"blocks.{i}."
            h = _rms(x, s[p + "attn_norm.weight"], eps)
            q = _rms(F.linear(h, s[p + "attn.q.weight"]).view(b, t, H, D), s[p + "attn.q_norm.weight"], eps).transpose(1, 2)
            k = _rms(F.linear(h, s[p + "attn.k.weight"]).view(b, t, KV, D), s[p + "attn.k_norm.weight"], eps).transpose(1, 2)
            v = F.linear(h, s[p + "attn.v.weight"]).view(b, t, KV, D).transpose(1, 2)
            q, k = _rope(q, cos, sin), _rope(k, cos, sin)
            if kv:
                k = torch.cat([kv[i][0], k], 2)
                v = torch.cat([kv[i][1], v], 2)
            new.append((k, v))
            ke, ve = k.repeat_interleave(H // KV, 1), v.repeat_interleave(H // KV, 1)
            y = F.scaled_dot_product_attention(q, ke, ve, is_causal=(off == 0 and t > 1))
            x = x + F.linear(y.transpose(1, 2).reshape(b, t, H * D), s[p + "attn.o.weight"])
            h = _rms(x, s[p + "mlp_norm.weight"], eps)
            g, u = F.linear(h, s[p + "mlp.gate_up.weight"]).chunk(2, -1)
            x = x + F.linear(F.silu(g) * u, s[p + "mlp.down.weight"])
        return F.linear(_rms(x[:, -1:], s["norm.weight"], eps), s["embed.weight"]), new

    @torch.inference_mode()
    def generate(self, prompt: str, *, max_new_tokens: int = 1024, prefill: str | None = None) -> str:
        role = self.role
        pre = PREFILL.get(role or "", "") if prefill is None else prefill
        ids = [self.bos] + self.tok.encode(prompt, add_special_tokens=False).ids
        if pre:
            ids = ids + self.tok.encode(pre, add_special_tokens=False).ids
        room = self.c["max_seq"] - max_new_tokens
        ids = ids[-max(room, 64) :]
        x = torch.tensor([ids], device=self.dev)
        out: list[int] = []
        with _LOCK:
            logits, kv = self.forward(x, None)
            for _ in range(min(max_new_tokens, self.c["max_seq"] - len(ids))):
                n = int(logits[0, -1].argmax())
                if n == self.eos:
                    break
                out.append(n)
                if len(out) % 4 == 0 and _done(role, pre + self.tok.decode(out, skip_special_tokens=True)):
                    break
                logits, kv = self.forward(torch.tensor([[n]], device=self.dev), kv)
        return _cut(role, pre + self.tok.decode(out, skip_special_tokens=True))


def load_role(
    ckpt_path: str | Path,
    role: str | None = None,
    device: str | None = None,
    *,
    blob: dict[str, Any] | None = None,
) -> SLMRole:
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    key = (str(Path(ckpt_path).resolve()), dev)
    if key not in _CACHE:
        _CACHE[key] = SLMRole(ckpt_path, dev, blob=blob)
    base = _CACHE[key]
    r = object.__new__(SLMRole)
    r.__dict__.update(base.__dict__)
    r.role = role
    return r
