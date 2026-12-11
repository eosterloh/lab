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
import inspect
import os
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
    def generate(self, prompt: str, *, max_new_tokens: int = 1024, prefill: str | None = None) -> str: ...


class ScriptedBackend:
    """Deterministic role backend for offline tests and dry runs."""

    def __init__(self, replies: list[str] | Callable[[str], str]) -> None:
        self.prompts: list[str] = []
        self.prefills: list[str | None] = []
        self._fn: Callable[[str], str] | None = replies if callable(replies) else None
        self._queue: list[str] = [] if callable(replies) else list(replies)

    def generate(self, prompt: str, *, max_new_tokens: int = 1024, prefill: str | None = None) -> str:
        self.prompts.append(prompt)
        self.prefills.append(prefill)
        if self._fn is not None:
            reply = self._fn(prompt)
        elif self._queue:
            reply = self._queue.pop(0)
        else:
            return SENTINEL_REPLY
        if prefill and not reply.startswith(prefill) and not reply.lstrip().startswith("ACTION:"):
            reply = prefill + reply
        return reply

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


class _TinyGPTRunner:
    """Byte-level runner for lab.train.loop TinyGPT .pt checkpoints (smoke tests)."""

    def __init__(self, model: Any, seq_len: int, device: Any) -> None:
        self.model = model
        self.seq_len = seq_len
        self.device = device

    def generate(self, prompt: str, *, max_new_tokens: int = 1024, prefill: str | None = None) -> str:
        import torch

        text_in = prompt + (prefill or "")
        ids = list(text_in.encode("utf-8", errors="replace")) or [0]
        generated: list[int] = []
        with torch.inference_mode():
            for _ in range(max_new_tokens):
                ctx = ids[-self.seq_len :]
                logits = self.model(torch.tensor([ctx], dtype=torch.long, device=self.device))
                nxt = int(logits[0, -1].argmax().item())
                generated.append(nxt)
                ids.append(nxt)
        return (prefill or "") + bytes(i & 0xFF for i in generated).decode("utf-8", errors="replace")


def _try_custom_loader(ckpt_path: Path, role: str, device: str | None) -> Any | None:
    spec = os.environ.get("LAB_ROLE_LOADER", "").strip()
    if not spec:
        return None
    pt_root = Path(os.environ.get("LAB_PT_ROOT", "~/pt")).expanduser()
    if pt_root.is_dir() and str(pt_root) not in sys.path:
        sys.path.insert(0, str(pt_root))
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

    from lab.slm_loader import is_slm_checkpoint, load_role as load_slm_role

    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if hasattr(blob, "generate") and callable(blob.generate):
        return blob
    if is_slm_checkpoint(blob):
        return load_slm_role(ckpt_path, role=role, device=device, blob=blob)

    if isinstance(blob, dict) and isinstance(blob.get("model"), dict):
        state = _strip_prefix(blob["model"])
        if "tok.weight" in state and "pos.weight" in state and any(k.startswith("blocks.layers.") for k in state):
            from lab.train.loop import load_checkpoint

            dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
            model, arch, dev_loaded, _ = load_checkpoint(ckpt_path, device=dev)
            model.eval()
            return _TinyGPTRunner(model, int(arch["seq_len"]), dev_loaded)

    keys = sorted(blob)[:12] if isinstance(blob, dict) else [type(blob).__name__]
    raise RuntimeError(
        f"unsupported role '{role}' checkpoint {ckpt_path} (keys={keys}); "
        "expected an slm270 .pt with config.model or set LAB_ROLE_LOADER=module:load_role"
    )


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

    def generate(self, prompt: str, *, max_new_tokens: int = 1024, prefill: str | None = None) -> str:
        with self._lock:
            if self._runner is None:
                self._runner = load_pt_role(
                    self.ckpt_path,
                    role=self.role,
                    device=self.device,
                    infer_root=self.infer_root,
                )
            fn = self._runner.generate if hasattr(self._runner, "generate") else self._runner
            if prefill is not None:
                try:
                    params = inspect.signature(fn).parameters
                    if "prefill" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                        return str(fn(prompt, max_new_tokens=max_new_tokens, prefill=prefill))
                except (TypeError, ValueError):
                    pass
                out = str(fn(prompt + prefill, max_new_tokens=max_new_tokens))
                return out if out.startswith(prefill) else prefill + out
            return str(fn(prompt, max_new_tokens=max_new_tokens))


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

    def generate(self, role: str, prompt: str, *, max_new_tokens: int = 1024, prefill: str | None = None) -> str:
        b = self.backend(role)
        if prefill is not None:
            return b.generate(prompt, max_new_tokens=max_new_tokens, prefill=prefill)
        return b.generate(prompt, max_new_tokens=max_new_tokens)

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
