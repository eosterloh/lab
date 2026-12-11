from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

from lab.data_cache import default_cache_dir

ROLES = ("thinker", "tooler", "coder")


def _env_path(name: str) -> Path | None:
    raw = os.environ.get(name)
    return Path(raw).expanduser() if raw else None


def default_roles_dir() -> Path:
    return Path(os.environ.get("LAB_ROLES_DIR", "~/pt/roles")).expanduser()


def role_env_vars(role: str) -> tuple[str, str]:
    upper = role.upper()
    return (f"LAB_{upper}_CKPT", f"LAB_{upper}_MODEL")


def resolve_role_ckpt(role: str, explicit: Path | None = None) -> Path:
    """Resolve a role checkpoint: explicit path -> env var -> ~/pt/roles/<role>/best.pt."""
    if explicit is not None:
        return Path(explicit).expanduser()
    for var in role_env_vars(role):
        found = _env_path(var)
        if found is not None:
            return found
    return default_roles_dir() / role / "best.pt"


@dataclass
class LabConfig:
    run_dir: Path
    thinker_ckpt: Path | None = None
    tooler_ckpt: Path | None = None
    coder_ckpt: Path | None = None
    corpus_path: Path | None = None
    data_cache_dir: Path | None = None
    gpu_lock_path: Path | None = None
    subject_checkpoint: str = "subjects/tinytrain-8m"
    tinytrain_root: Path | None = None
    infer_root: Path | None = None
    allow_network: bool = True
    max_rounds: int = 12
    max_tool_calls: int = 10
    max_parse_errors: int = 4
    max_new_tokens: int = 1024
    device: str | None = None
    sandbox_max_bytes: int = 50 * 1024 * 1024
    train_max_hours: float = 3.5
    exec_timeout_s: float = 30.0

    def __post_init__(self) -> None:
        self.run_dir = Path(self.run_dir).expanduser().resolve()
        if self.corpus_path is None:
            self.corpus_path = self.run_dir / "corpus.jsonl"
        else:
            self.corpus_path = Path(self.corpus_path).expanduser().resolve()
        if self.data_cache_dir is None:
            self.data_cache_dir = default_cache_dir()
        else:
            self.data_cache_dir = Path(self.data_cache_dir).expanduser().resolve()
        if self.gpu_lock_path is None:
            self.gpu_lock_path = self.run_dir / "gpu.lock"
        else:
            self.gpu_lock_path = Path(self.gpu_lock_path).expanduser().resolve()
        if self.tinytrain_root is not None:
            self.tinytrain_root = Path(self.tinytrain_root).expanduser().resolve()
        if self.infer_root is not None:
            self.infer_root = Path(self.infer_root).expanduser().resolve()
        for role in ROLES:
            attr = f"{role}_ckpt"
            val = getattr(self, attr)
            if val is not None:
                setattr(self, attr, Path(val).expanduser())

    def role_ckpt(self, role: str) -> Path:
        return resolve_role_ckpt(role, getattr(self, f"{role}_ckpt"))

    @classmethod
    def from_env(cls, run_dir: Path, **overrides: object) -> LabConfig:
        base: dict[str, object] = {
            "run_dir": run_dir,
            "thinker_ckpt": _env_path("LAB_THINKER_CKPT") or _env_path("LAB_THINKER_MODEL"),
            "tooler_ckpt": _env_path("LAB_TOOLER_CKPT") or _env_path("LAB_TOOLER_MODEL"),
            "coder_ckpt": _env_path("LAB_CODER_CKPT") or _env_path("LAB_CODER_MODEL"),
            "corpus_path": _env_path("LAB_CORPUS_PATH"),
            "data_cache_dir": _env_path("LAB_DATA_CACHE") or default_cache_dir(),
            "gpu_lock_path": _env_path("LAB_GPU_LOCK") or Path("/tmp/lab-gpu.lock"),
            "subject_checkpoint": os.environ.get("LAB_SUBJECT_CHECKPOINT", "subjects/tinytrain-8m"),
            "tinytrain_root": _env_path("LAB_TINYTRAIN_ROOT"),
            "infer_root": _env_path("LAB_INFER_ROOT"),
            "allow_network": os.environ.get("LAB_ALLOW_NETWORK", "1") != "0",
            "max_rounds": int(os.environ.get("LAB_MAX_ROUNDS", "12")),
            "max_tool_calls": int(os.environ.get("LAB_MAX_TOOL_CALLS", "10")),
            "device": os.environ.get("LAB_ROLE_DEVICE") or None,
        }
        for k, v in overrides.items():
            if v is not None:
                base[k] = v
        return cls(**base)  # type: ignore[arg-type]

    @property
    def sandbox_dir(self) -> Path:
        return self.run_dir / "sandbox"

    @property
    def packs_dir(self) -> Path:
        return self.run_dir / "packs"

    @property
    def jobs_dir(self) -> Path:
        return self.run_dir / "jobs"

    @property
    def frozen_eval_dir(self) -> Path:
        return self.run_dir / "frozen_eval"

    @property
    def checkpoints_dir(self) -> Path:
        return self.run_dir / "checkpoints"

    @property
    def state_path(self) -> Path:
        return self.run_dir / "state.json"

    @property
    def champion_path(self) -> Path:
        return self.run_dir / "champion.json"
