from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any
import json
import math

MAX_TRAIN_HOURS = 3.5
TRAINERS = frozenset({"lab", "tinytrain"})
LAB_REQUIRED_CONFIG_KEYS = ("lr", "steps", "hidden", "layers", "heads", "seq_len", "batch")
LAB_OPTIONAL_CONFIG_KEYS = ("seed",)
LAB_CONFIG_KEYS = LAB_REQUIRED_CONFIG_KEYS + LAB_OPTIONAL_CONFIG_KEYS
_INT_KEYS = frozenset({"steps", "hidden", "layers", "heads", "seq_len", "batch", "seed"})

BASE_LAB_CONFIG: dict[str, Any] = {
    "lr": 0.001,
    "steps": 64,
    "hidden": 32,
    "layers": 1,
    "heads": 1,
    "seq_len": 32,
    "batch": 8,
}


def config_signature(cfg: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    """Canonical comparable key over the 7 training config fields (ignores seed)."""
    out: list[tuple[str, Any]] = []
    for k in LAB_REQUIRED_CONFIG_KEYS:
        if k in cfg and cfg[k] is not None:
            v = cfg[k]
            out.append((k, round(float(v), 12) if k == "lr" else int(v)))
    return tuple(out)


def _parse_number(key: str, raw: Any) -> tuple[int | float, str | None]:
    """Parse a numeric config value. Coerces numeric strings visibly; rejects everything else."""
    if isinstance(raw, bool) or raw is None:
        raise ValueError(f"config.{key} must be a number, got {raw!r}")
    repaired: str | None = None
    if isinstance(raw, str):
        s = raw.strip()
        if not s or (s.startswith("<") and s.endswith(">")):
            raise ValueError(f"config.{key} is {raw!r}, not a number")
        try:
            num = float(s)
        except ValueError as e:
            raise ValueError(f"config.{key} is {raw!r}, not a number") from e
        repaired = f"coerced {raw!r}"
    elif isinstance(raw, (int, float)):
        num = float(raw)
    else:
        raise ValueError(f"config.{key} must be a number, got {type(raw).__name__}")
    if not math.isfinite(num):
        raise ValueError(f"config.{key} must be finite, got {raw!r}")
    if key in _INT_KEYS:
        if num != int(num):
            raise ValueError(f"config.{key} must be an integer, got {raw!r}")
        val: int | float = int(num)
    else:
        val = float(num)
    if repaired is not None:
        repaired = f"{repaired} -> {val}"
    return val, repaired


def validate_lab_config(raw: Any) -> tuple[dict[str, Any], dict[str, str]]:
    """Strictly validate a complete lab trainer config without silently defaulting any key."""
    if not isinstance(raw, dict) or not raw:
        raise ValueError(
            "config must be a non-empty JSON object with keys: "
            + ", ".join(LAB_REQUIRED_CONFIG_KEYS)
        )
    errors: list[str] = []
    repairs: dict[str, str] = {}
    unknown = sorted(set(raw) - set(LAB_CONFIG_KEYS))
    if unknown:
        errors.append(
            f"unknown config key(s): {', '.join(unknown)} "
            f"(valid: {', '.join(LAB_CONFIG_KEYS)})"
        )
    missing = [k for k in LAB_REQUIRED_CONFIG_KEYS if k not in raw or raw[k] is None]
    if missing:
        errors.append(
            f"missing required config key(s): {', '.join(missing)} "
            f"(must specify all of: {', '.join(LAB_REQUIRED_CONFIG_KEYS)})"
        )

    out: dict[str, Any] = {}
    for key in LAB_CONFIG_KEYS:
        if key not in raw or raw[key] is None:
            continue
        try:
            val, rep = _parse_number(key, raw[key])
        except ValueError as e:
            errors.append(str(e))
            continue
        out[key] = val
        if rep is not None:
            repairs[key] = rep

    if "lr" in out and not (0.0 < float(out["lr"]) <= 1.0):
        errors.append(f"config.lr must be in (0, 1], got {out['lr']}")
    for k in ("steps", "hidden", "layers", "heads", "batch"):
        if k in out and int(out[k]) < 1:
            errors.append(f"config.{k} must be >= 1, got {out[k]}")
    if "seq_len" in out and int(out["seq_len"]) < 2:
        errors.append(f"config.seq_len must be >= 2, got {out['seq_len']}")
    if "hidden" in out and "heads" in out and int(out["heads"]) >= 1:
        if int(out["hidden"]) % int(out["heads"]) != 0:
            errors.append(
                f"config.hidden ({out['hidden']}) must be divisible by config.heads ({out['heads']})"
            )

    if errors:
        raise ValueError("; ".join(errors))
    return out, repairs


def resolve_lab_config(
    raw: Any, parent_config: dict[str, Any] | None = None
) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    """Validate a train config; when parent_config is given, visibly fill omitted keys from it.

    Invalid values (None, bad types, unknown keys, out-of-range) still raise ValueError.
    Returns ``(normalized_config, repairs, inherited)``.
    """
    if parent_config is None:
        cfg, repairs = validate_lab_config(raw)
        return cfg, repairs, {}
    if not isinstance(raw, dict) or not raw:
        raise ValueError(
            "config must be a non-empty JSON object specifying at least one key to change "
            f"(keys: {', '.join(LAB_REQUIRED_CONFIG_KEYS)})"
        )
    merged: dict[str, Any] = dict(raw)
    inherited: dict[str, Any] = {}
    # Only fill keys completely absent from raw; explicit null/bad values stay in merged to fail validation.
    for key in LAB_REQUIRED_CONFIG_KEYS:
        if key not in raw:
            val = parent_config.get(key, BASE_LAB_CONFIG[key])
            merged[key] = val
            inherited[key] = val
    cfg, repairs = validate_lab_config(merged)
    return cfg, repairs, inherited


@dataclass
class Budgets:
    max_hours: float = 0.05
    max_tokens: int | None = None
    max_steps: int | None = None

    def validate(self) -> None:
        if self.max_hours <= 0:
            raise ValueError("budgets.max_hours must be > 0")
        if self.max_hours > MAX_TRAIN_HOURS:
            raise ValueError(f"budgets.max_hours cannot exceed {MAX_TRAIN_HOURS}")


@dataclass
class ArtifactPack:
    hypothesis: str
    trainer: str
    config: dict[str, Any]
    data_manifest: dict[str, Any]
    eval_suite_id: str
    eval_suite_version: int
    parent_checkpoint: str
    budgets: Budgets = field(default_factory=Budgets)
    cycle: int = 0

    def validate(self) -> None:
        if not self.hypothesis.strip():
            raise ValueError("hypothesis is required")
        if self.trainer not in TRAINERS:
            raise ValueError(f"trainer must be one of {sorted(TRAINERS)}")
        if not isinstance(self.config, dict) or not self.config:
            raise ValueError("config must be a non-empty object")
        if not isinstance(self.data_manifest, dict):
            raise ValueError("data_manifest must be an object")
        if not self.eval_suite_id.strip():
            raise ValueError("eval_suite_id is required")
        if not isinstance(self.eval_suite_version, int) or self.eval_suite_version < 0:
            raise ValueError("eval_suite_version must be a non-negative int")
        if not self.parent_checkpoint.strip():
            raise ValueError("parent_checkpoint is required")
        self.budgets.validate()
        if self.trainer == "tinytrain" and not self.config.get("command"):
            raise ValueError("tinytrain packs require config.command (argv list)")
        if self.trainer == "lab":
            normalized, _ = validate_lab_config(self.config)
            self.config = normalized

    def canonical(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "hypothesis": self.hypothesis.strip(),
            "trainer": self.trainer,
            "config": self.config,
            "data_manifest": self.data_manifest,
            "eval_suite_id": self.eval_suite_id,
            "eval_suite_version": self.eval_suite_version,
            "parent_checkpoint": self.parent_checkpoint,
            "budgets": asdict(self.budgets),
        }
        if self.cycle:
            out["cycle"] = int(self.cycle)
        return out

    def digest(self) -> str:
        blob = json.dumps(self.canonical(), sort_keys=True, separators=(",", ":"))
        return sha256(blob.encode()).hexdigest()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArtifactPack:
        raw = dict(data)
        budgets = raw.pop("budgets", {}) or {}
        cycle = int(raw.pop("cycle", 0) or 0)
        extra = set(raw) - {
            "hypothesis",
            "trainer",
            "config",
            "data_manifest",
            "eval_suite_id",
            "eval_suite_version",
            "parent_checkpoint",
        }
        if extra:
            raise ValueError(f"unknown pack fields: {sorted(extra)}")
        pack = cls(
            hypothesis=str(raw.get("hypothesis", "")),
            trainer=str(raw.get("trainer", "")),
            config=raw.get("config") or {},
            data_manifest=raw.get("data_manifest") or {},
            eval_suite_id=str(raw.get("eval_suite_id", "")),
            eval_suite_version=int(raw.get("eval_suite_version", -1)),
            parent_checkpoint=str(raw.get("parent_checkpoint", "")),
            budgets=Budgets(
                max_hours=float(budgets.get("max_hours", 0.05)),
                max_tokens=budgets.get("max_tokens"),
                max_steps=budgets.get("max_steps"),
            ),
            cycle=cycle,
        )
        pack.validate()
        return pack


class PackStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, pack: ArtifactPack) -> str:
        digest = pack.digest()
        dest = self.root / digest
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / "pack.json"
        path.write_text(json.dumps(pack.canonical(), indent=2, sort_keys=True), encoding="utf-8")
        return digest

    def load(self, digest: str) -> ArtifactPack:
        path = self.root / digest / "pack.json"
        if not path.is_file():
            raise FileNotFoundError(digest)
        return ArtifactPack.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def exists(self, digest: str) -> bool:
        return (self.root / digest / "pack.json").is_file()
