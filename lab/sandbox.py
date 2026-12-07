from __future__ import annotations

from pathlib import Path
import os
import re
import site
import subprocess
import sys
from typing import Any

from lab.config import LabConfig

FORBIDDEN_PREFIXES = ("/", "~")
FORBIDDEN_COMMANDS = frozenset({"rm", "sudo", "chmod", "chown", "mkfs"})
PASSTHROUGH_ENV = ("LAB_TRAIN_DEVICE", "CUDA_VISIBLE_DEVICES")
REPO_ROOT = Path(__file__).resolve().parents[1]
GREP_MAX_FILE_BYTES = 2 * 1024 * 1024


def _decode(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


def dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _pythonpath() -> str:
    parts = [str(REPO_ROOT)]
    if not os.environ.get("VIRTUAL_ENV"):
        try:
            user_site = site.getusersitepackages()
            if user_site and Path(user_site).is_dir() and user_site not in parts:
                parts.append(user_site)
        except Exception:
            pass
    return os.pathsep.join(parts)


class Sandbox:
    def __init__(self, cfg: LabConfig) -> None:
        self.cfg = cfg
        self.root = cfg.sandbox_dir
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve(self, rel: str) -> Path:
        if not rel or rel.startswith(FORBIDDEN_PREFIXES) or ".." in Path(rel).parts:
            raise ValueError("path must be a relative sandbox path")
        path = (self.root / rel).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError("path escapes sandbox")
        return path

    def list_files(self, rel: str = ".") -> list[str]:
        path = self.resolve(rel) if rel not in {".", ""} else self.root
        if not path.exists():
            return []
        return [str(p.relative_to(self.root)) for p in sorted(path.rglob("*")) if p.is_file()]

    def read_file(self, rel: str, max_bytes: int = 32_000) -> str:
        path = self.resolve(rel)
        if not path.is_file():
            raise FileNotFoundError(rel)
        return path.read_bytes()[:max_bytes].decode("utf-8", errors="replace")

    def write_file(self, rel: str, content: str) -> str:
        encoded = content.encode("utf-8")
        projected = dir_size(self.root) + len(encoded)
        dest = self.resolve(rel)
        if dest.is_file():
            projected -= dest.stat().st_size
        if projected > self.cfg.sandbox_max_bytes:
            raise ValueError("sandbox disk cap exceeded")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
        return str(dest.relative_to(self.root))

    def grep_files(self, pattern: str, rel: str = ".", max_hits: int = 50) -> list[dict[str, Any]]:
        rx = re.compile(pattern)
        hits: list[dict[str, Any]] = []
        for name in self.list_files(rel or "."):
            if len(hits) >= max_hits:
                break
            fpath = self.root / name
            try:
                if fpath.stat().st_size > GREP_MAX_FILE_BYTES:
                    continue
                data = fpath.read_bytes()
            except OSError:
                continue
            if b"\x00" in data[:8192]:
                continue
            for lineno, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), start=1):
                if rx.search(line):
                    hits.append({"path": name, "line": lineno, "text": line[:200]})
                    if len(hits) >= max_hits:
                        break
        return hits

    def _timeout(self, timeout_s: float | None) -> float:
        cap = float(os.environ.get("LAB_EXEC_MAX_TIMEOUT_S", "300"))
        if timeout_s is None:
            return min(float(self.cfg.exec_timeout_s), cap)
        return max(0.01, min(float(timeout_s), cap))

    def _env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(self.root),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
        }
        for key in PASSTHROUGH_ENV:
            val = os.environ.get(key)
            if val:
                env[key] = val
        if extra:
            env.update(extra)
        return env

    def _run(self, argv: list[str], env: dict[str, str], timeout_s: float) -> dict[str, Any]:
        try:
            proc = subprocess.run(
                argv,
                cwd=self.root,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as e:
            return {
                "returncode": -1,
                "stdout": _decode(e.stdout)[:32_000],
                "stderr": f"timeout after {timeout_s:g}s",
                "timed_out": True,
            }
        return {
            "returncode": proc.returncode,
            "stdout": (proc.stdout or "")[:32_000],
            "stderr": (proc.stderr or "")[:32_000],
        }

    def exec(self, argv: list[str], timeout_s: float | None = None) -> dict[str, Any]:
        if not argv or not isinstance(argv, list) or not all(isinstance(x, str) for x in argv):
            raise ValueError("argv must be a list of strings")
        if argv[0] in FORBIDDEN_COMMANDS:
            raise ValueError(f"command not allowed: {argv[0]}")
        return self._run(argv, self._env(), self._timeout(timeout_s))

    def run_python(
        self,
        rel_path: str,
        args: list[str] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        path = self.resolve(rel_path)
        if not path.is_file():
            raise FileNotFoundError(rel_path)
        args = list(args or [])
        if not all(isinstance(x, str) for x in args):
            raise ValueError("args must be a list of strings")
        env = self._env(
            {
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": _pythonpath(),
                "LAB_RUN_DIR": str(self.cfg.run_dir),
            }
        )
        out = self._run([sys.executable, str(path), *args], env, self._timeout(timeout_s))
        out["path"] = str(path.relative_to(self.root))
        return out

    def write_and_run(
        self,
        rel_path: str,
        content: str,
        args: list[str] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        rel = self.write_file(rel_path, content)
        return self.run_python(rel, args, timeout_s=timeout_s)
