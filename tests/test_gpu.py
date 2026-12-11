"""GPU mutex: one train job on the box at a time."""

from __future__ import annotations

from pathlib import Path

from lab.gpu import GpuLock


def test_gpu_lock_blocks_second_holder_until_release(tmp_path: Path) -> None:
    lock_file = tmp_path / "gpu.lock"
    a = GpuLock(lock_file)
    b = GpuLock(lock_file)

    assert a.acquire(blocking=False) is True
    assert a.held is True
    assert b.acquire(blocking=False) is False
    assert b.held is False

    a.release()
    assert a.held is False
    assert b.acquire(blocking=False) is True
    b.release()
