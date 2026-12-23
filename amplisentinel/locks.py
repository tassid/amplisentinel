"""Locks between processes: one command at a time per run, one watcher per workspace.

The operating system releases a lock when its process ends, also after a crash,
so an old lock file never blocks anything.
"""

from __future__ import annotations

import functools
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO
from urllib.parse import quote

WAIT_SECONDS = 1.0


def _take(fh: BinaryIO) -> bool:
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError):
        return False
    return True


def _give_back(fh: BinaryIO) -> None:
    if os.name == "nt":
        import msvcrt

        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


@contextmanager
def try_lock(path: Path, wait: float = 0.0) -> Iterator[bool]:
    """Yield True when the lock was free and is now held, False when somebody else holds it.

    `wait` is how many seconds to keep trying. Looking whether a lock is free
    holds it for an instant, so commands that need it try for a moment.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + wait
    with path.open("a+b") as fh:
        while not _take(fh):
            if time.monotonic() >= deadline:
                yield False
                return
            time.sleep(0.05)
        try:
            yield True
        finally:
            _give_back(fh)


def run_lock_path(ws, run: str) -> Path:
    return ws.home / "locks" / f"{quote(run, safe='')}.lock"


def one_command_per_run(refused: type[Exception]) -> Callable:
    """Refuse `fn(ws, run, ...)` while another command works on the same run."""

    def wrap(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def inner(ws, run, *args, **kwargs):
            if run not in ws.runs():
                return fn(ws, run, *args, **kwargs)  # refuses the unknown run itself
            with try_lock(run_lock_path(ws, run), WAIT_SECONDS) as free:
                if not free:
                    raise refused(f"{run} está em uso por outro comando do AmpliSentinel")
                return fn(ws, run, *args, **kwargs)

        return inner

    return wrap
