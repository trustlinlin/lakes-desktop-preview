"""Reentrant thread/process locks shared by CLI writers and the web server."""
from contextlib import contextmanager
from pathlib import Path
import os
import threading
import time

if os.name == "nt":
    import msvcrt
else:
    import fcntl

_GUARD = threading.Lock()
_LOCKS = {}
_LOCAL = threading.local()


def _after_fork():
    global _GUARD, _LOCKS, _LOCAL
    for handle in getattr(_LOCAL, 'owned', {}).values():
        handle.close()
    _GUARD, _LOCKS, _LOCAL = threading.Lock(), {}, threading.local()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _lock_file(handle, blocking):
    if os.name != "nt":
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        return
    while True:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            return
        except OSError as error:
            if error.errno not in (13, 36):
                raise
            if not blocking:
                raise BlockingIOError(f"已有任务正在使用锁：{handle.name}") from error
            time.sleep(0.05)


def _unlock_file(handle):
    if os.name == "nt":
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)



@contextmanager
def process_lock(path, *, blocking=True):
    key = str(Path(path).resolve())
    with _GUARD:
        lock = _LOCKS.setdefault(key, threading.RLock())
    if not lock.acquire(blocking=blocking):
        raise BlockingIOError(f"已有任务正在使用锁：{key}")
    owned = getattr(_LOCAL, 'owned', None)
    if owned is None:
        owned = _LOCAL.owned = {}
    try:
        if key in owned:
            yield
            return
        Path(key).parent.mkdir(parents=True, exist_ok=True)
        with open(key, 'a+') as handle:
            _lock_file(handle, blocking)
            owned[key] = handle
            try:
                yield
            finally:
                del owned[key]
                _unlock_file(handle)
    finally:
        lock.release()
