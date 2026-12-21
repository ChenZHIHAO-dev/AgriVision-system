"""Cross-process local GPU lease; the OS releases the lock after a killed worker."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time


@contextmanager
def gpu_lease(path, owner, *, timeout=60.0, receipt=None):
    """Acquire before CUDA initialization. One shared path coordinates all workers.

    The first byte is the OS-lock region; JSON after it records the last owner.
    A stale JSON owner never blocks a new process after the kernel releases it.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT)
    stream = os.fdopen(descriptor, 'r+b', buffering=0)
    acquired = False
    try:
        if os.fstat(descriptor).st_size == 0:
            stream.write(b'\0')
        deadline = time.monotonic() + timeout
        while True:
            stream.seek(0)
            try:
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except (BlockingIOError, OSError):
                if time.monotonic() >= deadline:
                    raise TimeoutError('Shared GPU queue busy; no concurrent CUDA job started')
                time.sleep(min(.1, max(0, deadline - time.monotonic())))
        record = {'owner': owner, 'pid': os.getpid(), 'started_utc': datetime.now(timezone.utc).isoformat(),
                  'lock_path': str(path.resolve()), 'status': 'acquired'}

        def publish(value):
            stream.seek(1)
            stream.write((json.dumps(value, ensure_ascii=False) + '\n').encode())
            stream.truncate()
            if receipt is not None:
                receipt_path = Path(receipt)
                receipt_path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

        publish(record)
        try:
            yield record
        finally:
            publish({**record, 'status': 'released', 'released_utc': datetime.now(timezone.utc).isoformat()})
    finally:
        if acquired:
            stream.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(descriptor, fcntl.LOCK_UN)
        stream.close()
