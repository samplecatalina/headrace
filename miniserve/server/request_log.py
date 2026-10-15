"""A per-request log: one JSON line for every request that ends, in the order they end.

It records what a trace of the workload needs and what only the server sees:
the exact prompt and output token ids (the output cut at the token that
completed a stop string), when the request arrived, produced its first token
and finished (monotonic seconds, plus the wall-clock arrival), how many prompt
tokens the prefix cache supplied when its first token was produced, how often
it was preempted, the seed the engine sampled it with, and how it ended.

Lines are serialized and appended by one writer thread, so the event loop
never waits on the disk. ``close`` writes what is queued and closes the file.
"""

from __future__ import annotations

import json
import queue
import threading
from pathlib import Path

_CLOSE = object()


class RequestLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "a", buffering=1)
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._run, name="request-log", daemon=True)
        self._thread.start()
        self.written = 0

    def write(self, record: dict) -> None:
        """Queue one record (a copy is taken, so the caller may keep using the dict)."""
        self._queue.put(dict(record))

    def _run(self) -> None:
        while (rec := self._queue.get()) is not _CLOSE:
            self._file.write(json.dumps(rec, separators=(",", ":")) + "\n")
            self.written += 1
        self._file.close()

    def close(self) -> None:
        if self._thread.is_alive():
            self._queue.put(_CLOSE)
            self._thread.join()
