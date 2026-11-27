"""Profiling aids for bench/offline.py: a timed capture window and NVTX ranges around host work.

Window (``--profile-window A:B``). An NVTX range ``window`` opens A seconds after the measured
run starts and closes at B; the run then ends, whatever is still in flight. A profiler told to
capture that range (``nsys --capture-range=nvtx --nvtx-capture=window``, ``ncu --nvtx
--nvtx-include window/``) records B - A seconds of a run that would otherwise last as long as
its longest trajectory (half an hour for some agent cells), and the process exits soon after.
The rows of such a run describe only what completed before B; they document the profiled run
and are not measurements.

Detail (``--nvtx-detail``). Ranges ``schedule`` (the scheduler's whole call), ``preempt`` (one
preemption: release and requeue) and ``evict`` (a KV reservation that has to evict from the
prefix cache) are pushed around the engine's own methods, and the step mark carries the number
of requests left waiting (``decode 4 w12``). The wrappers call the methods unchanged, on the
instance only: the engine's code and its outputs are the same with and without them.
"""

from __future__ import annotations

import functools
from typing import Callable

import torch


def parse_window(text: str) -> tuple[float, float]:
    """``"A:B"`` -> (A, B) in seconds, 0 <= A < B."""
    try:
        a, b = (float(x) for x in text.split(":"))
    except ValueError:
        raise ValueError(f"a window is A:B in seconds, got {text!r}") from None
    if not 0 <= a < b:
        raise ValueError(f"a window needs 0 <= A < B, got {text!r}")
    return a, b


class Window:
    """The ``window`` range from A to B seconds of run time. ``tick(t)`` at every turn of the run
    loop opens and closes it and says when the run must stop; ``next_edge`` bounds an idle sleep
    so that the range opens and closes on time even while the engine has nothing to do."""

    def __init__(self, a: float, b: float, nvtx=None):
        self.a, self.b = a, b
        self.nvtx = nvtx if nvtx is not None else torch.cuda.nvtx
        self.opened = self.closed = False

    def tick(self, t: float) -> bool:
        if not self.opened and t >= self.a:
            self.nvtx.range_push("window")
            self.opened = True
        if self.opened and not self.closed and t >= self.b:
            self.nvtx.range_pop()
            self.closed = True
        return self.closed

    @property
    def next_edge(self) -> float:
        return self.b if self.opened else self.a

    def finish(self) -> None:
        """Close the range if the run ended inside it."""
        if self.opened and not self.closed:
            self.nvtx.range_pop()
            self.closed = True


def step_label(batch, sched, detail: bool) -> str:
    """The text of the mark after a step: phase and batch size, and with ``detail`` the
    requests left waiting (``w`` + count)."""
    label = f"{batch.phase.value} {len(batch.requests)}"
    return f"{label} w{len(sched.waiting)}" if detail else label


def _ranged(fn: Callable, name: str, nvtx, when: Callable[..., bool] | None = None) -> Callable:
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if when is not None and not when(*args, **kwargs):
            return fn(*args, **kwargs)
        nvtx.range_push(name)
        try:
            return fn(*args, **kwargs)
        finally:
            nvtx.range_pop()

    return wrapper


def instrument(eng, nvtx=None) -> Callable[[], None]:
    """Push ``schedule`` / ``preempt`` / ``evict`` ranges around the engine's methods (on the
    instances, not the classes). Returns the function that removes them."""
    nvtx = nvtx if nvtx is not None else torch.cuda.nvtx
    sched, kv = eng.scheduler, eng.runner.kv
    undo: list[tuple[object, str]] = []

    def wrap(obj, attr, name, when=None):
        setattr(obj, attr, _ranged(getattr(obj, attr), name, nvtx, when))
        undo.append((obj, attr))

    wrap(sched, "schedule", "schedule")
    wrap(sched, "_preempt", "preempt")
    if kv is not None:
        # reserve() evicts only when the free blocks fall short and a prefix cache exists; the
        # range marks exactly those calls (the tree is looked up per call: switching the cache
        # off and on replaces it).
        wrap(kv, "reserve", "evict", when=lambda n: kv.tree is not None and n > kv.allocator.num_free)

    def remove() -> None:
        for obj, attr in reversed(undo):
            delattr(obj, attr)  # the instance attribute goes; the class method shows again

    return remove
