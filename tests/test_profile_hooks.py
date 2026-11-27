"""Profiling aids (bench/profile_hooks.py) on the CPU toy engine: no GPU, no model.

The NVTX module is replaced by a recorder, so the tests see every range and mark the harness
emits and check that they nest; the engine's outputs are compared with and without the
wrappers.
"""

from __future__ import annotations

import time

import pytest
import torch
from test_engine import _assert_no_leak, _toy_engine
from test_trace_replay import make_traj, replay

from bench.offline import RunResult, Workload, run
from bench.profile_hooks import Window, instrument, parse_window
from bench.trace_replay import TraceWorkload, run_trace


class Recorder:
    """Stands in for torch.cuda.nvtx: a log of ("push", name) / ("pop",) / ("mark", text)."""

    def __init__(self):
        self.log: list[tuple] = []
        self.depth = 0

    def range_push(self, name):
        self.log.append(("push", name))
        self.depth += 1

    def range_pop(self):
        assert self.depth > 0, "pop without a push"
        self.log.append(("pop",))
        self.depth -= 1

    def mark(self, text):
        self.log.append(("mark", text))

    def ranges(self) -> list[str]:
        return [e[1] for e in self.log if e[0] == "push"]

    def marks(self) -> list[str]:
        return [e[1] for e in self.log if e[0] == "mark"]


@pytest.fixture
def nvtx(monkeypatch):
    rec = Recorder()
    monkeypatch.setattr(torch.cuda, "nvtx", rec)
    return rec


def test_parse_window():
    assert parse_window("180:240") == (180.0, 240.0)
    assert parse_window("0:0.5") == (0.0, 0.5)
    for bad in ("240:180", "5", "a:b", "-1:3", "3:3"):
        with pytest.raises(ValueError):
            parse_window(bad)


def test_window_opens_and_closes_once():
    rec = Recorder()
    w = Window(1.0, 2.0, rec)
    assert w.next_edge == 1.0 and not w.tick(0.5) and rec.log == []
    assert not w.tick(1.0) and rec.log == [("push", "window")] and w.next_edge == 2.0
    assert not w.tick(1.9)
    assert w.tick(2.0) and rec.log == [("push", "window"), ("pop",)]
    assert w.tick(3.0) and len(rec.log) == 2  # closed stays closed
    w.finish()
    assert len(rec.log) == 2 and rec.depth == 0
    late = Window(0.0, 10.0, rec)
    late.tick(0.0)
    late.finish()  # the run ended inside the window: the range is closed
    assert rec.depth == 0 and late.closed


def pressure_trajs():
    sufs = [[7] * 6, [9] * 5]
    return [make_traj(f"t{i}", [i + 1] * 12, [[5 + i] * 8, [6] * 8, [8] * 6], sufs) for i in range(4)]


@pytest.mark.parametrize("overlap", [True, False])
def test_instrument_marks_host_work_and_changes_nothing(nvtx, overlap):
    """Under KV pressure (preemption and eviction happen): with the wrappers the calls produce
    the same records (all but timing), the ranges are those of the wrapped methods and nest,
    and removing them leaves no instance attribute behind."""

    def records(eng):
        _, tr = replay(eng, pressure_trajs(), agents=3)
        drop = {"admit_wait_ms", "ttft_ms", "e2e_ms", "gap_s"}
        return sorted((tuple((k, v) for k, v in r.items() if k not in drop) for r in tr.calls))

    kw = dict(max_running=8, max_prefill_tokens=64, overlap=overlap)
    plain = _toy_engine(12, 4, **kw)
    want = records(plain)
    assert set(nvtx.ranges()) == {"step"}

    nvtx.log.clear()
    eng = _toy_engine(12, 4, **kw)
    remove = instrument(eng, nvtx)
    got = records(eng)
    assert got == want
    assert eng.scheduler.num_preemptions == plain.scheduler.num_preemptions > 0
    names = set(nvtx.ranges())
    assert {"step", "schedule", "preempt", "evict"} <= names, names
    assert names <= {"step", "schedule", "preempt", "evict"}
    assert nvtx.depth == 0
    # every schedule call is inside a step; preempt inside schedule (the decode path) or a step
    stack = []
    for e in nvtx.log:
        if e[0] == "push":
            if e[1] in ("schedule", "evict", "preempt"):
                assert stack and stack[0] == "step", (e, stack)
            stack.append(e[1])
        elif e[0] == "pop":
            stack.pop()
    marks = nvtx.marks()
    assert marks and all(m.split()[0] in ("prefill", "decode", "mixed") for m in marks)
    assert all(len(m.split()) == 2 for m in marks)  # the waiting count needs nvtx_detail

    remove()
    for obj, attr in ((eng.scheduler, "schedule"), (eng.scheduler, "_preempt"), (eng.runner.kv, "reserve")):
        assert attr not in vars(obj)
    _assert_no_leak(eng)


def test_detail_marks_carry_the_waiting_count(nvtx):
    eng = _toy_engine(12, 4, max_running=2, max_prefill_tokens=64)
    run_trace(eng, TraceWorkload(pressure_trajs(), 3, 0.0), RunResult(0.0), lambda *a: None, nvtx_detail=True)
    marks = nvtx.marks()
    assert marks and all(m.split()[2].startswith("w") for m in marks)
    assert any(int(m.split()[2][1:]) > 0 for m in marks), "3 agents, 2 running: someone waits"


def test_window_ends_the_replay(nvtx):
    """Gaps of 50 ms keep the replay going for at least 0.2 s; a window of 0.02-0.08 s cuts it:
    the range opens and closes once, and only calls finished by then are recorded."""
    trajs = [make_traj(f"g{i}", [i + 1] * 10, [[5] * 4] * 5, [[7] * 3] * 4, gap=0.05) for i in range(2)]
    eng = _toy_engine(256, 4, max_running=8)
    w = Window(0.02, 0.08, nvtx)
    t0 = time.perf_counter()
    res = RunResult(0.0)
    tr = run_trace(eng, TraceWorkload(trajs, 2, 1.0), res, lambda *a: None, window=w)
    assert time.perf_counter() - t0 < 0.2
    assert w.closed and nvtx.depth == 0
    assert nvtx.ranges().count("window") == 1
    assert 0 < len(tr.calls) < 10
    assert all(r["output_tokens"] == 4 for r in tr.calls)
    assert res.output_tokens == 4 * len(tr.calls)


def test_window_ends_an_open_loop_run(nvtx):
    """offline.run: requests arriving over 1 s, a window ending at 0.05 s: the run stops there and
    the latencies cover only requests that got a token."""
    n = 20
    w = Workload([[3] * 8] * n, [4] * n, [i * 0.05 for i in range(n)], [False] * n)
    eng = _toy_engine(256, 4, max_running=8)
    win = Window(0.0, 0.05, nvtx)
    res = run(eng, w, win)
    assert win.closed and nvtx.depth == 0
    assert 0 < len(res.ttft) < n and res.output_tokens <= 4 * len(res.ttft)
    # without a window the same workload runs to the end and every request is complete
    res = run(_toy_engine(256, 4, max_running=8), Workload([[3] * 8] * 4, [4] * 4, [0.0] * 4, [False] * 4))
    assert len(res.ttft) == 4 and res.output_tokens == 16
