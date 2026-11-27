"""Replaying agent traces on the engine: closed-loop trajectories, accounted per call.

A trace (``bench/trace.py``) holds trajectories: model calls on one growing context,
with the time the agent spent outside the engine (running a tool) after each call.
Replay keeps ``agents`` trajectories in flight. A trajectory submits its first call at
the start; when call k's last token is read back, call k+1 is submitted
``gap_after_s x gap_scale`` seconds later; when a trajectory ends, the next one not yet
started begins at once, until every selected trajectory has run.

Each call is the trace's prompt with ``max_new_tokens`` equal to the trace's output
length and no stop tokens: the engine generates greedily an output of the recorded
length, and the next prompt comes from the trace, not from what the engine wrote. The
blocks holding the engine's own output therefore cannot serve the next prompt past the
first token where the two outputs differ; ``reusable_tokens`` is what could be served
given the engine's actual output, and ``replay_bound_tokens`` what that loses against
the recorded output (both exact, from the token ids).

Per call: the prefix-cache hit at first admission (the scheduler's admission log),
the prefill tokens computed (split into first admission and readmissions after
preemption, attributed from each step's prefill rows), time to admission, first and
last token, and the gap before it with the tokens other requests wrote into the pool
during it (``gap_work_tokens``; over the pool size, the gap's turnover). On the
speculative path, every proposal is counted under the label of the output position it
was proposed for (``bench/trace_labels.py`` on the engine's own output).
"""

from __future__ import annotations

import collections
import hashlib
import heapq
import statistics
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import torch

from bench.profile_hooks import step_label
from bench.trace import LABELS, Trajectory, common_prefix_len
from miniserve.engine.request import SamplingParams

# Labels whose acceptance is reported; ``past_end`` positions are excluded (TD: past the end
# of the agent's own output, a fixed-length replay still decodes).
ALPHA_LABELS = tuple(lab for lab in LABELS if lab != "past_end")


@dataclass
class TraceWorkload:
    trajectories: list[Trajectory]
    agents: int
    gap_scale: float
    sha256: str | None = None

    @property
    def calls(self) -> int:
        return sum(len(t.calls) for t in self.trajectories)

    @property
    def prompt_tokens(self) -> int:
        return sum(len(c.prompt_ids) for t in self.trajectories for c in t.calls)

    @property
    def mean_prompt(self) -> float:
        """C: the mean prompt length over all calls."""
        return self.prompt_tokens / self.calls


def max_context(t: Trajectory) -> int:
    """The largest prompt + output of the trajectory's calls: what one request must fit in."""
    return max(len(c.prompt_ids) + len(c.output_ids) for c in t.calls)


def select_trajectories(
    trajs: Sequence[Trajectory], seed: int, count: int | None, warmup: int, max_ctx: int | None = None
) -> tuple[list[Trajectory], list[Trajectory]]:
    """(measured, warm-up): the trajectories that fit ``max_ctx``, ordered by
    ``sha256(seed|name)``; the first ``count`` (all if None) are measured, the next
    ``warmup`` warm up, wrapping around to the start when there are not enough."""
    pool = [t for t in trajs if max_ctx is None or max_context(t) <= max_ctx]
    if not pool:
        raise ValueError(f"no trajectory fits a context of {max_ctx} tokens")
    pool.sort(key=lambda t: hashlib.sha256(f"{seed}|{t.trajectory}".encode()).hexdigest())
    n = len(pool) if count is None else count
    if n > len(pool):
        raise ValueError(f"{n} trajectories asked for, {len(pool)} fit")
    warm = [pool[(n + i) % len(pool)] for i in range(warmup)]
    return pool[:n], warm


def floor_to(x: int, b: int) -> int:
    return x // b * b


def reusable(prompt: Sequence[int], prev_prompt: Sequence[int], prev_out: Sequence[int], block_size: int) -> int:
    """Tokens of ``prompt`` the previous call can serve from the prefix cache at most: the full
    blocks of its common prefix with what the previous call left in the cache (its prompt and
    output but the last output token, which was sampled and never had KV), and never the
    prompt's last token (acquire matches ``seq_len - 1`` tokens)."""
    if not prev_prompt:
        return 0
    left = list(prev_prompt) + list(prev_out[:-1])
    return floor_to(min(common_prefix_len(prompt, left), len(prompt) - 1), block_size)


@dataclass
class _InFlight:
    traj: int
    k: int
    req: object
    t_submit: float
    gap_s: float | None
    gap_work: int | None
    cached: int | None = None
    t_admit: float | None = None
    admissions: int = 0
    computed_first: int = 0
    computed_readmit: int = 0
    times: list[float] = field(default_factory=list)
    req_output: list[int] = field(default_factory=list)  # the engine's output, once finished


@dataclass
class TraceRun:
    calls: list[dict]  # one per call, in completion order
    spec: list[dict]  # per (trajectory, label): proposed, accepted, tokens (speculative path only)
    evictions: int
    evicted_blocks: int


def run_trace(eng, tw: TraceWorkload, res, account: Callable, tokenizer=None, window=None,
              nvtx_detail: bool = False) -> TraceRun:
    """Replay ``tw`` on ``eng``; fills ``res`` (offline.py's RunResult: per-call TTFT and
    end-to-end time, ITL, step counters through ``account(res, batch, t_step)``) and
    returns the per-call records. ``tokenizer`` is needed on the speculative path only.

    Each step is an NVTX range ``step`` followed by a mark with its phase and batch size
    (``bench.profile_hooks.step_label``). With ``window`` (``bench.profile_hooks.Window``) the
    replay stops when the window closes: calls still in flight are left out of the records."""
    sched = eng.scheduler
    alloc = eng.runner.allocator
    bs, pool_tokens = alloc.block_size, alloc.num_blocks * alloc.block_size
    tree = getattr(eng.runner.kv, "tree", None)
    ev0 = (tree.num_evictions, tree.num_evicted_blocks) if tree is not None else (0, 0)
    sched.admissions = []
    rounds: dict[int, list[tuple[int, int, int]]] | None = None
    if hasattr(eng, "round_hook"):
        if tokenizer is None:
            raise ValueError("the speculative path needs a tokenizer to label proposals")
        rounds = collections.defaultdict(list)
        eng.round_hook = lambda req, start, n, acc, kept: rounds[req.rid].append((start, n, acc))

    trajs = tw.trajectories
    heap: list[tuple[float, int, int, int, float | None, int | None]] = []  # (t, seq, traj, k, gap, work0)
    seq = 0
    for i in range(min(tw.agents, len(trajs))):
        heap.append((0.0, seq, i, 0, None, None))
        seq += 1
    next_traj = len(heap)
    cum = 0  # tokens written into the pool: computed prefill + read-back output
    flight: dict[int, _InFlight] = {}
    prev_out: dict[int, list[int]] = {}  # trajectory -> the engine's output of its last finished call
    records: list[dict] = []
    finished: list[_InFlight] = []
    nvtx = torch.cuda.nvtx
    t0 = time.perf_counter()
    try:
        while heap or eng.has_unfinished:
            now = time.perf_counter() - t0
            if window is not None and window.tick(now):
                break
            while heap and heap[0][0] <= now:
                t_sched, _, ti, k, gap, work0 = heapq.heappop(heap)
                call = trajs[ti].calls[k]
                req = eng.add_request(call.prompt_ids, SamplingParams(len(call.output_ids)))
                flight[req.rid] = _InFlight(ti, k, req, t_sched, gap, None if work0 is None else cum - work0)
            if not eng.has_unfinished:
                wake = heap[0][0] if window is None else min(heap[0][0], window.next_edge)
                time.sleep(max(0.0, wake - (time.perf_counter() - t0)))
                continue
            n_adm = len(sched.admissions)
            t_before = time.perf_counter() - t0
            nvtx.range_push("step")
            t_step = time.perf_counter()
            batch = eng.step()
            t_step = time.perf_counter() - t_step
            nvtx.range_pop()
            if batch is not None:
                nvtx.mark(step_label(batch, sched, nvtx_detail))
            t = time.perf_counter() - t0
            for rid, _, cached, npre, _ in sched.admissions[n_adm:]:
                st = flight[rid]
                st.admissions += 1
                if npre == 0:
                    st.cached, st.t_admit = cached, t_before
            if batch is None:
                continue
            account(res, batch, t_step)
            for i in range(batch.num_decode, len(batch.requests)):
                r, n = batch.requests[i], batch.extend_lens[i]
                st = flight[r.rid]
                if r.num_preemptions == 0:
                    st.computed_first += n
                else:
                    st.computed_readmit += n
                cum += n
            for r in batch.requests:
                st = flight[r.rid]
                ready = len(r.ready_ids)
                cum += max(0, ready - len(st.times))
                while ready > len(st.times):
                    st.times.append(t)
            for r in batch.requests:
                st = flight.get(r.rid)
                if st is None or len(st.times) < len(trajs[st.traj].calls[st.k].output_ids):
                    continue
                del flight[r.rid]
                finished.append(st)
                calls = trajs[st.traj].calls
                if st.k + 1 < len(calls):
                    gap = (calls[st.k].gap_after_s or 0.0) * tw.gap_scale
                    heapq.heappush(heap, (st.times[-1] + gap, seq, st.traj, st.k + 1, gap, cum))
                    seq += 1
                elif next_traj < len(trajs):
                    heapq.heappush(heap, (st.times[-1], seq, next_traj, 0, None, None))
                    seq += 1
                    next_traj += 1
                st.req_output = list(r.output_ids)
    finally:
        sched.admissions = None
        if rounds is not None:
            eng.round_hook = None
        if window is not None:
            window.finish()

    for st in sorted(finished, key=lambda s: s.times[-1]):
        records.append(_call_record(st, trajs, prev_out, bs, pool_tokens))
        prev_out[st.traj] = st.req_output
    for st in finished:
        res.ttft.append(st.times[0] - st.t_submit)
        res.e2e.append(st.times[-1] - st.t_submit)
        res.itl += [b - a for a, b in zip(st.times, st.times[1:])]
    res.output_tokens = sum(len(st.times) for st in finished)
    res.span_s = max((st.times[-1] for st in finished), default=0.0)
    res.wall_s = time.perf_counter() - t0
    spec = _label_acceptance(finished, trajs, rounds, tokenizer) if rounds is not None else []
    ev1 = (tree.num_evictions, tree.num_evicted_blocks) if tree is not None else (0, 0)
    return TraceRun(records, spec, ev1[0] - ev0[0], ev1[1] - ev0[1])


def _call_record(st: _InFlight, trajs, prev_out: dict[int, list[int]], bs: int, pool_tokens: int) -> dict:
    t = trajs[st.traj]
    call = t.calls[st.k]
    prompt = call.prompt_ids
    prev = t.calls[st.k - 1] if st.k else None
    reuse = reusable(prompt, prev.prompt_ids, prev_out[st.traj], bs) if prev else 0
    ideal = reusable(prompt, prev.prompt_ids, prev.output_ids, bs) if prev else 0
    new = len(prompt) - call.common_prefix_with_prev
    computed = st.computed_first + st.computed_readmit
    cached = st.cached or 0
    return dict(
        trajectory=t.trajectory,
        task_class=t.task_class or "",
        k=st.k,
        kind=call.kind,
        prompt_len=len(prompt),
        new_tokens=new,
        output_tokens=len(st.times),
        cached_tokens=cached,
        reusable_tokens=reuse,
        replay_bound_tokens=ideal - reuse,
        survival=round(min(cached, reuse) / reuse, 4) if reuse else "",
        served=round(cached / len(prompt), 4),
        computed_prefill_tokens=computed,
        recompute_first=st.computed_first,
        recompute_readmit=st.computed_readmit,
        recompute=round(computed / new, 4) if new else "",
        preemptions=st.req.num_preemptions,
        admissions=st.admissions,
        admit_wait_ms=round((st.t_admit - st.t_submit) * 1e3, 2),
        ttft_ms=round((st.times[0] - st.t_submit) * 1e3, 2),
        e2e_ms=round((st.times[-1] - st.t_submit) * 1e3, 2),
        gap_s="" if st.gap_s is None else round(st.gap_s, 3),
        gap_work_tokens="" if st.gap_work is None else st.gap_work,
        gap_turnover="" if st.gap_work is None else round(st.gap_work / pool_tokens, 4),
    )


def _label_acceptance(finished: list[_InFlight], trajs, rounds, tokenizer) -> list[dict]:
    """Proposals and acceptances per (trajectory, label) of the proposed output position."""
    from bench.trace_labels import byte_pieces, final_labels, label_tokens

    counts: dict[tuple[str, str], list[int]] = collections.defaultdict(lambda: [0, 0, 0])
    for st in finished:
        out = st.req_output
        prompt = trajs[st.traj].calls[st.k].prompt_ids
        regions, copied = label_tokens(
            out, byte_pieces(tokenizer, out), prompt_ids=prompt, prompt_pieces=byte_pieces(tokenizer, prompt)
        )
        labels = final_labels(regions, copied)
        name = trajs[st.traj].trajectory
        for lab in labels:
            counts[(name, lab)][2] += 1
        for start, n, acc in rounds.get(st.req.rid, ()):
            for j in range(n):
                pos = start + j
                if pos >= len(labels):
                    break
                c = counts[(name, labels[pos])]
                c[0] += 1
                c[1] += j < acc
    return [
        dict(trajectory=name, label=lab, proposed=p, accepted=a, tokens=n)
        for (name, lab), (p, a, n) in sorted(counts.items())
    ]


def summarize(tw: TraceWorkload, tr: TraceRun, pool_tokens: int) -> dict:
    """The trace columns of the aggregate row."""

    def p50(key, rows):
        xs = [r[key] for r in rows if r[key] != ""]
        return round(statistics.median(xs), 4) if xs else ""

    later = [r for r in tr.calls if r["k"] > 0]
    surv = [r["survival"] for r in later if r["survival"] != ""]
    out = dict(
        trace_sha256=(tw.sha256 or "")[:16],
        trajectories=len(tw.trajectories),
        agents=tw.agents,
        gap_scale=tw.gap_scale,
        calls=len(tr.calls),
        C=round(tw.mean_prompt, 1),
        rho=round(tw.agents * tw.mean_prompt / pool_tokens, 3),
        survival_p50=round(statistics.median(surv), 4) if surv else "",
        chain_cut_frac=round(sum(s < 0.5 for s in surv) / len(surv), 4) if surv else "",
        served_p50=p50("served", later),
        recompute_p50=p50("recompute", tr.calls),
        gap_turnover_p50=p50("gap_turnover", later),
        evictions=tr.evictions,
        evicted_blocks=tr.evicted_blocks,
    )
    if tr.spec:
        for lab in ALPHA_LABELS:
            p = sum(r["proposed"] for r in tr.spec if r["label"] == lab)
            a = sum(r["accepted"] for r in tr.spec if r["label"] == lab)
            out[f"alpha_{lab}"] = round(a / p, 4) if p else ""
    return out
