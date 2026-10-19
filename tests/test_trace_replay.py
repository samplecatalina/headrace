"""Trace replay (bench/trace_replay.py) on the CPU toy engine: no GPU, no model.

The toy engine is the real scheduler, KV cache and model runner over a toy model
(``test_engine._toy_engine``); trajectories are synthetic, with token ids in the
toy vocabulary.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from test_engine import _assert_no_leak, _toy_engine, _toy_generate
from test_spec import _toy_spec_engine

from bench.offline import RunResult, account_step
from bench.trace import Call, Trajectory
from bench.trace_labels import byte_pieces, final_labels, label_tokens
from bench.trace_replay import (
    TraceWorkload,
    _InFlight,
    _label_acceptance,
    max_context,
    reusable,
    run_trace,
    select_trajectories,
    summarize,
)
from miniserve.engine.request import SamplingParams


def make_traj(name: str, first: list[int], outs: list[list[int]], suffixes: list[list[int]], gap: float = 0.0):
    """Calls whose prompt is the previous prompt, its output and a suffix (a tool output)."""
    calls, prompt = [], list(first)
    for k, out in enumerate(outs):
        if k:
            prev = calls[-1]
            prompt = prev.prompt_ids + prev.output_ids + suffixes[k - 1]
        cp = len(calls[-1].prompt_ids) + len(calls[-1].output_ids) if k else 0
        last = k == len(outs) - 1
        calls.append(Call(k, "continue", list(prompt), list(out), cp, gap_after_s=None if last else gap))
    return Trajectory(name, "test", name, None, "derived", calls)


def toy_outputs(first, lens, suffixes):
    """Outputs equal to what the toy model generates greedily on each call's prompt."""
    outs, prompt = [], list(first)
    for k, n in enumerate(lens):
        if k:
            prompt = prompt + outs[-1] + suffixes[k - 1]
        outs.append(_toy_generate(prompt, SamplingParams(n)))
    return outs


def replay(eng, trajs, agents, gap_scale=0.0, tokenizer=None):
    res = RunResult(0.0)
    tr = run_trace(eng, TraceWorkload(trajs, agents, gap_scale), res, account_step, tokenizer)
    return res, tr


def by_key(tr):
    return {(r["trajectory"], r["k"]): r for r in tr.calls}


# ---------------------------------------------------------------- selection and the exact bound


def test_select_trajectories():
    ts = [make_traj(f"t{i}", [i + 1] * (4 + i), [[1, 2]], []) for i in range(6)]
    m, w = select_trajectories(ts, seed=0, count=3, warmup=2)
    assert len(m) == 3 and len(w) == 2 and not {t.trajectory for t in m} & {t.trajectory for t in w}
    assert [t.trajectory for t in select_trajectories(ts, 0, 3, 2)[0]] == [t.trajectory for t in m]
    assert [t.trajectory for t in select_trajectories(ts, 1, 6, 0)[0]] != [t.trajectory for t in select_trajectories(ts, 0, 6, 0)[0]]
    m, w = select_trajectories(ts, 0, None, 3)
    assert len(m) == 6 and [t.trajectory for t in w] == [t.trajectory for t in m[:3]]  # wraps around
    m, _ = select_trajectories(ts, 0, None, 0, max_ctx=8)
    assert sorted(t.trajectory for t in m) == ["t0", "t1", "t2"] and all(max_context(t) <= 8 for t in m)
    with pytest.raises(ValueError, match="fit"):
        select_trajectories(ts, 0, 4, 0, max_ctx=8)
    with pytest.raises(ValueError, match="no trajectory"):
        select_trajectories(ts, 0, None, 0, max_ctx=3)


def test_reusable():
    prev = list(range(1, 11))  # 10 tokens
    assert reusable([1, 2, 3], [], [], 4) == 0
    # the previous output minus its last token is in the cache: 10 + 2 = 12 tokens, 3 blocks
    assert reusable(prev + [20, 21, 22, 30, 31], prev, [20, 21, 22], 4) == 12
    # the prompt departs from the engine's output after one token: 11 -> 8
    assert reusable(prev + [20, 99, 22, 30], prev, [20, 21, 22], 4) == 8
    # never the prompt's last token: 13 tokens of common prefix in a 13-token prompt -> 12 -> 12
    assert reusable(prev + [20, 21, 22], prev, [20, 21, 22, 23], 4) == 12
    assert reusable(prev + [20, 21], prev, [20, 21, 22], 4) == 8  # 12 tokens, capped at 11


# ---------------------------------------------------------------- replay on the toy engine


@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("chunk", [0, 8])
def test_replay_with_room_for_everything(overlap, chunk):
    """A pool that holds every context: each call finds all its trajectory left behind, the
    engine generates exactly the recorded lengths, and only first admissions compute."""
    sufs = [[7] * 5, [9] * 6]
    a = make_traj("a", [3] * 13, [[5] * 6, [6] * 4, [8] * 3], sufs)
    b = make_traj("b", [4] * 9, [[2] * 7, [1] * 5, [2] * 2], sufs)
    c_first, c_lens = [11] * 10, [6, 5, 4]
    c = make_traj("c", c_first, toy_outputs(c_first, c_lens, sufs), sufs)  # the trace output IS the engine's
    eng = _toy_engine(512, 4, max_running=8, chunked_prefill_size=chunk, overlap=overlap)
    res, tr = replay(eng, [a, b, c], agents=2)
    recs = by_key(tr)
    assert len(tr.calls) == 9 and eng.scheduler.admissions is None
    for t in (a, b, c):
        for call in t.calls:
            r = recs[(t.trajectory, call.k)]
            assert r["output_tokens"] == len(call.output_ids)
            assert r["preemptions"] == 0 and r["recompute_readmit"] == 0 and r["admissions"] == 1
            assert r["computed_prefill_tokens"] == r["prompt_len"] - r["cached_tokens"]
            assert r["new_tokens"] == len(call.prompt_ids) - call.common_prefix_with_prev
            if call.k:
                assert r["cached_tokens"] == r["reusable_tokens"] > 0 and r["survival"] == 1.0
                assert r["gap_s"] == 0.0 and r["gap_work_tokens"] == 0
            else:
                assert r["survival"] == "" and r["gap_s"] == "" and r["reusable_tokens"] == 0
    for k in (1, 2):
        rc = recs[("c", k)]
        prev = c.calls[k - 1]
        # the engine wrote what the trace says: the cache serves the previous output too
        assert rc["replay_bound_tokens"] == 0
        assert rc["reusable_tokens"] == (min(len(prev.prompt_ids) + len(prev.output_ids) - 1, rc["prompt_len"] - 1)) // 4 * 4
        assert recs[("a", k)]["replay_bound_tokens"] >= 0
    assert recs[("a", 1)]["replay_bound_tokens"] == 4  # the toy did not write a's output: 16 -> 12
    assert res.prefill_tokens_computed == sum(r["computed_prefill_tokens"] for r in tr.calls)
    assert res.output_tokens == sum(len(cl.output_ids) for t in (a, b, c) for cl in t.calls)
    _assert_no_leak(eng)


@pytest.mark.parametrize("overlap", [True, False])
def test_replay_under_kv_pressure(overlap):
    """A pool too small for three trajectories at once: calls are preempted and readmitted,
    the recomputation is attributed to them, and every call still completes in full."""
    sufs = [[7] * 6, [9] * 5]
    trajs = [make_traj(f"t{i}", [i + 1] * 12, [[5 + i] * 8, [6] * 8, [8] * 6], sufs) for i in range(4)]
    eng = _toy_engine(12, 4, max_running=8, max_prefill_tokens=64, overlap=overlap)  # the largest call: 45 tokens
    res, tr = replay(eng, trajs, agents=3)
    assert len(tr.calls) == 12
    assert eng.scheduler.num_preemptions > 0, "the small pool should force preemption"
    assert any(r["recompute_readmit"] > 0 for r in tr.calls)
    assert sum(r["preemptions"] for r in tr.calls) == eng.scheduler.num_preemptions
    assert res.prefill_tokens_computed == sum(r["computed_prefill_tokens"] for r in tr.calls)
    assert tr.evicted_blocks > 0 and tr.evictions > 0
    assert all(0.0 <= r["survival"] <= 1.0 for r in tr.calls if r["survival"] != "")
    _assert_no_leak(eng)


def test_gaps_are_replayed_and_turnover_counts_other_requests():
    """One trajectory alone: each gap is the recorded one times the scale, and nothing else
    writes into the pool during it. Two at once: the other trajectory does."""
    sufs = [[7] * 3, [9] * 3]
    t = make_traj("solo", [3] * 8, [[5] * 4, [6] * 4, [8] * 4], sufs, gap=0.03)
    eng = _toy_engine(256, 4, max_running=8)
    t0 = time.perf_counter()
    _, tr = replay(eng, [t], agents=1, gap_scale=2.0)
    assert time.perf_counter() - t0 >= 0.12
    for r in tr.calls[1:]:
        assert r["gap_s"] == 0.06 and r["gap_work_tokens"] == 0 and r["gap_turnover"] == 0.0
        assert r["ttft_ms"] >= 0 and r["admit_wait_ms"] >= 0

    slow = make_traj("slow", [4] * 8, [[2] * 60], [])  # one long call, decoding through solo's gaps
    _, tr = replay(_toy_engine(256, 4, max_running=8), [t, slow], agents=2, gap_scale=1.0)
    gaps = [r for r in tr.calls if r["trajectory"] == "solo" and r["k"]]
    assert all(r["gap_work_tokens"] >= 0 for r in gaps) and any(r["gap_work_tokens"] > 0 for r in gaps)


# ---------------------------------------------------------------- the speculative path


class PieceTok:
    """A tokenizer whose every id is an added token decoding to a fixed string."""

    def __init__(self, table: dict[int, str]):
        self.added_tokens_decoder = dict(table)

    def convert_ids_to_tokens(self, ids):
        return [self.added_tokens_decoder[i] for i in ids]


def test_label_acceptance_counts_by_proposed_position():
    tok = PieceTok({10: "<think>", 11: "x", 12: "</think>", 13: "<answer>", 14: "y", 15: "</answer>", 16: "z"})
    out = [10, 11, 11, 12, 13, 14, 14, 15]
    t = make_traj("t", [16, 16], [out], [])
    st = _InFlight(0, 0, SimpleNamespace(rid=7), 0.0, None, None, req_output=out)
    rounds = {7: [(1, 3, 2), (4, 3, 3), (7, 3, 0)]}  # the last round's positions 8, 9 are past the output
    rows = _label_acceptance([st], [t], rounds, tok)
    regions, copied = label_tokens(out, byte_pieces(tok, out), prompt_ids=[16, 16], prompt_pieces=byte_pieces(tok, [16, 16]))
    labels = final_labels(regions, copied)
    want: dict[str, list[int]] = {}
    for start, n, acc in rounds[7]:
        for j in range(n):
            if start + j < len(out):
                c = want.setdefault(labels[start + j], [0, 0])
                c[0] += 1
                c[1] += j < acc
    got = {r["label"]: [r["proposed"], r["accepted"]] for r in rows if r["proposed"]}
    assert got == want and sum(p for p, _ in got.values()) == 7
    assert sum(r["tokens"] for r in rows) == len(out)


def test_replay_on_the_speculative_path():
    tok = PieceTok({i: chr(ord("a") + i % 26) for i in range(64)})
    sufs = [[7] * 4]
    trajs = [make_traj(f"s{i}", [i + 1] * 9, [[5] * 12, [6] * 10], sufs) for i in range(3)]
    eng = _toy_spec_engine(128, 4, 3, "sometimes")
    _, tr = replay(eng, trajs, agents=2, tokenizer=tok)
    assert len(tr.calls) == 6 and eng.round_hook is None
    s = eng.spec_stats
    assert 0 < sum(r["proposed"] for r in tr.spec) <= s["proposed"]
    assert 0 < sum(r["accepted"] for r in tr.spec) <= s["accepted"]
    assert sum(r["tokens"] for r in tr.spec) == sum(r["output_tokens"] for r in tr.calls)
    row = summarize(TraceWorkload(trajs, 2, 0.0), tr, 128 * 4)
    assert any(k.startswith("alpha_") and v != "" for k, v in row.items())
    with pytest.raises(ValueError, match="tokenizer"):
        replay(_toy_spec_engine(128, 4, 3, "sometimes"), trajs, agents=2)


def test_summarize():
    sufs = [[7] * 5]
    trajs = [make_traj(f"t{i}", [i + 1] * 10, [[5] * 4, [6] * 4], sufs) for i in range(2)]
    eng = _toy_engine(256, 4, max_running=8)
    _, tr = replay(eng, trajs, agents=2)
    row = summarize(TraceWorkload(trajs, 2, 0.0, "ab" * 32), tr, 1024)
    C = (10 + 19) / 2
    assert row["C"] == C and row["rho"] == round(2 * C / 1024, 3) and row["calls"] == 4
    assert row["survival_p50"] == 1.0 and row["chain_cut_frac"] == 0.0 and row["trace_sha256"] == "ab" * 8
    assert "alpha_think" not in row


# ---------------------------------------------------------------- on the GPU, with Qwen3-0.6B


@pytest.fixture(scope="module")
def qwen3(qwen3_path):
    from miniserve.model.qwen3 import Qwen3Config, Qwen3ForCausalLM
    from miniserve.model.weights import load_config, load_weights

    return Qwen3ForCausalLM(Qwen3Config.from_dict(load_config(qwen3_path)), load_weights(qwen3_path))


def gpu_trajs():
    sufs = [list(range(2000, 2040)), list(range(3000, 3030))]
    return [make_traj(f"g{i}", [1000 + i] * 200 + list(range(500, 600)), [[11] * 24, [12] * 16, [13] * 8], sufs)
            for i in range(3)]


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("radix", [True, False])
def test_replay_on_the_gpu(qwen3, radix):
    """The default engine (paged attention, chunked prefill, CUDA Graphs, overlap): every call
    completes at its recorded length; with the cache on, each call finds its trajectory's
    context (survival 1 in a pool that holds everything); with it off, nothing is served."""
    from miniserve.engine.engine import Engine

    eng = Engine(qwen3, kv_pool_tokens=8192, radix=radix)
    trajs = gpu_trajs()
    _, tr = replay(eng, trajs, agents=2)
    assert len(tr.calls) == 9
    for r in tr.calls:
        assert r["output_tokens"] == len(next(t for t in trajs if t.trajectory == r["trajectory"]).calls[r["k"]].output_ids)
        assert r["computed_prefill_tokens"] == r["prompt_len"] - r["cached_tokens"]
        if r["k"] and radix:
            assert r["survival"] == 1.0 and r["cached_tokens"] >= 288
        if not radix:
            assert r["cached_tokens"] == 0
    _assert_no_leak(eng)


@pytest.mark.gpu
@pytest.mark.slow
def test_replay_on_the_gpu_speculative(qwen3, qwen3_path):
    """The speculative engine with its graphs: the round hook sees every row, proposals are
    labelled with the real tokenizer, and the hook is removed afterwards."""
    from transformers import AutoTokenizer

    from miniserve.spec.engine import SpecEngine

    eng = SpecEngine(qwen3, qwen3, gamma=3, max_running=4, kv_pool_tokens=4096)
    _, tr = replay(eng, gpu_trajs(), agents=2, tokenizer=AutoTokenizer.from_pretrained(str(qwen3_path)))
    assert len(tr.calls) == 9 and eng.round_hook is None
    assert sum(r["proposed"] for r in tr.spec) > 0
    assert sum(r["tokens"] for r in tr.spec) == sum(r["output_tokens"] for r in tr.calls)
