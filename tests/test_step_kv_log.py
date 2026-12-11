"""The memory-traffic diagnostics' bookkeeping, without a GPU.

* ``bench/kv_count.py``: the per-step KV counts (logical tokens, the union of the decode rows'
  blocks) on stub block tables, and the step numbering at launch on a stub engine whose ``step``
  returns the previous batch, as overlap scheduling does;
* the ``distinct-dedup`` sequence count and the layouts of ``bench/decode_sharing.py``;
* ``bench/nsys_window.py --per-step`` on the hand-made export of ``tests/test_nsys_window.py``;
* the pure parts of ``bench/gemm_bw.py`` (shapes, copies, the copy-bandwidth denominator).

Everything except the last test runs without torch (``--noconftest``); that one replays the CPU
toy engine and is skipped where torch is absent.
"""

from __future__ import annotations

import csv
import enum
from dataclasses import dataclass, field

import pytest
from test_nsys_window import make_db

from bench import decode_sharing, gemm_bw, nsys_window
from bench.kv_count import StepKvLog, decode_kv_counts, dedup_num_seqs, shared_unique_blocks


@dataclass
class Table:
    blocks: list[int]
    num_tokens: int


# --------------------------------------------------------------------------- counts


def test_counts_take_the_union_of_the_blocks():
    # Two rows on one cached prefix (blocks 0-3), each with blocks of its own; a third alone.
    tables = [Table([0, 1, 2, 3, 10], 70), Table([0, 1, 2, 3, 11, 12], 81), Table([20, 21], 17)]
    c = decode_kv_counts(tables, 16)
    assert c == dict(decode_rows=3, logical_kv_tokens=70 + 81 + 17, distinct_blocks=4 + 1 + 2 + 2,
                     distinct_kv_tokens=9 * 16)


def test_counts_of_unshared_rows_round_up_to_whole_blocks():
    c = decode_kv_counts([Table([5, 6], 17), Table([7], 1)], 16)
    assert c["distinct_blocks"] == 3 and c["distinct_kv_tokens"] == 48 and c["logical_kv_tokens"] == 18


def test_counts_of_nothing():
    assert decode_kv_counts([], 16) == dict(decode_rows=0, logical_kv_tokens=0, distinct_blocks=0, distinct_kv_tokens=0)


# --------------------------------------------------------------------------- the log on a stub engine


class Phase(enum.Enum):
    PREFILL = "prefill"
    DECODE = "decode"
    MIXED = "mixed"


@dataclass
class Req:
    cache: Table


@dataclass
class Batch:
    phase: Phase
    requests: list[Req]
    num_decode: int


@dataclass
class StubEngine:
    """Launches the next scheduled batch (calling the hook, as ``Engine._launch`` does) and returns
    the one launched before it, as ``Engine.step`` does under overlap scheduling."""

    schedule: list
    logits_hook: object = None
    inflight: object = None
    returned: list = field(default_factory=list)

    def step(self):
        batch = self.schedule.pop(0) if self.schedule else None
        prev, self.inflight = self.inflight, batch
        if batch is not None and self.logits_hook is not None:
            self.logits_hook(batch, "logits")
        self.returned.append(prev)
        return prev


def test_the_log_counts_batches_at_launch_and_numbers_every_step():
    shared = [0, 1, 2]
    prefill = Batch(Phase.PREFILL, [Req(Table([0, 1, 2, 3], 60))], 0)
    decode = Batch(Phase.DECODE, [Req(Table(shared + [4], 49)), Req(Table(shared + [5], 50))], 2)
    mixed = Batch(Phase.MIXED, [Req(Table(shared + [4], 50)), Req(Table([7, 8], 20))], 1)
    eng = StubEngine([prefill, decode, None, mixed])
    seen = []
    earlier = eng.logits_hook = lambda b, logits: seen.append(b)  # an earlier hook keeps being called
    log = StepKvLog(16, run_id="R")
    remove = log.install(eng)
    log.run, log.arm, log.policy = 3, "default", "cache"
    for _ in range(5):
        eng.step()
    # Step 1 launched the decode batch (and returned the prefill); step 3 the mixed one, whose
    # prefill row is not counted. Step 2 launched nothing; step 0 had no decode rows.
    assert [(r["step"], r["phase"], r["decode_rows"]) for r in log.rows] == [(1, "decode", 2), (3, "mixed", 1)]
    assert log.rows[0] == dict(run_id="R", run=3, arm="default", schedule_policy="cache", step=1, phase="decode",
                               rows=2, decode_rows=2, logical_kv_tokens=99, distinct_blocks=5, distinct_kv_tokens=80)
    assert log.rows[1]["logical_kv_tokens"] == 50 and log.rows[1]["distinct_blocks"] == 4
    assert eng.returned[2] is decode  # overlap: what step 2 returned is what step 1 launched
    assert seen == [prefill, decode, mixed]
    assert list(log.rows[0]) == list(StepKvLog.FIELDS)
    remove()
    assert "step" not in vars(eng) and eng.logits_hook is earlier
    eng.schedule = [decode]
    eng.step()
    assert len(log.rows) == 2  # no longer counting


# --------------------------------------------------------------------------- distinct-dedup


@pytest.mark.parametrize("groups, unique, n", [
    # The H800 sweep: 256 sequences of 65 blocks (1,040 tokens), 64 of them a prefix.
    (1, 64 + 256, 5),         # 320 / 65 = 4.92
    (2, 128 + 256, 6),        # 384 / 65 = 5.91
    (8, 512 + 256, 12),       # 768 / 65 = 11.8
    (64, 4096 + 256, 67),     # 4352 / 65 = 66.95
    (256, 16384 + 256, 256),  # every sequence its own prefix: the unshared layout itself
    (1000, 16384 + 256, 256),  # more groups than sequences form no more prefixes
])
def test_dedup_sequence_count(groups, unique, n):
    assert shared_unique_blocks(256, 65, 64, groups) == unique
    assert dedup_num_seqs(256, 65, 64, groups) == n


def test_dedup_rounds_half_up_and_never_to_zero():
    # 3 groups x 1 prefix block + 4 sequences x 1 own block = 7 blocks of 2-block sequences: 3.5 -> 4
    assert dedup_num_seqs(4, 2, 1, 3) == 4
    assert dedup_num_seqs(1, 100, 99, 1) == 1
    with pytest.raises(ValueError):
        shared_unique_blocks(4, 2, 3, 1)


def test_layouts_match_the_counts():
    for groups in (1, 2, 4, 8, 16, 32, 64):
        lay = decode_sharing.layouts(256, 65, 64, groups)
        assert len({b for t in lay["shared"] for b in t}) == shared_unique_blocks(256, 65, 64, groups)
        dd = lay["distinct-dedup"]
        assert len(dd) == dedup_num_seqs(256, 65, 64, groups)
        assert all(len(t) == 65 for t in dd) and len({b for t in dd for b in t}) == 65 * len(dd)
    lay = decode_sharing.layouts(64, 72, 64, 8)  # the defaults: the three original layouts unchanged
    assert len(lay["distinct"]) == len(lay["shared"]) == len(lay["shared-all"]) == 64
    assert len({b for t in lay["shared-all"] for b in t}) == 64 + 64 * 8


def test_variants_keep_the_case_order_and_run_groupless_cases_once():
    assert decode_sharing.variants(list(decode_sharing.DEFAULT_CASES), [8], [0]) == [
        ("distinct", None, 0), ("shared", 8, 0), ("shared-all", None, 0)]
    v = decode_sharing.variants(["shared", "distinct-dedup", "distinct"], [1, 2, 4, 8, 16, 32, 64], [0, 512])
    assert len(v) == 7 * 4 + 2 and len(set(v)) == len(v)
    assert v[:6] == [("shared", 1, 0), ("distinct-dedup", 1, 0), ("distinct", None, 0),
                     ("shared", 1, 512), ("distinct-dedup", 1, 512), ("distinct", None, 512)]


def test_sleep_is_bounded():
    assert decode_sharing.sleep_cycles(0.0) == 200_000
    assert decode_sharing.sleep_cycles(1e-3) == 6_000_000
    assert decode_sharing.sleep_cycles(100.0) == 4_000_000_000


# --------------------------------------------------------------------------- nsys_window --per-step


def test_per_step_rows(tmp_path):
    db = str(tmp_path / "t.sqlite")
    make_db(db)
    out = tmp_path / "steps.csv"
    assert nsys_window.main([db, "--per-step", str(out)]) == 0
    rows = list(csv.DictReader(out.open()))
    assert list(rows[0]) == list(nsys_window.PER_STEP_FIELDS)
    assert [(r["step"], r["mark"], r["phase"], r["batch"], r["waiting"]) for r in rows] == [
        ("0", "decode 4 w3", "decode", "4", "3"), ("1", "decode 4 w0", "decode", "4", "0"),
        ("2", "prefill 1 w0", "prefill", "1", "0")]
    # step 0 launched an 8 ms GEMM and a 2 ms attention kernel; step 1 a 4 ms elementwise one
    assert [(float(r["gpu_ms"]), float(r["attention_ms"]), float(r["gemm_ms"]), float(r["other_ms"])) for r in rows] == [
        (10.0, 2.0, 8.0, 0.0), (4.0, 0.0, 0.0, 4.0), (0.0, 0.0, 0.0, 0.0)]
    assert [float(r["host_ms"]) for r in rows] == [2.0, 1.0, 2.0]
    assert [float(r["start_ms"]) for r in rows] == [10.0, 30.0, 50.0]
    assert {r["node_level"] for r in rows} == {"True"}


def test_per_step_leaves_the_summary_unchanged(tmp_path):
    db = str(tmp_path / "t.sqlite")
    make_db(db)
    steps = []
    assert nsys_window.analyse(db, steps) == nsys_window.analyse(db)
    assert len(steps) == 3


def test_per_step_of_a_graph_level_capture_puts_replays_in_graph(tmp_path):
    db = str(tmp_path / "t.sqlite")
    make_db(db, graph_level=True)
    steps = []
    nsys_window.analyse(db, steps)
    assert float(steps[0]["graph_ms"]) == 10.0 and float(steps[0]["attention_ms"]) == 0.0
    assert {s["node_level"] for s in steps} == {False}


# --------------------------------------------------------------------------- gemm_bw


QWEN3_0_6B = dict(hidden_size=1024, intermediate_size=3072, num_attention_heads=16, num_key_value_heads=8, head_dim=128)
QWEN3_8B = dict(hidden_size=4096, intermediate_size=12288, num_attention_heads=32, num_key_value_heads=8, head_dim=128)


def test_projection_shapes():
    assert gemm_bw.projection_shapes(QWEN3_0_6B) == [
        ("q", 2048, 1024), ("k", 1024, 1024), ("v", 1024, 1024), ("o", 1024, 2048),
        ("gate", 3072, 1024), ("up", 3072, 1024), ("down", 1024, 3072),
        ("qkv", 4096, 1024), ("gate_up", 6144, 1024)]
    shapes = dict((n, (o, i)) for n, o, i in gemm_bw.projection_shapes(QWEN3_8B))
    assert shapes["qkv"] == (6144, 4096) and shapes["gate_up"] == (24576, 4096) and shapes["down"] == (4096, 12288)
    # the fused shapes are the concatenations the fused path builds
    assert shapes["qkv"][0] == shapes["q"][0] + shapes["k"][0] + shapes["v"][0]


def test_copies_hold_the_rotation():
    assert gemm_bw.copies_for(2 * 2**20, 200 * 2**20) == 100
    assert gemm_bw.copies_for(192 * 2**20, 200 * 2**20) == 2
    assert gemm_bw.copies_for(400 * 2**20, 200 * 2**20) == 1


def test_copy_bandwidth_is_the_largest_copy_of_the_latest_run(tmp_path):
    p = tmp_path / "roofline.csv"
    p.write_text(
        "run_id,device,kernel,dtype,size,iters,ms_median,bytes,flops,gb_s,tflop_s,spec_mem_gb_s,pct_of_spec,git_commit\n"
        "20261203T143449,H800,copy,bfloat16,64MiB,50,0.08,134217728,0,1687.8,,,,x\n"
        "20261203T143449,H800,copy,bfloat16,1024MiB,50,1.16,2147483648,0,1846.8,,,,x\n"
        "20261203T143449,H800,read,bfloat16,1024MiB,50,0.57,1073741824,0,1871.7,,,,x\n"
        "20261201T000000,H800,copy,bfloat16,1024MiB,50,1.20,2147483648,0,1800.0,,,,x\n")
    gb_s, src = gemm_bw.copy_bandwidth(str(p))
    assert gb_s == 1846.8 and src["run_id"] == "20261203T143449" and src["size"] == "1024MiB"
    assert gemm_bw.copy_bandwidth(str(tmp_path / "absent.csv"))[0] is None
    q = tmp_path / "gemm_only.csv"
    q.write_text("run_id,kernel,size,bytes,gb_s\n1,gemm,2048,0,\n")
    assert gemm_bw.copy_bandwidth(str(q))[0] is None


# --------------------------------------------------------------------------- the real engine (torch)


@pytest.mark.parametrize("overlap", [True, False])
def test_the_log_on_the_toy_engine_counts_launches_and_changes_nothing(overlap):
    pytest.importorskip("torch")
    from test_engine import _assert_no_leak, _toy_engine

    from miniserve.engine.request import SamplingParams

    prompts = [[1, 2, 3, 4, 5, 6, 7, 8, 10 + i, 20 + i] for i in range(6)]
    kw = dict(max_running=4, max_prefill_tokens=64, overlap=overlap)
    want = _toy_engine(64, 4, **kw).generate(prompts, SamplingParams(5))
    eng = _toy_engine(64, 4, **kw)
    log = StepKvLog(4)
    remove = log.install(eng)
    reqs = [eng.add_request(p, SamplingParams(5)) for p in prompts]
    expect, k = [], 0
    while eng.has_unfinished:
        eng.step()
        b = eng.launched  # the batch this step launched (with overlap, not the one it returned)
        if b is not None and b.num_decode:
            expect.append((k, b.num_decode))
        k += 1
    assert [r.output_ids for r in reqs] == want
    assert expect and [(r["step"], r["decode_rows"]) for r in log.rows] == expect
    assert all(r["distinct_blocks"] > 0 and r["logical_kv_tokens"] >= r["decode_rows"] for r in log.rows)
    remove()
    assert "step" not in vars(eng) and eng.logits_hook is None
    _assert_no_leak(eng)
