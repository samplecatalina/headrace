"""Decode attention with and without shared KV blocks: FlashInfer's decode kernel on a paged KV pool.

A batch of sequences of equal length is decoded against a KV pool in these layouts: every
sequence on its own blocks (``distinct``), groups of sequences sharing their leading blocks
(``shared``, as a radix cache produces for requests with a common prefix), all sequences sharing
one prefix (``shared-all``), and an unshared layout with fewer sequences, as many as bring its
distinct bytes nearest to those of ``shared`` at the same groups (``distinct-dedup``; its row
gives that number of sequences). The first three read the same logical amount of KV; only how
many distinct bytes sit behind it changes. If shared blocks are served from L2 instead of DRAM,
the kernel gets faster as sharing grows, and ``shared`` takes about as long as ``distinct-dedup``:
its time follows its distinct bytes, not its logical ones. Read that way, the results are
inferences from timing; nothing here reads a hardware counter.

Shapes are Qwen3-0.6B's (16 query heads, 8 KV heads, head_dim 128, BF16) and the engine's decode
wrapper settings. ``--layers L`` gives every layer KV buffers of its own (bytes x L) and launches
the kernel once per layer per iteration, as a decode step does; one iteration is one plan and L
launches.

Timing, by CUDA events:

- without an L2 flush: one pair of events around ``--iters`` back-to-back iterations; a sample is
  the mean time per iteration;
- with ``--flush-l2-mb M``: before every iteration a buffer of M MiB is written (not timed), which
  evicts the L2, and every iteration is timed on its own; a sample is the mean of ``--iters`` of
  them. What reuse remains is the reuse within one iteration.

Before a timed stretch a sleep kernel holds the GPU until every launch of the stretch has been
queued, so the GPU does not wait for the host inside a timed window; ``queue_drained`` counts the
samples in which the GPU had reached the window before the last launch was queued (a warning, not
proof of a gap). ``--repeats`` samples per visit.

Sweeps: ``--groups`` and ``--flush-l2-mb`` take comma-separated lists (``0``: no flush) and
``--cases`` several layouts; every combination is a variant (``distinct`` and ``shared-all`` do not
depend on the groups and run once per flush size). ``--alternate R`` visits the variants in turn,
A B C A B C ..., R times in one process; each row is one variant, the median over all its samples.
``--warmup-s`` loads the GPU with the heaviest variant until the SM clock settles before anything
is timed (default 0: no warm-up beyond the 10 untimed launches before every visit).

Usage: make bench-decode-sharing BENCH_ARGS="--out m2_1_decode_sharing"
Under Nsight Compute, ``--case`` and small ``--iters`` select one layout.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import statistics
import sys
import time

from bench import sidecar
from bench.kv_count import dedup_num_seqs

NUM_QO_HEADS, NUM_KV_HEADS, HEAD_DIM, BLOCK = 16, 8, 128, 16
KV_BYTES_PER_TOKEN = 2 * NUM_KV_HEADS * HEAD_DIM * 2  # K and V, BF16, one layer
CASES = ("distinct", "shared", "shared-all", "distinct-dedup")
GROUPED = ("shared", "distinct-dedup")  # the cases that depend on --groups
DEFAULT_CASES = ("distinct", "shared", "shared-all")
FIELDS = (
    "run_id", "case", "num_seqs", "seq_len", "prefix_len", "groups", "logical_kv_mib", "unique_kv_mib",
    "kernel_us", "kernel_us_min", "kernel_us_max", "logical_gb_s", "unique_gb_s", "sm_mhz_mean", "git_commit",
    # added for the sweeps; the columns above keep their meaning
    "layers", "flush_l2_mb", "visits", "samples", "queue_drained", "mem_util_pct_mean",
)


def layouts(num_seqs: int, seq_blocks: int, prefix_blocks: int, groups: int) -> dict[str, list[list[int]]]:
    """Block ids per sequence for each case."""
    own = seq_blocks - prefix_blocks
    out = {}
    out["distinct"] = [list(range(s * seq_blocks, (s + 1) * seq_blocks)) for s in range(num_seqs)]

    def grouped(g):
        tables, nxt = [], g * prefix_blocks
        for s in range(num_seqs):
            prefix = list(range((s % g) * prefix_blocks, (s % g + 1) * prefix_blocks))
            tables.append(prefix + list(range(nxt, nxt + own)))
            nxt += own
        return tables

    out["shared"] = grouped(groups)
    out["shared-all"] = grouped(1)
    # Unshared, with as many sequences as bring its distinct blocks nearest to "shared"'s.
    out["distinct-dedup"] = out["distinct"][: dedup_num_seqs(num_seqs, seq_blocks, prefix_blocks, groups)]
    return out


def int_list(text: str) -> list[int]:
    try:
        vals = [int(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated integers, got {text!r}") from None
    if not vals:
        raise argparse.ArgumentTypeError("empty list")
    return vals


def variants(cases, groups, flushes) -> list[tuple[str, int | None, int]]:
    """(case, groups or None, flush MiB) for every combination, in the order of ``cases`` within
    each groups value and flush size; the groups-independent cases once per flush size, with the
    first groups value. One groups value and one flush size give ``cases`` in its own order."""
    out = []
    for i, g in enumerate(groups):
        for flush in flushes:
            out += [(c, g if c in GROUPED else None, flush) for c in cases if c in GROUPED or i == 0]
    return out


def sleep_cycles(enqueue_s: float) -> int:
    """Cycles for ``torch.cuda._sleep`` that outlast ``enqueue_s`` of host work at any clock up to
    3 GHz, twice over; between 0.2 million and 4 billion (about two seconds)."""
    return min(4_000_000_000, max(200_000, int(enqueue_s * 3e9 * 2)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--num-seqs", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=1152, help="tokens per sequence (a multiple of 16)")
    ap.add_argument("--prefix-len", type=int, default=1024, help="shared leading tokens (a multiple of 16)")
    ap.add_argument("--groups", type=int_list, default="8",
                    help="sequences share a prefix in this many groups; a comma-separated list sweeps")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--case", choices=CASES, default=None, help="run one layout only")
    ap.add_argument("--cases", default=None, help=f"comma-separated layouts ({', '.join(CASES)})")
    ap.add_argument("--layers", type=int, default=1, help="KV buffers of their own per layer, one launch per layer")
    ap.add_argument("--alternate", type=int, default=1, help="visit the variants in turn this many times")
    ap.add_argument("--flush-l2-mb", type=int_list, default="0",
                    help="MiB written before every timed iteration to evict the L2 (0: none); a list sweeps")
    ap.add_argument("--warmup-s", type=float, default=0.0, help="load the GPU until the SM clock settles, at least this long")
    ap.add_argument("--warmup-max-s", type=float, default=90.0)
    ap.add_argument("--out", default=None, help="results name (omit under a profiler)")
    ap.add_argument("--results-dir", default=None, help="default: the device profile's (bench/sidecar.py)")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    if args.case and args.cases:
        ap.error("--case or --cases, not both")
    cases = [args.case] if args.case else (args.cases.split(",") if args.cases else list(DEFAULT_CASES))
    unknown = [c for c in cases if c not in CASES]
    if unknown:
        ap.error(f"unknown cases {unknown} (known: {', '.join(CASES)})")
    if args.layers < 1 or args.alternate < 1 or args.iters < 1 or args.repeats < 1:
        ap.error("--layers, --alternate, --iters and --repeats are at least 1")
    if min(args.flush_l2_mb) < 0 or min(args.groups) < 1:
        ap.error("--flush-l2-mb is at least 0 and --groups at least 1")
    if args.seq_len % BLOCK or args.prefix_len % BLOCK or not 0 <= args.prefix_len <= args.seq_len:
        ap.error(f"--seq-len and --prefix-len are multiples of {BLOCK}, prefix at most the sequence")
    import flashinfer
    import torch

    pre = sidecar.preflight() if args.out else None
    env = sidecar.environment()
    if args.out and env["git_dirty"] and not args.allow_dirty:
        print("refusing to measure uncommitted code (tracked files modified)", file=sys.stderr)
        return 2
    path = None
    if args.out:
        results_dir = args.results_dir or sidecar.device_profile()[1].results_dir
        os.makedirs(results_dir, exist_ok=True)
        path = f"{results_dir}/{args.out}.csv"
        if os.path.exists(path):
            with open(path, newline="") as f:
                header = next(csv.reader(f), [])
            if header != list(FIELDS):
                # Rows appended under another header would be read back into the wrong columns.
                print(f"{path} has other columns than this version writes; use a new --out", file=sys.stderr)
                return 2

    seq_blocks, prefix_blocks = args.seq_len // BLOCK, args.prefix_len // BLOCK
    todo = variants(cases, args.groups, args.flush_l2_mb)
    num_blocks = args.num_seqs * seq_blocks
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)
    kv = []
    for _ in range(args.layers):
        k = torch.randn(num_blocks, BLOCK, NUM_KV_HEADS, HEAD_DIM, device=dev, dtype=torch.bfloat16, generator=g)
        kv.append((k, torch.randn_like(k)))
    q = torch.randn(args.num_seqs, NUM_QO_HEADS, HEAD_DIM, device=dev, dtype=torch.bfloat16, generator=g)
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout="NHD", use_tensor_cores=NUM_QO_HEADS // NUM_KV_HEADS >= 4, backend="fa2"
    )
    flush_buf = torch.empty(max(args.flush_l2_mb) * 2**20, dtype=torch.uint8, device=dev) if max(args.flush_l2_mb) else None
    i32 = dict(dtype=torch.int32, device=dev)

    def tables_of(case, groups):
        return layouts(args.num_seqs, seq_blocks, prefix_blocks, groups or 1)[case]

    def plan(tables):
        n = len(tables)
        indptr = torch.tensor([0] + [seq_blocks * (s + 1) for s in range(n)], **i32)
        indices = torch.tensor([b for t in tables for b in t], **i32)
        last = torch.full((n,), BLOCK, **i32)
        wrapper.plan(indptr, indices, last, num_qo_heads=NUM_QO_HEADS, num_kv_heads=NUM_KV_HEADS,
                     head_dim=HEAD_DIM, page_size=BLOCK, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
        return q[:n]

    def iteration(qn):
        for k, v in kv:
            wrapper.run(qn, (k, v))

    def visit(variant) -> tuple[list[float], int]:
        """Plan one variant, 10 untimed iterations, then ``--repeats`` samples (microseconds per
        iteration); also the number of samples whose queue drained."""
        case, groups, flush_mb = variant
        qn = plan(tables_of(case, groups))
        laps = []
        for _ in range(10):
            t0 = time.perf_counter()
            iteration(qn)
            laps.append(time.perf_counter() - t0)
        enqueue_s = statistics.median(laps)  # host time to queue one iteration (a first call's JIT left out)
        torch.cuda.synchronize()
        flush = flush_buf[: flush_mb * 2**20] if flush_mb else None
        times, drained = [], 0
        for _ in range(args.repeats):
            if flush is None:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                torch.cuda._sleep(sleep_cycles(enqueue_s * args.iters))
                start.record()
                for _ in range(args.iters):
                    iteration(qn)
                end.record()
                drained += start.query()
                end.synchronize()
                times.append(start.elapsed_time(end) * 1e3 / args.iters)  # microseconds per iteration
            else:
                pairs, late = [], False
                for i in range(args.iters):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    flush.fill_(i & 0xFF)  # not timed: it runs before the start event
                    torch.cuda._sleep(sleep_cycles(enqueue_s))
                    start.record()
                    iteration(qn)
                    end.record()
                    late = late or start.query()
                    pairs.append((start, end))
                torch.cuda.synchronize()
                drained += late
                times.append(sum(s.elapsed_time(e) for s, e in pairs) * 1e3 / args.iters)
        return times, drained

    rows = []
    run_id = dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    samples = {v: [] for v in todo}
    drained = dict.fromkeys(todo, 0)
    windows = {v: [] for v in todo}
    warmup = dict(note="10 untimed iterations before every visit")
    with sidecar.GpuSampler() as gpu:
        if args.warmup_s > 0:
            # The variant with the most distinct bytes, without a flush: the heaviest load on DRAM.
            heavy = max(todo, key=lambda v: (len({b for t in tables_of(v[0], v[1]) for b in t}), -v[2]))
            qh = plan(tables_of(heavy[0], heavy[1]))

            def once(_arm):
                for _ in range(max(1, args.iters)):
                    iteration(qh)
                torch.cuda.synchronize()

            warmup = dict(sidecar.warm_up(gpu, once, args.warmup_s, args.warmup_max_s), variant=list(heavy),
                          note="then 10 untimed iterations before every visit")
            if not warmup["settled_by"]:
                print(f"SM clock not settled after {warmup['seconds']:.0f} s of warm-up; measuring anyway "
                      "(recorded in the sidecar)", file=sys.stderr)
        for _ in range(args.alternate):
            for v in todo:
                t_start = gpu.sample_now()
                ts, d = visit(v)
                windows[v].append((t_start, gpu.sample_now()))
                samples[v] += ts
                drained[v] += d
        gpu_summary = gpu.summary()
        snap = gpu.snapshot()

    for v in todo:
        case, groups, flush_mb = v
        tables = tables_of(case, groups)
        times = samples[v]
        us = statistics.median(times)
        n = len(tables)
        logical = n * args.seq_len * KV_BYTES_PER_TOKEN * args.layers
        unique = len({b for t in tables for b in t}) * BLOCK * KV_BYTES_PER_TOKEN * args.layers
        if case in GROUPED:
            col_groups = groups  # distinct-dedup: the groups of the "shared" layout it is sized against
        else:
            col_groups = 1 if case == "shared-all" else n
        inside = [x for x in snap if any(a <= x.t <= b for a, b in windows[v])]
        mem = [x.mem_util for x in inside if x.mem_util is not None]
        rows.append(dict(
            run_id=run_id, case=case, num_seqs=n, seq_len=args.seq_len, prefix_len=args.prefix_len,
            groups=col_groups,
            logical_kv_mib=round(logical / 2**20, 1), unique_kv_mib=round(unique / 2**20, 1),
            kernel_us=round(us, 2), kernel_us_min=round(min(times), 2), kernel_us_max=round(max(times), 2),
            logical_gb_s=round(logical / us / 1e3, 1), unique_gb_s=round(unique / us / 1e3, 1),
            sm_mhz_mean=round(statistics.mean(x.sm_mhz for x in inside), 1) if inside else "",
            git_commit=env["git_commit"][:12],
            layers=args.layers, flush_l2_mb=flush_mb, visits=args.alternate, samples=len(times),
            queue_drained=drained[v],
            mem_util_pct_mean=round(statistics.mean(mem), 1) if mem else "",
        ))
        print(" ".join(f"{a}={b}" for a, b in rows[-1].items() if a not in ("run_id", "git_commit")), flush=True)

    if args.out:
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(FIELDS))
            if new:
                w.writeheader()
            w.writerows(rows)
        sidecar.write_sidecar(f"{results_dir}/{args.out}.{run_id}.sidecar.json", dict(
            run_id=run_id, config=dict(vars(args), cases=cases, variants=[list(v) for v in todo],
                                       l2_cache_bytes=torch.cuda.get_device_properties(0).L2_cache_size),
            environment=env, preflight=pre, warmup=warmup, gpu_during_runs=[gpu_summary],
        ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
