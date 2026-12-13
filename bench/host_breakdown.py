"""Host-side cost of one decode step, broken down by component.

An end-to-end benchmark gives the host's share of a step only as a total; it
does not say which part of the host path to move first. This script times the
host work of a CUDA-graph decode step piece by piece, for a batch of requests
that are all in decode with ``--ctx`` tokens of context and share no prefix.

What is timed (median per step over ``--steps`` steps, both 10% tails trimmed):

- ``schedule``: ``Scheduler.schedule``.
- ``ids_pos``, ``reserve``, ``slots``: the host part of ``ModelRunner.forward``
  (input ids and positions, KV block reservation, slot expansion).
- ``graph_stage``: ``DecodeGraphs._stage`` (ids, positions and slots into the
  pinned staging buffer, then the copy to the graph's input buffer).
- ``plan_pack``, ``plan_to_device``, ``flashinfer_plan``: ``DecodeGraphs._plan``
  (block tables packed by ``PackedTables`` into resident pinned buffers, the
  page indices sent to the device, and a FlashInfer decode wrapper in CUDA-graph
  mode planned on them; the last only on a CUDA device).
- ``launch_bookkeeping``, ``process_writeback``: the bookkeeping of
  ``Engine._launch`` and the token writeback of ``Engine._process`` (without
  waiting for the device).

The scheduler, KV cache manager, block allocator (``--block-backend``), block
tables, packing and FlashInfer planning are the engine's own objects; the glue
between them is restated here in the shape of the engine's decode path, with a
batch that fills its graph exactly (no padding rows). Not covered: the graph
replay itself, anything on the GPU, the tokenizer and the HTTP front end.

``--micro`` times one ``allocate(1)`` + ``free(1)`` pair on the selected block
allocator instead, binding crossing included.

Results of this script on an L40S: ``results/l40s/m5_7_host_breakdown_*.json``.

With ``--json X.json`` a sidecar ``X.sidecar.json`` is written next to it
(``bench.radix_host.write_host_sidecar``): commit, CPU, Python and its build
configuration, lock file, image, instance and merge-gate verdict, with the
run's arguments and device as ``config``; no GPU preflight or GPU sampling
(host timings).

Usage: python -m bench.host_breakdown --batches 32 128 248 --block-backend cpp --json out.json
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time

import flashinfer
import torch

from bench.radix_host import host_environment, write_host_sidecar
from miniserve.cache.backend import allocator_class
from miniserve.cache.kv_cache import KVCacheManager
from miniserve.cache.packing import PackedTables
from miniserve.engine.request import PLACEHOLDER, Request, RequestState, SamplingParams
from miniserve.engine.scheduler import Phase, Scheduler

BLOCK_SIZE = 16


class Timer:
    def __init__(self):
        self.acc: dict[str, list[float]] = {}

    def add(self, name: str, dt: float) -> None:
        self.acc.setdefault(name, []).append(dt)


def build(batch: int, ctx: int, radix: bool, pool_tokens: int, backend: str):
    """``batch`` requests already in DECODE with ``ctx`` tokens of context, on a real allocator."""
    alloc = allocator_class(backend)(pool_tokens // BLOCK_SIZE, BLOCK_SIZE)
    kv = KVCacheManager(alloc, radix=radix)
    sched = Scheduler(max_running=batch, max_prefill_tokens=16384, kv=kv, chunked_prefill_size=4096)
    rng = random.Random(1234)
    reqs = []
    for i in range(batch):
        # No shared prefixes: random prompts, as in the D(1024,256) serving workload.
        prompt = [rng.randrange(1000, 150000) for _ in range(ctx)]
        r = Request(i, prompt, SamplingParams(max_new_tokens=100000))
        kv.acquire(r)
        r.transition(RequestState.PREFILL)
        r.cache.append_tokens(ctx)
        kv.commit(r)
        r.transition(RequestState.DECODE)
        r.output_ids.append(rng.randrange(1000, 150000))
        sched.running.append(r)
        reqs.append(r)
    return alloc, kv, sched, reqs


def run(batch: int, ctx: int, steps: int, radix: bool, device: torch.device, backend: str,
        workspace_mb: int = 128) -> dict:
    pool_tokens = (batch * (ctx + steps + 64) // BLOCK_SIZE + batch + 16) * BLOCK_SIZE
    alloc, kv, sched, reqs = build(batch, ctx, radix, pool_tokens, backend)
    t = Timer()
    # The graph's static buffers (shape as in cuda_graph.py: rows ids / pos / slots).
    staging = torch.empty(3, batch, dtype=torch.long).pin_memory() if device.type == "cuda" else torch.empty(3, batch, dtype=torch.long)
    inputs = torch.empty(3, batch, dtype=torch.long, device=device)
    rng = random.Random(7)

    # A real FlashInfer decode wrapper in CUDA-graph mode on static buffers, as in cuda_graph.py.
    wrapper = plan_args = None
    if device.type == "cuda":
        workspace = torch.empty(workspace_mb * 1024 * 1024, dtype=torch.uint8, device=device)
        indptr_buf = torch.empty(batch + 1, dtype=torch.int32, device=device)
        indices_buf = torch.empty(pool_tokens // BLOCK_SIZE + 1, dtype=torch.int32, device=device)
        last_buf = torch.empty(batch, dtype=torch.int32, device=device)
        wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            workspace,
            kv_layout="NHD",
            use_cuda_graph=True,
            paged_kv_indptr_buffer=indptr_buf,
            paged_kv_indices_buffer=indices_buf,
            paged_kv_last_page_len_buffer=last_buf,
            use_tensor_cores=True,
            backend="fa2",
        )
        plan_args = dict(
            num_qo_heads=16,
            num_kv_heads=8,
            head_dim=128,
            page_size=BLOCK_SIZE,
            sm_scale=0.0883883476,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
            non_blocking=True,
        )

    packed = PackedTables(device, rows=batch, indices=batch * 128)
    for _ in range(steps):
        c = time.perf_counter

        t0 = c()
        b = sched.schedule()
        t1 = c()
        assert b is not None and b.phase is Phase.DECODE, f"expected a decode step, got {b and b.phase}"
        t.add("schedule", t1 - t0)

        # --- host part of ModelRunner.forward ---
        t0 = c()
        ids: list[int] = []
        pos: list[int] = []
        for r, start, n in zip(b.requests, b.starts, b.extend_lens):
            ids += r.output_ids[start - len(r.prompt_ids) : start - len(r.prompt_ids) + n]
            pos += range(start, start + n)
        t1 = c()
        t.add("ids_pos", t1 - t0)

        caches = [r.cache for r in b.requests]
        seq_lens = b.seq_lens

        t0 = c()
        need = sum(tb.blocks_needed(n) for tb, n in zip(caches, seq_lens))
        kv.reserve(need)
        for tb, n in zip(caches, seq_lens):
            tb.append_tokens(n)
        t1 = c()
        t.add("reserve", t1 - t0)

        t0 = c()
        slots = [s for tb, n in zip(caches, seq_lens) for s in tb.tail_slots(n)]
        t1 = c()
        t.add("slots", t1 - t0)

        # --- DecodeGraphs._stage ---
        t0 = c()
        staging[0, :] = torch.tensor(ids, dtype=torch.long)
        staging[1, :] = torch.tensor(pos, dtype=torch.long)
        staging[2, :] = torch.tensor(slots, dtype=torch.long)
        inputs.copy_(staging, non_blocking=True)
        t1 = c()
        t.add("graph_stage", t1 - t0)

        # --- DecodeGraphs._plan: block tables packed into resident pinned buffers (PackedTables) ---
        t0 = c()
        _a, _idx, _c = packed.pack(caches)
        t1 = c()
        t.add("plan_pack", t1 - t0)

        t0 = c()
        _b = _idx.to(device, non_blocking=True)
        t1 = c()
        t.add("plan_to_device", t1 - t0)

        if wrapper is not None:
            t0 = c()
            wrapper.plan(_a, _b, _c, **plan_args)
            t1 = c()
            t.add("flashinfer_plan", t1 - t0)

        # --- bookkeeping of Engine._launch ---
        t0 = c()
        completes = b.completes()
        rows = {r.rid: i for i, r in enumerate(b.requests)}
        out_slots = []
        for r, complete in zip(b.requests, completes):
            assert complete
            out_slots.append(len(r.output_ids))
            r.output_ids.append(PLACEHOLDER)
            r.num_pending += 1
        t1 = c()
        t.add("launch_bookkeeping", t1 - t0)

        # --- writeback of Engine._process (without waiting for the device) ---
        t0 = c()
        values = [rng.randrange(1000, 150000) for _ in range(len(b.requests))]
        for r, tok, slot in zip(b.requests, values, out_slots):
            r.output_ids[slot] = tok
            r.num_pending -= 1
        t1 = c()
        t.add("process_writeback", t1 - t0)

    del _a, _b, _c, rows
    out = {}
    for name, xs in t.acc.items():
        xs = sorted(xs)[len(xs) // 10 : -max(1, len(xs) // 10)]  # trim 10% at both ends
        out[name] = statistics.median(xs) * 1e3  # ms
    out["blocks_per_request"] = reqs[0].cache.num_blocks
    return out


def micro(backend: str, json_path: str) -> None:
    """Cost of one allocate(1) + free(1) pair, binding crossing included.

    The pool is 22,000 blocks, the order of a datacenter GPU's full pool. Both
    backends take a block off the end of a free list (Python ``list.pop``, C++
    ``vector::pop_back``), so pool size only affects construction; a large pool
    shows that it does not affect the per-call cost.
    """
    cls = allocator_class(backend)
    a = cls(22000, BLOCK_SIZE)
    held = a.allocate(11000)
    reps = 200000
    # One allocate(1), one free(1): the free list keeps its length in steady state.
    t0 = time.perf_counter()
    for _ in range(reps):
        b = a.allocate(1)
        a.free(b)
    t1 = time.perf_counter()
    per_pair_us = (t1 - t0) / reps * 1e6
    # Empty-loop baseline (the Python for loop itself), subtracted to get the calls alone.
    t0 = time.perf_counter()
    for _ in range(reps):
        pass
    t1 = time.perf_counter()
    loop_us = (t1 - t0) / reps * 1e6
    a.free(held)
    a.check_invariants()
    print(f"\n--- micro: allocate(1) + free(1), backend={backend}, pool 22,000 blocks ---")
    print(f"  per pair             {per_pair_us:8.3f} us  (empty-loop baseline {loop_us:.3f} us)")
    print(f"  minus loop baseline  {per_pair_us - loop_us:8.3f} us")
    if json_path:
        with open(json_path, "w") as f:
            json.dump({"backend": backend, "per_pair_us": per_pair_us, "loop_us": loop_us}, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--batches", type=int, nargs="+", default=[32, 128, 248])
    ap.add_argument("--ctx", type=int, default=1141)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--no-radix", action="store_true")
    ap.add_argument("--attn-workspace-mb", type=int, default=128,
                    help="FlashInfer's scratch buffer in MiB (the engine's default, 128, is too small to plan "
                         "1,024 rows of 84 blocks: that needs 144 MiB for one of its arrays alone)")
    ap.add_argument("--block-backend", choices=("python", "cpp"), default="python")
    ap.add_argument("--micro", action="store_true", help="only run the block allocator microbenchmark")
    ap.add_argument("--json", type=str, default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_id = time.strftime("%Y%m%dT%H%M%S")
    env = host_environment(gpu=device.type == "cuda") if args.json else None
    print(f"device={device}  torch={torch.__version__}  ctx={args.ctx}  steps={args.steps}  "
          f"radix={not args.no_radix}  backend={args.block_backend}  workspace={args.attn_workspace_mb} MiB")
    if args.micro:
        micro(args.block_backend, args.json)
        if args.json:
            warmup = dict(runs=0, note="none: the mean over 200,000 allocate(1) + free(1) pairs, "
                                       "less an empty-loop baseline")
            print("sidecar", write_host_sidecar(args.json, run_id, dict(vars(args), device=str(device)), env, warmup))
        return
    results = {}
    for batch in args.batches:
        r = run(batch, args.ctx, args.steps, not args.no_radix, device, args.block_backend, args.attn_workspace_mb)
        results[batch] = r
        total = sum(v for k, v in r.items() if k != "blocks_per_request")
        print(f"\n--- batch {batch}  ({r['blocks_per_request']} blocks/request) ---")
        for name, ms in sorted(((k, v) for k, v in r.items() if k != "blocks_per_request"), key=lambda kv: -kv[1]):
            print(f"  {name:22s} {ms:8.3f} ms  {100 * ms / total:5.1f}%")
        print(f"  {'TOTAL':22s} {total:8.3f} ms")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)
        warmup = dict(runs=0, note="none: per component, the median over --steps steps with both 10% tails trimmed")
        print("sidecar", write_host_sidecar(args.json, run_id, dict(vars(args), device=str(device)), env, warmup))


if __name__ == "__main__":
    main()
