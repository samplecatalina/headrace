"""Host time spent in the prefix cache (RadixTree + KVCacheManager).

Two modes:

``engine`` (GPU, the engine's own code): runs ``bench.offline`` workloads
through an ``Engine`` with timers wrapped around ``KVCacheManager``'s
acquire / cached_prefix_len(s) / order_by_cached_prefix / commit / release /
reserve / abandon, the tree's match / prefix_len(s) / order_by_cached_prefix /
insert / evict / lock / unlock (Python ``RadixTree`` and, when the extension
is built, the C++ one), the scheduling policies' ``order()``,
``Scheduler.schedule`` and ``Engine.step``. Reports per operation the number
of calls, total ms and ms per step, and the prefix cache's share of
``Engine.step`` wall time (only the outermost cache-manager call of a nest
counts toward ``radix_total``). Every 25 steps the tree's node count and
cached blocks are sampled, outside any timed call.

``scale`` (CPU only): fills a pool of ``--num-blocks`` blocks (default
20,964 blocks of 16 = 335,435 tokens, a datacenter GPU's KV pool size) with
cached prefixes of a few shapes, then times single match / prefix_len /
insert / evict(one leaf) and match + lock + unlock calls against the node
count. The laptop-sized workloads of ``engine`` mode (32,768-token pools)
only ever build small trees; this mode answers which operation gets hot
once the tree is large. ``--block-backend`` selects the tree: ``python``, ``cpp``,
or ``cpp-walk`` (the C++ tree with full-traversal eviction instead of the
indexed one).

Results of this script on an L40S: ``results/l40s/m5_7_radix_host_*.json``
and ``results/l40s/m6_7_radix_host_*.json``.

Next to its JSON (``X.json``) each run writes a sidecar ``X.sidecar.json``
(``write_host_sidecar``, shared with ``bench/host_breakdown.py``): the same
record as an engine run's (``bench/sidecar.py``: commit, CPU, Python, lock
file, image, instance, merge-gate verdict) plus the interpreter's build
configuration and the host's CPU facts (``bench/pybench.py``), with the run's
arguments as ``config``. Host times depend on the interpreter and the CPU, so
a number without them cannot be compared across machines. There is no GPU
preflight and no GPU sampling: these are host timings.

Usage:
  python -m bench.radix_host engine --block-backend cpp --workloads many_small --out engine.json
  python -m bench.radix_host scale --block-backend cpp-walk --out scale.json
"""

from __future__ import annotations

import argparse
import functools
import json
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

BLOCK_SIZE = 16
REPO = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- timers


class Acc:
    def __init__(self):
        self.t: dict[str, float] = {}
        self.n: dict[str, int] = {}
        self.depth = 0  # only the outermost timed call of a nest counts toward "radix_total"

    def wrap(self, cls, name: str, label: str, outer: bool):
        fn = getattr(cls, name)

        @functools.wraps(fn)
        def timed(*a, **k):
            c = time.perf_counter
            self.depth += outer
            t0 = c()
            try:
                return fn(*a, **k)
            finally:
                dt = c() - t0
                self.depth -= outer
                self.t[label] = self.t.get(label, 0.0) + dt
                self.n[label] = self.n.get(label, 0) + 1
                if outer and self.depth == 0:
                    self.t["radix_total"] = self.t.get("radix_total", 0.0) + dt

        setattr(cls, name, timed)
        return fn

    def reset(self):
        self.t.clear()
        self.n.clear()


def tree_size(kv) -> tuple[int, int]:
    tree = kv.tree
    if tree is None:
        return 0, 0
    return sum(1 for _ in tree._nodes()), tree.num_cached_blocks


# --------------------------------------------------------------------------- engine mode

WORKLOADS = {
    # the two arms of the performance gate (bench/gate.py): 256 requests, pool 32768
    "gate_unique": dict(workload="unique", groups=16, per_group=16, prefix_len=96, suffix_len=32, output_len=96, pool=32768),
    "gate_shared": dict(workload="shared", groups=16, per_group=16, prefix_len=512, suffix_len=32, output_len=96, pool=32768),
    # the shared-prefix workload of the first radix cache runs (results/rtx4060-laptop/m2_1_radix.csv)
    "m2_1_shared": dict(workload="shared", groups=8, per_group=8, prefix_len=1024, suffix_len=64, output_len=64, pool=32768),
    # many small branches: 64 prefixes x 16 requests, 1-block suffixes, 1024 requests waiting at once
    "many_small": dict(workload="shared", groups=64, per_group=16, prefix_len=256, suffix_len=16, output_len=32, pool=32768),
    # the same shape at a datacenter GPU's pool: 4096 requests (1.1M prompt tokens) through a 335k-token
    # pool, so the tree grows to thousands of nodes and evicts all the time
    "many_small_big": dict(workload="shared", groups=256, per_group=16, prefix_len=256, suffix_len=16, output_len=32, pool=335000),
    # Real eviction pressure, sized by unique tokens rather than prompt tokens (many_small_big shares
    # too much to evict): 1024 groups x (512 shared + 4 x (32 + 32)) = 786k unique tokens through a
    # 335k-token pool; evict_small is the same shape at a laptop GPU's pool.
    "evict_big": dict(workload="shared", groups=1024, per_group=4, prefix_len=512, suffix_len=32, output_len=32, pool=335000),
    "evict_small": dict(workload="shared", groups=128, per_group=4, prefix_len=512, suffix_len=32, output_len=32, pool=32768),
}


def workload_ns(w: dict, seed: int) -> SimpleNamespace:
    return SimpleNamespace(
        workload=w["workload"], groups=w["groups"], per_group=w["per_group"], prefix_len=w["prefix_len"],
        suffix_len=w["suffix_len"], output_len=w["output_len"], num_long=8, long_len=3072, long_output_len=16,
        short_len=256, long_fraction=0.25, short_output_len=32, arrival_rate=0.0,
    )


def engine_main(args) -> dict:
    import torch

    from bench.offline import make_workload, run
    from miniserve.cache.kv_cache import KVCacheManager
    from miniserve.cache.radix_tree import RadixTree
    from miniserve.engine import policy as pol
    from miniserve.engine.engine import Engine
    from miniserve.engine.scheduler import Scheduler
    from miniserve.model.qwen3 import Qwen3Config, Qwen3ForCausalLM
    from miniserve.model.weights import load_config, load_weights, model_path, spec_for

    acc = Acc()
    for name in ("acquire", "cached_prefix_len", "cached_prefix_lens", "order_by_cached_prefix", "commit", "release", "reserve", "abandon"):
        if hasattr(KVCacheManager, name):
            acc.wrap(KVCacheManager, name, f"kv.{name}", outer=True)
    tree_classes = [RadixTree]
    try:
        from miniserve.cache._minicore import RadixTree as CppRadixTree

        tree_classes.append(CppRadixTree)
    except ImportError:
        pass
    for cls in tree_classes:
        for name in ("match", "prefix_len", "prefix_lens", "order_by_cached_prefix", "insert", "evict", "lock", "unlock"):
            if hasattr(cls, name):
                acc.wrap(cls, name, f"tree.{name}", outer=False)
    for p in (pol.FCFS, pol.ShortestJobFirst, pol.CacheAware):
        acc.wrap(p, "order", f"policy.order[{p.name}]", outer=False)
    acc.wrap(Scheduler, "schedule", "scheduler.schedule", outer=False)
    acc.wrap(Engine, "step", "engine.step", outer=False)

    sizes: list[tuple[int, int]] = []
    steps = [0]
    timed_step = Engine.step

    def counted_step(self):  # tree size sampled outside the timed call
        steps[0] += 1
        if steps[0] % 25 == 0:
            sizes.append(tree_size(self.runner.kv))
        return timed_step(self)

    Engine.step = counted_step

    path = model_path(spec_for("0.6B"), download=False)
    model = Qwen3ForCausalLM(Qwen3Config.from_dict(load_config(path)), load_weights(path))
    out = {"workloads": {}}
    for wname in args.workloads:
        w = WORKLOADS[wname]
        for policy in args.policies:
            eng = Engine(model, kv_pool_tokens=w["pool"], schedule_policy=policy, block_backend=args.block_backend)
            ns = workload_ns(w, 0)
            run(eng, make_workload(ns, seed=1_000_003))  # warm-up run (graphs, allocator caches)
            eng.runner.kv.tree.clear() if eng.runner.kv.tree else None
            reps = []
            for rep in range(args.reps):
                acc.reset()
                sizes.clear()
                steps[0] = 0
                if eng.runner.kv.tree is not None:
                    eng.runner.kv.tree.clear()
                res = run(eng, make_workload(ns, seed=rep))
                n_steps = acc.n.get("engine.step", 0)
                step_ms = acc.t["engine.step"] * 1e3
                ops = {k: dict(calls=acc.n.get(k, 0), total_ms=round(v * 1e3, 3), per_step_ms=round(v * 1e3 / n_steps, 4))
                       for k, v in sorted(acc.t.items())}
                reps.append(dict(
                    steps=n_steps, wall_s=round(res.wall_s, 3), output_tok_s=round(res.output_tokens / res.span_s, 1),
                    engine_step_total_ms=round(step_ms, 1),
                    radix_share_of_step=round(acc.t.get("radix_total", 0.0) * 1e3 / step_ms, 5),
                    max_nodes=max((s[0] for s in sizes), default=0), max_cached_blocks=max((s[1] for s in sizes), default=0),
                    ops=ops,
                ))
                print(f"{wname} {policy} rep{rep}: steps {n_steps}, {reps[-1]['output_tok_s']} tok/s, radix "
                      f"{acc.t.get('radix_total', 0) * 1e3:.1f} ms of {step_ms:.0f} ms step "
                      f"({100 * reps[-1]['radix_share_of_step']:.2f}%), max nodes {reps[-1]['max_nodes']}", flush=True)
            out["workloads"][f"{wname}/{policy}"] = dict(config=w, policy=policy, reps=reps)
            del eng
            torch.cuda.empty_cache()
    return out


# --------------------------------------------------------------------------- scale mode


def build_tree(shape: str, num_blocks: int, rng: random.Random, backend: str):
    """Fill a pool of ``num_blocks`` with cached, unlocked prefixes of a given shape.

    - ``unique``: independent prompts of 68 blocks (1088 tokens, the D(1024,...) caliber): few, long nodes.
    - ``chat``: 64 system prompts of 32 blocks, each with many 4-block turns chained 1-3 deep: the
      realistic many-node case.
    - ``fine``: 256 prefixes of 8 blocks, each with 1-block branches: the most nodes a pool can hold.
    """
    from miniserve.cache.backend import allocator_class, radix_tree_class

    alloc = allocator_class("python" if backend == "python" else "cpp")(num_blocks, BLOCK_SIZE)
    tree = radix_tree_class(alloc)(alloc) if backend != "cpp-walk" else radix_tree_class(alloc)(alloc, indexed_eviction=False)
    queries = []

    def put(tokens):
        n = len(tokens) // BLOCK_SIZE
        _, have = tree.match(tokens)
        need = n - len(have)
        if need > alloc.num_free:
            return False
        blocks = list(have) + alloc.allocate(need)
        tree.insert(tokens, blocks)
        alloc.free(blocks[len(have):])
        queries.append(tokens)
        return True

    def rand(k):
        return [rng.randrange(1, 150000) for _ in range(k * BLOCK_SIZE)]

    if shape == "unique":
        while put(rand(68)):
            pass
    elif shape == "chat":
        roots = [rand(32) for _ in range(64)]
        convs = [list(r) for r in roots]
        while True:
            i = rng.randrange(len(convs))
            if rng.random() < 0.3:
                convs[i] = list(roots[rng.randrange(64)])  # a new conversation on a system prompt
            convs[i] = convs[i] + rand(4)
            if not put(convs[i]):
                break
    elif shape == "fine":
        roots = [rand(8) for _ in range(256)]
        while put(roots[rng.randrange(256)] + rand(1)):
            pass
    else:
        raise ValueError(shape)
    return tree, alloc, queries


def scan_main(args) -> dict:
    out = {"num_blocks": args.num_blocks, "tree": args.block_backend, "shapes": {}}
    for shape in args.shapes:
        rng = random.Random(0)
        t0 = time.perf_counter()
        tree, alloc, queries = build_tree(shape, args.num_blocks, rng, args.block_backend)
        build_s = time.perf_counter() - t0
        nodes = sum(1 for _ in tree._nodes())
        leaves = sum(1 for n in tree._nodes() if n.is_leaf)
        c = time.perf_counter
        res = dict(nodes=nodes, leaves=leaves, cached_blocks=tree.num_cached_blocks, build_s=round(build_s, 2))

        def time_op(fn, reps):
            ts = []
            for _ in range(reps):
                t0 = c()
                fn()
                ts.append(c() - t0)
            return round(statistics.median(ts) * 1e6, 2)

        qs = [queries[rng.randrange(len(queries))] for _ in range(200)]
        it = iter(qs * 10)
        res["prefix_len_us"] = time_op(lambda: tree.prefix_len(next(it)), 1000)
        it = iter(qs * 10)
        res["match_us"] = time_op(lambda: tree.match(next(it)), 1000)
        it = iter(qs * 10)

        def lock_unlock():
            node, _ = tree.match(next(it))
            tree.lock(node)
            tree.unlock(node)

        res["match_lock_unlock_us"] = time_op(lock_unlock, 1000)

        # evict one leaf, then put an equal-size prefix back so the tree stays full
        ts = []
        for _ in range(200):
            t0 = c()
            freed = tree.evict(1)
            ts.append(c() - t0)
            q = list(qs[rng.randrange(len(qs))])
            q = q[: len(q) - BLOCK_SIZE] + [rng.randrange(1, 150000) for _ in range(BLOCK_SIZE)] if len(q) > BLOCK_SIZE else q
            n = len(q) // BLOCK_SIZE
            _, have = tree.match(q)
            need = n - len(have)
            if need <= alloc.num_free:
                blocks = list(have) + alloc.allocate(need)
                tree.insert(q, blocks)
                alloc.free(blocks[len(have):])
        res["evict_1_us"] = round(statistics.median(ts) * 1e6, 2)
        # a request's insert of a fresh 4-block turn under an existing path
        base = qs[0]
        ins = []
        for _ in range(200):
            tree.evict(4)
            q = base + [rng.randrange(1, 150000) for _ in range(4 * BLOCK_SIZE)]
            _, have = tree.match(q)
            blocks = list(have) + alloc.allocate(len(q) // BLOCK_SIZE - len(have))
            t0 = c()
            tree.insert(q, blocks)
            ins.append(c() - t0)
            alloc.free(blocks[len(have):])
        res["insert_us"] = round(statistics.median(ins) * 1e6, 2)
        tree.check_invariants()
        out["shapes"][shape] = res
        print(shape, res, flush=True)
    return out


# --------------------------------------------------------------------------- sidecar
# Shared with bench/host_breakdown.py. Defined here because this module imports neither torch nor
# FlashInfer at load time, so that ``scale`` runs on a CPU-only host.

NOT_SAMPLED = "host-side timings: no GPU preflight and no GPU clock sampling"


def host_environment(gpu: bool) -> dict:
    """The sidecar's ``environment`` for a host-side measurement, taken when the run starts.

    With ``gpu`` (the process runs on the GPU): ``bench.sidecar.environment()``, exactly what an
    engine run records (commit, CPU, Python, torch, CUDA, FlashInfer, driver, and the build
    environment: lock file, compilers, image, instance, package list, merge-gate verdict).
    Without it: the same less torch, CUDA, FlashInfer and the driver, so nothing here imports torch
    or needs nvidia-smi. Either way plus ``python_build`` (the interpreter's version and build
    configuration) and ``host`` (CPU count, container CPU quota, CPU model and clock), from
    ``bench.pybench``, because host times depend on both.
    """
    from bench import sidecar
    from bench.pybench import host_facts, interpreter_facts

    host = host_facts()
    if gpu:
        env = sidecar.environment()
    else:
        commit, dirty = sidecar.harness_commit()
        env = dict(git_commit=commit, git_dirty=dirty, python=platform.python_version(),
                   cpu=host["cpu_model"] or "unknown", **sidecar.build_environment())
    return dict(env, python_build=interpreter_facts(), host=host)


def write_host_sidecar(json_path: str, run_id: str, config: dict, environment: dict, warmup: dict) -> str:
    """Write the sidecar of a host measurement next to its JSON: ``X.json`` -> ``X.sidecar.json``.

    One sidecar per JSON, overwritten with it, so the two always describe the same run.
    ``bench.sidecar.write_sidecar`` refuses a record without a preflight, a warm-up and GPU samples;
    a host measurement has no GPU preflight or GPU samples, and those two fields say so.
    """
    from bench import sidecar

    base = json_path[: -len(".json")] if json_path.endswith(".json") else json_path
    path = f"{base}.sidecar.json"
    sidecar.write_sidecar(path, dict(
        run_id=run_id,
        config=config,
        environment=environment,
        preflight=dict(skipped=NOT_SAMPLED),
        warmup=warmup,
        gpu_during_runs=dict(skipped=NOT_SAMPLED),
    ))
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["engine", "scale"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--block-backend", default="python", help="python | cpp (scan also: cpp-walk)")
    ap.add_argument("--workloads", nargs="+", default=list(WORKLOADS))
    ap.add_argument("--policies", nargs="+", default=["fcfs", "cache"])
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--shapes", nargs="+", default=["unique", "chat", "fine"])
    ap.add_argument("--num-blocks", type=int, default=335435 // BLOCK_SIZE)
    args = ap.parse_args()
    run_id = time.strftime("%Y%m%dT%H%M%S")
    env = host_environment(gpu=args.mode == "engine")
    data = engine_main(args) if args.mode == "engine" else scan_main(args)
    data["git_commit"] = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    data["argv"] = sys.argv[1:]
    with open(args.out, "w") as f:
        json.dump(data, f, indent=1)
    print("wrote", args.out)
    if args.mode == "engine":
        warmup = dict(runs=1, note="per workload and policy, one untimed run of the same workload with another "
                                   "seed before the timed reps; the tree is cleared before every rep")
    else:
        warmup = dict(runs=0, note="none: the tree is built first, then each operation is the median of its "
                                   "repeated calls")
    print("sidecar", write_host_sidecar(args.out, run_id, vars(args), env, warmup))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
