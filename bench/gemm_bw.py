"""Weight bandwidth of the decoder's projection GEMMs, each timed alone: weight bytes over time.

A decode step reads every weight once, so at small batches a projection GEMM is bound by how fast
its weight streams in. For each model (Qwen3-0.6B, Qwen3-8B) and each projection of one decoder
layer -- q, k, v, o, gate, up and down, and the concatenated qkv and gate_up that the fused
operator path (``--fused-ops``) runs -- a BF16 ``F.linear`` of B rows against the weight (the
model's own call) is timed at B = 1, 8, 32 and 128. Shapes come from each model's ``config.json``.

Weight copies. Repeating one GEMM on one weight would find the weight in L2 from the second launch
on whenever it is smaller than the L2 (most of 0.6B's projections, and 8B's q, k, v and o), which
would time the L2. A decode step never rereads a weight: the whole model is far larger than the L2
and every layer has its own. So every launch takes the next of as many copies of the weight as
hold ``--rotate-mb`` together (default four times the L2), the way consecutive layers do.

Timing, by CUDA events: a sleep kernel holds the GPU until ``--iters`` back-to-back launches (each
on the next copy) are queued, then one pair of events around them; a sample is the mean time per
launch, which includes the GPU's gap between consecutive kernels -- for the smallest weights a
visible share of it. Median of ``--repeats`` samples; ``queue_drained`` counts samples in which the
GPU reached the window before the last launch was queued (a warning, not proof of a gap). Before
anything is timed the heaviest case runs until the SM clock settles (at least ``--warmup-min-s``).

Each row: the shape, weight bytes, time, weight bytes / time, and that over this GPU's measured
copy bandwidth -- the largest copy of the latest run in ``results/<device>/m9_1_roofline.csv``,
the denominator ``bench/roofline.py`` defines (empty when that file or its copy rows are absent).
How close a GEMM comes to streaming its weight at the copy rate is an inference from timing;
nothing here reads a hardware counter.

    python -m bench.gemm_bw --out NAME [--models 0.6B,8B] [--batches 1,8,32,128]
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import statistics
import sys
import time

from bench import sidecar

FIELDS = (
    "run_id", "model", "projection", "out_features", "in_features", "batch", "weight_bytes", "weight_mib", "copies",
    "iters", "us_median", "us_min", "us_max", "weight_gb_s", "copy_gb_s", "ratio_to_copy", "tflop_s",
    "queue_drained", "sm_mhz_mean", "mem_util_pct_mean", "git_commit",
)
BF16_BYTES = 2


def projection_shapes(cfg: dict) -> list[tuple[str, int, int]]:
    """(name, out_features, in_features) of every projection of one decoder layer of a Qwen3 dense
    model, from its ``config.json``: the separate ones, then the two the fused path concatenates."""
    h, inter = cfg["hidden_size"], cfg["intermediate_size"]
    nh, nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd = cfg.get("head_dim") or h // nh
    return [
        ("q", nh * hd, h), ("k", nkv * hd, h), ("v", nkv * hd, h), ("o", h, nh * hd),
        ("gate", inter, h), ("up", inter, h), ("down", h, inter),
        ("qkv", (nh + 2 * nkv) * hd, h), ("gate_up", 2 * inter, h),
    ]


def copies_for(weight_bytes: int, rotate_bytes: int) -> int:
    """Copies of a weight that hold at least ``rotate_bytes`` together (at least one)."""
    return max(1, math.ceil(rotate_bytes / weight_bytes))


def copy_bandwidth(path: str) -> tuple[float | None, dict]:
    """The measured copy bandwidth (GB/s) in a ``bench/roofline.py`` CSV: of the latest run that has
    copy rows, the largest copy. (None, reason) when the file or its copy rows are absent."""
    if not os.path.exists(path):
        return None, dict(path=path, missing="no such file")
    with open(path, newline="") as f:
        copies = [r for r in csv.DictReader(f) if r.get("kernel") == "copy" and r.get("gb_s")]
    if not copies:
        return None, dict(path=path, missing="no copy rows")
    latest = max(r["run_id"] for r in copies)
    best = max((r for r in copies if r["run_id"] == latest), key=lambda r: int(r["bytes"]))
    return float(best["gb_s"]), dict(path=path, run_id=latest, size=best["size"], gb_s=float(best["gb_s"]))


def sleep_cycles(enqueue_s: float) -> int:
    """Cycles for ``torch.cuda._sleep`` that outlast ``enqueue_s`` of host work at any clock up to
    3 GHz, twice over; between 0.2 million and 4 billion (about two seconds)."""
    return min(4_000_000_000, max(200_000, int(enqueue_s * 3e9 * 2)))


def str_list(text: str) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def int_list(text: str) -> list[int]:
    try:
        return [int(x) for x in str_list(text)]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated integers, got {text!r}") from None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", type=str_list, default="0.6B,8B", help="registered model names, comma-separated")
    ap.add_argument("--batches", type=int_list, default="1,8,32,128", help="rows per GEMM, comma-separated")
    ap.add_argument("--iters", type=int, default=100, help="back-to-back launches per sample")
    ap.add_argument("--repeats", type=int, default=7, help="samples per case; the median is reported")
    ap.add_argument("--rotate-mb", type=int, default=0,
                    help="MiB the copies of a weight hold together (0: four times this GPU's L2)")
    ap.add_argument("--warmup-min-s", type=float, default=30.0)
    ap.add_argument("--warmup-max-s", type=float, default=90.0)
    ap.add_argument("--roofline", default=None,
                    help="copy bandwidth from this roofline CSV (default: the device profile's m9_1_roofline.csv)")
    ap.add_argument("--out", required=True, help="results name: <results dir>/<out>.csv and a sidecar per run id")
    ap.add_argument("--results-dir", default=None, help="default: the device profile's (bench/sidecar.py)")
    ap.add_argument("--allow-dirty", action="store_true", help="development only: results from uncommitted code")
    args = ap.parse_args()
    if not args.models or not args.batches or min(args.batches) < 1 or args.iters < 1 or args.repeats < 1:
        ap.error("--models and --batches are non-empty, batches, --iters and --repeats at least 1")

    pre = sidecar.preflight()  # before anything is on the GPU
    _, profile = sidecar.device_profile()
    results_dir = args.results_dir or profile.results_dir
    env = sidecar.environment()
    if env["git_dirty"] and not args.allow_dirty:
        print("refusing to measure uncommitted code (tracked files modified)", file=sys.stderr)
        return 2
    path = f"{results_dir}/{args.out}.csv"
    if os.path.exists(path):
        with open(path, newline="") as f:
            if next(csv.reader(f), []) != list(FIELDS):
                print(f"{path} has other columns than this version writes; use a new --out", file=sys.stderr)
                return 2
    copy_gb_s, copy_src = copy_bandwidth(args.roofline or f"{profile.results_dir}/m9_1_roofline.csv")
    if copy_gb_s is None:
        print(f"no copy bandwidth ({copy_src}); the ratio column stays empty", file=sys.stderr)

    import torch
    import torch.nn.functional as F

    from miniserve.model.weights import load_config, model_path, spec_for

    l2 = torch.cuda.get_device_properties(0).L2_cache_size
    rotate = args.rotate_mb * 2**20 if args.rotate_mb else 4 * l2
    configs = {m: load_config(model_path(spec_for(m), download=False, weights=False)) for m in args.models}
    cases = [(m, name, n_out, n_in, b) for m in args.models for name, n_out, n_in in projection_shapes(configs[m])
             for b in args.batches]
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(0)

    def build(n_out, n_in, b):
        k = copies_for(n_out * n_in * BF16_BYTES, rotate)
        ws = [torch.randn(n_out, n_in, device=dev, dtype=torch.bfloat16, generator=gen) for _ in range(k)]
        x = torch.randn(b, n_in, device=dev, dtype=torch.bfloat16, generator=gen)
        return ws, x

    def time_case(ws, x) -> tuple[list[float], int]:
        n = len(ws)
        laps = []
        for i in range(10):  # untimed; also the host's time to queue one launch
            t0 = time.perf_counter()
            F.linear(x, ws[i % n])
            laps.append(time.perf_counter() - t0)
        enqueue_s = statistics.median(laps)
        torch.cuda.synchronize()
        times, drained = [], 0
        for _ in range(args.repeats):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda._sleep(sleep_cycles(enqueue_s * args.iters))
            start.record()
            for i in range(args.iters):
                F.linear(x, ws[i % n])
            end.record()
            drained += start.query()
            end.synchronize()
            times.append(start.elapsed_time(end) * 1e3 / args.iters)  # microseconds per launch
        return times, drained

    run_id = time.strftime("%Y%m%dT%H%M%S")
    rows, per_case = [], {}
    with sidecar.GpuSampler() as gpu:
        heavy = max(cases, key=lambda c: (c[2] * c[3], c[4]))
        heat = list(build(*heavy[2:]))  # [weight copies, input]

        def once(_arm):
            ws, x = heat
            t_end = time.perf_counter() + 0.5
            i = 0
            while time.perf_counter() < t_end:
                for _ in range(50):
                    F.linear(x, ws[i % len(ws)])
                    i += 1
                torch.cuda.synchronize()

        warmup = dict(sidecar.warm_up(gpu, once, args.warmup_min_s, args.warmup_max_s), case=list(heavy))
        heat.clear()
        if not warmup["settled_by"]:
            print(f"SM clock not settled after {warmup['seconds']:.0f} s of warm-up; measuring anyway "
                  "(recorded in the sidecar)", file=sys.stderr)
        for model, name, n_out, n_in, b in cases:
            ws, x = build(n_out, n_in, b)
            t_start = gpu.sample_now()
            times, drained = time_case(ws, x)
            win = gpu.summary(since=t_start, until=gpu.sample_now())
            per_case[f"{model}/{name}/{b}"] = win
            us = statistics.median(times)
            wbytes = n_out * n_in * BF16_BYTES
            gb_s = wbytes / us / 1e3
            rows.append(dict(
                run_id=run_id, model=model, projection=name, out_features=n_out, in_features=n_in, batch=b,
                weight_bytes=wbytes, weight_mib=round(wbytes / 2**20, 2), copies=len(ws), iters=args.iters,
                us_median=round(us, 3), us_min=round(min(times), 3), us_max=round(max(times), 3),
                weight_gb_s=round(gb_s, 1), copy_gb_s=copy_gb_s if copy_gb_s is not None else "",
                ratio_to_copy=round(gb_s / copy_gb_s, 3) if copy_gb_s else "",
                tflop_s=round(2 * b * n_out * n_in / us / 1e6, 2), queue_drained=drained,
                sm_mhz_mean=win["sm_mhz"]["mean"],
                mem_util_pct_mean=win["mem_util_pct"]["mean"] if "mem_util_pct" in win else "",
                git_commit=env["git_commit"][:12],
            ))
            print(" ".join(f"{k}={v}" for k, v in rows[-1].items() if k not in ("run_id", "git_commit")), flush=True)
            del ws, x
        gpu_during = gpu.summary()

    os.makedirs(results_dir, exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(FIELDS))
        if new:
            w.writeheader()
        w.writerows(rows)
    sidecar.write_sidecar(f"{results_dir}/{args.out}.{run_id}.sidecar.json", dict(
        run_id=run_id,
        config=dict(vars(args), rotate_bytes=rotate, l2_cache_bytes=l2, copy_bandwidth=copy_src,
                    model_configs={m: {k: c.get(k) for k in ("hidden_size", "intermediate_size", "num_attention_heads",
                                                            "num_key_value_heads", "head_dim")}
                                   for m, c in configs.items()}),
        environment=env, preflight=pre, warmup=warmup, gpu_during_runs=[gpu_during], per_case_gpu=per_case,
    ))
    print(f"{len(rows)} rows appended to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
