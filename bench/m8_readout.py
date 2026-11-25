"""Statistics of the per-call rows of trace replays, and of the recorded run itself.

``offline.py --workload trace`` writes one aggregate row per run (``NAME.csv``) and one
row per call (``NAME.calls.csv``). The aggregate row carries medians only; this script
computes the other statistics from the per-call rows: per run, then the median and
range over the runs of a cell (and arm).

    python -m bench.m8_readout cells results/h800/m8_5_*.csv
    python -m bench.m8_readout tau results/h800/m8_5_a2.csv results/h800/m8_5_a6.csv ... [--edges 0.01,0.03,...]
    python -m bench.m8_readout recorded --trace TRACE.jsonl --log REQUESTS.jsonl [--measured NAME.calls.csv]
    python -m bench.m8_readout spec results/h800/m8_6_s12.csv results/h800/m8_6_s3.csv results/h800/m8_6_s4.csv

Calls are counted from 0: call k = 0 opens a trajectory and has nothing to reuse, so the
reuse statistics (survival, served, gap turnover) are over k >= 1. Everything is printed
as JSON with the input files, so every number points at its rows.

``spec`` reads speculative runs (``NAME.csv`` and, when present, ``NAME.spec.csv``: proposals and
acceptances per trajectory and label): acceptance per label with a 95% interval over
trajectories, each label's share of the output, and the per-position acceptance ``p`` that
reproduces the measured acceptance when every draft position is accepted with probability
``p`` given the previous one was (a round of gamma proposals accepts ``p + ... + p^gamma``
in expectation, so accepted / proposed falls with gamma even when ``p`` does not).

``recorded`` reads the request log of the recording (one line per request, with the
cache hit at the first output token) and the trace built from it, and computes the
same reuse statistics against the recorded outputs; it imports the replay's
``reusable`` and so runs in the engine's image.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
from collections import defaultdict

DEFAULT_EDGES = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)


def num(x: str) -> float | None:
    return None if x in ("", None) else float(x)


def median(xs: list[float]) -> float | None:
    return round(statistics.median(xs), 4) if xs else None


def mean(xs: list[float]) -> float | None:
    return round(statistics.fmean(xs), 4) if xs else None


def share(flags: list[bool]) -> float | None:
    return round(sum(flags) / len(flags), 4) if flags else None


def ratio(a: float, b: float) -> float | None:
    return round(a / b, 4) if b else None


def calls_path(path: str) -> str:
    return path if path.endswith(".calls.csv") else path[: -len(".csv")] + ".calls.csv"


def read_calls(path: str) -> dict[tuple[str, str, str], list[dict]]:
    """Per-call rows grouped by (run_id, run, arm)."""
    runs: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    with open(calls_path(path), newline="") as f:
        for r in csv.DictReader(f):
            runs[(r["run_id"], r["run"], r["arm"])].append(r)
    return runs


def reuse_stats(surv: list[float]) -> dict:
    return dict(
        survival_n=len(surv),
        survival_mean=mean(surv),
        survival_p50=median(surv),
        survival_lt_0_5=share([s < 0.5 for s in surv]),
        survival_bimodal=share([s < 0.1 or s > 0.9 for s in surv]),
    )


def run_stats(calls: list[dict]) -> dict:
    later = [c for c in calls if int(c["k"]) > 0]
    surv = [num(c["survival"]) for c in later if c["survival"] != ""]
    tau = [num(c["gap_turnover"]) for c in later if c["gap_turnover"] != ""]
    rec_all = [num(c["recompute"]) for c in calls if c["recompute"] != ""]
    rec_later = [num(c["recompute"]) for c in later if c["recompute"] != ""]
    # the floor of the recompute ratio with an unbounded pool, given the engine's own output
    floor = [(int(c["prompt_len"]) - int(c["reusable_tokens"])) / int(c["new_tokens"]) for c in later if int(c["new_tokens"])]
    computed = sum(int(c["computed_prefill_tokens"]) for c in calls)
    readmit = sum(int(c["recompute_readmit"]) for c in calls)
    ttft = [num(c["ttft_ms"]) for c in calls]
    early = [num(c["ttft_ms"]) for c in calls if int(c["k"]) <= 1]
    late = [num(c["ttft_ms"]) for c in calls if int(c["k"]) >= 3]
    wait = [num(c["admit_wait_ms"]) for c in calls]
    early_p50, late_p50 = median(early), median(late)
    return dict(
        calls=len(calls),
        **reuse_stats(surv),
        served_p50=median([num(c["served"]) for c in later]),
        tau_p50=median(tau),
        recompute_p50_all=median(rec_all),
        recompute_p50_later=median(rec_later),
        recompute_floor_p50_later=median(floor),
        computed_prefill_tokens=computed,
        readmit_share=ratio(readmit, computed),
        preemptions=sum(int(c["preemptions"]) for c in calls),
        ttft_p50_ms=median(ttft),
        ttft_p50_k0_1_ms=early_p50,
        ttft_p50_k3plus_ms=late_p50,
        ttft_late_over_early=ratio(late_p50, early_p50) if early_p50 and late_p50 else None,
        admit_wait_share_p50=median([w / t for w, t in zip(wait, ttft) if t]),
        admit_wait_share_sum=ratio(sum(wait), sum(ttft)),
    )


def over_runs(per_run: list[dict]) -> dict:
    """Median and range over the runs of every statistic."""
    out = {}
    for key in per_run[0]:
        xs = [r[key] for r in per_run if r[key] is not None]
        if not xs:
            out[key] = None
        elif len(set(xs)) == 1:
            out[key] = xs[0]
        else:
            out[key] = dict(p50=median(xs), min=min(xs), max=max(xs))
    return out


def cells(paths: list[str]) -> dict:
    out = {}
    for path in paths:
        by_arm: dict[str, list[dict]] = defaultdict(list)
        for (_, _, arm), calls in sorted(read_calls(path).items(), key=lambda kv: (kv[0][0], int(kv[0][1]))):
            by_arm[arm].append(run_stats(calls))
        for arm, per_run in by_arm.items():
            out[f"{calls_path(path)}:{arm}"] = dict(runs=len(per_run), **over_runs(per_run))
    return out


def tau_bins(paths: list[str], edges: tuple[float, ...], arm: str | None) -> dict:
    """Survival over gap turnover bins, the runs of a file pooled; bin i is [edges[i-1], edges[i])."""
    bounds = (0.0, *edges, float("inf"))
    out = dict(edges=list(bounds), files={})
    for path in paths:
        bins: list[list[float]] = [[] for _ in range(len(bounds) - 1)]
        for (_, _, a), calls in read_calls(path).items():
            if arm is not None and a != arm:
                continue
            for c in calls:
                if int(c["k"]) == 0 or c["survival"] == "" or c["gap_turnover"] == "":
                    continue
                t = num(c["gap_turnover"])
                i = next(j for j in range(len(bounds) - 1) if bounds[j] <= t < bounds[j + 1])
                bins[i].append(num(c["survival"]))
        out["files"][calls_path(path)] = [
            dict(lo=bounds[i], hi=bounds[i + 1], n=len(b), survival_mean=mean(b), survival_p50=median(b))
            for i, b in enumerate(bins)
            if b
        ]
    return out


def recorded(trace: str, log: str, measured: str | None, block_size: int) -> dict:
    from bench.trace import load_trace
    from bench.trace_replay import reusable

    trajs, meta = load_trace(trace)
    hits: dict[tuple, list[dict]] = defaultdict(list)
    with open(log) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                hits[tuple(r["prompt_ids"])].append(r)
    keep = None
    if measured is not None:
        with open(calls_path(measured), newline="") as f:
            keep = {r["trajectory"] for r in csv.DictReader(f)}
    groups: dict[str, list[dict]] = defaultdict(list)
    unmatched = 0
    for t in trajs:
        for k, c in enumerate(t.calls):
            recs = [r for r in hits.get(tuple(c.prompt_ids), ()) if r["output_ids"] == c.output_ids]
            if not recs:
                unmatched += 1
                continue
            rec = recs[0]
            row = dict(k=k, prompt=len(c.prompt_ids), cached=rec["cached_tokens"], preemptions=rec.get("preemptions", 0))
            if k:
                prev = t.calls[k - 1]
                reuse = reusable(c.prompt_ids, prev.prompt_ids, prev.output_ids, block_size)
                row.update(reuse=reuse, prev_output_share=len(prev.output_ids) / len(c.prompt_ids))
            groups["all"].append(row)
            if keep is not None and t.trajectory in keep:
                groups["measured"].append(row)
    out = dict(trace=trace, trace_sha256=(meta or {}).get("jsonl_sha256"), log=log, unmatched_calls=unmatched)
    for name, rows in groups.items():
        later = [r for r in rows if r["k"] > 0]
        surv = [min(r["cached"], r["reuse"]) / r["reuse"] for r in later if r["reuse"]]
        out[name] = dict(
            calls=len(rows),
            trajectories=None,
            **reuse_stats(surv),
            served_p50=median([r["cached"] / r["prompt"] for r in later]),
            prev_output_share_p50=median([r["prev_output_share"] for r in later]),
            preempted_calls=sum(r["preemptions"] > 0 for r in rows),
        )
    if keep is not None:
        out["measured"]["trajectories"] = len(keep)
        out["measured_from"] = calls_path(measured)
    out["all"]["trajectories"] = len(trajs)
    return out


def bootstrap(per_traj: dict[str, tuple[int, int]], n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% interval of accepted / proposed, resampling trajectories."""
    keys = list(per_traj)
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        p = a = 0
        for k in (rng.choice(keys) for _ in keys):
            p += per_traj[k][0]
            a += per_traj[k][1]
        if p:
            vals.append(a / p)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def chain_alpha(p: float, gamma: int) -> float:
    """Accepted / proposed when each draft position is accepted with probability p given the
    previous one was."""
    return sum(p**j for j in range(1, gamma + 1)) / gamma


def per_position(alpha: float, gamma: int) -> float:
    """The p with chain_alpha(p, gamma) == alpha (bisection; chain_alpha rises with p)."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if chain_alpha(mid, gamma) < alpha else (lo, mid)
    return (lo + hi) / 2


def spec(paths: list[str]) -> dict:
    out = {}
    for path in paths:
        agg = {}
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                agg[(r["run_id"], r["run"])] = r
        per: dict[tuple[str, str], list[dict]] = defaultdict(list)
        spec_path = path[: -len(".csv")] + ".spec.csv"
        try:
            with open(spec_path, newline="") as f:
                for r in csv.DictReader(f):
                    per[(r["run_id"], r["run"])].append(r)
        except FileNotFoundError:
            spec_path = None
        for key, a in agg.items():
            gamma = int(a["spec_gamma"])
            alpha = float(a["spec_alpha"])
            p = per_position(alpha, gamma)
            row = dict(
                arm=a["arm"],
                workload=a["workload"],
                gamma=gamma,
                draft=a["draft_model"],
                requests=int(a["requests"]),
                output_tokens=int(a["output_tokens"]),
                alpha=alpha,
                tokens_per_round=float(a["spec_tokens_per_round"]),
                p_per_position=round(p, 4),
                tokens_per_round_from_p=round(1 + gamma * chain_alpha(p, gamma), 4),
            )
            rows = per.get(key, [])
            if rows:
                by_label: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
                tokens: dict[str, int] = defaultdict(int)
                for r in rows:
                    c = by_label[r["label"]][r["trajectory"]]
                    c[0] += int(r["proposed"])
                    c[1] += int(r["accepted"])
                    tokens[r["label"]] += int(r["tokens"])
                total = sum(tokens.values())
                inside = total - tokens.get("past_end", 0)
                labels = {}
                for lab in sorted(set(tokens) | set(by_label)):
                    pr = sum(v[0] for v in by_label[lab].values())
                    ac = sum(v[1] for v in by_label[lab].values())
                    lab_alpha = ac / pr if pr else None
                    labels[lab] = dict(
                        proposed=pr,
                        accepted=ac,
                        alpha=round(lab_alpha, 4) if lab_alpha is not None else None,
                        alpha_ci95=[round(x, 4) for x in bootstrap({k: tuple(v) for k, v in by_label[lab].items()})] if pr else None,
                        p_per_position=round(per_position(lab_alpha, gamma), 4) if lab_alpha else None,
                        tokens=tokens.get(lab, 0),
                        share_of_output=round(tokens.get(lab, 0) / total, 4),
                        share_inside_answer_or_call=None if lab == "past_end" else round(tokens.get(lab, 0) / inside, 4),
                    )
                pr = sum(v["proposed"] for k, v in labels.items() if k != "past_end")
                ac = sum(v["accepted"] for k, v in labels.items() if k != "past_end")
                row.update(
                    trajectories=len({r["trajectory"] for r in rows}),
                    alpha_without_past_end=round(ac / pr, 4) if pr else None,
                    labels=labels,
                )
            out[f"{path}:{a['run']}:{a['arm']}"] = row
        out.setdefault("_files", []).append(dict(aggregate=path, per_label=spec_path))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cells", help="per-cell statistics of NAME.calls.csv")
    c.add_argument("files", nargs="+")
    t = sub.add_parser("tau", help="survival over gap turnover bins")
    t.add_argument("files", nargs="+")
    t.add_argument("--edges", default=",".join(map(str, DEFAULT_EDGES)))
    t.add_argument("--arm", default=None)
    r = sub.add_parser("recorded", help="reuse statistics of the recorded run")
    r.add_argument("--trace", required=True)
    r.add_argument("--log", required=True)
    r.add_argument("--measured", default=None, help="a replay's NAME.calls.csv: also report its trajectories alone")
    r.add_argument("--block-size", type=int, default=16)
    sp = sub.add_parser("spec", help="acceptance by label of speculative runs")
    sp.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "cells":
        out = cells(a.files)
    elif a.cmd == "tau":
        out = tau_bins(a.files, tuple(float(x) for x in a.edges.split(",")), a.arm)
    elif a.cmd == "spec":
        out = spec(a.files)
    else:
        out = recorded(a.trace, a.log, a.measured, a.block_size)
    json.dump(out, sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
