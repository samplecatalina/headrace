"""The three figures of the agent-workload study, drawn from result rows only.

Each figure reads the aggregate rows of ``offline.py --workload trace`` runs
(``NAME.csv``) and the per-call or per-label rows written next to them
(``NAME.calls.csv``, ``NAME.spec.csv``), joined on (run_id, run). The files are
given on the command line and printed under the figure, so every line and bar
points at its rows.

    python -m bench.m8_figures pressure --agent results/h800/m8_5_a*.csv --chat results/h800/m8_5_c*.csv --out DIR
    python -m bench.m8_figures ttft --runs results/h800/m8_5_b1.csv results/h800/m8_5_b3.csv --out DIR
    python -m bench.m8_figures labels --spec results/h800/m8_6_s1.csv results/h800/m8_6_s2.csv \\
        [--self-bound results/h800/m8_6_s4.csv] [--mtbench results/h800/m8_6_s3.csv] --out DIR

Runs in the load generator's image, which has matplotlib (as ``bench/charts.py``).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import statistics
from collections import defaultdict

from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

from bench.charts import INK, INK_2, MARKERS, SERIES, SURFACE, figure, plt, style

ALPHA_LABELS = ("think", "tool_call", "answer", "cite", "copied", "other")


def rows(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def sibling(path: str, kind: str) -> str:
    return path[: -len(".csv")] + f".{kind}.csv"


def runs_of(path: str, kind: str | None = None) -> list[tuple[dict, list[dict]]]:
    """(aggregate row, its rows of ``kind``) for every run in the file."""
    agg = rows(path)
    if kind is None:
        return [(r, []) for r in agg]
    per = defaultdict(list)
    for r in rows(sibling(path, kind)):
        per[(r["run_id"], r["run"])].append(r)
    return [(r, per[(r["run_id"], r["run"])]) for r in agg]


def num(x: str) -> float | None:
    return None if x in ("", None) else float(x)


def quartiles(xs: list[float]) -> tuple[float, float, float]:
    xs = sorted(xs)
    if len(xs) == 1:
        return xs[0], xs[0], xs[0]
    q = statistics.quantiles(xs, n=4, method="inclusive")
    return q[0], statistics.median(xs), q[2]


def plain_log(axis) -> None:
    """A log axis labelled with plain numbers at 1, 2 and 5 times the decades (the default minor
    labels collide, and decades alone leave a short range unlabelled)."""
    axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def footer(fig, files: list[str]) -> None:
    fig.text(0.011, 0.005, "rows: " + ", ".join(os.path.relpath(f) for f in files), color=INK_2, fontsize=7,
             ha="left", va="bottom", wrap=True)


def save(fig, out: str, name: str) -> str:
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"{name}.png")
    fig.savefig(path, dpi=160, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- figure 1


def pressure(agent: list[str], chat: list[str], out: str) -> str:
    fig, (ax, bx) = figure(
        "Prefix reuse across tool calls under pool pressure",
        "Left: median share of what the previous call left in the cache that the next call still found (bars: "
        "quartiles),\nagainst rho = trajectories in flight x mean prompt / pool. Right: the same per call, against "
        "the tokens\nother requests wrote into the pool during the gap, in pools (turnover).")
    for i, (label, files) in enumerate((("agent trace", agent), ("chat trace", chat))):
        pts, cut = [], []
        for f in files:
            for agg, calls in runs_of(f, "calls"):
                s = [num(c["survival"]) for c in calls if int(c["k"]) > 0 and c["survival"] != ""]
                if s:
                    pts.append((float(agg["rho"]), *quartiles(s)))
                    cut.append((float(agg["rho"]), float(agg["chain_cut_frac"])))
        if not pts:
            continue
        pts.sort()
        x = [p[0] for p in pts]
        ax.errorbar(x, [p[2] for p in pts], yerr=[[p[2] - p[1] for p in pts], [p[3] - p[2] for p in pts]],
                    color=SERIES[i], marker=MARKERS[i], linestyle="-", capsize=3, label=f"{label}: survival")
        ax.plot([c[0] for c in sorted(cut)], [c[1] for c in sorted(cut)], color=SERIES[i], marker=MARKERS[i],
                linestyle=":", fillstyle="none", label=f"{label}: share of calls below 0.5")
    ax.set_xscale("log")
    plain_log(ax.xaxis)
    ax.set_ylim(-0.03, 1.05)
    style(ax, "Survival against pressure", "share")
    ax.set_xlabel("rho (log scale)", color=INK_2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)

    for i, f in enumerate(agent):
        pts = [(num(c["gap_turnover"]), num(c["survival"])) for _, calls in runs_of(f, "calls") for c in calls
               if int(c["k"]) > 0 and c["survival"] != "" and num(c["gap_turnover"])]
        if not pts:
            continue
        lo, hi = math.log10(min(p[0] for p in pts)), math.log10(max(p[0] for p in pts))
        nb = 8
        bins = defaultdict(list)
        for t, s in pts:
            b = min(nb - 1, int((math.log10(t) - lo) / max(hi - lo, 1e-9) * nb))
            bins[b].append((t, s))
        xs = [statistics.median(t for t, _ in v) for _, v in sorted(bins.items())]
        ys = [statistics.median(s for _, s in v) for _, v in sorted(bins.items())]
        bx.plot(xs, ys, color=SERIES[i % len(SERIES)], marker=MARKERS[i % len(MARKERS)],
                label=os.path.basename(f)[: -len(".csv")])
    bx.set_xscale("log")
    plain_log(bx.xaxis)
    bx.set_ylim(-0.03, 1.05)
    style(bx, "Survival against the gap's turnover", "median survival")
    bx.set_xlabel("tokens written during the gap / pool (log scale)", color=INK_2, fontsize=9)
    bx.legend(frameon=False, fontsize=8, labelcolor=INK)
    footer(fig, agent + chat)
    return save(fig, out, "m8_pressure")


# --------------------------------------------------------------------------- figure 2


def ttft(files: list[str], out: str) -> str:
    fig, (ax, bx) = figure(
        "What the first token of the k-th call waits for",
        "Left: median time to first token by call index. Right: prefill tokens computed per call against the "
        "tokens it brought\n(the tool output); the line is y = x, the hollow marks are the whole prompt, what "
        "a call without the cache computes.")
    series = defaultdict(list)
    for f in files:
        for agg, calls in runs_of(f, "calls"):
            series[(os.path.basename(f)[: -len(".csv")], agg["arm"])] += calls
    for i, ((name, arm), calls) in enumerate(sorted(series.items())):
        byk = defaultdict(list)
        for c in calls:
            byk[int(c["k"])].append(float(c["ttft_ms"]))
        ks = sorted(byk)
        color, marker = SERIES[i % len(SERIES)], MARKERS[i % len(MARKERS)]
        ax.plot(ks, [statistics.median(byk[k]) for k in ks], color=color, marker=marker, label=f"{name} {arm}")
        new = [int(c["new_tokens"]) for c in calls]
        bx.scatter(new, [int(c["computed_prefill_tokens"]) for c in calls], s=10, color=color, alpha=0.6,
                   label=f"{name} {arm}")
        bx.scatter(new, [int(c["prompt_len"]) for c in calls], s=10, facecolors="none", edgecolors=color, alpha=0.3)
    ax.set_yscale("log")
    plain_log(ax.yaxis)
    style(ax, "Time to first token", "ms (log scale)")
    ax.set_xlabel("call index k", color=INK_2, fontsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    lim = bx.get_xlim()
    bx.plot(lim, lim, color=INK_2, linewidth=0.8)
    bx.set_xscale("log")
    bx.set_yscale("log")
    plain_log(bx.xaxis)
    plain_log(bx.yaxis)
    style(bx, "Prefill computed per call", "tokens (log scale)")
    bx.set_xlabel("new tokens of the call (log scale)", color=INK_2, fontsize=9)
    bx.legend(frameon=False, fontsize=8, labelcolor=INK)
    footer(fig, files)
    return save(fig, out, "m8_ttft")


# --------------------------------------------------------------------------- figure 3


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


def labels(spec: list[str], self_bound: str | None, mtbench: str | None, out: str) -> str:
    fig, (ax,) = figure(
        "Draft acceptance by what the agent is writing",
        "Accepted / proposed draft tokens, by the label of the position proposed for (95% intervals: "
        "trajectories resampled).\nUnder each group: its share of the output tokens.", panels=1)
    shares, groups = {}, list(ALPHA_LABELS)
    series, errs = {}, {}
    # One series per gamma, whether the gammas come from separate files or from the arms of
    # one --ablate spec run.
    by_gamma: dict[str, list[list[dict]]] = defaultdict(list)
    for f in spec:
        for agg, srows in runs_of(f, "spec"):
            by_gamma[agg["spec_gamma"]].append(srows)
    for gamma, runs in sorted(by_gamma.items(), key=lambda kv: int(kv[0])):
        per = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        tokens = defaultdict(int)
        for srows in runs:
            for r in srows:
                c = per[r["label"]][r["trajectory"]]
                c[0] += int(r["proposed"])
                c[1] += int(r["accepted"])
                tokens[r["label"]] += int(r["tokens"])
        total = sum(tokens.values())
        shares = shares or {lab: tokens[lab] / total for lab in groups}
        vals, lo_hi = [], []
        for lab in groups:
            p = sum(v[0] for v in per[lab].values())
            a = sum(v[1] for v in per[lab].values())
            vals.append(a / p if p else 0.0)
            lo_hi.append(bootstrap({k: tuple(v) for k, v in per[lab].items()}) if p else (0.0, 0.0))
        series[f"gamma {gamma}"] = vals
        errs[f"gamma {gamma}"] = lo_hi
    if mtbench:
        groups.append("MT-Bench")
        a = statistics.median(float(r["spec_alpha"]) for r in rows(mtbench))
        for k in series:
            series[k].append(a if k.endswith(rows(mtbench)[0]["spec_gamma"]) else 0.0)
            errs[k].append((series[k][-1], series[k][-1]))
    n = len(series)
    span = 0.78
    for i, (name, vals) in enumerate(series.items()):
        xs = [g + (i - (n - 1) / 2) * (span / n) for g in range(len(groups))]
        lo = [v - e[0] for v, e in zip(vals, errs[name])]
        hi = [e[1] - v for v, e in zip(vals, errs[name])]
        ax.bar(xs, vals, span / n - 0.02, color=SERIES[i % len(SERIES)], edgecolor=SURFACE, linewidth=2,
               yerr=[lo, hi], ecolor=INK_2, capsize=2, label=name, hatch=None if i == 0 else "//")
        for x, v in zip(xs, vals):
            if v:
                ax.text(x, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
    if self_bound:
        b = statistics.median(float(r["spec_alpha"]) for r in rows(self_bound))
        ax.axhline(b, color=INK_2, linestyle="--", linewidth=1)
        ax.text(-0.45, b + 0.015, f"self-speculation bound {b:.2f}", ha="left", va="bottom", fontsize=8, color=INK_2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{g}\n{shares[g]:.0%}" if g in shares else g for g in groups], fontsize=9, color=INK_2)
    ax.set_ylim(0, 1.08)
    style(ax, "Acceptance by label", "accepted / proposed")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    footer(fig, spec + [f for f in (self_bound, mtbench) if f])
    return save(fig, out, "m8_labels")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="figure", required=True)
    p = sub.add_parser("pressure")
    p.add_argument("--agent", nargs="+", required=True)
    p.add_argument("--chat", nargs="*", default=[])
    t = sub.add_parser("ttft")
    t.add_argument("--runs", nargs="+", required=True)
    lab = sub.add_parser("labels")
    lab.add_argument("--spec", nargs="+", required=True)
    lab.add_argument("--self-bound", default=None)
    lab.add_argument("--mtbench", default=None)
    for s in (p, t, lab):
        s.add_argument("--out", required=True, help="directory for the PNG")
    a = ap.parse_args()
    if a.figure == "pressure":
        print(pressure(a.agent, a.chat, a.out))
    elif a.figure == "ttft":
        print(ttft(a.runs, a.out))
    else:
        print(labels(a.spec, a.self_bound, a.mtbench, a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
