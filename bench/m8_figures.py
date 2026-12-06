"""The three figures of the agent-workload study, drawn from result rows only.

Each figure reads the aggregate rows of ``offline.py --workload trace`` runs
(``NAME.csv``) and the per-call or per-label rows written next to them
(``NAME.calls.csv``, ``NAME.spec.csv``), joined on (run_id, run). The files are
given on the command line and printed under the figure, so every line and bar
points at its rows.

    python -m bench.m8_figures pressure --agent results/h800/m8_5_a{4,3,8,2,1,5}.csv \\
        --chat results/h800/m8_5_c{2,1}.csv --gap results/h800/m8_5_a{2,6,7}.csv --out DIR
    python -m bench.m8_figures ttft --runs results/h800/m8_5_b2.csv:radix_on:"cache on" ... --out DIR
    python -m bench.m8_figures labels --spec results/h800/m8_6_s1.csv results/h800/m8_6_s2.csv \\
        [--self-bound results/h800/m8_6_s4.csv] [--mtbench results/h800/m8_6_s3.csv] --out DIR

Runs in the load generator's image, which has matplotlib (as ``bench/charts.py``).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import statistics
from collections import defaultdict

from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

from bench.charts import INK, INK_2, MARKERS, SERIES, SURFACE, figure, plt, style
from bench.m8_readout import bootstrap, per_position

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
    # Autoscaling is lazy: read the limits through the axes, which applies it.
    lo, hi = axis.axes.get_xlim() if axis is axis.axes.xaxis else axis.axes.get_ylim()
    lo, hi = min(lo, hi), max(lo, hi)
    wide = lo > 0 and math.log10(hi / lo) > 2.5
    axis.set_major_locator(LogLocator(base=10, subs=(1.0,) if wide else (1.0, 2.0, 5.0)))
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


def survivals(path: str) -> tuple[dict, list[tuple[float, float, float]]]:
    """(first aggregate row, (survival, gap turnover, admission wait ms) of every call after the
    first of its trajectory, pooled over the file's runs)."""
    out, first = [], None
    for agg, calls in runs_of(path, "calls"):
        first = first or agg
        for c in calls:
            if int(c["k"]) > 0 and c["survival"] != "":
                out.append((float(c["survival"]), num(c["gap_turnover"]) or 0.0, float(c["admit_wait_ms"])))
    return first, out


def cell(path: str) -> str:
    return os.path.basename(path)[: -len(".csv")].split("_")[-1]


def pressure(agent: list[str], chat: list[str], gap: list[str], out: str) -> str:
    fig, (ax, bx) = figure(
        "Prefix reuse across tool calls under pool pressure",
        "Left: share of what the previous call left in the cache that the next call still found (mean, bars: "
        "quartiles; calls\nof all runs of a cell pooled), against rho = trajectories in flight x mean prompt / pool. "
        "Right: the same against the tokens\nother requests wrote into the pool during the gap, in pools "
        "(turnover); cells at one pressure, gaps scaled x0, x1, x4.")
    for i, (label, files) in enumerate((("agent trace, gap x1", agent), ("chat trace", chat))):
        pts = []
        for f in files:
            agg, s = survivals(f)
            if s:
                sv = [x[0] for x in s]
                q1, _, q3 = quartiles(sv)
                pts.append((float(agg["rho"]), q1, statistics.mean(sv), q3, sum(x < 0.5 for x in sv) / len(sv),
                            cell(f)))
        if not pts:
            continue
        pts.sort()
        x = [p[0] for p in pts]
        # The mean can lie outside the quartiles (most calls keep everything, a few lose most), so the
        # quartiles are drawn as their own bars.
        ax.vlines(x, [p[1] for p in pts], [p[3] for p in pts], color=SERIES[i], linewidth=1.2, alpha=0.6)
        ax.plot(x, [p[2] for p in pts], color=SERIES[i], marker=MARKERS[i], linestyle="-",
                label=f"{label}: survival, mean")
        ax.plot(x, [p[4] for p in pts], color=SERIES[i], marker=MARKERS[i], linestyle=":", fillstyle="none",
                label=f"{label}: share of calls below 0.5")
        for p in pts:
            ax.annotate(p[5], (p[0], p[2]), textcoords="offset points", xytext=(5, 4 if i == 0 else -11),
                        fontsize=7, color=INK_2)
    ax.set_xscale("log")
    ax.set_ylim(-0.03, 1.05)
    style(ax, "Survival against pressure", "share")
    plain_log(ax.xaxis)
    ax.set_xlabel("rho (log scale)", color=INK_2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)

    edge = []
    for i, f in enumerate(gap):
        agg, s = survivals(f)
        pts = [(t, v) for v, t, _ in s if t > 0]
        if not pts:
            edge.append((i, f, agg, [v for v, _, _ in s]))
            continue
        lo, hi = math.log10(min(p[0] for p in pts)), math.log10(max(p[0] for p in pts))
        nb = 8
        bins = defaultdict(list)
        for t, v in pts:
            b = min(nb - 1, int((math.log10(t) - lo) / max(hi - lo, 1e-9) * nb))
            bins[b].append((t, v))
        xs = [statistics.median(t for t, _ in v) for _, v in sorted(bins.items())]
        ys = [statistics.mean(v for _, v in v) for _, v in sorted(bins.items())]
        g = float(agg["gap_scale"])
        bx.plot(xs, ys, color=SERIES[i % len(SERIES)], marker=MARKERS[i % len(MARKERS)],
                label=f"{cell(f)}: gap x{g:g}")
    bx.set_xscale("log")
    left = bx.get_xlim()[0]
    for i, f, agg, sv in edge:
        # No gap: every call's turnover is 0, so the cell has no place on a log axis. One point at
        # the left edge, its mean over all calls.
        m = statistics.mean(sv)
        bx.plot([left], [m], color=SERIES[i % len(SERIES)], marker=MARKERS[i % len(MARKERS)], fillstyle="none",
                linestyle="none", markersize=8,
                label=f"{cell(f)}: gap x{float(agg['gap_scale']):g}, turnover 0 (left edge): calls wait for admission")
        bx.annotate(f"{cell(f)} {m:.2f}", (left, m), textcoords="offset points", xytext=(8, -3), fontsize=7,
                    color=INK_2)
    bx.set_xlim(left / 1.6, bx.get_xlim()[1])
    plain_log(bx.xaxis)
    bx.set_ylim(-0.03, 1.05)
    style(bx, "Survival against the gap's turnover", "mean survival")
    bx.set_xlabel("tokens written during the gap / pool (log scale)", color=INK_2, fontsize=9)
    bx.legend(frameon=False, fontsize=8, labelcolor=INK)
    footer(fig, agent + chat + [f for f in gap if f not in agent])
    return save(fig, out, "m8_pressure")


# --------------------------------------------------------------------------- figure 2


def ttft(specs: list[str], out: str, min_calls: int = 10) -> str:
    """``specs``: FILE:ARM:LABEL[:line], one series each (ARM as in the rows' ``arm`` column);
    ``:line`` leaves the series out of the scatter. Three colours, so the fourth series and on are
    told apart by a dashed line and a hollow marker."""
    fig, (ax, bx) = figure(
        "What the first token of the k-th call waits for",
        "Left: median time to first token by call index (indices with at least "
        f"{min_calls} calls). Right: prefill tokens computed per call\nagainst the tokens it brought "
        "(the tool output); the line is y = x, the hollow marks are the whole prompt, what a call without\n"
        "the cache computes. The chat series is left out of the right panel.")
    files = []
    for i, spec in enumerate(specs):
        path, arm, label, *rest = spec.split(":")
        files.append(path)
        calls = [c for agg, cs in runs_of(path, "calls") if agg["arm"] == arm for c in cs]
        byk = defaultdict(list)
        for c in calls:
            byk[int(c["k"])].append(float(c["ttft_ms"]))
        ks = sorted(k for k in byk if len(byk[k]) >= min_calls)
        color, marker = SERIES[i % len(SERIES)], MARKERS[i % len(MARKERS)]
        extra = i >= len(SERIES)
        ax.plot(ks, [statistics.median(byk[k]) for k in ks], color=color, marker=marker, label=label,
                linestyle="--" if extra else "-", fillstyle="none" if extra else "full")
        if rest == ["line"]:
            continue
        new = [int(c["new_tokens"]) for c in calls]
        bx.scatter(new, [max(1, int(c["computed_prefill_tokens"])) for c in calls], s=8, color=color, alpha=0.5,
                   label=label)
        bx.scatter(new, [int(c["prompt_len"]) for c in calls], s=8, facecolors="none", edgecolors=color, alpha=0.25)
    ax.set_yscale("log")
    plain_log(ax.yaxis)
    style(ax, "Time to first token", "ms (log scale)")
    ax.set_xlabel("call index k", color=INK_2, fontsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    bx.set_xscale("log")
    bx.set_yscale("log")
    lim = (min(bx.get_xlim()[0], bx.get_ylim()[0]), max(bx.get_xlim()[1], bx.get_ylim()[1]))
    bx.plot(lim, lim, color=INK_2, linewidth=0.8)
    plain_log(bx.xaxis)
    plain_log(bx.yaxis)
    style(bx, "Prefill computed per call", "tokens (log scale)")
    bx.set_xlabel("new tokens of the call (log scale)", color=INK_2, fontsize=9)
    bx.legend(frameon=False, fontsize=8, labelcolor=INK)
    footer(fig, list(dict.fromkeys(files)))
    return save(fig, out, "m8_ttft")


# --------------------------------------------------------------------------- figure 3


def spec_counts(path: str) -> dict[str, list[dict[str, list[int]]]]:
    """gamma -> per run: label -> trajectory -> [proposed, accepted, tokens]."""
    out: dict[str, list] = defaultdict(list)
    for agg, srows in runs_of(path, "spec"):
        per = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
        for r in srows:
            c = per[r["label"]][r["trajectory"]]
            c[0] += int(r["proposed"])
            c[1] += int(r["accepted"])
            c[2] += int(r["tokens"])
        out[agg["spec_gamma"]].append(per)
    return out


def labels(spec: list[str], self_bound: str | None, mtbench: str | None, out: str) -> str:
    """Acceptance by label, leaving out ``past_end`` (positions past the agent's own output, which a
    fixed-length replay generates but the agent never wrote). Under each group, its share of the
    output inside the agent's text and the per-position acceptance p (alpha = (p + ... + p^gamma) /
    gamma) of each gamma: the quantity comparable across gammas."""
    fig, (ax,) = figure(
        "Draft acceptance by what the agent is writing",
        "Accepted / proposed draft tokens, by the label of the position proposed for, positions past the "
        "agent's own output\nleft out (95% intervals: trajectories resampled). Under each group: its share "
        "of the output, and the per-position\nacceptance p for gamma 2 / 4 (alpha = (p + ... + p^gamma) / gamma).",
        panels=1)
    groups = list(ALPHA_LABELS) + ["all"]
    by_gamma: dict[str, list] = defaultdict(list)
    for f in spec:
        for g, runs in spec_counts(f).items():
            by_gamma[g] += runs
    series, errs, ps, shares = {}, {}, defaultdict(list), {}
    for gamma, runs in sorted(by_gamma.items(), key=lambda kv: int(kv[0])):
        merged = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
        for per in runs:
            for lab, trajs in per.items():
                if lab == "past_end":
                    continue
                for t, c in trajs.items():
                    for j in range(3):
                        merged[lab][t][j] += c[j]
                        merged["all"][t][j] += c[j]
        total = sum(c[2] for c in merged["all"].values())
        shares = shares or {lab: sum(c[2] for c in merged[lab].values()) / total for lab in ALPHA_LABELS}
        vals, lo_hi = [], []
        for lab in groups:
            p = sum(c[0] for c in merged[lab].values())
            a = sum(c[1] for c in merged[lab].values())
            vals.append(a / p if p else math.nan)
            lo_hi.append(bootstrap({k: (v[0], v[1]) for k, v in merged[lab].items()}) if p else (0.0, 0.0))
            ps[lab].append(per_position(a / p, int(gamma)) if p else 0.0)
        series[f"gamma {gamma}"] = vals
        errs[f"gamma {gamma}"] = lo_hi
    if mtbench:
        groups.append("MT-Bench")
        mrow = rows(mtbench)
        a = statistics.median(float(r["spec_alpha"]) for r in mrow)
        for k, vals in series.items():
            vals.append(a if k == f"gamma {mrow[0]['spec_gamma']}" else math.nan)
            errs[k].append((a, a))
        ps["MT-Bench"] = [per_position(a, int(mrow[0]["spec_gamma"]))]
    n = len(series)
    span = 0.78
    for i, (name, vals) in enumerate(series.items()):
        xs = [g + (i - (n - 1) / 2) * (span / n) for g in range(len(groups))]
        lo = [0.0 if math.isnan(v) else v - e[0] for v, e in zip(vals, errs[name])]
        hi = [0.0 if math.isnan(v) else e[1] - v for v, e in zip(vals, errs[name])]
        ax.bar(xs, vals, span / n - 0.02, color=SERIES[i % len(SERIES)], edgecolor=SURFACE, linewidth=2,
               yerr=[lo, hi], ecolor=INK_2, capsize=2, label=name, hatch=None if i == 0 else "//")
        for x, v in zip(xs, vals):
            if not math.isnan(v):
                ax.text(x, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
    if self_bound:
        sb = spec_counts(self_bound)
        (g, runs), = sb.items()
        pr = sum(c[0] for per in runs for lab, tr in per.items() if lab != "past_end" for c in tr.values())
        ac = sum(c[1] for per in runs for lab, tr in per.items() if lab != "past_end" for c in tr.values())
        b = ac / pr
        ax.axhline(b, color=INK_2, linestyle="--", linewidth=1)
        ax.text(-0.45, b + 0.015, f"self-speculation bound (gamma {g}) {b:.2f}", ha="left", va="bottom", fontsize=8,
                color=INK_2)

    def tick(g: str) -> str:
        p = " / ".join(f"{x:.2f}"[1:] for x in ps[g])
        head = f"{g}\n{shares[g]:.0%}" if g in shares else (f"{g}\n100%" if g == "all" else f"{g}\n")
        return f"{head}\np {p}"

    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([tick(g) for g in groups], fontsize=8, color=INK_2)
    ax.set_ylim(0, 1.08)
    style(ax, "Acceptance by label", "accepted / proposed")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper right", bbox_to_anchor=(1.0, 0.92))
    footer(fig, spec + [f for f in (self_bound, mtbench) if f])
    return save(fig, out, "m8_labels")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="figure", required=True)
    p = sub.add_parser("pressure")
    p.add_argument("--agent", nargs="+", required=True)
    p.add_argument("--chat", nargs="*", default=[])
    p.add_argument("--gap", nargs="*", default=[], help="cells at one pressure with different gap scales")
    t = sub.add_parser("ttft")
    t.add_argument("--runs", nargs="+", required=True, help="FILE:ARM:LABEL, one series each")
    lab = sub.add_parser("labels")
    lab.add_argument("--spec", nargs="+", required=True)
    lab.add_argument("--self-bound", default=None)
    lab.add_argument("--mtbench", default=None)
    for s in (p, t, lab):
        s.add_argument("--out", required=True, help="directory for the PNG")
    a = ap.parse_args()
    if a.figure == "pressure":
        print(pressure(a.agent, a.chat, a.gap, a.out))
    elif a.figure == "ttft":
        print(ttft(a.runs, a.out))
    else:
        print(labels(a.spec, a.self_bound, a.mtbench, a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
