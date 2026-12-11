"""Reading an Nsight Systems timeline of bench/offline.py: where a capture window's time goes.

Input: a report (``.nsys-rep``, exported to SQLite next to it with ``nsys export``) or its SQLite
export. The window is the NVTX range ``window`` (``--profile-window``), else ``measure``, else
the whole capture. Inside it:

* GPU: busy fraction (the union of kernels, graph replays, copies and sets) and the idle gaps
  between busy intervals, by length.
* Steps: each NVTX range ``step`` is paired with the mark that follows it (``decode 4``, with
  ``--nvtx-detail`` ``decode 4 w12``: requests left waiting). GPU work is attributed to the
  step whose host range launched it (runtime call -> correlation id -> kernel or graph replay);
  per phase and batch size: host time, GPU time, the GPU span from first to last kernel, the
  period to the next step and the share of it the GPU was busy. With waiting counts, steps with
  requests waiting for admission are reported apart.
* Host ranges: count, total, median, p99 and share of the window for ``step``, ``schedule``,
  ``preempt``, ``evict`` and the speculative round's ``draft_prefill`` / ``propose`` /
  ``draft_extend`` / ``draft_decode`` / ``verify`` / ``readback`` / ``settle``, each with the GPU
  time of the work it launched (as M5.4 / M6.4 read a round).
* Kernels by class (``gemm`` / ``attention`` / ``other``, the M6.4 split) and the largest ones by
  time. A graph-level capture (no ``--cuda-graph-trace=node``) shows a replayed graph as one
  interval: its kernels are counted as ``graph``.

Shape, not magnitude: tracing lengthens the host path (M5.7), so step times under nsys are not
measurements; the numbers that are come from the CSV rows of runs without a profiler.

``--per-step CSV`` writes every ``step`` range of the window as a row: its index (from 0, in time
order within the window), the text of the mark after it, host time, the GPU time of the work it
launched (union) and that time by class (``attention``, ``gemm``, ``other``, ``graph``, ``copy``).
With overlap scheduling the mark names the batch the step read back (launched one step earlier),
while the GPU work is that of the batch the step launched; ``bench/offline.py --step-kv-log``
counts at launch with the same indices, so the two files join on the step index. Attention time
inside replayed CUDA Graphs is visible only in a node-level capture (``node_level`` column).

    python -m bench.nsys_window REPORT [REPORT ...] [--json OUT] [--per-step CSV]
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import os
import shutil
import sqlite3
import statistics
import subprocess
import sys
from collections import Counter, defaultdict

HOST_RANGES = ("step", "schedule", "preempt", "evict", "draft_prefill", "propose", "draft_extend",
               "draft_decode", "verify", "readback", "settle")
PHASES = ("prefill", "decode", "mixed")
IDLE_BINS_MS = (0.1, 1.0, 10.0, 100.0)


def category(name: str, full: str = "") -> str:
    """M6.4's split: GEMMs (cuBLAS, CUTLASS, nvjet), attention (FlashInfer), everything else."""
    low = (name + " " + full).lower()
    if "norm" in low:  # FlashInfer's fused norms are CuTe kernels with "cutlass" in the name
        return "other"
    if name == "Kernel2" or any(k in low for k in ("gemm", "gemv", "cutlass", "xmma", "nvjet")):
        return "gemm"
    if any(k in name for k in ("Decode", "Prefill", "MergeStates")) or "flash" in low:
        return "attention"
    return "other"


def to_sqlite(path: str) -> str:
    if path.endswith(".sqlite"):
        return path
    out = path.rsplit(".", 1)[0] + ".sqlite"
    if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(path):
        nsys = shutil.which("nsys")
        if nsys is None:
            raise SystemExit(f"{path}: nsys is not on PATH to export it; pass the .sqlite")
        subprocess.run([nsys, "export", "--type", "sqlite", "--force-overwrite", "true", "-o", out, path], check=True,
                       stdout=subprocess.DEVNULL)
    return out


def _tables(db) -> set[str]:
    return {r[0] for r in db.execute("select name from sqlite_master where type='table'")}


def _cols(db, table) -> set[str]:
    return {r[1] for r in db.execute(f"pragma table_info({table})")}


def _union(intervals):
    """Merge sorted (start, end) intervals."""
    out = []
    for a, b in intervals:
        if out and a <= out[-1][1]:
            if b > out[-1][1]:
                out[-1][1] = b
        else:
            out.append([a, b])
    return out


def _clip(intervals, lo, hi):
    return [(max(a, lo), min(b, hi)) for a, b in intervals if b > lo and a < hi]


def _q(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    i = int(k)
    return xs[i] + (xs[min(i + 1, len(xs) - 1)] - xs[i]) * (k - i)


def _ms(x):
    return None if x is None else round(x / 1e6, 4)


class Timeline:
    def __init__(self, path: str):
        self.path = path
        db = sqlite3.connect(to_sqlite(path))
        tables = _tables(db)
        names = dict(db.execute("select id, value from StringIds")) if "StringIds" in tables else {}
        self.ranges: dict[str, list[tuple[int, int, int]]] = defaultdict(list)  # name -> (start, end, tid)
        self.marks: list[tuple[int, str]] = []
        if "NVTX_EVENTS" in tables:
            tid_col = "globalTid" if "globalTid" in _cols(db, "NVTX_EVENTS") else "0"
            for a, b, text, tid_, gt in db.execute(f"select start, end, text, textId, {tid_col} from NVTX_EVENTS"):
                t = text if text is not None else names.get(tid_)
                if t is None:
                    continue
                if b is None:
                    self.marks.append((a, t))
                else:
                    self.ranges[t].append((a, b, gt))
        self.marks.sort()
        for v in self.ranges.values():
            v.sort()
        # GPU work: (start, end, correlation id, name, full name)
        self.kernels: list[tuple[int, int, int, str, str]] = []
        if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
            for a, b, c, sn, dn in db.execute(
                    "select start, end, correlationId, shortName, demangledName from CUPTI_ACTIVITY_KIND_KERNEL"):
                self.kernels.append((a, b, c, names.get(sn, str(sn)), names.get(dn, "")))
        self.graphs: list[tuple[int, int, int]] = []
        if "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" in tables:
            self.graphs = list(db.execute("select start, end, correlationId from CUPTI_ACTIVITY_KIND_GRAPH_TRACE"))
        self.copies: list[tuple[int, int, int]] = []
        for t in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
            if t in tables:
                self.copies += list(db.execute(f"select start, end, correlationId from {t}"))
        # Host launches, on the thread that runs the steps (the engine's).
        steps = self.ranges.get("step", [])
        main_tid = steps[0][2] if steps else None
        self.launches: list[tuple[int, int]] = []  # (start, correlation id)
        if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
            has_tid = "globalTid" in _cols(db, "CUPTI_ACTIVITY_KIND_RUNTIME")
            q = "select start, correlationId" + (", globalTid" if has_tid else ", 0") + " from CUPTI_ACTIVITY_KIND_RUNTIME"
            self.launches = sorted((a, c) for a, c, gt in db.execute(q) if main_tid is None or not has_tid or gt == main_tid)
        self.launch_t = [a for a, _ in self.launches]
        self.by_corr: dict[int, list[tuple[int, int, str]]] = defaultdict(list)  # corr -> (start, end, class)
        for a, b, c, n, full in self.kernels:
            self.by_corr[c].append((a, b, category(n, full)))
        kernel_corr = {c for _, _, c, _, _ in self.kernels}
        for a, b, c in self.graphs:
            if c not in kernel_corr:  # a graph-level capture: the replay is one interval
                self.by_corr[c].append((a, b, "graph"))
        for a, b, c in self.copies:
            self.by_corr[c].append((a, b, "copy"))
        db.close()
        self.node_level = bool(self.kernels) and not any(k == "graph" for v in self.by_corr.values() for *_, k in v)

    def window(self) -> tuple[str, int, int]:
        for name in ("window", "measure"):
            if self.ranges.get(name):
                a, b, _ = self.ranges[name][0]
                return name, a, b
        pts = [x for a, b, *_ in self.kernels + self.graphs for x in (a, b)] + [a for a, _ in self.marks]
        return "capture", min(pts), max(pts)

    def launched(self, a: int, b: int) -> list[tuple[int, int, str]]:
        """GPU work launched from the engine thread between host times a and b."""
        i, j = bisect.bisect_left(self.launch_t, a), bisect.bisect_right(self.launch_t, b)
        return [x for _, c in self.launches[i:j] for x in self.by_corr.get(c, ())]


PER_STEP_FIELDS = ("report", "step", "start_ms", "mark", "phase", "batch", "waiting", "host_ms", "gpu_ms", "span_ms",
                   "attention_ms", "gemm_ms", "other_ms", "graph_ms", "copy_ms", "node_level")


def analyse(path: str, per_step: list | None = None) -> dict:
    """The summary of one report; with ``per_step`` (a list), one dict per step range is appended to it."""
    tl = Timeline(path)
    wname, ws, we = tl.window()
    wall = we - ws
    # Busy is all GPU work in the window, whoever launched it.
    busy_iv = _union(sorted(_clip(sorted((a, b) for v in tl.by_corr.values() for a, b, _ in v), ws, we)))
    busy = sum(b - a for a, b in busy_iv)
    gaps = [nxt[0] - cur[1] for cur, nxt in zip(busy_iv, busy_iv[1:])]
    if busy_iv:
        gaps = [busy_iv[0][0] - ws] + gaps + [we - busy_iv[-1][1]]
    idle = {}
    lo = 0.0
    for hi in IDLE_BINS_MS + (float("inf"),):
        sel = [g for g in gaps if lo * 1e6 <= g < hi * 1e6]
        idle[f"{lo:g}-{hi:g}ms"] = dict(n=len(sel), total_ms=_ms(sum(sel)))
        lo = hi
    out = dict(file=os.path.basename(path), window=wname, wall_ms=_ms(wall), node_level=tl.node_level,
               gpu_busy_pct=round(100 * busy / wall, 2) if wall else None, gpu_idle_gaps=idle)

    # Steps: each "step" range and the mark after it.
    steps = [(a, b) for a, b, _ in tl.ranges.get("step", []) if a >= ws and b <= we]
    mark_t = [t for t, _ in tl.marks]
    rows = []
    all_steps = [(a, b) for a, b, _ in tl.ranges.get("step", [])]
    starts = [a for a, _ in all_steps]
    for a, b in steps:
        k = bisect.bisect_left(mark_t, b)
        nxt = bisect.bisect_right(starts, a)
        nxt_start = all_steps[nxt][0] if nxt < len(all_steps) else None
        text = tl.marks[k][1] if k < len(tl.marks) and (nxt_start is None or tl.marks[k][0] <= nxt_start) else ""
        parts = text.split()
        if not parts or parts[0] not in PHASES:
            label, waiting = "none", None
        else:
            label = f"{parts[0]} {parts[1]}"
            waiting = int(parts[2][1:]) if len(parts) > 2 and parts[2].startswith("w") else None
        work = tl.launched(a, b)
        u = _union(sorted((x, y) for x, y, _ in work))
        period_end = min(nxt_start, we) if nxt_start is not None else b
        busy_p = sum(y - x for x, y in _clip(busy_iv, a, period_end))
        rows.append(dict(label=label, waiting=waiting, host=b - a, gpu=sum(y - x for x, y in u),
                         span=(u[-1][1] - u[0][0]) if u else 0, period=period_end - a, busy=busy_p,
                         by_class=_class_times(work)))
        if per_step is not None:
            r, cls = rows[-1], rows[-1]["by_class"]
            per_step.append(dict(
                report=os.path.basename(path), step=len(rows) - 1, start_ms=_ms(a - ws), mark=text,
                phase=label.split()[0] if label != "none" else "", batch=int(label.split()[1]) if label != "none" else "",
                waiting="" if waiting is None else waiting, host_ms=_ms(r["host"]), gpu_ms=_ms(r["gpu"]),
                span_ms=_ms(r["span"]), **{f"{k}_ms": _ms(cls.get(k, 0)) for k in ("attention", "gemm", "other", "graph", "copy")},
                node_level=tl.node_level,
            ))
    out["steps"] = _step_summary(rows)
    if any(r["waiting"] is not None for r in rows):
        out["steps_by_waiting"] = {
            "waiting": _step_summary([r for r in rows if r["waiting"]], by_label=False),
            "none_waiting": _step_summary([r for r in rows if r["waiting"] == 0], by_label=False),
        }

    # Host ranges and the GPU time of what they launched.
    hr = {}
    for name in HOST_RANGES:
        iv = [(a, b) for a, b, _ in tl.ranges.get(name, []) if a >= ws and b <= we]
        if not iv:
            continue
        d = [b - a for a, b in iv]
        g = [sum(y - x for x, y, _ in tl.launched(a, b)) for a, b in iv]
        hr[name] = dict(n=len(iv), total_ms=_ms(sum(d)), share_pct=round(100 * sum(d) / wall, 2),
                        median_ms=_ms(_q(d, 0.5)), p99_ms=_ms(_q(d, 0.99)), max_ms=_ms(max(d)),
                        gpu_median_ms=_ms(_q(g, 0.5)))
    out["host_ranges"] = hr

    # Kernels by class and the largest ones, inside the window.
    cls_t, cls_n, top_t, top_n = Counter(), Counter(), Counter(), Counter()
    for a, b, c, n, full in tl.kernels:
        if a >= ws and b <= we:
            k = category(n, full)
            cls_t[k] += b - a
            cls_n[k] += 1
            top_t[n] += b - a
            top_n[n] += 1
    for a, b, c in tl.graphs:
        if a >= ws and b <= we and not tl.node_level:
            cls_t["graph"] += b - a
            cls_n["graph"] += 1
    tot = sum(cls_t.values())
    out["kernel_classes"] = {k: dict(total_ms=_ms(t), share_pct=round(100 * t / tot, 2) if tot else None, n=cls_n[k])
                             for k, t in cls_t.most_common()}
    out["top_kernels"] = [dict(name=n[:60], total_ms=_ms(t), n=top_n[n], mean_us=round(t / top_n[n] / 1e3, 2))
                          for n, t in top_t.most_common(12)]

    # Speculative rounds: propose start to the next propose start.
    props = [a for a, b, _ in tl.ranges.get("propose", []) if a >= ws and b <= we]
    if len(props) > 1:
        walls, busys = [], []
        for p, q in zip(props, props[1:]):
            walls.append(q - p)
            busys.append(sum(y - x for x, y in _clip(busy_iv, p, q)))
        out["spec_rounds"] = dict(n=len(walls), wall_median_ms=_ms(_q(walls, 0.5)), gpu_busy_median_ms=_ms(_q(busys, 0.5)),
                                  busy_pct=round(100 * sum(busys) / sum(walls), 2))
    return out


def _class_times(work):
    c = Counter()
    for a, b, k in work:
        c[k] += b - a
    return c


def _step_summary(rows, by_label=True) -> dict:
    groups = defaultdict(list)
    for r in rows:
        groups[r["label"] if by_label else "all"].append(r)
    out = {}
    for label, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        cls = Counter()
        for r in rs:
            cls.update(r["by_class"])
        out[label] = dict(
            n=len(rs),
            host_median_ms=_ms(_q([r["host"] for r in rs], 0.5)),
            gpu_median_ms=_ms(_q([r["gpu"] for r in rs], 0.5)),
            gpu_span_median_ms=_ms(_q([r["span"] for r in rs], 0.5)),
            period_median_ms=_ms(_q([r["period"] for r in rs], 0.5)),
            period_p99_ms=_ms(_q([r["period"] for r in rs], 0.99)),
            busy_pct=round(100 * sum(r["busy"] for r in rs) / sum(r["period"] for r in rs), 2)
            if sum(r["period"] for r in rs) else None,
            gpu_ms_per_step_by_class={k: _ms(v / len(rs)) for k, v in cls.most_common()},
        )
    return out


def render(r: dict) -> str:
    lines = [f"== {r['file']}  window={r['window']}  {r['wall_ms']:.1f} ms  node_level={r['node_level']}  "
             f"GPU busy {r['gpu_busy_pct']}%"]
    lines.append("  GPU idle gaps: " + "  ".join(f"{k}: {v['n']} ({v['total_ms']} ms)" for k, v in r["gpu_idle_gaps"].items()))
    lines.append("  steps (label: n | host / GPU / span / period median ms | period p99 | busy% | GPU ms per step by class)")
    for label, s in list(r["steps"].items())[:8]:
        lines.append(f"    {label:12s} {s['n']:6d} | {s['host_median_ms']} / {s['gpu_median_ms']} / {s['gpu_span_median_ms']} / "
                     f"{s['period_median_ms']} | {s['period_p99_ms']} | {s['busy_pct']} | {s['gpu_ms_per_step_by_class']}")
    for k, v in r.get("steps_by_waiting", {}).items():
        s = v.get("all")
        if s:
            lines.append(f"    [{k}] n {s['n']}, period median {s['period_median_ms']} ms, busy {s['busy_pct']}%")
    lines.append("  host ranges (n | total ms | share% | median / p99 / max ms | GPU median ms launched)")
    for k, v in r["host_ranges"].items():
        lines.append(f"    {k:13s} {v['n']:7d} | {v['total_ms']} | {v['share_pct']} | {v['median_ms']} / {v['p99_ms']} / "
                     f"{v['max_ms']} | {v['gpu_median_ms']}")
    lines.append("  kernel classes: " + "  ".join(f"{k} {v['total_ms']} ms ({v['share_pct']}%, n {v['n']})"
                                                  for k, v in r["kernel_classes"].items()))
    for t in r["top_kernels"][:8]:
        lines.append(f"    {t['name']:60s} {t['total_ms']} ms  x{t['n']}  {t['mean_us']} us")
    if "spec_rounds" in r:
        s = r["spec_rounds"]
        lines.append(f"  speculative rounds: {s['n']}, wall median {s['wall_median_ms']} ms, GPU busy median "
                     f"{s['gpu_busy_median_ms']} ms ({s['busy_pct']}%)")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--json", default=None, help="write the results as JSON (a list, one per report)")
    ap.add_argument("--per-step", default=None, metavar="CSV", help="write one row per step range (all reports)")
    args = ap.parse_args(argv)
    steps: list | None = [] if args.per_step else None
    res = [analyse(p, steps) for p in args.reports]
    for r in res:
        print(render(r))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)
    if args.per_step:
        with open(args.per_step, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(PER_STEP_FIELDS))
            w.writeheader()
            w.writerows(steps)
        print(f"{len(steps)} step rows written to {args.per_step}")
        if any(not r["node_level"] for r in res):
            print("note: a graph-level capture shows each graph replay as one interval; attention time inside "
                  "graphs is in graph_ms (record with --cuda-graph-trace=node to split it)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
