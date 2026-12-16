"""Count sglang's retractions and prefill tokens per serving run, from its server logs.

sglang does not report retractions to the load generator, so the `preemptions`
column of the serving CSVs is empty on its rows. Its scheduler logs every
retraction and every prefill batch, and those lines are the only record:

  [2026-12-08 12:47:27] KV cache pool is full. Retract requests. #retracted_reqs: 1,
      #new_tokens_gained: 1185, #new_token_ratio: 0.5194 -> 0.7812
  [2026-12-08 12:47:27] Prefill batch, #new-seq: 3, #new-token: 3072, #cached-token: 0, ...

For every sglang row of the given serving CSVs (one run of one arm at one
concurrency) this script reads the server log the run's sidecar names
(`environment.server_env.log`) and sums those lines inside the run's window.
The window is the whole load-generator call at that concurrency, from
"Starting benchmark with concurrency" to "Filtering out first" in its
`genai_bench.log`, warm-up included. This engine's own counters in the
sidecar (`per_concurrency.c<N>.engine`) cover the same call, so the two are
counted over the same span.

Columns:
  retract_events          retraction log lines in the window
  retracted_reqs          sum of #retracted_reqs (comparable to this engine's `preemptions`)
  ratio_before_first / ratio_after_first
                          new_token_ratio at the first retraction in the window:
                          sglang raises its estimate of each running request's
                          remaining length after every retraction
  ratio_after_max         highest new_token_ratio after a retraction in the window
  prefill_batches, prefill_new_tokens, prefill_cached_tokens
                          sums over the window's prefill batches
  recompute_upper_bound   retracted_reqs * tokens_per_request / prefill_new_tokens:
                          a retracted request recomputes at most its prompt plus the
                          tokens it had generated (1,024 + 256 for D(1024,256))
  server_log, server_log_sha256
                          the log file read, by name and content hash. The logs
                          are not in the repository; the hash identifies the copy
                          these counts came from.

Timestamps in both logs are the instance's local time, second resolution.

Usage:
  python3 -m bench.sglang_retractions --logs DIR \
      --serving results/h800/m10_2_serving_06b.csv results/h800/m10_2_serving_8b.csv \
      --out results/h800/m10_2_sglang_retractions.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import re
import sys

RE_TS = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
RE_PREFILL = re.compile(
    r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] Prefill batch, #new-seq: (\d+), "
    r"#new-token: (\d+), #cached-token: (\d+)")
RE_RETRACT = re.compile(
    r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] KV cache pool is full\. Retract requests\. "
    r"#retracted_reqs: (\d+)(?:.*#new_token_ratio: ([0-9.]+) -> ([0-9.]+))?")
SCENARIO_TOKENS = re.compile(r"^D\((\d+),(\d+)\)$")

COLUMNS = [
    "run_id", "arm", "model", "scenario", "concurrency", "window_start", "window_end",
    "retract_events", "retracted_reqs", "ratio_before_first", "ratio_after_first",
    "ratio_after_max", "prefill_batches", "prefill_new_tokens", "prefill_cached_tokens",
    "recompute_upper_bound", "server_log", "server_log_sha256",
]


def window(rawdir: str, concurrency: int) -> tuple[str, str]:
    path = os.path.join(rawdir, f"c{concurrency}", "genai_bench.log")
    start = end = None
    with open(path, errors="replace") as fh:
        for line in fh:
            if start is None and "Starting benchmark with concurrency" in line:
                start = RE_TS.search(line).group(1)
            elif end is None and "Filtering out first" in line:
                end = RE_TS.search(line).group(1)
    if not (start and end):
        raise SystemExit(f"no benchmark window in {path}")
    return start, end


def parse_log(path: str) -> tuple[list, list]:
    prefill, retract = [], []
    with open(path, errors="replace") as fh:
        for line in fh:
            m = RE_PREFILL.match(line)
            if m:
                prefill.append((m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))))
                continue
            m = RE_RETRACT.match(line)
            if m:
                before = float(m.group(3)) if m.group(3) else None
                after = float(m.group(4)) if m.group(4) else None
                retract.append((m.group(1), int(m.group(2)), before, after))
    return prefill, retract


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sidecars(serving_csv: str) -> dict:
    stem = serving_csv[: -len(".csv")]
    out = {}
    for path in glob.glob(f"{stem}.2*.sidecar.json"):
        with open(path) as fh:
            d = json.load(fh)
        out[d["run_id"]] = d
    return out


def fmt_ratio(x):
    return "" if x is None else f"{x:.4f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--logs", required=True, help="directory holding the sglang server logs")
    ap.add_argument("--serving", nargs="+", required=True, help="serving CSVs whose sglang rows to count")
    ap.add_argument("--arm-prefix", default="sglang", help="rows whose arm starts with this are counted")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    results_dir = os.path.dirname(args.serving[0])
    parsed: dict[str, tuple[list, list, str]] = {}
    rows = []
    for serving_csv in args.serving:
        scs = sidecars(serving_csv)
        with open(serving_csv, newline="") as fh:
            serving_rows = [r for r in csv.DictReader(fh) if r["arm"].startswith(args.arm_prefix)]
        for r in serving_rows:
            sc = scs[r["run_id"]]
            log_name = sc["environment"]["server_env"]["log"]
            if log_name not in parsed:
                log_path = os.path.join(args.logs, log_name)
                parsed[log_name] = (*parse_log(log_path), sha256(log_path))
            prefill, retract, digest = parsed[log_name]
            c = int(r["concurrency"])
            t0, t1 = window(os.path.join(results_dir, sc["raw"]), c)
            pre = [x for x in prefill if t0 <= x[0] <= t1]
            ret = [x for x in retract if t0 <= x[0] <= t1]
            new_tokens = sum(x[2] for x in pre)
            retracted = sum(x[1] for x in ret)
            m = SCENARIO_TOKENS.match(r["scenario"])
            per_request = int(m.group(1)) + int(m.group(2)) if m else None
            bound = (f"{retracted * per_request / new_tokens:.6f}"
                     if per_request and new_tokens else "")
            afters = [x[3] for x in ret if x[3] is not None]
            rows.append({
                "run_id": r["run_id"],
                "arm": r["arm"],
                "model": sc["config"].get("model_name", ""),
                "scenario": r["scenario"],
                "concurrency": c,
                "window_start": t0,
                "window_end": t1,
                "retract_events": len(ret),
                "retracted_reqs": retracted,
                "ratio_before_first": fmt_ratio(ret[0][2] if ret else None),
                "ratio_after_first": fmt_ratio(ret[0][3] if ret else None),
                "ratio_after_max": fmt_ratio(max(afters) if afters else None),
                "prefill_batches": len(pre),
                "prefill_new_tokens": new_tokens,
                "prefill_cached_tokens": sum(x[3] for x in pre),
                "recompute_upper_bound": bound,
                "server_log": log_name,
                "server_log_sha256": digest,
            })

    rows.sort(key=lambda x: (x["model"], x["arm"], x["concurrency"], x["run_id"]))
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows from {len(parsed)} server logs -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
