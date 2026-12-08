"""A short benchmark that a change has to clear before it is merged.

The point of a gate is that it measures the same thing every time, so the
workload is written down here rather than taken from the command line: a
caliber that can be adjusted per run cannot detect anything. The baseline file
``results/<device>/gate_baseline.json`` records the reference commit and the
exact arguments; if the arguments no longer match, the gate refuses to run
instead of subtracting two numbers that were never comparable.

The verdict is relative and taken within one session. On this machine the same
code has read +2.6-3.1% on one day and -3.6-3.7% on another against a baseline
recorded earlier (``results/rtx4060-laptop/m5_2_gate_drift_*.csv``), with the
GPU clock at its ceiling both times -- more than half the threshold, from
nothing the repository did. So the gate checks the reference commit out
into a temporary worktree, runs it and the working commit alternately in four processes
per arm (reference, current, current, reference), and compares the medians of
all their runs. A drift that is linear in time lands on both sides equally, and
the two reference processes say how much the session itself moved: when they
disagree by more than half the threshold, the verdict is "inconclusive" rather
than pass or fail. The number recorded in the baseline file is still printed
next to the reference's number, as a running record of drift across sessions.

The reference is the commit the baseline file names, not the parent commit:
comparing each change only with the one before lets five 2% regressions in a
row each pass.

Two arms, because one does not cover the engine:

- ``unique`` -- 256 requests with no shared prefix. Decode-bound; four separate
  processes of three runs each on one commit stayed inside 0.81%
  (``results/rtx4060-laptop/m5_1_block_backend.csv``).
- ``shared`` -- the same requests behind a shared prefix, so that the prefix
  cache is on the measured path. Without it a regression in the radix tree
  costs nothing the gate can see.

The gate fails on a gain above the threshold as well. A reference that is only
ever allowed to be met drifts downwards in usefulness: once throughput has
improved and the reference has not, the next real regression falls from a
higher place and still clears the line.

    python -m bench.gate            # check the working commit against the reference
    python -m bench.gate --update   # make the working commit the reference

Runs are written to a temporary directory, not to ``results/``: only the
baseline file belongs in the record.

The caliber follows the device. The one above is the development laptop's
(``rtx4060``). On a rented H800 (``h800``) three arms cover the paths most of
that platform's numbers take: host and scheduling with the reference operators
(0.6B, no shared prefix), the radix path (0.6B, shared prefixes), and the GPU
path (8B on fused operators). Instances are not fixed and two of the same model
differ by several percent, so absolute numbers do not carry from one session to
the next and there is no baseline file: the reference commit is named on the
command line, the comparison is the same within-session bracketing, and each
run can leave a record (``--record``) with the instance, both commits and every
measurement, so that drift is only ever compared between records of one
instance.

    python -m bench.gate --reference COMMIT [--current COMMIT] [--arms A,B] [--record PATH]

``--current`` runs the current side from a checkout of that commit as well
(the working tree otherwise, which must be clean); ``--arms`` runs a subset;
``--shrink K`` cuts every arm to 1/K of its requests and one run per process,
to check that the gate runs at all -- its verdict carries no weight.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import functools
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time

from bench import sidecar
from bench.revisions import resolve_commit

# The caliber. Shared by both arms; 256 requests, a run of about seven seconds.
# Taken from the block-backend comparison, whose repeated runs are what the
# threshold below is justified against.
COMMON = [
    "--groups", "16",
    "--per-group", "16",
    "--suffix-len", "32",
    "--output-len", "96",
    "--rounds", "3",
    # Pinned, not left to the engine's own sizing. Without this the pool is
    # derived from whatever GPU memory happens to be free, which on a desktop
    # machine moves by hundreds of megabytes between one day and the next; a
    # larger pool preempts less and reads as a throughput gain that no change
    # to this repository caused. A run that cannot get these tokens fails
    # rather than quietly taking fewer.
    "--kv-pool-tokens", "32768",
]

ARMS = {
    # No prefix is shared, so every request pays its own prefill.
    "unique": COMMON + ["--workload", "unique", "--prefix-len", "96"],
    # Sixteen groups of sixteen requests behind a 512-token shared prefix: the
    # second request of each group onwards should find it in the prefix cache.
    "shared": COMMON + ["--workload", "shared", "--prefix-len", "512"],
}

# The H800 caliber. Pools are pinned at sizes any 80 GB instance has room for (about half of
# each model's full pool), for the same reason as above: a pool that follows the free memory
# of the instance moves the number with nothing the repository did. The warm-up window is the
# platform's 30 s, the same on both sides.
H800_WARMUP = ["--warmup-min-s", "30"]
H800_ARMS = {
    # Host and scheduling on the reference operators: 1,024 requests with no shared prefix,
    # 256 tokens out each.
    "h800_06b_unique": [
        "--model", "0.6B", "--workload", "unique", "--groups", "64", "--per-group", "16",
        "--prefix-len", "96", "--suffix-len", "32", "--output-len", "256",
        "--max-running", "256", "--cuda-graph-max-bs", "256", "--kv-pool-tokens", "335000",
        "--rounds", "3", *H800_WARMUP,
    ],
    # The same requests behind a 512-token prefix shared within each group of 16: the radix path.
    "h800_06b_shared": [
        "--model", "0.6B", "--workload", "shared", "--groups", "64", "--per-group", "16",
        "--prefix-len", "512", "--suffix-len", "32", "--output-len", "256",
        "--max-running", "256", "--cuda-graph-max-bs", "256", "--kv-pool-tokens", "335000",
        "--rounds", "3", *H800_WARMUP,
    ],
    # The GPU path: the 8B model on fused operators, 512 requests.
    "h800_8b_fused": [
        "--model", "8B", "--fused-ops", "--attn-workspace-mb", "512", "--workload", "unique",
        "--groups", "32", "--per-group", "16", "--prefix-len", "96", "--suffix-len", "32",
        "--output-len", "256", "--max-running", "128", "--cuda-graph-max-bs", "128",
        "--kv-pool-tokens", "200000", "--rounds", "3", *H800_WARMUP,
    ],
}

CALIBERS = {"rtx4060": ARMS, "h800": H800_ARMS}

# Five percent: far enough outside the measured run-to-run spread that an alarm
# is worth acting on, close enough that a real regression cannot hide under it.
TOLERANCE = 0.05
# When the reference moves this much between its two processes within one
# session, the session is too unsteady for a 5% verdict to mean anything.
UNSTEADY = TOLERANCE / 2
# Process order per arm: the reference brackets the working commit, so a drift
# that is linear in time costs both sides the same.
ORDER = ("reference", "current", "current", "reference")

BASELINE_NAME = "gate_baseline.json"


def measure(arm: str, out_dir: str, extra: list[str], tree: str | None = None,
            arms: dict | None = None) -> dict:
    """Run one arm in one process and return its rows' throughput, or raise on a failed run.

    ``tree``: a checkout of another commit to run instead of the working tree.
    It is a git worktree, so the run records that commit through git like any
    other; an exported copy without git would leave commits older than the
    ``MINISERVE_GIT`` override unable to say what they are.
    ``arms``: the caliber the arm belongs to (default: the laptop's).
    """
    args = (ARMS if arms is None else arms)[arm]
    argv = [sys.executable, "-m", "bench.offline", *args, *extra,
            "--results-dir", out_dir, "--out", f"gate_{arm}"]
    env = None if tree is None else dict(os.environ, PYTHONPATH=tree)
    r = subprocess.run(argv, cwd=tree, env=env)
    if r.returncode != 0:
        raise SystemExit(f"gate: the {arm} arm did not complete (exit {r.returncode})")
    with open(f"{out_dir}/gate_{arm}.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    tok_s = sorted(float(row["output_tok_s"]) for row in rows)
    if not tok_s:
        raise SystemExit(f"gate: the {arm} arm produced no rows")
    return {
        "tok_s": round(statistics.median(tok_s), 1),
        "runs": tok_s,
        "spread": round((tok_s[-1] - tok_s[0]) / statistics.median(tok_s), 4),
        "commit": rows[0]["git_commit"],
        "args": args,
    }


@contextlib.contextmanager
def checkout(commit: str, dest: str):
    """A detached worktree of ``commit`` at ``dest`` for the duration of the block.

    Removed afterwards, including on failure; a worktree left behind by a
    killed process is cleared by the next ``git worktree prune``.
    """
    reference = resolve_commit(commit)
    r = subprocess.run(["git", "worktree", "add", "--detach", "--quiet", dest, reference])
    if r.returncode != 0:
        raise SystemExit(f"gate: could not check out reference commit {commit}")
    try:
        yield dest
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", dest])


def run_abba(arm: str, tmp: str, extra: list[str], ref_tree: str, run=measure,
             cur_tree: str | None = None) -> dict:
    """Four processes of one arm in ORDER; returns every process's result by side.
    ``cur_tree``: a checkout to run the current side from (default: the working tree)."""
    sides = {"reference": [], "current": []}
    for k, side in enumerate(ORDER):
        print(f"--- {arm} [{k + 1}/{len(ORDER)}] {side}", flush=True)
        if side == "reference":
            sides[side].append(run(arm, f"{tmp}/{arm}_{k}", [], tree=ref_tree))
        elif cur_tree is None:
            sides[side].append(run(arm, f"{tmp}/{arm}_{k}", extra))
        else:
            sides[side].append(run(arm, f"{tmp}/{arm}_{k}", extra, tree=cur_tree))
    return sides


def judge(arm: str, sides: dict, recorded: dict | None = None,
          faster_hint: str | None = None) -> tuple[str, str]:
    """Verdict for one arm: ("pass" | "fail" | "inconclusive", line to print).
    ``faster_hint``: what to do about a gain past the threshold (default: the baseline file's way)."""
    ref_runs = [x for m in sides["reference"] for x in m["runs"]]
    cur_runs = [x for m in sides["current"] for x in m["runs"]]
    ref, cur = statistics.median(ref_runs), statistics.median(cur_runs)
    ratio = cur / ref
    first, last = (m["tok_s"] for m in sides["reference"])
    wander = abs(last - first) / ref
    delta = (f"{cur:.1f} vs {ref:.1f} tok/s ({ratio - 1:+.1%}; reference moved {wander:.1%} "
             f"within the session)")
    drift = ""
    if recorded is not None:
        drift = f"\n      reference now vs recorded {recorded['tok_s']}: {ref / recorded['tok_s'] - 1:+.1%}"
    if wander > UNSTEADY:
        return "inconclusive", (f"{arm}: INCONCLUSIVE  {delta}: the reference itself moved more than "
                                f"{UNSTEADY:.1%}; rerun when the machine is steady{drift}")
    if ratio < 1 - TOLERANCE:
        return "fail", f"{arm}: REGRESSED  {delta}{drift}"
    if ratio > 1 + TOLERANCE:
        hint = faster_hint or "rerun with --update so the next change is measured against this."
        return "fail", (f"{arm}: FASTER than the reference by more than {TOLERANCE:.0%}  {delta}\n"
                        f"      {hint}{drift}")
    return "pass", f"{arm}: ok  {delta}{drift}"


def uncommitted() -> bool:
    """Tracked files differ from HEAD. Checked before anything runs: the
    reference goes first, and a refusal after its first process would cost a
    minute to say what one command can."""
    out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                         capture_output=True, text=True, check=True).stdout
    return bool(out.strip())


def host_state() -> str:
    raw = os.environ.get("MINISERVE_HOST_POWER")
    return raw if raw else "(not recorded)"


# ---------------------------------------------------------------------------- the H800 caliber

# Options that only the H800 caliber takes (it keeps no baseline file); the laptop's refuses them.
H800_ONLY = ("reference", "current", "arms", "record", "shrink")
H800_FASTER = "if the gain is meant, make this commit the reference (--reference) of the next comparison."


def caliber_of(profile) -> str:
    """The caliber of a device profile: ``h800`` for every H800 spelling (they share one results
    directory), the laptop's for anything else -- which is what the gate ran before there was a choice."""
    return "h800" if os.path.basename(profile.results_dir.rstrip("/")) == "h800" else "rtx4060"


def pick_arms(caliber: dict, names: str | None) -> dict:
    """The arms named in a comma-separated list, in the caliber's order (all of them for None)."""
    if names is None:
        return dict(caliber)
    wanted = [n for n in names.split(",") if n]
    unknown = [n for n in wanted if n not in caliber]
    if unknown or not wanted:
        raise ValueError(f"unknown arm(s) {unknown or names!r}; this caliber has {', '.join(caliber)}")
    return {arm: args for arm, args in caliber.items() if arm in wanted}


def shrink(args: list[str], k: int) -> list[str]:
    """An arm cut to 1/k of its request groups (the requests per group unchanged) and one run per
    process: enough to see the gate run end to end, not enough to judge anything."""
    out = list(args)
    i = out.index("--groups")
    groups = int(out[i + 1])
    if k < 1 or groups % k:
        raise ValueError(f"--shrink {k} does not divide the arm's {groups} request groups")
    out[i + 1] = str(groups // k)
    out[out.index("--rounds") + 1] = "1"
    return out


def arm_record(sides: dict, verdict: str, args: list[str]) -> dict:
    """Every measurement of one arm and the numbers its verdict was taken from (as in ``judge``)."""
    ref = statistics.median([x for m in sides["reference"] for x in m["runs"]])
    cur = statistics.median([x for m in sides["current"] for x in m["runs"]])
    first, last = (m["tok_s"] for m in sides["reference"])

    def strip(m):
        return {k: v for k, v in m.items() if k != "args"}

    return {
        "args": args,
        "reference": {"median_tok_s": ref, "processes": [strip(m) for m in sides["reference"]]},
        "current": {"median_tok_s": cur, "processes": [strip(m) for m in sides["current"]]},
        "ratio": round(cur / ref, 4),
        "reference_moved": round(abs(last - first) / ref, 4),
        "verdict": verdict,
    }


def overall(verdicts: dict) -> tuple[str, int]:
    """The gate's verdict over its arms and the exit code that says it."""
    if "inconclusive" in verdicts.values():
        return "inconclusive", 3
    if "fail" in verdicts.values():
        return "fail", 1
    return "pass", 0


def main_h800(args: argparse.Namespace, device: str) -> int:
    """The H800 caliber: no baseline file, the reference commit named; optionally a record."""
    if args.update or args.baseline is not None or args.repeat != 1:
        print("gate: the h800 caliber keeps no baseline file (no --update, --repeat or --baseline); "
              "name the reference with --reference", file=sys.stderr)
        return 2
    if not args.reference:
        print("gate: the h800 caliber needs --reference COMMIT", file=sys.stderr)
        return 2
    try:
        arms = pick_arms(H800_ARMS, args.arms)
        if args.shrink is not None:
            arms = {arm: shrink(a, args.shrink) for arm, a in arms.items()}
        ref_commit = resolve_commit(args.reference)
        cur_commit = resolve_commit(args.current if args.current else "HEAD")
    except ValueError as e:
        print(f"gate: {e}", file=sys.stderr)
        return 2
    host_before = host_state()
    print(f"gate: host {host_before}", flush=True)
    if args.current is None and not args.allow_dirty and uncommitted():
        print("gate: the working tree has uncommitted changes; commit them first", file=sys.stderr)
        return 2
    if args.shrink is not None:
        print(f"gate: every arm cut to 1/{args.shrink} of its requests and one run per process: "
              "this shows that the gate runs, its verdict carries no weight", flush=True)
    extra = ["--allow-dirty"] if args.allow_dirty else []
    run = functools.partial(measure, arms=arms)
    started = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="miniserve-gate-") as tmp:
        with checkout(ref_commit, f"{tmp}/reference") as ref_tree:
            current = checkout(cur_commit, f"{tmp}/current") if args.current else contextlib.nullcontext()
            with current as cur_tree:
                results = {arm: run_abba(arm, tmp, extra, ref_tree, run=run, cur_tree=cur_tree) for arm in arms}
    elapsed = time.monotonic() - t0
    verdicts = {}
    for arm in arms:
        verdicts[arm], line = judge(arm, results[arm], faster_hint=H800_FASTER)
        print(line)
    verdict, code = overall(verdicts)
    host_after = host_state()
    print(f"gate: host {host_after}", flush=True)
    if args.record:
        rec_arms = {arm: arm_record(results[arm], verdicts[arm], arms[arm]) for arm in arms}
        record = {
            "caliber": "h800",
            "device": device,
            "instance": os.environ.get("MINISERVE_INSTANCE") or platform.node(),
            "reference_commit": ref_commit,
            "current_commit": cur_commit,
            "current_from": "worktree" if args.current else "working tree",
            "inject": os.environ.get("MINISERVE_INJECT", ""),
            "shrink": args.shrink,
            "tolerance": TOLERANCE,
            "unsteady": UNSTEADY,
            "order": list(ORDER),
            "started": started,
            "elapsed_s": round(elapsed, 1),
            "host_before": host_before,
            "host_after": host_after,
            "arms": rec_arms,
            # The largest of every arm's |current - reference| / reference and reference movement:
            # what a comparison of a commit with itself says about the session's resolution.
            "max_deviation": round(max(max(abs(a["ratio"] - 1), a["reference_moved"]) for a in rec_arms.values()), 4),
            "verdict": verdict,
            "exit_code": code,
        }
        os.makedirs(os.path.dirname(args.record) or ".", exist_ok=True)
        with open(args.record, "w") as f:
            json.dump(record, f, indent=2)
            f.write("\n")
        print(f"gate: record written to {args.record}", flush=True)
    side = f"current {cur_commit[:12]} ({'worktree' if args.current else 'working tree'})"
    print(f"gate: {verdict.upper() if verdict != 'pass' else verdict} against reference {ref_commit[:12]}, "
          f"{side} ({elapsed:.0f} s)", flush=True)
    return code


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--update", action="store_true",
                    help="measure the working commit and make it the reference")
    ap.add_argument("--repeat", type=int, default=1,
                    help="with --update: measure this many times and take the median of the medians")
    ap.add_argument("--baseline", default=None, help="default: the device profile's results directory")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="development only: measure uncommitted code")
    g = ap.add_argument_group("h800 caliber (no baseline file)")
    g.add_argument("--reference", default=None, metavar="COMMIT", help="the reference commit (required)")
    g.add_argument("--current", default=None, metavar="COMMIT",
                   help="run the current side from a checkout of COMMIT (default: the clean working tree)")
    g.add_argument("--arms", default=None, metavar="A,B", help="only these arms")
    g.add_argument("--record", default=None, metavar="PATH",
                   help="write the instance, both commits, every measurement and the verdict as JSON")
    g.add_argument("--shrink", type=int, default=None, metavar="K",
                   help="1/K of each arm's requests and one run per process (a rehearsal, not a verdict)")
    args = ap.parse_args()

    device, profile = sidecar.device_profile()
    if caliber_of(profile) == "h800":
        return main_h800(args, device)
    given = [f"--{name}" for name in H800_ONLY if getattr(args, name) is not None]
    if given:
        print(f"gate: {', '.join(given)} belong to the h800 caliber; this device uses the baseline file",
              file=sys.stderr)
        return 2
    path = args.baseline or f"{profile.results_dir}/{BASELINE_NAME}"
    extra = ["--allow-dirty"] if args.allow_dirty else []
    print(f"gate: host {host_state()}", flush=True)

    if args.update:
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="miniserve-gate-") as tmp:
            takes = [{arm: measure(arm, f"{tmp}/{k}_{arm}", extra) for arm in ARMS}
                     for k in range(args.repeat)]
        measured = {}
        for arm in ARMS:
            per_take = sorted(t[arm]["tok_s"] for t in takes)
            pick = min(takes, key=lambda t: abs(t[arm]["tok_s"] - statistics.median(per_take)))
            measured[arm] = dict(pick[arm], takes=per_take)
        commits = {m["commit"] for m in measured.values()}
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump({"device": device, "tolerance": TOLERANCE, "reference_commit": commits.pop(),
                       "arms": measured}, f, indent=2)
            f.write("\n")
        for arm, m in measured.items():
            print(f"{arm}: {m['tok_s']} tok/s  spread {m['spread']:.2%}  takes {m['takes']}")
        print(f"gate: baseline written to {path} ({time.monotonic() - t0:.0f} s)")
        return 0

    if not os.path.exists(path):
        print(f"gate: no baseline at {path}; record one with --update", file=sys.stderr)
        return 2
    with open(path) as f:
        base = json.load(f)
    if base["device"] != device:
        print(f"gate: the baseline is for {base['device']}, this is {device}", file=sys.stderr)
        return 2
    for arm in ARMS:
        was = base["arms"].get(arm)
        if was is None or was["args"] != ARMS[arm]:
            print(f"gate: the baseline has no {arm} arm with the current arguments; rerun with --update",
                  file=sys.stderr)
            return 2
    ref_commit = base.get("reference_commit") or base["arms"]["unique"]["commit"]
    if not args.allow_dirty and uncommitted():
        print("gate: the working tree has uncommitted changes; commit them first", file=sys.stderr)
        return 2

    t0 = time.monotonic()
    verdicts = {}
    with tempfile.TemporaryDirectory(prefix="miniserve-gate-") as tmp:
        with checkout(ref_commit, f"{tmp}/reference") as ref_tree:
            results = {arm: run_abba(arm, tmp, extra, ref_tree) for arm in ARMS}
    elapsed = time.monotonic() - t0
    for arm in ARMS:
        verdicts[arm], line = judge(arm, results[arm], base["arms"][arm])
        print(line)
    if "inconclusive" in verdicts.values():
        verdict, code = "INCONCLUSIVE", 3
    elif "fail" in verdicts.values():
        verdict, code = "FAIL", 1
    else:
        verdict, code = "pass", 0
    # Everything on one stream: a caller that redirects output wants the
    # verdict next to the lines it followed from, and the exit code is what
    # says pass, fail or inconclusive.
    print(f"gate: {verdict} against reference {ref_commit[:12]} ({elapsed:.0f} s)", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
