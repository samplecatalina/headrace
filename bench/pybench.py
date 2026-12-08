"""Pure-Python micro-benchmark for comparing interpreters on one CPU.

The engine's host path (scheduling, block tables, prefix-tree bookkeeping) runs in the Python
interpreter, so its speed depends on two things that change together when the platform changes:
the interpreter (CPython version and build: compiler and flags, shared or static libpython, frame
pointers, PGO / LTO) and the machine (CPU model and clock, a container's CPU quota). Running
several interpreters on the same CPU separates the first from the second: with the CPU and
container held fixed, time ratios between interpreters measure the build and version alone. The
premise, stated with every result, is that a build's effect does not itself depend on the CPU.

Six kernels mimic the Python operations that dominate the host path: a per-request loop reading
attributes of small objects and appending ints to short lists (as when block tables are packed),
dict insert / lookup / delete with int keys (block tables, a prefix tree's children), sorting
tuples by a key function (the scheduler's ordering), calls with keyword arguments, small-integer
arithmetic, and a list comprehension with a sum. Iteration counts are fixed, not adaptive, so
every interpreter does the same work; each kernel returns a checksum, which must agree across
interpreters. Times are reported in ns per iteration.

    python3 bench/pybench.py run [--rounds N] [--scale X]
    python3 bench/pybench.py compare --interp U=/usr/bin/python3.12 --interp P12=/opt/venv/bin/python \\
        [--rounds 5] [--judge P12/U] --out FILE

``run`` makes one discarded warm-up pass over all kernels, then N timed passes, and prints one JSON
object (median ns per iteration per kernel, checksums, interpreter build facts). ``compare`` runs
each interpreter in a fresh process (``PATH -I pybench.py run --rounds 1``), forward in odd rounds
and reversed in even rounds, so a slow drift of clock or temperature falls on every interpreter
alike. Its ratios are geometric means over kernels of the per-kernel median time.

``--judge NUM/DEN`` reads the ratio NUM/DEN as the share of a host-path slowdown an interpreter
change explains. The thresholds are fixed before any measurement: ratio >= 1.40, the interpreter
is the main cause; 1.15 < ratio < 1.40, both the interpreter and the machine contribute;
ratio <= 1.15, it is not the interpreter (by elimination, the CPU or the container). When any
kernel of NUM or DEN varies by more than 5% across rounds ((max - min) / median), the result is
reported as noisy and no verdict is given.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import sysconfig
import time
from pathlib import Path
from typing import Callable

CONFIG_VARS = ("CONFIG_ARGS", "PY_CFLAGS", "PY_CFLAGS_NODIST", "Py_ENABLE_SHARED", "LDFLAGS", "CC")
FACT_KEYS = ("version", "executable", "implementation", "compiler", "sysconfig")
HOST_KEYS = ("cpu_count", "cgroup_cpu_max", "cpu_model", "cpu_mhz_mean", "platform")

INTERPRETER_RATIO = 1.40  # at or above: the interpreter is the main cause
BOTH_RATIO = 1.15  # above (and below INTERPRETER_RATIO): both contribute; at or below: not the interpreter
NOISE_RANGE = 0.05  # a kernel's (max - min) / median across rounds above this: no verdict


# ---------------------------------------------------------------------------------------------
# Kernels: each takes an iteration count and returns an integer checksum


class _Request:
    """A request as the scheduler sees it: a few scalar attributes and a short block list."""

    def __init__(self, rid: int, blocks: list[int]):
        self.rid = rid
        self.blocks = blocks
        self.num_tokens = len(blocks) * 16 - rid % 16
        self.cached = rid % 3


def block_tables(n: int) -> int:
    """Per request: read its attributes and pack its blocks into a fresh list (4-8 appends)."""
    requests = [_Request(i, [(i * 37 + j * 11) % 4096 for j in range(4 + i % 5)]) for i in range(64)]
    total = 0
    for i in range(n):
        req = requests[i & 63]
        row = []
        for block in req.blocks:
            row.append(block)
        row.append(req.num_tokens - req.cached)
        total += row[0] + row[-1] + len(row)
    return total


def dict_churn(n: int) -> int:
    """Per iteration: one insert, one lookup and one delete in a dict of about 512 int keys."""
    table: dict[int, int] = {}
    total = 0
    for i in range(n):
        key = (i * 40503) & 8191
        table[key] = i
        hit = table.get(((i - (i & 15)) * 40503) & 8191)
        if hit is not None:
            total += hit & 1023
        old = ((i - 512) * 40503) & 8191
        if old in table:
            del table[old]
    return total + len(table)


def _order(item: tuple[int, int, int]) -> tuple[int, int]:
    return (-item[0], item[1])


def sort_tuples(n: int) -> int:
    """Per iteration: sort a list of 32 (priority, arrival, rid) tuples by a key function."""
    batches = []
    x = 12345
    for _ in range(16):
        batch = []
        for rid in range(32):
            x = (x * 75 + 74) % 65537
            batch.append((x % 4, x, rid))
        batches.append(batch)
    total = 0
    for i in range(n):
        ordered = sorted(batches[i & 15], key=_order)
        total += ordered[0][2] + ordered[-1][2]
    return total


def _admit(rid: int, tokens: int, *, budget: int, reserve: int = 0, chunk: int | None = None) -> int:
    if chunk is not None and tokens > chunk:
        tokens = chunk
    return tokens + reserve if tokens <= budget else rid & 1


def kwargs_calls(n: int) -> int:
    """Per iteration: one call with two positional and three keyword arguments."""
    total = 0
    for i in range(n):
        total += _admit(i, i & 1023, budget=512, reserve=i & 3, chunk=768)
    return total


def int_arith(n: int) -> int:
    """Per iteration: a few operations on integers below 2**30 (one CPython digit)."""
    x = 1
    total = 0
    for _ in range(n):
        x = (x * 75 + 74) % 65537
        total = (total + ((x >> 3) ^ (x & 255))) & 0xFFFFFFF
    return total


def listcomp_sum(n: int) -> int:
    """Per iteration: a 32-element list comprehension and its sum."""
    base = list(range(32))
    total = 0
    for i in range(n):
        total += sum([v * 3 + (i & 7) for v in base])
    return total


# Fixed iteration counts, sized so each kernel takes about 0.2 s per pass under the Ubuntu 24.04
# python3.12 on a Ryzen 9 7945HX. They must not change between measurements that are compared.
KERNELS: tuple[tuple[str, Callable[[int], int], int], ...] = (
    ("block_tables", block_tables, 800_000),
    ("dict_churn", dict_churn, 650_000),
    ("sort_tuples", sort_tuples, 50_000),
    ("kwargs_calls", kwargs_calls, 1_500_000),
    ("int_arith", int_arith, 1_600_000),
    ("listcomp_sum", listcomp_sum, 200_000),
)
KERNEL_NAMES = tuple(name for name, _, _ in KERNELS)


# ---------------------------------------------------------------------------------------------
# Facts


def interpreter_facts() -> dict:
    """Version and build of the running interpreter."""
    return {
        "version": sys.version,
        "executable": sys.executable,
        "implementation": platform.python_implementation(),
        "compiler": platform.python_compiler(),
        "sysconfig": {var: sysconfig.get_config_var(var) for var in CONFIG_VARS},
    }


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def host_facts() -> dict:
    """CPU count, container CPU quota, CPU model and mean current clock, platform string."""
    model = None
    mhz: list[float] = []
    for line in (_read("/proc/cpuinfo") or "").splitlines():
        name, _, value = line.partition(":")
        name = name.strip()
        if name == "model name" and model is None:
            model = value.strip()
        elif name == "cpu MHz":
            try:
                mhz.append(float(value))
            except ValueError:
                pass
    return {
        "cpu_count": os.cpu_count(),
        "cgroup_cpu_max": _read("/sys/fs/cgroup/cpu.max"),
        "cpu_model": model,
        "cpu_mhz_mean": statistics.fmean(mhz) if mhz else None,
        "platform": platform.platform(),
    }


# ---------------------------------------------------------------------------------------------
# One interpreter


def measure(rounds: int = 5, scale: float = 1.0) -> dict:
    """One discarded warm-up pass, then ``rounds`` timed passes over every kernel."""
    if rounds < 1 or scale <= 0:
        raise ValueError("rounds must be >= 1 and scale > 0")
    plan = [(name, fn, max(1, round(count * scale))) for name, fn, count in KERNELS]
    checksums = {name: fn(n) for name, fn, n in plan}  # warm-up, not timed
    times: dict[str, list[int]] = {name: [] for name in KERNEL_NAMES}
    for _ in range(rounds):
        for name, fn, n in plan:
            gc.collect()
            start = time.perf_counter_ns()
            checksum = fn(n)
            times[name].append(time.perf_counter_ns() - start)
            if checksum != checksums[name]:
                raise RuntimeError(f"{name}: checksum changed between passes")
    kernels = {
        name: {
            "iterations": n,
            "ns_per_iter": statistics.median(times[name]) / n,
            "pass_s": [t / 1e9 for t in times[name]],
            "checksum": checksums[name],
        }
        for name, _, n in plan
    }
    return {"rounds": rounds, "scale": scale, "kernels": kernels, "interpreter": interpreter_facts()}


# ---------------------------------------------------------------------------------------------
# Several interpreters


def geomean_ratio(medians: dict[str, dict[str, float]], num: str, den: str) -> float:
    """Geometric mean over kernels of median(num) / median(den)."""
    return statistics.geometric_mean([medians[num][k] / medians[den][k] for k in medians[den]])


def verdict(ratio: float, max_range: float) -> str:
    """The fixed reading of a NUM/DEN ratio; ``noisy`` when the rounds disagree too much to read it."""
    if max_range > NOISE_RANGE:
        return "noisy"
    if ratio >= INTERPRETER_RATIO:
        return "interpreter"
    if ratio > BOTH_RATIO:
        return "both"
    return "not_interpreter"


def judge(result: dict, num: str, den: str) -> dict:
    medians = {label: {k: v["median"] for k, v in per.items()} for label, per in result["kernels"].items()}
    ratio = geomean_ratio(medians, num, den)
    max_range = max(result["kernels"][label][k]["range"] for label in (num, den) for k in result["kernels"][label])
    return {"num": num, "den": den, "ratio": ratio, "max_range": max_range, "verdict": verdict(ratio, max_range),
            "thresholds": {"interpreter": INTERPRETER_RATIO, "both": BOTH_RATIO, "noise_range": NOISE_RANGE}}


def run_child(path: str, scale: float) -> dict:
    """One ``run --rounds 1`` of this file under another interpreter, isolated (``-I``)."""
    cmd = [path, "-I", str(Path(__file__).resolve()), "run", "--rounds", "1", "--scale", str(scale)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} exited {proc.returncode}: {proc.stderr.strip()[-2000:]}")
    return json.loads(proc.stdout)


def compare(interps: list[tuple[str, str]], rounds: int = 5, scale: float = 1.0,
            runner: Callable[[str, float], dict] = run_child) -> dict:
    """Alternate the interpreters over ``rounds`` rounds (forward, reversed, forward, ...)."""
    labels = [label for label, _ in interps]
    if len(set(labels)) != len(labels):
        raise ValueError(f"duplicate labels in {labels}")
    paths = dict(interps)
    samples = {label: {k: [] for k in KERNEL_NAMES} for label in labels}
    seen_sums: dict[str, set[int]] = {k: set() for k in KERNEL_NAMES}
    checksums: dict[str, dict[str, int]] = {label: {} for label in labels}
    iterations: dict[str, int] = {}
    facts: dict[str, dict] = {}
    order_log = []
    for r in range(1, rounds + 1):
        order = labels if r % 2 == 1 else labels[::-1]
        order_log.append(list(order))
        for label in order:
            out = runner(paths[label], scale)
            facts.setdefault(label, out["interpreter"])
            for k in KERNEL_NAMES:
                kernel = out["kernels"][k]
                samples[label][k].append(kernel["ns_per_iter"])
                seen_sums[k].add(kernel["checksum"])
                checksums[label].setdefault(k, kernel["checksum"])
                iterations.setdefault(k, kernel["iterations"])
    kernels = {}
    for label in labels:
        kernels[label] = {}
        for k in KERNEL_NAMES:
            values = samples[label][k]
            median = statistics.median(values)
            kernels[label][k] = {"ns_per_iter": values, "median": median, "range": (max(values) - min(values)) / median}
    medians = {label: {k: kernels[label][k]["median"] for k in KERNEL_NAMES} for label in labels}
    first = labels[0]
    return {
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "rounds": rounds,
        "scale": scale,
        "iterations": iterations,
        "interps": paths,
        "order": order_log,
        "kernels": kernels,
        "checksums": checksums,
        "checksums_agree": all(len(s) == 1 for s in seen_sums.values()),
        "interpreters": facts,
        "host": host_facts(),
        "ratios": {f"{label}/{first}": geomean_ratio(medians, label, first) for label in labels[1:]},
        "kernel_ratios": {f"{label}/{first}": {k: medians[label][k] / medians[first][k] for k in KERNEL_NAMES}
                          for label in labels[1:]},
        "judge": None,
    }


def summary(result: dict) -> str:
    labels = list(result["interps"])
    lines = [f"pybench compare: {len(labels)} interpreters x {result['rounds']} rounds, scale {result['scale']}"]
    lines.append("kernel".ljust(14) + "".join(f"{label + ' ns/iter (range)':>26}" for label in labels))
    for k in KERNEL_NAMES:
        cells = "".join(f"{result['kernels'][label][k]['median']:>17.1f} ({result['kernels'][label][k]['range']:5.1%})"
                        for label in labels)
        lines.append(k.ljust(14) + cells)
    if result["ratios"]:
        lines.append("ratios: " + "  ".join(f"{name} {value:.3f}" for name, value in result["ratios"].items()))
    lines.append(f"checksums agree: {'yes' if result['checksums_agree'] else 'NO'}")
    j = result.get("judge")
    if j:
        lines.append(f"judge {j['num']}/{j['den']}: ratio {j['ratio']:.3f}, max range {j['max_range']:.1%} -> {j['verdict']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# Command line


def _interp(text: str) -> tuple[str, str]:
    label, sep, path = text.partition("=")
    if not sep or not label or not path or "/" in label:
        raise argparse.ArgumentTypeError(f"{text!r}: expected LABEL=PATH (a label without '/')")
    return label, path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pure-Python micro-benchmark for comparing interpreters.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="measure the running interpreter, print JSON")
    r.add_argument("--rounds", type=int, default=5)
    r.add_argument("--scale", type=float, default=1.0, help="multiplies every iteration count")
    c = sub.add_parser("compare", help="alternate several interpreters, write JSON")
    c.add_argument("--interp", type=_interp, action="append", required=True, metavar="LABEL=PATH")
    c.add_argument("--rounds", type=int, default=5)
    c.add_argument("--scale", type=float, default=1.0)
    c.add_argument("--judge", metavar="NUM/DEN")
    c.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    if args.rounds < 1 or args.scale <= 0:
        parser.error("--rounds must be >= 1 and --scale > 0")
    if args.cmd == "run":
        print(json.dumps(measure(args.rounds, args.scale), indent=2))
        return 0

    labels = [label for label, _ in args.interp]
    if args.judge is not None:
        num, sep, den = args.judge.partition("/")
        if not sep or num not in labels or den not in labels or num == den:
            parser.error(f"--judge {args.judge}: expected NUM/DEN, two different labels among {', '.join(labels)}")
    result = compare(args.interp, args.rounds, args.scale)
    if args.judge is not None:
        result["judge"] = judge(result, num, den)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(summary(result))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
