"""Load parameters of the M10 measurements, computed from a calibration file.

At 80 GB the M10 workloads are sized from constants measured on the instance itself instead of
being fixed by hand: the full KV pool of each engine configuration (P_full), the decode step time
by batch, the prefill time by prompt length, a workload's capacity in requests per second, the L2
size, and the pools the comparison engines choose for themselves. A calibration step measures
them once per instance and writes one JSON file; every parameter of a measurement is then
computed from that file by a formula registered here, so nothing in a workload is tuned by hand
once the constants are known.

The module uses the standard library only, so the same formulas serve three callers: the dry-run
expansion of the job scripts on a host without torch or a GPU, the rehearsal on the instance, and
the measured runs. The example calibration (assembled from the H800 sidecars of M9, with
``"example": true``) exists for the first two; formal mode refuses it.

Calibration file (one object):

* ``p_full``: one entry per engine configuration (model, max_running, max_prefill_tokens,
  fused_ops, spec_draft, graph_max_bs, attn_workspace_mb, spec_gamma) with ``max_blocks``,
  ``tokens = max_blocks * 16`` and ``tokens_usable``, the largest pool at which graph capture up
  to graph_max_bs succeeded (null when none did). attn_workspace_mb and spec_gamma may be left
  out of an entry or a registry line; left out, null and ``-`` all mean the engine's default
  (128 MiB, 4 proposals per round), the value ``bench/kv_probe.py`` records when the flag is not
  given;
* ``decode_step_ms`` (model, fused_ops, batch), ``prefill_ms`` (model, fused_ops, prompt_len;
  field ``ttft_ms``), ``capacity`` (name; field ``req_per_s``);
* ``engines`` (name, model): the pool a comparison engine picks when none is given,
  ``max_total_num_tokens`` for sglang and ``tokens`` for mini-sglang;
* ``l2_bytes`` and ``pybench`` (single values), and the meta fields instance, commit, boot_id,
  created.

The registry (``autodl/m10_calib.tsv``) lists what each piece needs, one item per line:
``kind<TAB>key=value,...<TAB>registered_by[<TAB>arguments]``. The optional fourth field holds
command-line arguments for the calibration step and is not a match key. ``check`` reports the
items the calibration lacks. A piece is one M10 measurement (``m10_1``, ``m10_2``, ...); its
parameter function is registered in ``PIECES`` with the ``piece`` decorator.

    python3 -m bench.m10_plan plan --calib FILE [--formal] PIECE      # export KEY=VALUE lines
    python3 -m bench.m10_plan plan --list
    python3 -m bench.m10_plan check --calib FILE --registry TSV
    python3 -m bench.m10_plan part --kind K --csv FILE --field F [--where COL=VAL ...]
                                   [--set KEY=VAL ...] --out PART.json
    python3 -m bench.m10_plan assemble --parts DIR --out FILE [--meta KEY=VAL ...]
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import re
import shlex
import statistics
import sys
from fractions import Fraction
from pathlib import Path
from typing import Callable

BLOCK_TOKENS = 16

# Match keys of each kind, in the order they are printed and sorted by.
KEYS: dict[str, tuple[str, ...]] = {
    "p_full": ("model", "max_running", "max_prefill_tokens", "fused_ops", "spec_draft", "graph_max_bs",
               "attn_workspace_mb", "spec_gamma"),
    "decode_step_ms": ("model", "fused_ops", "batch"),
    "prefill_ms": ("model", "fused_ops", "prompt_len"),
    "capacity": ("name",),
    "engine": ("name", "model"),
    "l2_bytes": (),
    "pybench": (),
}
# Keys a registry line or a calibration entry may leave out; one left out reads as '-' (the
# engine's default). Added after the first registry lines were written, which keep matching.
OPTIONAL_KEYS: dict[str, frozenset[str]] = {"p_full": frozenset({"attn_workspace_mb", "spec_gamma"})}
LIST_KINDS = ("p_full", "decode_step_ms", "prefill_ms", "capacity", "engine")
SCALAR_KINDS = ("l2_bytes", "pybench")
# Where each list kind lives in the calibration file.
CAL_FIELD = {"p_full": "p_full", "decode_step_ms": "decode_step_ms", "prefill_ms": "prefill_ms",
             "capacity": "capacity", "engine": "engines"}
# The measured field of each list kind; an entry whose field is null counts as missing.
MEASURED = {"p_full": "tokens_usable", "decode_step_ms": "decode_step_ms", "prefill_ms": "ttft_ms",
            "capacity": "req_per_s"}
ENGINE_VALUE = {"sglang": "max_total_num_tokens", "minisgl": "tokens"}
# The name ``part`` gives the median, by kind (other kinds use the field string).
PART_OUTPUT = {"decode_step_ms": "decode_step_ms", "prefill_ms": "ttft_ms", "capacity": "req_per_s"}
META = ("instance", "commit", "boot_id", "created")

INT_KEYS = frozenset({"max_running", "max_prefill_tokens", "graph_max_bs", "attn_workspace_mb", "spec_gamma",
                      "batch", "prompt_len"})
BOOL_KEYS = frozenset({"fused_ops"})
STR_KEYS = frozenset({"model", "name", "spec_draft"})
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class PlanError(Exception):
    """A calibration, registry or argument problem; the CLI prints it and exits with status 2."""


# ---------------------------------------------------------------------------------------------
# Values and matching


def _to_bool(key: str, value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("0", "false"):
            return False
        if low in ("1", "true"):
            return True
    raise PlanError(f"{key}: expected 0/1 or false/true, got {value!r}")


def _to_int(key: str, value) -> int:
    if isinstance(value, bool):
        raise PlanError(f"{key}: expected an integer, got {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            pass
    raise PlanError(f"{key}: expected an integer, got {value!r}")


def norm(key: str, value):
    """One match-key value in canonical form: ints as ints, fused_ops as a bool, '-' / '' / null as None."""
    if value is None or (isinstance(value, str) and value.strip() in ("", "-")):
        return None
    if key in BOOL_KEYS:
        return _to_bool(key, value)
    if key in INT_KEYS:
        return _to_int(key, value)
    return value.strip() if isinstance(value, str) else value


def parse_value(key: str, raw: str):
    """A ``KEY=VAL`` value from the command line: match keys as ``norm`` reads them, other keys
    as bool (true/false), None (null or -), int, float or else the string."""
    if key in INT_KEYS or key in BOOL_KEYS or key in STR_KEYS:
        return norm(key, raw)
    low = raw.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("null", "-"):
        return None
    for cast in (int, float):
        try:
            return cast(raw)
        except ValueError:
            pass
    return raw


def describe(keys: dict) -> str:
    """Keys as the registry writes them: ``model=0.6B,fused_ops=0,spec_draft=-``."""
    def show(v) -> str:
        if v is None:
            return "-"
        return str(int(v)) if isinstance(v, bool) else str(v)
    return ",".join(f"{k}={show(v)}" for k, v in keys.items())


def _entry_matches(entry: dict, keys: dict) -> bool:
    return all(norm(k, entry.get(k)) == norm(k, v) for k, v in keys.items())


def measured_field(kind: str, entry_or_keys: dict) -> str:
    """The field that holds the measured value of a list kind's entry."""
    if kind == "engine":
        name = norm("name", entry_or_keys.get("name"))
        if name not in ENGINE_VALUE:
            raise PlanError(f"engine: unknown engine {name!r}; known: {', '.join(ENGINE_VALUE)}")
        return ENGINE_VALUE[name]
    return MEASURED[kind]


def floor16(n: int) -> int:
    """Round down to a whole number of KV blocks (16 tokens)."""
    return int(n // BLOCK_TOKENS) * BLOCK_TOKENS


def required_keys(kind: str) -> tuple[str, ...]:
    """The match keys a registry line of this kind must give."""
    optional = OPTIONAL_KEYS.get(kind, frozenset())
    return tuple(k for k in KEYS[kind] if k not in optional)


# ---------------------------------------------------------------------------------------------
# The calibration file


def load(path: str | Path, formal: bool = False) -> dict:
    """Read a calibration file. In formal mode only a measured calibration (``"example": false``)
    is accepted: the example exists for dry runs and rehearsals."""
    try:
        with open(path) as f:
            cal = json.load(f)
    except OSError as e:
        raise PlanError(f"{path}: {e.strerror}") from None
    except json.JSONDecodeError as e:
        raise PlanError(f"{path}: not valid JSON ({e})") from None
    if not isinstance(cal, dict):
        raise PlanError(f"{path}: a calibration is a JSON object")
    if formal and cal.get("example") is not False:
        raise PlanError(f"{path} is not a measured calibration (\"example\": {json.dumps(cal.get('example'))}); "
                        "a formal run needs the calibration measured on this instance")
    return cal


def matches(cal: dict, kind: str, **keys) -> list[dict]:
    """Every entry of a list kind whose keys match; keys not given are not compared."""
    if kind not in LIST_KINDS:
        raise PlanError(f"{kind}: not a list kind ({', '.join(LIST_KINDS)})")
    unknown = sorted(set(keys) - set(KEYS[kind]))
    if unknown:
        raise PlanError(f"{kind}: unknown keys {', '.join(unknown)}; its keys are {', '.join(KEYS[kind])}")
    entries = cal.get(CAL_FIELD[kind]) or []
    return [e for e in entries if _entry_matches(e, keys)]


def lookup(cal: dict, kind: str, **keys) -> dict | None:
    """The one entry of a list kind whose keys match, or None. More than one match is an error:
    the caller has to give more keys."""
    found = matches(cal, kind, **keys)
    if len(found) > 1:
        raise PlanError(f"{kind}: {len(found)} entries match {describe(keys)}; give more keys")
    return found[0] if found else None


def measured(cal: dict, kind: str, **keys):
    """The measured value of the one matching entry; missing or null is an error."""
    entry = lookup(cal, kind, **keys)
    if entry is None:
        raise PlanError(f"{kind}: the calibration has no entry for {describe(keys)}")
    field = measured_field(kind, entry)
    if entry.get(field) is None:
        raise PlanError(f"{kind}: {describe(keys)} has no value ({field} is null)")
    return entry[field]


def scalar(cal: dict, key: str):
    """A single-valued item (l2_bytes, pybench); null or absent is an error."""
    value = cal.get(key)
    if value is None:
        raise PlanError(f"the calibration has no {key}")
    return value


def p_full(cal: dict, model: str, max_running: int, max_prefill_tokens: int, fused_ops: bool = False,
           spec_draft: str | None = None, graph_max_bs: int | None = None,
           attn_workspace_mb: int | None = None, spec_gamma: int | None = None) -> int:
    """The usable full pool (tokens) of one engine configuration. graph_max_bs is compared only
    when given; spec_draft, attn_workspace_mb and spec_gamma always, None meaning '-' (no draft,
    the engine's default workspace, the default proposals per round), since each moves the pool."""
    keys = {"model": model, "max_running": max_running, "max_prefill_tokens": max_prefill_tokens,
            "fused_ops": fused_ops, "spec_draft": spec_draft}
    if graph_max_bs is not None:
        keys["graph_max_bs"] = graph_max_bs
    keys["attn_workspace_mb"] = attn_workspace_mb
    keys["spec_gamma"] = spec_gamma
    entry = lookup(cal, "p_full", **keys)
    if entry is None:
        raise PlanError(f"p_full: the calibration has no entry for {describe(keys)}")
    if entry.get("tokens_usable") is None:
        raise PlanError(f"p_full: no usable pool for {describe(keys)} (tokens_usable is null: startup or "
                        "graph capture failed at every pool size tried)")
    return _to_int("tokens_usable", entry["tokens_usable"])


def engine_pool(cal: dict, name: str, model: str) -> int:
    """The pool (tokens) a comparison engine chooses for a model when none is given."""
    return _to_int(measured_field("engine", {"name": name}), measured(cal, "engine", name=name, model=model))


def _exact(kind: str, keys: dict, value) -> Fraction:
    """A measured time or rate as the exact fraction of its decimal form, so that a ratio compared
    with a threshold agrees with the same comparison done by hand; it has to be a positive number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise PlanError(f"{kind}: {describe(keys)} is {value!r}, not a positive number")
    return Fraction(str(value))


def prefill_ms(cal: dict, model: str, fused_ops: bool, prompt_len: int) -> Fraction:
    """The time to first token (ms) of one request of prompt_len tokens, alone in the engine."""
    keys = {"model": model, "fused_ops": fused_ops, "prompt_len": prompt_len}
    return _exact("prefill_ms", keys, measured(cal, "prefill_ms", **keys))


def decode_step_ms(cal: dict, model: str, fused_ops: bool, batch: int) -> Fraction:
    """The decode step time (ms) with batch requests running."""
    keys = {"model": model, "fused_ops": fused_ops, "batch": batch}
    return _exact("decode_step_ms", keys, measured(cal, "decode_step_ms", **keys))


def capacity(cal: dict, name: str) -> Fraction:
    """The capacity (requests/s) of a registered workload arriving all at once."""
    keys = {"name": name}
    return _exact("capacity", keys, measured(cal, "capacity", **keys))


# ---------------------------------------------------------------------------------------------
# Pieces: one parameter function each

PIECES: dict[str, Callable[[dict], dict[str, str | int | float]]] = {}


def piece(name: str):
    """Register a piece's parameter function: calibration in, ``{ENV_NAME: value}`` out."""
    def register(fn):
        if name in PIECES:
            raise ValueError(f"piece {name} registered twice")
        PIECES[name] = fn
        return fn
    return register


@piece("m10_0")
def _m10_0(cal: dict) -> dict[str, str | int | float]:
    """The calibration's own read-back: L2 size and the 0.6B full pool at max_running 256."""
    return {"L2_BYTES": scalar(cal, "l2_bytes"),
            "P_FULL_06B_256": p_full(cal, "0.6B", 256, 8192, graph_max_bs=256)}


# Constants shared by the formulas below. The fractions are exact, so a hand computation with the
# same decimals agrees to the token; rounding is Python's round (half to even) on exact values.

# Two builds of one configuration differ by a few blocks (the probe's own test allows max(16 blocks,
# 0.5%)); a pool 1% below the smallest full pool leaves twice that.
POOL_MARGIN = Fraction(99, 100)
# FlashInfer workspace (MiB) the 8B model needs in graph mode on the H800; the engine's default is
# 128. It comes out of the KV pool, so its pools are calibrated with it.
WS_8B = 512
# The 8B speculative verify graphs at 256 running requests and gamma 6 need more: FlashInfer's
# prefill plan for 256 x 7 query tokens asks for a 652,214,272-byte batch_prefill_tmp_v (the first
# H800 calibration of M10, where 512 MiB failed). The workspace only has to be large enough: the
# split decisions depend on the grid size (scheduler.cuh, max_batch_size_if_split), not on it.
WS_8B_SPEC = 1024


def pool_below(*pools: int) -> int:
    """floor16(0.99 x the smallest of the given pools): one whole-block pool that every listed
    configuration can build, with room for the blocks a repeat build may lose."""
    return floor16(math.floor(POOL_MARGIN * min(pools)))


@piece("m10_2")
def _m10_2(cal: dict) -> dict[str, str | int | float]:
    """Serving against sglang up to 1024 concurrent requests, one pool per model for every server.

    POOL_06B = floor16(0.99 x min(P_full(0.6B, 1024 running, 16384 prefill tokens, reference
    operators, graphs to 512), the same with fused operators, the pool sglang picks for 0.6B));
    POOL_8B the same for 8B, whose two P_full configurations use the 512 MiB workspace. All four
    servers then run one pool, so the ratios carry no pool-size term.
    """
    out: dict[str, str | int | float] = {}
    for name, model, ws in (("POOL_06B", "0.6B", None), ("POOL_8B", "8B", WS_8B)):
        out[name] = pool_below(*(p_full(cal, model, 1024, 16384, fused_ops=fused, graph_max_bs=512,
                                        attn_workspace_mb=ws) for fused in (False, True)),
                               engine_pool(cal, "sglang", model))
    return out


@piece("m10_3")
def _m10_3(cal: dict) -> dict[str, str | int | float]:
    """Feature ablations while serving, one pool per model for both arms of every pair.

    POOL3_06B = floor16(0.99 x P_full(0.6B, 1024 running, 8192 prefill tokens, reference operators,
    graphs to 512)); POOL3_8B the same for 8B with the 512 MiB workspace. The graphs-on build has
    the smallest pool (the graphs take memory), so the graphs-off, overlap-off and chunking-off arms
    only gain headroom at the same pool.
    """
    return {"POOL3_06B": pool_below(p_full(cal, "0.6B", 1024, 8192, graph_max_bs=512)),
            "POOL3_8B": pool_below(p_full(cal, "8B", 1024, 8192, graph_max_bs=512, attn_workspace_mb=WS_8B))}


# The C++ core comparison: at a running cap of 256, prompts of 1,024 tokens plus 256 out filled
# 97.8% of a 335,000-token pool (256 x 1,280 / 335,000), and the eviction workload held 2.35 pools
# of unique tokens with 1,024 groups at that pool. The larger pools keep both ratios.
RHO4 = Fraction(978, 1000)
POOL4_EARLIER = 335_000
GROUPS4_EARLIER = 1024
OUTPUT4, SUFFIX4 = 256, 32
CAPS4 = (256, 512, 1024)


@piece("m10_4")
def _m10_4(cal: dict) -> dict[str, str | int | float]:
    """C++ core against the Python reference at running caps 256 / 512 / 1024, and under eviction.

    For each cap c: POOL4_c = floor16(0.99 x P_full(0.6B, c running, 8192 prefill tokens, reference
    operators, graphs to min(c, 512))) and PREFIX4_c = floor(0.978 x POOL4_c / c) - 256 - 32, so c
    requests at their full length (prefix + 32 suffix + 256 out) fill 97.8% of the pool and none is
    preempted; a prefix under 16 tokens is an error. Under eviction: POOL4_EVICT = floor16(0.99 x
    P_full(0.6B, 256, 8192, reference, graphs to 256)), GROUPS4_EVICT = round(1024 x POOL4_EVICT /
    335000) keeps unique tokens per pool, NUM_BLOCKS_BIG = POOL4_EVICT // 16 sizes the large radix
    scan.
    """
    out: dict[str, str | int | float] = {}
    for c in CAPS4:
        pool = pool_below(p_full(cal, "0.6B", c, 8192, graph_max_bs=min(c, 512)))
        prefix = math.floor(RHO4 * pool / c) - OUTPUT4 - SUFFIX4
        if prefix < BLOCK_TOKENS:
            raise PlanError(f"m10_4: PREFIX4_{c} = floor(0.978 x {pool} / {c}) - {OUTPUT4} - {SUFFIX4} = {prefix}, "
                            f"under {BLOCK_TOKENS} tokens: the pool is too small for {c} running requests")
        out[f"POOL4_{c}"] = pool
        out[f"PREFIX4_{c}"] = prefix
    evict = pool_below(p_full(cal, "0.6B", 256, 8192, graph_max_bs=256))
    out["POOL4_EVICT"] = evict
    out["GROUPS4_EVICT"] = round(Fraction(GROUPS4_EARLIER * evict, POOL4_EARLIER))
    out["NUM_BLOCKS_BIG"] = evict // BLOCK_TOKENS
    return out


@piece("m10_5")
def _m10_5(cal: dict) -> dict[str, str | int | float]:
    """Speculative decoding of the 8B target with the 0.6B draft, caps 1 to 256, and self-drafting.

    POOL5 = floor16(0.99 x min(P_full(8B, 256 running, 8192 prefill tokens, reference operators,
    draft 0.6B, graphs to 256, gamma 6, 1024 MiB workspace), the same with fused operators)): the
    largest graphs and the most sampled rows (gamma 6) leave the smallest pool, so every cap and
    gamma fits, and the plain and speculative processes share it to keep pool size out of the
    speedup (they all run with the 1024 MiB workspace, WS_8B_SPEC). POOL5_SELF = floor16(0.99 x
    P_full(8B, 32, 8192, fused, draft 'same', graphs to 32, gamma 6, 512 MiB)).
    """
    spec = dict(spec_draft="0.6B", graph_max_bs=256, spec_gamma=6, attn_workspace_mb=WS_8B_SPEC)
    return {"POOL5": pool_below(*(p_full(cal, "8B", 256, 8192, fused_ops=fused, **spec) for fused in (False, True))),
            "POOL5_SELF": pool_below(p_full(cal, "8B", 32, 8192, fused_ops=True, spec_draft="same", graph_max_bs=32,
                                            spec_gamma=6, attn_workspace_mb=WS_8B))}


# The pool the five workloads of the mini-sglang comparison were sized for at first.
POOL6_EARLIER = 32_768


@piece("m10_6")
def _m10_6(cal: dict) -> dict[str, str | int | float]:
    """Against mini-sglang at running caps 256 and 1024, both engines on one pool.

    POOL6 = floor16(0.99 x min(P_full(0.6B, 1024 running, 8192 prefill tokens, reference operators,
    graphs to 512), the same with fused operators, the pool mini-sglang picks with the same cap and
    graphs)): the cap-1024 builds have the larger graph pools, so the cap-256 runs fit as well, and
    equal pools leave only the admission policies to differ. SCALE6 = POOL6 / 32768 (exact; printed
    with 4 decimals) multiplies the group counts (and the long-request count of mixed) of the
    workloads first sized for a 32,768-token pool, so every workload keeps its demand per pool;
    the counts are round(16 or 32 x SCALE6), half to even.
    """
    pool = pool_below(*(p_full(cal, "0.6B", 1024, 8192, fused_ops=fused, graph_max_bs=512) for fused in (False, True)),
                      engine_pool(cal, "minisgl", "0.6B"))
    scale = Fraction(pool, POOL6_EARLIER)
    return {"POOL6": pool, "SCALE6": f"{float(scale):.4f}",
            "G6_UNIQUE": round(16 * scale), "G6_CHAT": round(32 * scale),
            "G6_MIXED": round(16 * scale), "LONG6_MIXED": round(32 * scale), "G6_COLD": round(16 * scale)}


# The scheduling-policy workload: groups of 8 sharing a 512-token prefix, 32-token suffixes, a
# quarter of the requests 512 tokens out and the rest 32. On average a request holds
# 512 / 8 + 32 + 0.75 x 32 + 0.25 x 512 = 64 + 32 + 24 + 128 = 248 tokens.
TOKENS7 = 248
PER_GROUP7 = 8
# Target loads rho_on, largest first: the three pools of the laptop-GPU runs, the three of the
# cluster runs, and points between them. A tag is the value without its decimal point.
RHOS7 = ("5.24", "3.93", "2.75", "1.97", "1.50", "1.10", "0.32")
# Loads added after the first measurement, which jumped from above the band where the policies
# agree (1.10) to below it (0.32): measured in a later boot, apart from the seven above.
RHOS7_EXTRA = ("0.60", "0.80")


@piece("m10_7")
def _m10_7(cal: dict) -> dict[str, str | int | float]:
    """Scheduling policies on the policy workload at seven loads, one pool for all of them.

    POOL7 = floor16(0.99 x P_full(0.6B, 1024 running, 8192 prefill tokens, reference operators,
    graphs to 512)), the item m10_3 registered. The load rho_on is the tokens the workload holds
    (groups x prefix + requests x suffix + all output) over the pool; at 248 tokens per request
    and 8 requests per group, G7_R<tag> = max(1, round(rho x POOL7 / (248 x 8))) groups give
    rho_on = rho for rho in 5.24, 3.93, 2.75, 1.97, 1.50, 1.10, 0.32 (tags R524 ... R032; at least
    one group however small the pool). RHOS7 lists the tags in that order, for the job script to
    loop over; RHOS7_EXTRA the same for the loads added later (0.60 and 0.80, tags R060 R080), by the
    same formula.
    """
    pool = pool_below(p_full(cal, "0.6B", 1024, 8192, graph_max_bs=512))
    out: dict[str, str | int | float] = {"POOL7": pool}
    for name, rhos in (("RHOS7", RHOS7), ("RHOS7_EXTRA", RHOS7_EXTRA)):
        tags = []
        for rho in rhos:
            tag = "R" + rho.replace(".", "")
            tags.append(tag)
            out[f"G7_{tag}"] = max(1, round(Fraction(rho) * pool / (TOKENS7 * PER_GROUP7)))
        out[name] = " ".join(tags)
    return out


# Radix cache and chunked prefill: requests of 1,024 + 64 tokens in and 64 out, 1,152 tokens at
# full length, in groups of 8 sharing the 1,024-token prefix.
TOKENS8 = 1152
PER_GROUP8 = 8
RHO8_OFF = Fraction(9, 4)  # pools the requests would fill without the prefix cache
RHO8_FITS = Fraction(4, 5)  # ... with every request fitting even without it
U8_RADIX = Fraction(172, 1000)  # arrival rate over capacity of the earlier light-load radix run
U8_CHUNKED = Fraction(53, 100)  # ... of the earlier chunked-prefill run
STALL8_TARGET = 11  # prefill time of the long prompt over a decode step, in the earlier chunked-prefill run
LENGTHS8 = (2048, 4096, 8192, 16384, 32768)  # the longest stays within the model's 40,960 positions


@piece("m10_8")
def _m10_8(cal: dict) -> dict[str, str | int | float]:
    """Radix cache and chunked prefill at the engine level, each workload sized by the quantity
    that decides the effect.

    POOL8 = floor16(0.99 x P_full(0.6B, 1024 running, 8192 prefill tokens, reference operators,
    graphs to 512)), the item m10_3 registered.
    G8_R1 = round(2.25 x POOL8 / 1152 / 8) groups of 8: the requests would fill 2.25 pools without
    the prefix cache and about half a pool with it (radix all at once; chunking with one batch of
    prefills). G8_R1S = round(0.8 x POOL8 / 1152 / 8) and CAP8_R1S = 8 x G8_R1S, the running cap
    equal to the request count: everything fits without the cache too, leaving only the skipped
    prefill. RATE8_R2 = 0.172 x capacity('r1_radix_on') req/s (3 decimals): the R1 workload at the
    earlier run's fraction of capacity.
    L8, the long prompt among short requests, is the shortest length in 2048, 4096, 8192, 16384,
    32768 whose stall ratio prefill_ms(0.6B, reference, L) / decode_step_ms(0.6B, reference,
    batch 8) is at least 11, the earlier run's; when none is, 32768 with STALL8_REACHED = 0.
    STALL8 is the ratio at L8 (2 decimals); lengths above L8 are not read. RATE8_R3 = 0.53 x
    capacity('r3_short') req/s (3 decimals): the capacity of the short requests alone (512
    prompts of 256 tokens, 128 out, all at once) stands for that of the whole workload, whose
    long prompts are one request in eight. POOL8_R3 = floor16(0.99 x P_full(0.6B, 1024, max(8192,
    L8) prefill tokens, reference operators, graphs to 512)): the long-prompt row runs with a
    prefill budget of max(8192, L8), whose larger activation peak leaves a smaller pool.
    """
    pool = pool_below(p_full(cal, "0.6B", 1024, 8192, graph_max_bs=512))
    groups_fits = round(RHO8_FITS * pool / TOKENS8 / PER_GROUP8)
    step = decode_step_ms(cal, "0.6B", False, PER_GROUP8)
    reached = False
    for length in LENGTHS8:
        ratio = prefill_ms(cal, "0.6B", False, length) / step
        if ratio >= STALL8_TARGET:
            reached = True
            break
    return {"POOL8": pool,
            "G8_R1": round(RHO8_OFF * pool / TOKENS8 / PER_GROUP8),
            "G8_R1S": groups_fits, "CAP8_R1S": PER_GROUP8 * groups_fits,
            "RATE8_R2": f"{float(U8_RADIX * capacity(cal, 'r1_radix_on')):.3f}",
            "L8": length, "STALL8": f"{float(ratio):.2f}", "STALL8_REACHED": int(reached),
            "RATE8_R3": f"{float(U8_CHUNKED * capacity(cal, 'r3_short')):.3f}",
            "POOL8_R3": pool if length <= 8192 else pool_below(p_full(cal, "0.6B", 1024, length, graph_max_bs=512))}


# CUDA Graph x overlap sweep: running caps, and the earlier workload's 480-token prefix with a
# 32-token suffix and 256 tokens out.
CAPS9 = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
PREFIX9_MAX, SUFFIX9, OUTPUT9 = 480, 32, 256
FILL9 = Fraction(95, 100)


@piece("m10_9")
def _m10_9(cal: dict) -> dict[str, str | int | float]:
    """CUDA Graph x overlap over running caps 1 to 1024, 0.6B and 8B, one pool per model.

    POOL9_06B = floor16(0.99 x P_full(0.6B, 1024 running, 8192 prefill tokens, reference
    operators, graphs to 1024)); POOL9_8B the same for 8B with the 512 MiB workspace. Graphs to
    1024 take the most memory, so that pool fits every cap and graph bucket. For each cap n:
    PREFIX9_<model>_<n> = min(480, floor(0.95 x POOL9 / n) - 32 - 256): the earlier 480-token
    prefix while n requests at full length fit in 95% of the pool, shorter beyond it, so no
    request is preempted; a prefix under 16 tokens is an error.
    """
    out: dict[str, str | int | float] = {}
    for tag, model, ws in (("06B", "0.6B", None), ("8B", "8B", WS_8B)):
        pool = pool_below(p_full(cal, model, 1024, 8192, graph_max_bs=1024, attn_workspace_mb=ws))
        out[f"POOL9_{tag}"] = pool
        for n in CAPS9:
            prefix = min(PREFIX9_MAX, math.floor(FILL9 * pool / n) - SUFFIX9 - OUTPUT9)
            if prefix < BLOCK_TOKENS:
                raise PlanError(f"m10_9: PREFIX9_{tag}_{n} = floor(0.95 x {pool} / {n}) - {SUFFIX9} - {OUTPUT9} = "
                                f"{prefix}, under {BLOCK_TOKENS} tokens: the pool is too small for {n} running requests")
            out[f"PREFIX9_{tag}_{n}"] = prefix
    return out


def plan(cal: dict, name: str) -> list[str]:
    """The ``export KEY=VALUE`` lines of one piece, values shell-quoted. Everything is computed
    before anything is returned, so a failing formula prints nothing."""
    if name not in PIECES:
        raise PlanError(f"unknown piece {name!r}; registered: {', '.join(sorted(PIECES))}")
    lines = []
    for key, value in PIECES[name](cal).items():
        if not _IDENT.fullmatch(key):
            raise PlanError(f"{name}: {key!r} is not a shell variable name")
        if isinstance(value, bool):
            value = int(value)
        if not isinstance(value, (str, int, float)):
            raise PlanError(f"{name}: {key} is {value!r}, not a string or number")
        lines.append(f"export {key}={shlex.quote(str(value))}")
    return lines


# ---------------------------------------------------------------------------------------------
# The registry


@dataclasses.dataclass(frozen=True)
class Item:
    """One registry line: what a piece needs from the calibration."""
    kind: str
    keys: dict  # normalized match keys
    raw: str  # the key field as written
    registered_by: str
    line: int
    args: str = ""  # arguments for the calibration step; not a match key


def _parse_keys(raw: str) -> dict[str, str]:
    if raw in ("", "-"):
        return {}
    keys: dict[str, str] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise PlanError(f"{part!r} is not key=value")
        key, value = part.split("=", 1)
        key = key.strip()
        if key in keys:
            raise PlanError(f"key {key} given twice")
        keys[key] = value.strip()
    return keys


def parse_registry(path: str | Path) -> list[Item]:
    """Read the registry: ``kind<TAB>key=value,...<TAB>registered_by[<TAB>arguments]`` per line;
    blank lines and lines starting with ``#`` are skipped."""
    items = []
    seen: dict[tuple, int] = {}
    try:
        lines = Path(path).read_text().splitlines()
    except OSError as e:
        raise PlanError(f"{path}: {e.strerror}") from None
    for n, line in enumerate(lines, 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) not in (3, 4):
            raise PlanError(f"{path}:{n}: expected kind<TAB>keys<TAB>registered_by[<TAB>arguments], "
                            f"got {len(fields)} tab-separated fields")
        kind, raw, by = (f.strip() for f in fields[:3])
        args = fields[3].strip() if len(fields) == 4 else ""
        if kind not in KEYS:
            raise PlanError(f"{path}:{n}: unknown kind {kind!r}; known: {', '.join(KEYS)}")
        try:
            given = _parse_keys(raw)
            required = required_keys(kind)
            if not set(required) <= set(given) <= set(KEYS[kind]):
                optional = [k for k in KEYS[kind] if k not in required]
                raise PlanError(f"{kind} takes keys {', '.join(required) or '(none)'}"
                                + (f", optionally {', '.join(optional)}" if optional else "")
                                + f"; got {', '.join(given) or '(none)'}")
            keys = {k: norm(k, given.get(k)) for k in KEYS[kind]}
            if kind == "engine":
                measured_field(kind, keys)
        except PlanError as e:
            raise PlanError(f"{path}:{n}: {e}") from None
        # One calibration entry per item: a second line for the same item would be measured twice
        # and stop the assembly at the second part.
        same = seen.get((kind, tuple(keys.values())))
        if same is not None:
            raise PlanError(f"{path}:{n}: the same item as line {same} ({kind} {describe(keys) or '-'})")
        seen[(kind, tuple(keys.values()))] = n
        items.append(Item(kind, keys, raw or "-", by, n, args))
    return items


def present(cal: dict, item: Item) -> bool:
    """Whether the calibration holds a non-null value for a registry item."""
    if item.kind in LIST_KINDS:
        field = measured_field(item.kind, item.keys)
        return any(e.get(field) is not None for e in matches(cal, item.kind, **item.keys))
    return cal.get(item.kind) is not None


def missing(cal: dict, items: list[Item]) -> list[Item]:
    return [item for item in items if not present(cal, item)]


# ---------------------------------------------------------------------------------------------
# Building a calibration: parts from result CSVs, then one file


def _field_value(row: dict, cols: list[str], path: str) -> float:
    values = []
    for col in cols:
        raw = row.get(col)
        try:
            values.append(float(raw))
        except (TypeError, ValueError):
            raise PlanError(f"{path}: run {row.get('run_id', '?')} has no number in {col} ({raw!r})") from None
    if len(values) == 1:
        return values[0]
    if values[1] == 0:
        raise PlanError(f"{path}: run {row.get('run_id', '?')} has {cols[1]} = 0")
    return values[0] / values[1]


def part(kind: str, csv_path: str, field: str, where: dict[str, str], sets: dict) -> dict | None:
    """The median of ``field`` (a column, or ``colA/colB`` for the per-row ratio) over the rows of a
    results CSV that match every ``where`` (string comparison), as a calibration part; None when no
    row matches."""
    out_name = PART_OUTPUT.get(kind, field)
    reserved = {"kind", "rows", "run_id", "from", out_name}
    clash = sorted(reserved & set(sets))
    if clash:
        raise PlanError(f"--set cannot give {', '.join(clash)}")
    if kind in LIST_KINDS:
        need = sorted(set(required_keys(kind)) - set(sets))
        if need:
            raise PlanError(f"a {kind} part needs --set for {', '.join(need)}")
    cols = field.split("/", 1) if "/" in field else [field]
    try:
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            header = reader.fieldnames or []
            for col in [*where, *cols]:
                if col not in header:
                    raise PlanError(f"{csv_path}: no column {col!r}")
            rows = [r for r in reader if all(r.get(c) == v for c, v in where.items())]
    except OSError as e:
        raise PlanError(f"{csv_path}: {e.strerror}") from None
    if not rows:
        return None
    values = [_field_value(r, cols, csv_path) for r in rows]
    run_ids = sorted({r.get("run_id") or "" for r in rows} - {""})
    return {"kind": kind, **sets, out_name: statistics.median(values), "rows": len(rows),
            "run_id": ",".join(run_ids), "from": str(csv_path)}


def _rank(value) -> tuple:
    """A sort key that orders None, then numbers, then strings, without comparing across types."""
    if value is None:
        return (0, 0, "")
    if isinstance(value, (int, float)):
        return (1, value, "")
    return (2, 0, str(value))


def _sort_key(kind: str, entry: dict) -> tuple:
    return tuple(_rank(norm(k, entry.get(k))) for k in KEYS[kind])


def assemble(parts_dir: str | Path, meta: dict[str, str] | None = None) -> dict:
    """Merge every ``*.json`` part in a directory into one calibration (``"example": false``)."""
    cal: dict = {"example": False, **{k: "" for k in META}, "l2_bytes": None,
                 **{CAL_FIELD[k]: [] for k in LIST_KINDS}, "pybench": None}
    for key, value in (meta or {}).items():
        if key not in META:
            raise PlanError(f"unknown meta key {key!r}; known: {', '.join(META)}")
        cal[key] = value
    for path in sorted(Path(parts_dir).glob("*.json")):
        try:
            obj = json.loads(path.read_text())
        except json.JSONDecodeError as e:
            raise PlanError(f"{path}: not valid JSON ({e})") from None
        if not isinstance(obj, dict) or "kind" not in obj:
            raise PlanError(f"{path}: a part is a JSON object with a 'kind'")
        kind = obj["kind"]
        rest = {k: v for k, v in obj.items() if k != "kind"}
        if kind in LIST_KINDS:
            cal[CAL_FIELD[kind]].append(rest)
        elif kind == "l2_bytes":
            if cal["l2_bytes"] is not None:
                raise PlanError(f"{path}: a second l2_bytes part")
            if "value" not in rest:
                raise PlanError(f"{path}: an l2_bytes part needs a 'value'")
            cal["l2_bytes"] = rest["value"]
        elif kind == "pybench":
            if cal["pybench"] is not None:
                raise PlanError(f"{path}: a second pybench part")
            cal["pybench"] = rest
        else:
            raise PlanError(f"{path}: unknown kind {kind!r}")
    for kind in LIST_KINDS:
        entries = sorted(cal[CAL_FIELD[kind]], key=lambda e, k=kind: _sort_key(k, e))
        seen = set()
        for entry in entries:
            if kind == "engine":
                measured_field(kind, entry)
            key = tuple(norm(k, entry.get(k)) for k in KEYS[kind])
            if key in seen:
                raise PlanError(f"{kind}: two parts for {describe(dict(zip(KEYS[kind], key)))}")
            seen.add(key)
        cal[CAL_FIELD[kind]] = entries
    return cal


# ---------------------------------------------------------------------------------------------
# Command line


def _pairs(items: list[str], flag: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise PlanError(f"{flag} {item!r}: expected KEY=VALUE")
        key, value = item.split("=", 1)
        out[key.strip()] = value
    return out


def _cmd_plan(args) -> int:
    if args.list:
        print("\n".join(sorted(PIECES)))
        return 0
    if not args.calib or not args.piece:
        raise PlanError("plan needs --calib FILE and a piece name (or --list)")
    for line in plan(load(args.calib, formal=args.formal), args.piece):
        print(line)
    return 0


def _cmd_check(args) -> int:
    items = parse_registry(args.registry)
    gaps = missing(load(args.calib), items)
    for item in gaps:
        print(f"missing: {item.kind} {item.raw} (registered by {item.registered_by or '?'}, "
              f"{args.registry}:{item.line})")
    if gaps:
        print(f"{len(gaps)} of {len(items)} registry items missing from {args.calib}")
        return 1
    print(f"ok: all {len(items)} registry items present in {args.calib}")
    return 0


def _cmd_part(args) -> int:
    where = _pairs(args.where, "--where")
    sets = {k: parse_value(k, v) for k, v in _pairs(args.set, "--set").items()}
    result = part(args.kind, args.csv, args.field, where, sets)
    if result is None:
        print(f"m10_plan: no row of {args.csv} matches {describe(where) or '(no filter)'}", file=sys.stderr)
        return 1
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    out_name = PART_OUTPUT.get(args.kind, args.field)
    print(f"{args.out}: {args.kind} {out_name} = {result[out_name]} over {result['rows']} rows")
    return 0


def _cmd_assemble(args) -> int:
    cal = assemble(args.parts, _pairs(args.meta, "--meta"))
    Path(args.out).write_text(json.dumps(cal, indent=2) + "\n")
    counts = ", ".join(f"{CAL_FIELD[k]} {len(cal[CAL_FIELD[k]])}" for k in LIST_KINDS)
    print(f"{args.out}: {counts}; l2_bytes {'set' if cal['l2_bytes'] is not None else 'null'}; "
          f"pybench {'set' if cal['pybench'] is not None else 'null'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m bench.m10_plan",
                                     description="Load parameters of the M10 measurements from a calibration file.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("plan", help="print a piece's parameters as export lines")
    p.add_argument("--calib", help="calibration JSON")
    p.add_argument("--formal", action="store_true", help="refuse an example calibration")
    p.add_argument("--list", action="store_true", help="list the registered pieces")
    p.add_argument("piece", nargs="?")
    p.set_defaults(fn=_cmd_plan)

    c = sub.add_parser("check", help="report registry items the calibration lacks")
    c.add_argument("--calib", required=True)
    c.add_argument("--registry", required=True)
    c.set_defaults(fn=_cmd_check)

    t = sub.add_parser("part", help="one calibration part: the median of a CSV field")
    t.add_argument("--kind", required=True)
    t.add_argument("--csv", required=True)
    t.add_argument("--field", required=True, help="a column, or colA/colB for the per-row ratio")
    t.add_argument("--where", action="append", default=[], metavar="COL=VAL")
    t.add_argument("--set", action="append", default=[], metavar="KEY=VAL")
    t.add_argument("--out", required=True)
    t.set_defaults(fn=_cmd_part)

    a = sub.add_parser("assemble", help="merge parts into one calibration file")
    a.add_argument("--parts", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--meta", action="append", default=[], metavar="KEY=VAL")
    a.set_defaults(fn=_cmd_assemble)

    args = parser.parse_args(argv)
    try:
        return args.fn(args)
    except PlanError as e:
        print(f"m10_plan: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
