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
  fused_ops, spec_draft, graph_max_bs) with ``max_blocks``, ``tokens = max_blocks * 16`` and
  ``tokens_usable``, the largest pool at which graph capture up to graph_max_bs succeeded
  (null when none did);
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
import re
import shlex
import statistics
import sys
from pathlib import Path
from typing import Callable

BLOCK_TOKENS = 16

# Match keys of each kind, in the order they are printed and sorted by.
KEYS: dict[str, tuple[str, ...]] = {
    "p_full": ("model", "max_running", "max_prefill_tokens", "fused_ops", "spec_draft", "graph_max_bs"),
    "decode_step_ms": ("model", "fused_ops", "batch"),
    "prefill_ms": ("model", "fused_ops", "prompt_len"),
    "capacity": ("name",),
    "engine": ("name", "model"),
    "l2_bytes": (),
    "pybench": (),
}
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

INT_KEYS = frozenset({"max_running", "max_prefill_tokens", "graph_max_bs", "batch", "prompt_len"})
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
           spec_draft: str | None = None, graph_max_bs: int | None = None) -> int:
    """The usable full pool (tokens) of one engine configuration; graph_max_bs is compared only
    when given."""
    keys = {"model": model, "max_running": max_running, "max_prefill_tokens": max_prefill_tokens,
            "fused_ops": fused_ops, "spec_draft": spec_draft}
    if graph_max_bs is not None:
        keys["graph_max_bs"] = graph_max_bs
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
            if set(given) != set(KEYS[kind]):
                raise PlanError(f"{kind} takes keys {', '.join(KEYS[kind]) or '(none)'}; "
                                f"got {', '.join(given) or '(none)'}")
            keys = {k: norm(k, given[k]) for k in KEYS[kind]}
            if kind == "engine":
                measured_field(kind, keys)
        except PlanError as e:
            raise PlanError(f"{path}:{n}: {e}") from None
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
        need = sorted(set(KEYS[kind]) - set(sets))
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
