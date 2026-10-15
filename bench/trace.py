"""Agent workload traces: format, validation, reading and writing.

A trajectory is a sequence of model calls on one growing context: a deep research
agent calls the model, runs a tool, appends the tool output to the text, and calls
the model again. A trace stores, per call, the token ids of the prompt and of the
output and the time the trajectory spent outside the engine before its next call.
Replay (``bench/offline.py``) submits the next call of a trajectory only after the
previous one has finished, so the KV cache sees the reuse pattern of an agent.

One JSON object per trajectory per line in ``NAME.trace.jsonl``, plus
``NAME.trace.meta.json`` with provenance and the SHA-256 of the jsonl::

    {"trajectory": str, "source": str, "question_id": str, "task_class": str | null,
     "ids": "exact" | "retokenized" | "derived", "num_calls": int,
     "calls": [{"k": int, "kind": "continue" | "answer_fallback",
                "prompt_len": int, "common_prefix_with_prev": int, "suffix_ids": [int],
                "output_len": int, "output_ids": [int],
                "stop_reason": "tool_call" | "answer" | "eos" | "length" | "abort" | null,
                "t_submit": float | null, "t_done": float | null, "gap_after_s": float | null,
                "segments": [{"label": str, "start": int, "end": int}] | null}]}

``common_prefix_with_prev`` is the longest common prefix of call k's prompt with
call k-1's prompt followed by its output, and ``suffix_ids`` the prompt after it,
so a prompt is stored once and the prefix stability that prefix caching depends
on is a recorded, checkable quantity. The agent sends text and the server
re-tokenizes the whole string on every call, so this prefix can end before the
previous output does (a byte-level BPE merges across the seam).

``ids`` says where the ids come from: ``exact`` as served (a request log),
``retokenized`` output text tokenized again, ``derived`` tokenized from a dataset.
``kind`` is ``continue`` for a call whose prompt extends the context (the first
call included) and ``answer_fallback`` for the extra call an agent makes when a
trajectory ends without an answer, whose prompt is rendered afresh.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

SCHEMA_VERSION = 1
KINDS = ("continue", "answer_fallback")
STOP_REASONS = ("tool_call", "answer", "eos", "length", "abort")
ID_KINDS = ("exact", "retokenized", "derived")
# Labels of output token positions (see bench/trace_labels.py).
LABELS = ("think", "tool_call", "answer", "cite", "copied", "past_end", "other")

_TOP_KEYS = ("trajectory", "source", "question_id", "task_class", "ids", "num_calls", "calls")
_CALL_KEYS = (
    "k", "kind", "prompt_len", "common_prefix_with_prev", "suffix_ids", "output_len", "output_ids",
    "stop_reason", "t_submit", "t_done", "gap_after_s", "segments",
)
_GAP_TOLERANCE_S = 1e-3


class TraceError(ValueError):
    """A trace row that does not satisfy the format."""


@dataclass(frozen=True)
class Call:
    k: int
    kind: str
    prompt_ids: list[int]
    output_ids: list[int]
    common_prefix_with_prev: int
    stop_reason: str | None = None
    gap_after_s: float | None = None
    t_submit: float | None = None
    t_done: float | None = None
    segments: list[dict] | None = None

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_ids)

    @property
    def output_len(self) -> int:
        return len(self.output_ids)


@dataclass(frozen=True)
class Trajectory:
    trajectory: str
    source: str
    question_id: str
    task_class: str | None
    ids: str
    calls: list[Call]


def common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    """Length of the longest common prefix of two id sequences."""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def encode_trajectory(
    trajectory: str,
    source: str,
    question_id: str,
    calls: Sequence[dict],
    *,
    task_class: str | None = None,
    ids: str = "derived",
) -> dict:
    """The trace row for a trajectory given each call's full prompt and output ids.

    Each element of ``calls`` has ``prompt_ids`` and ``output_ids`` and optionally
    ``kind``, ``stop_reason``, ``gap_after_s``, ``t_submit``, ``t_done`` and
    ``segments``. The row is validated before it is returned.
    """
    out_calls = []
    prev: list[int] = []
    for k, c in enumerate(calls):
        prompt = [int(t) for t in c["prompt_ids"]]
        output = [int(t) for t in c["output_ids"]]
        cp = common_prefix_len(prompt, prev) if k else 0
        out_calls.append(
            {
                "k": k,
                "kind": c.get("kind", "continue"),
                "prompt_len": len(prompt),
                "common_prefix_with_prev": cp,
                "suffix_ids": prompt[cp:],
                "output_len": len(output),
                "output_ids": output,
                "stop_reason": c.get("stop_reason"),
                "t_submit": c.get("t_submit"),
                "t_done": c.get("t_done"),
                "gap_after_s": c.get("gap_after_s"),
                "segments": c.get("segments"),
            }
        )
        prev = prompt + output
    row = {
        "trajectory": trajectory,
        "source": source,
        "question_id": question_id,
        "task_class": task_class,
        "ids": ids,
        "num_calls": len(out_calls),
        "calls": out_calls,
    }
    decode_trajectory(row)
    return row


def _fail(row: dict, k: int | None, msg: str) -> TraceError:
    where = f"trajectory {row.get('trajectory')!r}" + (f" call {k}" if k is not None else "")
    return TraceError(f"{where}: {msg}")


def _check_ids(row: dict, k: int, name: str, ids: Any, vocab_size: int | None) -> None:
    if not isinstance(ids, list) or not all(isinstance(t, int) and not isinstance(t, bool) for t in ids):
        raise _fail(row, k, f"{name} must be a list of ints")
    if any(t < 0 for t in ids) or (vocab_size is not None and any(t >= vocab_size for t in ids)):
        raise _fail(row, k, f"{name} has an id outside [0, {vocab_size})")


def _is_time(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _check_segments(row: dict, k: int, segs: Any, output_len: int) -> None:
    if segs is None:
        return
    if not isinstance(segs, list):
        raise _fail(row, k, "segments must be a list or null")
    pos = 0
    for s in segs:
        if not isinstance(s, dict) or s.get("label") not in LABELS:
            raise _fail(row, k, f"segment {s!r} has no known label")
        if s.get("start") != pos or not isinstance(s.get("end"), int) or s["end"] <= pos:
            raise _fail(row, k, f"segments must tile the output contiguously, got {s!r} at {pos}")
        pos = s["end"]
    if pos != output_len:
        raise _fail(row, k, f"segments cover {pos} of {output_len} output tokens")


def decode_trajectory(row: dict, *, vocab_size: int | None = None) -> Trajectory:
    """Validate a trace row and rebuild every call's full prompt.

    Raises ``TraceError`` naming the trajectory and the call at fault.
    """
    if not isinstance(row, dict):
        raise TraceError(f"a trace row must be an object, got {type(row).__name__}")
    missing = [k for k in _TOP_KEYS if k not in row]
    if missing:
        raise _fail(row, None, f"missing keys {missing}")
    for key in ("trajectory", "source", "question_id"):
        if not isinstance(row[key], str) or not row[key]:
            raise _fail(row, None, f"{key} must be a non-empty string")
    if row["task_class"] is not None and not isinstance(row["task_class"], str):
        raise _fail(row, None, "task_class must be a string or null")
    if row["ids"] not in ID_KINDS:
        raise _fail(row, None, f"ids must be one of {ID_KINDS}, got {row['ids']!r}")
    calls = row["calls"]
    if not isinstance(calls, list) or not calls:
        raise _fail(row, None, "calls must be a non-empty list")
    if row["num_calls"] != len(calls):
        raise _fail(row, None, f"num_calls {row['num_calls']} != {len(calls)} calls")

    out: list[Call] = []
    prev: list[int] = []
    for i, c in enumerate(calls):
        if not isinstance(c, dict):
            raise _fail(row, i, "a call must be an object")
        missing = [key for key in _CALL_KEYS if key not in c]
        if missing:
            raise _fail(row, i, f"missing keys {missing}")
        if c["k"] != i:
            raise _fail(row, i, f"k is {c['k']}, expected {i}")
        if c["kind"] not in KINDS:
            raise _fail(row, i, f"kind must be one of {KINDS}, got {c['kind']!r}")
        if i == 0 and c["kind"] != "continue":
            raise _fail(row, i, "the first call of a trajectory cannot be an answer fallback")
        if c["stop_reason"] is not None and c["stop_reason"] not in STOP_REASONS:
            raise _fail(row, i, f"stop_reason must be one of {STOP_REASONS} or null, got {c['stop_reason']!r}")
        _check_ids(row, i, "suffix_ids", c["suffix_ids"], vocab_size)
        _check_ids(row, i, "output_ids", c["output_ids"], vocab_size)
        cp = c["common_prefix_with_prev"]
        if not isinstance(cp, int) or cp < 0:
            raise _fail(row, i, "common_prefix_with_prev must be a non-negative int")
        if i == 0 and cp != 0:
            raise _fail(row, i, "the first call has no previous call to share a prefix with")
        if cp > len(prev):
            raise _fail(row, i, f"common prefix {cp} is longer than the previous context ({len(prev)})")
        suffix = c["suffix_ids"]
        if c["prompt_len"] != cp + len(suffix):
            raise _fail(row, i, f"prompt_len {c['prompt_len']} != common prefix {cp} + suffix {len(suffix)}")
        if c["prompt_len"] < 1:
            raise _fail(row, i, "empty prompt")
        if i and suffix and cp < len(prev) and suffix[0] == prev[cp]:
            raise _fail(row, i, f"common prefix {cp} is not the longest one")
        if c["output_len"] != len(c["output_ids"]) or c["output_len"] < 1:
            raise _fail(row, i, f"output_len {c['output_len']} must equal len(output_ids) and be >= 1")
        last = i == len(calls) - 1
        gap = c["gap_after_s"]
        if last and gap is not None:
            raise _fail(row, i, "the last call has no gap after it")
        if not last and (not _is_time(gap) or gap < 0):
            raise _fail(row, i, f"gap_after_s must be a non-negative number, got {gap!r}")
        ts, td = c["t_submit"], c["t_done"]
        if (ts is None) != (td is None):
            raise _fail(row, i, "t_submit and t_done are both set or both null")
        if ts is not None:
            if not (_is_time(ts) and _is_time(td)) or td < ts:
                raise _fail(row, i, f"t_done {td!r} must be a number not before t_submit {ts!r}")
        _check_segments(row, i, c["segments"], c["output_len"])

        prompt = prev[:cp] + suffix
        out.append(
            Call(
                k=i,
                kind=c["kind"],
                prompt_ids=prompt,
                output_ids=list(c["output_ids"]),
                common_prefix_with_prev=cp,
                stop_reason=c["stop_reason"],
                gap_after_s=gap,
                t_submit=ts,
                t_done=td,
                segments=c["segments"],
            )
        )
        prev = prompt + list(c["output_ids"])

    for a, b in zip(out, out[1:]):
        if a.t_done is not None and b.t_submit is not None:
            if abs((b.t_submit - a.t_done) - a.gap_after_s) > _GAP_TOLERANCE_S:
                raise _fail(row, a.k, f"gap_after_s {a.gap_after_s} != t_submit(k+1) - t_done(k)")

    return Trajectory(
        trajectory=row["trajectory"],
        source=row["source"],
        question_id=row["question_id"],
        task_class=row["task_class"],
        ids=row["ids"],
        calls=out,
    )


def meta_path(path: str | Path) -> Path:
    """``X.trace.jsonl`` -> ``X.trace.meta.json``."""
    p = Path(path)
    name = p.name
    if not name.endswith(".jsonl"):
        raise ValueError(f"a trace file ends in .jsonl, got {name}")
    return p.with_name(name[: -len(".jsonl")] + ".meta.json")


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_trace(path: str | Path, rows: Iterable[dict], meta: dict) -> dict:
    """Write the rows (validated) and their meta; returns the meta as written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    seen = set()
    for r in rows:
        decode_trajectory(r)
        if r["trajectory"] in seen:
            raise TraceError(f"duplicate trajectory {r['trajectory']!r}")
        seen.add(r["trajectory"])
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    meta = dict(meta)
    meta.update(
        schema_version=SCHEMA_VERSION,
        trajectories=len(rows),
        calls=sum(r["num_calls"] for r in rows),
        jsonl=path.name,
        jsonl_sha256=file_sha256(path),
    )
    meta_path(path).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return meta


def load_trace(
    path: str | Path, *, check_sha: bool = True, vocab_size: int | None = None
) -> tuple[list[Trajectory], dict | None]:
    """Read and validate a trace; checks the jsonl's SHA-256 against its meta when there is one."""
    path = Path(path)
    mp = meta_path(path)
    meta = json.loads(mp.read_text()) if mp.exists() else None
    if meta is not None:
        if meta.get("schema_version") != SCHEMA_VERSION:
            raise TraceError(f"{mp}: schema_version {meta.get('schema_version')!r}, expected {SCHEMA_VERSION}")
        if check_sha and meta.get("jsonl_sha256") != file_sha256(path):
            raise TraceError(f"{path}: SHA-256 differs from {mp.name}; the trace changed after it was written")
    trajs = []
    seen = set()
    with open(path) as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise TraceError(f"{path}:{n}: not JSON ({e})") from None
            t = decode_trajectory(row, vocab_size=vocab_size)
            if t.trajectory in seen:
                raise TraceError(f"{path}:{n}: duplicate trajectory {t.trajectory!r}")
            seen.add(t.trajectory)
            trajs.append(t)
    if meta is not None and meta.get("trajectories") not in (None, len(trajs)):
        raise TraceError(f"{path}: {len(trajs)} trajectories, meta says {meta.get('trajectories')}")
    return trajs, meta
