"""Agent traces from the server's request log (``python -m miniserve.server --request-log``).

The log has one line per finished request with the exact prompt and output ids.
Requests are grouped into trajectories by text, which is what the agent works
with: request B continues trajectory T when B's prompt text starts with the text
of T's last prompt followed by its output as the client received it (the output
ids decoded, an end-of-sequence token dropped and the characters after a stop
string cut off). Token ids are not enough to group by: the agent concatenates
text and the server re-tokenizes the whole string, so ids can differ at the seam.

An answer fallback call (a trajectory ended without an answer and the agent asks
for one) is not a continuation: its prompt renders the conversation afresh and
ends with the generation prefix ``<answer>``. It is attached to the trajectory
whose first user turn it starts with. Aborted and failed requests are skipped
(the agent retries those with the same prompt).

    python -m bench.trace_from_log --log requests.jsonl --model DR-Tulu-8B --out traces/rec.trace.jsonl \\
        [--server-info server_info.json] [--agent-commit SHA] [--agent-config "..."]
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import socket
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from bench.trace import encode_trajectory, file_sha256, write_trace
from bench.trace_from_sft import git_commit

FALLBACK_PREFIX = "<answer>"
USER_TURN = "<|im_start|>user\n"
END_TURN = "<|im_end|>"
TOOL_STOPS = ("</call_tool>", "</call>")


@dataclass
class _Traj:
    head: str  # first prompt up to the end of its first user turn
    records: list[dict] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    context: str = ""  # last prompt + output text, as the client saw it
    t_free: float = 0.0  # when its last request finished


def output_text(rec: dict, decode: Callable[[Sequence[int]], str], eos_ids: frozenset[int]) -> str:
    """The output as the client received it."""
    ids = list(rec["output_ids"])
    if ids and ids[-1] in eos_ids and rec.get("stop_reason") is None:
        ids = ids[:-1]
    text = decode(ids)
    cut = rec.get("truncated_chars") or 0
    return text[: len(text) - cut] if cut else text


def first_user_turn(prompt: str) -> str | None:
    """The prompt up to the end of its first user turn, or None if it has none."""
    i = prompt.find(USER_TURN)
    if i < 0:
        return None
    j = prompt.find(END_TURN, i)
    return None if j < 0 else prompt[: j + len(END_TURN)]


def stop_reason_of(rec: dict, out: str) -> str:
    if rec["finish_reason"] == "stop":
        if rec.get("stop_reason") in TOOL_STOPS:
            return "tool_call"
        return "answer" if "</answer>" in out else "eos"
    return "length" if rec["finish_reason"] == "length" else "abort"


def group(records: Sequence[dict], decode: Callable[[Sequence[int]], str], eos_ids: frozenset[int]):
    """Trajectories of finished requests: ``(list of _Traj, counts of what was skipped)``."""
    skipped: collections.Counter = collections.Counter()
    trajs: list[_Traj] = []
    for rec in sorted(records, key=lambda r: r["t_arrival"]):
        if rec["finish_reason"] in ("abort", "error"):
            skipped[rec["finish_reason"]] += 1
            continue
        prompt = decode(rec["prompt_ids"])
        out = output_text(rec, decode, eos_ids)
        rec = dict(rec, _prompt_text=prompt, _output_text=out)
        # a continuation of the trajectory with the longest matching context
        best = None
        for t in trajs:
            if t.t_free <= rec["t_arrival"] and prompt.startswith(t.context) and (best is None or len(t.context) > len(best.context)):
                best = t
        kind = "continue"
        if best is None and prompt.endswith(FALLBACK_PREFIX) and prompt.count(USER_TURN) >= 2:
            for t in trajs:
                if t.t_free <= rec["t_arrival"] and prompt.startswith(t.head):
                    best, kind = t, "answer_fallback"
                    break
        if best is None:
            head = first_user_turn(prompt)
            if head is None:
                skipped["no_user_turn"] += 1
                continue
            best = _Traj(head=head)
            trajs.append(best)
        best.records.append(rec)
        best.kinds.append(kind)
        best.context = prompt + out
        best.t_free = rec["t_finish"]
    return trajs, skipped


def to_rows(trajs: Sequence[_Traj], source: str) -> list[dict]:
    rows = []
    for i, t in enumerate(trajs):
        t0 = t.records[0]["t_arrival"]
        calls = []
        for k, (rec, kind) in enumerate(zip(t.records, t.kinds)):
            last = k == len(t.records) - 1
            ts, td = rec["t_arrival"] - t0, rec["t_finish"] - t0
            calls.append(
                {
                    "prompt_ids": rec["prompt_ids"],
                    "output_ids": rec["output_ids"],
                    "kind": kind,
                    "stop_reason": stop_reason_of(rec, rec["_output_text"]),
                    "t_submit": round(ts, 6),
                    "t_done": round(td, 6),
                    "gap_after_s": None if last else round(t.records[k + 1]["t_arrival"] - rec["t_finish"], 6),
                }
            )
        # gaps and times are rounded separately: recompute the gap from the rounded times
        for a, b in zip(calls, calls[1:]):
            a["gap_after_s"] = round(b["t_submit"] - a["t_done"], 6)
        qid = hashlib.sha256(t.head.encode()).hexdigest()[:16]
        rows.append(encode_trajectory(f"rec-{i:04d}", source, qid, calls, ids="exact"))
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--log", required=True, help="request log of the server (JSONL)")
    ap.add_argument("--model", required=True, help="registered model the server ran (its tokenizer decodes the ids)")
    ap.add_argument("--out", required=True, help="output path, NAME.trace.jsonl")
    ap.add_argument("--server-info", help="the server's /server_info, saved as JSON")
    ap.add_argument("--agent-commit", default=None)
    ap.add_argument("--agent-config", default=None, help="the agent's configuration, recorded as given")
    ap.add_argument("--route", default="/v1/completions", help="only requests to this route ('' for all)")
    a = ap.parse_args(argv)
    if not a.out.endswith(".trace.jsonl"):
        ap.error("--out must end in .trace.jsonl")

    from transformers import AutoTokenizer

    from miniserve.model.weights import model_path, spec_for

    spec = spec_for(a.model)
    path = model_path(spec, weights=False)
    tok = AutoTokenizer.from_pretrained(str(path))
    eos = json.loads((path / "generation_config.json").read_text())["eos_token_id"]
    eos_ids = frozenset(eos if isinstance(eos, list) else [eos])

    def decode(ids):
        return tok.decode(list(ids), skip_special_tokens=False)

    records = [json.loads(line) for line in open(a.log) if line.strip()]
    other_route = [r for r in records if a.route and r.get("route") != a.route]
    records = [r for r in records if not a.route or r.get("route") == a.route]
    trajs, skipped = group(records, decode, eos_ids)
    skipped["other_route"] = len(other_route)
    source = f"{spec.repo_id}@{spec.revision[:7]}/miniserve"
    rows = to_rows(trajs, source)
    meta = {
        "source": source,
        "ids": "exact",
        "tokenizer": {"repo_id": spec.repo_id, "revision": spec.revision},
        "request_log": {"path": a.log, "sha256": file_sha256(a.log), "records": len(records) + len(other_route)},
        "server_info": json.loads(Path(a.server_info).read_text()) if a.server_info else None,
        "agent": {"commit": a.agent_commit, "config": a.agent_config},
        "generator": {"script": "bench/trace_from_log.py", "args": vars(a), "git_commit": git_commit()},
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": socket.gethostname(),
        "skipped": dict(sorted(skipped.items())),
        "kinds": dict(collections.Counter(k for t in trajs for k in t.kinds)),
    }
    meta = write_trace(a.out, rows, meta)
    print(f"{a.out}: {meta['trajectories']} trajectories, {meta['calls']} calls, skipped {dict(skipped)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
