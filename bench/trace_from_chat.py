"""Multi-turn chat traces: the control for agent traces.

A multi-turn chat also grows one context call by call, but what is appended between
calls is a short user turn instead of a long tool output, and there is no system
prompt shared by every conversation. Turn k's prompt is the chat template applied
to the history up to the k-th user turn; the history's answers are the dataset's
own assistant turns, so the next prompt comes from the trace exactly as in an agent
trace, and a replay that regenerates the answers has the same replay bound. Call
k's output is the dataset's answer followed by the end-of-turn token.

Dataset: ``HuggingFaceH4/ultrachat_200k`` (MIT), split ``test_sft``, conversations
with 3-4 user turns. Chat contexts are much shorter than agent contexts, so with
``--match AGENT_TRACE`` conversations are taken (in ``sha256(seed|prompt_id)``
order) until their total prompt tokens reach the agent trace's: the two traces
then carry the same prefill work in different numbers of trajectories, and are
compared at equal KV pressure (trajectories x mean context / pool), not at equal
trajectory count. Gaps are drawn as for the SFT-derived agent trace.

    python -m bench.trace_from_chat --out traces/chat.trace.jsonl --match traces/sft.trace.jsonl [--download]
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import random
import socket
import sys
from typing import Callable, Sequence

from bench.trace import encode_trajectory, file_sha256, load_trace, write_trace
from bench.trace_from_sft import (
    GAP_MEDIAN_S,
    GAP_SIGMA,
    git_commit,
    load_tokenizer,
    sample_key,
    synth_gaps,
)

REPO = "HuggingFaceH4/ultrachat_200k"
REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
FILE = "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet"
SHA256 = "c18fd6e77395577652bdefbc5a87044ea799e989451ecfca5c6cf977ae5c6f70"
END_OF_TURN = "<|im_end|>"


class ChatError(ValueError):
    """A conversation that cannot be a chat trajectory; the message is the reason."""


def chat_calls(messages: Sequence[dict], render: Callable[[list[dict]], str], end: str = END_OF_TURN) -> list[tuple[str, str]]:
    """``[(prompt_text, output_text), ...]``, one per user turn.

    ``render`` applies the chat template with a generation prompt. Each next prompt
    must extend the previous prompt and output as text, or the conversation is refused.
    """
    roles = [m["role"] for m in messages]
    if not roles or len(roles) % 2 or roles != ["user", "assistant"] * (len(roles) // 2):
        raise ChatError("roles")
    if any(not m["content"].strip() for m in messages):
        raise ChatError("empty_turn")
    calls = []
    for k in range(len(messages) // 2):
        prompt = render(list(messages[: 2 * k + 1]))
        output = messages[2 * k + 1]["content"] + end
        if calls:
            prev_prompt, prev_output = calls[-1]
            if not prompt.startswith(prev_prompt + prev_output):
                raise ChatError("template_breaks_continuation")
        calls.append((prompt, output))
    return calls


def take_until_total(items: Sequence[tuple[str, int]], target: int) -> list[str]:
    """Keys of ``items`` (key, total) in the given order until the totals reach ``target``."""
    out, acc = [], 0
    for key, total in items:
        if acc >= target:
            break
        out.append(key)
        acc += total
    return out


def dataset_rows(download: bool) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, FILE, repo_type="dataset", revision=REVISION, local_files_only=not download)
    got = file_sha256(path)
    if got != SHA256:
        raise SystemExit(f"{path}: sha256 {got} != pinned {SHA256}")
    return pq.read_table(path).to_pylist()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="output path, NAME.trace.jsonl")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--match", help="agent trace whose total prompt tokens to match")
    g.add_argument("--n", type=int, help="number of conversations instead of matching")
    ap.add_argument("--min-turns", type=int, default=3)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gap-median-s", type=float, default=GAP_MEDIAN_S)
    ap.add_argument("--gap-sigma", type=float, default=GAP_SIGMA)
    ap.add_argument("--tokenizer", default="DR-Tulu-8B")
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args(argv)
    if not a.out.endswith(".trace.jsonl"):
        ap.error("--out must end in .trace.jsonl")

    spec, tok = load_tokenizer(a.tokenizer, a.download)

    def render(msgs: list[dict]) -> str:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    target = None
    match_meta = None
    if a.match:
        agent, ameta = load_trace(a.match)
        target = sum(c.prompt_len for t in agent for c in t.calls)
        match_meta = {"trace": a.match, "jsonl_sha256": (ameta or {}).get("jsonl_sha256"),
                      "trajectories": len(agent), "prompt_tokens": target}

    excluded: collections.Counter = collections.Counter()
    candidates = []
    for r in dataset_rows(a.download):
        turns = sum(m["role"] == "user" for m in r["messages"])
        if not a.min_turns <= turns <= a.max_turns:
            excluded["turns"] += 1
            continue
        candidates.append((sample_key(a.seed, r["prompt_id"]), r))
    candidates.sort(key=lambda x: x[0])

    rows = []
    total = 0
    for _, r in candidates:
        if (target is not None and total >= target) or (a.n is not None and len(rows) >= a.n):
            break
        try:
            texts = chat_calls(r["messages"], render)
        except ChatError as e:
            excluded[str(e)] += 1
            continue
        name = f"chat-{r['prompt_id'][:12]}"
        gaps = synth_gaps(random.Random(f"{a.seed}|{name}"), len(texts) - 1, a.gap_median_s, a.gap_sigma)
        calls = []
        for k, (prompt, output) in enumerate(texts):
            last = k == len(texts) - 1
            calls.append(
                {
                    "prompt_ids": tok(prompt).input_ids,
                    "output_ids": tok(output, add_special_tokens=False).input_ids,
                    "stop_reason": "eos",
                    "gap_after_s": None if last else gaps[k],
                }
            )
        row = encode_trajectory(name, f"{REPO}@{REVISION[:7]}/test_sft", r["prompt_id"], calls, task_class="chat")
        rows.append(row)
        total += sum(c["prompt_len"] for c in row["calls"])
    if a.n is not None and len(rows) < a.n:
        raise SystemExit(f"only {len(rows)} usable conversations < --n {a.n}")
    if target is not None and total < target:
        raise SystemExit(f"all usable conversations give {total} prompt tokens < {target}")

    meta = {
        "source": f"{REPO}@{REVISION[:7]}/test_sft",
        "ids": "derived",
        "tokenizer": {"repo_id": spec.repo_id, "revision": spec.revision},
        "datasets": [{"repo_id": REPO, "revision": REVISION, "file": FILE, "sha256": SHA256}],
        "generator": {"script": "bench/trace_from_chat.py", "args": vars(a), "git_commit": git_commit()},
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": socket.gethostname(),
        "matched": match_meta,
        "prompt_tokens": total,
        "excluded": dict(sorted(excluded.items())),
        "gaps": {"distribution": "lognormal", "median_s": a.gap_median_s, "sigma": a.gap_sigma, "seeded_by": "seed|trajectory"},
    }
    meta = write_trace(a.out, rows, meta)
    ratio = f", {total / target:.3f} of the matched trace's prompt tokens" if target else ""
    print(f"{a.out}: {meta['trajectories']} trajectories, {meta['calls']} calls, {total} prompt tokens{ratio}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
