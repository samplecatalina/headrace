"""Agent traces derived from the published DR Tulu SFT trajectories (no recording needed).

Each row of ``rl-research/dr-tulu-sft-data`` holds one whole trajectory as a single
assistant message: reasoning, ``<call_tool>`` blocks, the ``<tool_output>`` blocks
the tools returned, and the final ``<answer>``. The agent (dr-agent-lib, workflow
``auto_search_sft``) produces such a text by continuation: the first prompt is the
chat template applied to ``[system, user]``; every generation stops at the first
stop string (``</call_tool>`` or ``</call>``, kept in the output); the agent appends
the tool output to the text and sends the whole string as the next prompt. This
script cuts the assistant text the same way:

- call k's output runs from the end of the previous tool output to the next stop
  string (the last call's output to the end of the text, which must hold ``</answer>``);
- what follows a stop string must be (whitespace and) ``<tool_output>...</tool_output>``;
  it is appended to the next prompt;
- prompts are tokenized as a server tokenizes a prompt string, outputs on their own,
  as a model would generate them.

Rows that do not fit (a tool call without an output, no answer) are excluded and
counted in the meta; so is a second trajectory of a question already taken (the
data holds several per question), which would share a whole first prompt. The text was written by GPT-5, not by DR-Tulu-8B; for prefix
reuse only lengths and structure matter. There are no timings in the data: the gap
after each call is drawn from a log-normal distribution (median 3 s, sigma 0.8),
seeded by trajectory.

Three task classes, as in the paper's breakdown: ``long`` (OpenScholar prompts),
``arena`` (SearchArena), ``browse`` (BrowseComp-style). Only trajectories within the
workflow's tool-call cap (10) are used; each class is sampled by sorting on
``sha256(seed|row id)``. ``--ids`` instead takes the named rows, from any source
(for a rehearsal that needs one particular trajectory); a row id can appear more
than once in the data, and the first usable row with that id is taken.

    python -m bench.trace_from_sft --out traces/sft.trace.jsonl [--per-class 40] [--seed 0] [--download]
    python -m bench.trace_from_sft --out traces/one.trace.jsonl --ids ROW_ID [ROW_ID ...]
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import math
import random
import re
import socket
import subprocess
import sys
from pathlib import Path

from bench.trace import encode_trajectory, file_sha256, write_trace
from bench.trace_labels import byte_pieces, final_labels, label_tokens, segments

REPO = "rl-research/dr-tulu-sft-data"
REVISION = "5480d9fa638ffffe05e2c38560b278ebfc6367e0"
FILE = "train.jsonl"
SHA256 = "171bff78e3907a419dcb6f956192cc7b5e79cd127ff9953131dfb17a110c5549"

STOP_STRINGS = ("</call_tool>", "</call>")  # the v20250824 tool-call parser's stop sequences
MAX_TOOL_CALLS = 10  # auto_search_sft.yaml: search_agent_max_tool_calls
CLASSES = {
    "long": ("openscholar",),
    "arena": ("searcharena",),
    "browse": ("browsecomp_gpt5", "browsecomp_32b"),
}
GAP_MEDIAN_S = 3.0
GAP_SIGMA = 0.8

_TOOL_OUTPUT_START = re.compile(r"\s*<tool_output>")


class SplitError(ValueError):
    """The assistant text is not a well-formed continuation trajectory; the message is the reason."""


def split_assistant(text: str, stops: tuple[str, ...] = STOP_STRINGS) -> list[tuple[str, str]]:
    """Cut a trajectory into calls: ``[(output, appended_after), ...]``.

    ``appended_after`` is the text the agent adds after the output before the next
    call (the tool output block); it is empty for the last call.
    """
    stop_re = re.compile("|".join(re.escape(s) for s in stops))
    calls: list[tuple[str, str]] = []
    pos = 0
    while True:
        m = stop_re.search(text, pos)
        if m is None:
            out = text[pos:]
            if "<tool_output>" in out:
                raise SplitError("tool_output_in_output")
            if "</answer>" not in out:
                raise SplitError("no_answer")
            calls.append((out, ""))
            return calls
        out = text[pos : m.end()]
        if "<tool_output>" in out:
            raise SplitError("tool_output_in_output")
        t = _TOOL_OUTPUT_START.match(text, m.end())
        if t is None:
            raise SplitError("no_tool_output_after_call")
        close = text.find("</tool_output>", t.end())
        if close < 0:
            raise SplitError("unclosed_tool_output")
        end = close + len("</tool_output>")
        calls.append((out, text[m.end() : end]))
        pos = end
        if not text[pos:].strip():
            raise SplitError("ends_after_tool_output")


def synth_gaps(rng: random.Random, n: int, median_s: float = GAP_MEDIAN_S, sigma: float = GAP_SIGMA) -> list[float]:
    """``n`` log-normal gaps in seconds (rounded to ms) with the given median."""
    return [round(rng.lognormvariate(math.log(median_s), sigma), 3) for _ in range(n)]


def sample_key(seed: int, row_id: str) -> str:
    return hashlib.sha256(f"{seed}|{row_id}".encode()).hexdigest()


def class_of(source: str) -> str | None:
    for name, sources in CLASSES.items():
        if source in sources:
            return name
    return None


def row_parts(r: dict, max_tool_calls: int) -> list[tuple[str, str]]:
    """The calls of one data row (``split_assistant``); ``SplitError`` names why a row is unusable."""
    if [m["role"] for m in r["conversations"]] != ["system", "user", "assistant"]:
        raise SplitError("roles")
    parts = split_assistant(r["conversations"][2]["content"])
    if len(parts) - 1 > max_tool_calls:
        raise SplitError("over_tool_call_cap")
    return parts


def pick_by_ids(rows, ids: list[str], max_tool_calls: int = MAX_TOOL_CALLS) -> list[tuple[dict, list]]:
    """``[(row, parts), ...]`` for the first usable row of each id, in the order the ids are given."""
    want = list(dict.fromkeys(ids))
    found: dict[str, tuple[dict, list]] = {}
    reasons: dict[str, list[str]] = {i: [] for i in want}
    for r in rows:
        rid = r["id"]
        if rid not in reasons or rid in found:
            continue
        try:
            found[rid] = (r, row_parts(r, max_tool_calls))
        except SplitError as e:
            reasons[rid].append(str(e))
    missing = [f"{i} ({', '.join(reasons[i]) or 'not in the data'})" for i in want if i not in found]
    if missing:
        raise ValueError("no usable row for: " + "; ".join(missing))
    return [found[i] for i in want]


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout
        return out + ("-dirty" if dirty.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def dataset_file(download: bool) -> Path:
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(REPO, FILE, repo_type="dataset", revision=REVISION, local_files_only=not download))
    got = file_sha256(path)
    if got != SHA256:
        raise SystemExit(f"{path}: sha256 {got} != pinned {SHA256}")
    return path


def load_tokenizer(name: str, download: bool):
    from transformers import AutoTokenizer

    from miniserve.model.weights import model_path, spec_for

    spec = spec_for(name)
    return spec, AutoTokenizer.from_pretrained(str(model_path(spec, download=download, weights=False)))


def build_calls(tok, system: str, user: str, parts: list[tuple[str, str]], gaps: list[float]) -> list[dict]:
    """Token ids, stop reason, gap and segments of each call of one trajectory."""
    prompt_text = tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
    )
    calls = []
    for k, (out_text, appended) in enumerate(parts):
        prompt_ids = tok(prompt_text).input_ids  # as the server tokenizes a prompt string
        output_ids = tok(out_text, add_special_tokens=False).input_ids
        regions, copied = label_tokens(
            output_ids,
            byte_pieces(tok, output_ids),
            prompt_ids=prompt_ids,
            prompt_pieces=byte_pieces(tok, prompt_ids),
        )
        last = k == len(parts) - 1
        calls.append(
            {
                "prompt_ids": prompt_ids,
                "output_ids": output_ids,
                "kind": "continue",
                "stop_reason": "answer" if last else "tool_call",
                "gap_after_s": None if last else gaps[k],
                "segments": segments(final_labels(regions, copied)),
            }
        )
        prompt_text = prompt_text + out_text + appended
    return calls


def sample_classes(path: Path, a: argparse.Namespace, trajectory) -> dict:
    """The per-class sample: ``--per-class`` distinct questions per class, ordered by ``sha256(seed|row id)``."""
    excluded: collections.Counter = collections.Counter()
    eligible: dict[str, list[tuple[str, dict, list]]] = {c: [] for c in CLASSES}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            cls = class_of(r["source"])
            if cls is None:
                excluded["other_source"] += 1
                continue
            try:
                parts = row_parts(r, a.max_tool_calls)
            except SplitError as e:
                excluded[str(e)] += 1
                continue
            eligible[cls].append((sample_key(a.seed, r["id"]), r, parts))

    rows = []
    picked: dict[str, list[str]] = {}
    seen_questions: set[str] = set()
    for cls, items in eligible.items():
        # stable sort: rows sharing an id keep file order, and only the first is taken
        items.sort(key=lambda x: x[0])
        taken = []
        for _, r, parts in items:
            q = " ".join(r["question"].split()).lower()
            if q in seen_questions:
                # the same question twice would share a whole first prompt across trajectories
                excluded["duplicate_question"] += 1
                continue
            seen_questions.add(q)
            taken.append((r, parts))
            if len(taken) == a.per_class:
                break
        if len(taken) < a.per_class:
            raise SystemExit(f"class {cls}: {len(taken)} distinct eligible questions < --per-class {a.per_class}")
        picked[cls] = []
        for r, parts in taken:
            rows.append(trajectory(r, parts, cls))
            picked[cls].append(r["id"])
        print(f"{cls}: {len(items)} eligible, {a.per_class} taken", file=sys.stderr)
    return {
        "eligible": {c: len(v) for c, v in eligible.items()},
        "excluded": dict(sorted(excluded.items())),
        "picked_ids": picked,
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="output path, NAME.trace.jsonl (meta written next to it)")
    ap.add_argument("--per-class", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tool-calls", type=int, default=MAX_TOOL_CALLS)
    ap.add_argument("--gap-median-s", type=float, default=GAP_MEDIAN_S)
    ap.add_argument("--gap-sigma", type=float, default=GAP_SIGMA)
    ap.add_argument("--tokenizer", default="DR-Tulu-8B", help="registered model whose tokenizer is used")
    ap.add_argument("--download", action="store_true", help="fetch the dataset and tokenizer if not cached")
    ap.add_argument("--ids", nargs="+", default=None, metavar="ROW_ID",
                    help="take exactly these rows (any source, in this order) instead of sampling the classes")
    a = ap.parse_args(argv)
    if not a.out.endswith(".trace.jsonl"):
        ap.error("--out must end in .trace.jsonl")

    path = dataset_file(a.download)
    spec, tok = load_tokenizer(a.tokenizer, a.download)

    def trajectory(r: dict, parts: list, cls: str | None) -> dict:
        name = f"sft-{cls or r['source']}-{r['id'][:12]}"
        gaps = synth_gaps(random.Random(f"{a.seed}|{name}"), len(parts) - 1, a.gap_median_s, a.gap_sigma)
        conv = r["conversations"]
        calls = build_calls(tok, conv[0]["content"], conv[1]["content"], parts, gaps)
        return encode_trajectory(name, f"{REPO}@{REVISION[:7]}", r["id"], calls, task_class=cls, ids="derived")

    if a.ids:
        with open(path) as f:
            try:
                taken = pick_by_ids((json.loads(line) for line in f), a.ids, a.max_tool_calls)
            except ValueError as e:
                raise SystemExit(str(e)) from None
        rows = [trajectory(r, parts, class_of(r["source"])) for r, parts in taken]
        selection = {"picked_ids": [r["id"] for r, _ in taken], "picked_sources": [r["source"] for r, _ in taken]}
    else:
        selection = sample_classes(path, a, trajectory)
        rows = selection.pop("rows")

    meta = {
        "source": f"{REPO}@{REVISION[:7]}",
        "ids": "derived",
        "tokenizer": {"repo_id": spec.repo_id, "revision": spec.revision},
        "datasets": [{"repo_id": REPO, "revision": REVISION, "file": FILE, "sha256": SHA256}],
        "generator": {"script": "bench/trace_from_sft.py", "args": vars(a), "git_commit": git_commit()},
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": socket.gethostname(),
        "classes": {c: list(s) for c, s in CLASSES.items()},
        **selection,
        "gaps": {"distribution": "lognormal", "median_s": a.gap_median_s, "sigma": a.gap_sigma, "seeded_by": "seed|trajectory"},
        "stop_strings": list(STOP_STRINGS),
    }
    meta = write_trace(a.out, rows, meta)
    print(f"{a.out}: {meta['trajectories']} trajectories, {meta['calls']} calls, sha256 {meta['jsonl_sha256'][:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
