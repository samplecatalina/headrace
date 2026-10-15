"""Statistics of agent / chat traces: the quantities the replay experiments are planned around.

- ``C``: mean prompt length over all calls; KV pressure of a replay cell is
  ``rho = N * C / P`` for ``N`` concurrent trajectories and a pool of ``P`` tokens.
- per call: prompt, output, appended (what the next prompt adds after the previous
  prompt and output: tool output or user turn), uncached (prompt beyond the common
  prefix with the previous context: what prefill must compute even if nothing was
  evicted).
- prefix stability of continuation calls: the common prefix with the previous
  prompt (``cp / prompt_prev``; a prefix cache serves at most this) and with the
  previous prompt plus output (``cp / (prompt_prev + out_prev)``). They differ when
  re-tokenizing the concatenated text merges tokens across a seam.
- the prefix shared across trajectories (a common system prompt).
- with ``--labels``: the share of output tokens per label (bench/trace_labels.py),
  and the copied share within answers and within reasoning.

    python -m bench.trace_stats traces/sft.trace.jsonl traces/chat.trace.jsonl [--labels] [--json OUT]
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path
from typing import Sequence

from bench.trace import Trajectory, common_prefix_len, load_trace

PREFIX_OK = 0.95


def dist(values: Sequence[float]) -> dict:
    """n, mean, min, p10, p50, p90, max (nearest-rank percentiles)."""
    v = sorted(values)
    if not v:
        return {"n": 0}

    def pct(p: float) -> float:
        return v[max(0, math.ceil(p * len(v)) - 1)]

    return {"n": len(v), "mean": round(sum(v) / len(v), 3), "min": v[0], "p10": pct(0.1),
            "p50": pct(0.5), "p90": pct(0.9), "max": v[-1]}


def share(flags: Sequence[bool]) -> float | None:
    return round(sum(flags) / len(flags), 4) if flags else None


def summarize(trajs: Sequence[Trajectory]) -> dict:
    calls = [c for t in trajs for c in t.calls]
    prompt = [c.prompt_len for c in calls]
    appended, uncached, vs_prompt, vs_context, seam, out_reuse = [], [], [], [], [], []
    fallback_vs_prompt = []
    for t in trajs:
        for prev, c in zip(t.calls, t.calls[1:]):
            context = prev.prompt_len + prev.output_len
            cp = c.common_prefix_with_prev
            if c.kind == "answer_fallback":
                fallback_vs_prompt.append(cp / prev.prompt_len)
                continue
            appended.append(c.prompt_len - context)
            vs_prompt.append(cp / prev.prompt_len)
            vs_context.append(cp / context)
            if cp < prev.prompt_len:
                seam.append(prev.prompt_len - cp)
            out_reuse.append(max(0, cp - prev.prompt_len) / prev.output_len)
        uncached.extend(c.prompt_len - c.common_prefix_with_prev for c in t.calls)

    firsts = sorted((list(t.calls[0].prompt_ids) for t in trajs))
    shared = []
    for i, p in enumerate(firsts):
        left = common_prefix_len(p, firsts[i - 1]) if i else 0
        right = common_prefix_len(p, firsts[i + 1]) if i + 1 < len(firsts) else 0
        shared.append(max(left, right))
    all_shared = common_prefix_len(firsts[0], firsts[-1]) if len(firsts) > 1 else 0

    c_mean = sum(prompt) / len(prompt) if prompt else 0.0
    return {
        "trajectories": len(trajs),
        "calls": len(calls),
        "kinds": dict(collections.Counter(c.kind for c in calls)),
        "task_classes": dict(collections.Counter(t.task_class for t in trajs)),
        "calls_per_trajectory": dist([len(t.calls) for t in trajs]),
        "C": round(c_mean, 1),
        "prompt": dist(prompt),
        "output": dist([c.output_len for c in calls]),
        "appended": dist(appended),
        "uncached": dist(uncached),
        "final_context": dist([t.calls[-1].prompt_len + t.calls[-1].output_len for t in trajs]),
        "prompt_tokens_per_trajectory": dist([sum(c.prompt_len for c in t.calls) for t in trajs]),
        "prompt_tokens": sum(prompt),
        "output_tokens": sum(c.output_len for c in calls),
        "gap_s": dist([c.gap_after_s for c in calls if c.gap_after_s is not None]),
        "prefix": {
            "continuation_calls": len(vs_prompt),
            "vs_prev_prompt_ge_0.95": share([x >= PREFIX_OK for x in vs_prompt]),
            "vs_prev_prompt_full": share([x >= 1.0 for x in vs_prompt]),
            "vs_prev_context_ge_0.95": share([x >= PREFIX_OK for x in vs_context]),
            "vs_prev_context_full": share([x >= 1.0 for x in vs_context]),
            "vs_prev_prompt": dist(vs_prompt),
            "vs_prev_context": dist(vs_context),
            "seam_shortfall_tokens": dist(seam),
            "prev_output_reused": dist(out_reuse),
            "answer_fallback_vs_prev_prompt": dist(fallback_vs_prompt),
        },
        "shared_first_prompt_prefix": {"common_to_all": all_shared, "with_nearest_other": dist(shared)},
        "rho_at_N16": {f"{p // 1000}k": round(16 * c_mean / p, 2) for p in (40_000, 80_000, 160_000)},
    }


def label_summary(trajs: Sequence[Trajectory], tok) -> dict:
    """Output-token shares per label, and the copied share inside answers and reasoning."""
    from bench.trace_labels import byte_pieces, final_labels, label_tokens

    counts: collections.Counter = collections.Counter()
    region_copied: dict[str, list[bool]] = collections.defaultdict(list)
    for t in trajs:
        for c in t.calls:
            regions, copied = label_tokens(
                c.output_ids,
                byte_pieces(tok, c.output_ids),
                prompt_ids=c.prompt_ids,
                prompt_pieces=byte_pieces(tok, c.prompt_ids),
            )
            counts.update(final_labels(regions, copied))
            for r, cp in zip(regions, copied):
                region_copied["answer" if r == "cite" else r].append(cp)
    total = sum(counts.values())
    return {
        "output_tokens": total,
        "share": {k: round(v / total, 4) for k, v in sorted(counts.items())},
        "copied_share_within": {r: share(v) for r, v in sorted(region_copied.items())},
    }


def _fmt(d: dict) -> str:
    if not d.get("n"):
        return "-"
    return f"n={d['n']} mean={d['mean']} p10={d['p10']} p50={d['p50']} p90={d['p90']} max={d['max']}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--labels", action="store_true", help="label output tokens (loads the trace's tokenizer)")
    ap.add_argument("--json", help="write all statistics here")
    a = ap.parse_args(argv)
    report = {}
    for path in a.traces:
        trajs, meta = load_trace(path)
        s = summarize(trajs)
        if a.labels:
            from transformers import AutoTokenizer

            from miniserve.model.weights import ModelSpec, model_path

            spec = ModelSpec(meta["tokenizer"]["repo_id"], meta["tokenizer"]["revision"])
            s["labels"] = label_summary(trajs, AutoTokenizer.from_pretrained(str(model_path(spec, weights=False))))
        report[path] = {"jsonl_sha256": (meta or {}).get("jsonl_sha256"), "source": (meta or {}).get("source"), **s}
        p = s["prefix"]
        print(f"== {path}  ({s['trajectories']} trajectories, {s['calls']} calls, kinds {s['kinds']})")
        print(f"  C (mean prompt) {s['C']}   prompt tokens {s['prompt_tokens']}   output tokens {s['output_tokens']}")
        for key in ("calls_per_trajectory", "prompt", "output", "appended", "uncached", "final_context",
                    "prompt_tokens_per_trajectory", "gap_s"):
            print(f"  {key:30} {_fmt(s[key])}")
        print(f"  prefix vs previous prompt  >=0.95: {p['vs_prev_prompt_ge_0.95']}  full: {p['vs_prev_prompt_full']}"
              f"   ({p['continuation_calls']} continuation calls)")
        print(f"  prefix vs previous context >=0.95: {p['vs_prev_context_ge_0.95']}  full: {p['vs_prev_context_full']}")
        print(f"  seam shortfall (tokens)        {_fmt(p['seam_shortfall_tokens'])}")
        print(f"  previous output reused         {_fmt(p['prev_output_reused'])}")
        sh = s["shared_first_prompt_prefix"]
        print(f"  first-prompt prefix shared by all {sh['common_to_all']}; with nearest other {_fmt(sh['with_nearest_other'])}")
        print(f"  rho at N=16: {s['rho_at_N16']}")
        if a.labels:
            lab = s["labels"]
            print(f"  label shares {lab['share']}")
            print(f"  copied share within {lab['copied_share_within']}")
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
