"""Measure the teacher-forced margins of a non-reference path, to set the anchor's tolerance on a GPU.

The anchor (``tests/anchor.py``) lets a path diverge from the reference only where the
reference's top-1/top-2 gap is at most EPS, and holds every token the path produced to
within EPS of the reference maximum, teacher-forced. EPS is a property of the GPU, the
kernels and the model, so it is measured on correct code and set with a margin:
EPS = max(0.5, 2 x the largest margin observed). This probe produces that measurement.

Over 32 prompts (the anchor's prompts plus generated ones), 128 new tokens each, the
engine runs in three arrival patterns -- each prompt alone (batch 1), all at once, and
staggered (8 at once, then one every third step) -- and the reference path, stepping
forward on the engine's own output, gives each token's margin: the reference maximum
logit minus the logit of the token the engine chose (0 where they agree).

    python -m miniserve.tools.margin_probe --model 0.6B --out margins_0.6B.json
    python -m miniserve.tools.margin_probe --model 8B --fused-ops --spec-draft 0.6B \\
        --attn-workspace-mb 512 --out margins_8B_spec_fused.json
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import torch

from miniserve.tools.anchor_check import SEED, _load

N_PROMPTS = 32
TOPICS = ["photosynthesis", "the French Revolution", "binary search", "black holes", "the stock market",
          "coral reefs", "the Roman Empire", "neural networks", "volcanoes", "jazz music", "the immune system",
          "climate change", "the printing press", "quantum computing"]
GAP_THRESHOLDS = (0.125, 0.5, 1.0, 1.5, 2.0)


def probe_prompts(prompts_mod, tok) -> tuple[list[str], list[list[int]]]:
    """The anchor's prompts, then two generated ones per topic, up to N_PROMPTS."""
    names = list(prompts_mod.PROMPTS)
    ids = [prompts_mod.encode(tok, p) for p, _ in prompts_mod.PROMPTS.values()]
    for t in TOPICS:
        ids.append(prompts_mod.encode(tok, f"Explain {t} to a high school student."))
        names.append(f"explain:{t}")
        ids.append(prompts_mod.encode(tok, [{"role": "user", "content": f"Give me three facts about {t}."}]))
        names.append(f"facts:{t}")
    return names[:N_PROMPTS], ids[:N_PROMPTS]


def arrivals(mode: str, n: int) -> dict[int, list[int]] | None:
    """Step -> prompt indices added at that step; None for one prompt at a time."""
    if mode == "alone":
        return None
    if mode == "all_at_once":
        return {0: list(range(n))}
    if mode == "staggered":
        return {0: list(range(min(8, n))), **{3 * k: [8 + k - 1] for k in range(1, n - 7)}}
    raise ValueError(mode)


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


@torch.inference_mode()
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="0.6B", help="registered model (miniserve/model/weights.py)")
    ap.add_argument("--fused-ops", action="store_true", help="the engine on fused operators")
    ap.add_argument("--spec-draft", default=None, help="registered draft model: probe the speculative engine")
    ap.add_argument("--spec-gamma", type=int, default=4)
    ap.add_argument("--attn-workspace-mb", type=int, default=None,
                    help="FlashInfer scratch buffer in MiB (default 128; an 8B model needs 512)")
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--modes", nargs="+", default=["alone", "all_at_once", "staggered"],
                    choices=["alone", "all_at_once", "staggered"])
    ap.add_argument("--out", required=True, help="JSON report")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    from miniserve.engine.engine import Engine
    from miniserve.engine.request import SamplingParams
    from miniserve.model.generate import greedy_generate
    from miniserve.model.qwen3 import Qwen3Config, Qwen3ForCausalLM
    from miniserve.model.weights import load_config, load_weights, model_path, spec_for
    from miniserve.spec.engine import SpecEngine

    prompts_mod, anchor = _load("prompts"), _load("anchor")
    t0 = time.time()
    spec = spec_for(args.model)
    path = model_path(spec, download=False)
    tok = AutoTokenizer.from_pretrained(str(path))
    torch.manual_seed(SEED)
    model = Qwen3ForCausalLM(Qwen3Config.from_dict(load_config(path)), load_weights(path))
    draft = None
    if args.spec_draft:
        dpath = model_path(spec_for(args.spec_draft), download=False)
        draft = Qwen3ForCausalLM(Qwen3Config.from_dict(load_config(dpath)), load_weights(dpath))
    stop = frozenset(anchor.STOP_IDS)
    names, prompts = probe_prompts(prompts_mod, tok)
    n_new = args.new_tokens

    report: dict = dict(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        git_commit=git_commit(),
        model=f"{spec.repo_id}@{spec.revision}",
        fused_ops=args.fused_ops,
        spec_draft=(f"{spec_for(args.spec_draft).repo_id}@{spec_for(args.spec_draft).revision}"
                    if args.spec_draft else None),
        spec_gamma=args.spec_gamma if args.spec_draft else None,
        attn_workspace_mb=args.attn_workspace_mb,
        prompts=len(prompts),
        new_tokens=n_new,
    )

    # The reference path: greedy tokens and the top-1/top-2 gap at every position.
    refs, gaps = [], []
    for p in prompts:
        g: list[float] = []
        refs.append(greedy_generate(model, p, n_new, stop_ids=stop, top2_gaps=g))
        gaps.append(g)
    flat = torch.tensor([x for g in gaps for x in g])
    report["reference_top2_gap"] = dict(positions=len(flat),
                                        **{f"n_le_{t:g}": int((flat <= t).sum()) for t in GAP_THRESHOLDS})

    def new_engine():
        kw = dict(attn_workspace_mb=args.attn_workspace_mb, fused_ops=args.fused_ops)
        if draft is not None:
            return SpecEngine(model, draft, gamma=args.spec_gamma, **kw)
        return Engine(model, **kw)

    report["modes"] = {}
    worst_all = 0.0
    for mode in args.modes:
        eng = new_engine()
        arr = arrivals(mode, len(prompts))
        params = SamplingParams(n_new, stop)
        if arr is None:
            outs = [eng.generate([p], params)[0] for p in prompts]
        else:
            reqs, step = {}, 0
            while eng.has_unfinished or step <= max(arr):
                for i in arr.get(step, []):
                    reqs[i] = eng.add_request(prompts[i], params)
                eng.step()
                step += 1
            outs = [reqs[i].output_ids for i in range(len(prompts))]
        acceptance = round(eng.acceptance, 4) if draft is not None else None
        del eng
        gc.collect()
        torch.cuda.empty_cache()

        per, diverged = [], 0
        for i, (p, o) in enumerate(zip(prompts, outs)):
            div = next((k for k in range(min(len(o), len(refs[i]))) if o[k] != refs[i][k]), None)
            if div is None and len(o) != len(refs[i]):
                div = min(len(o), len(refs[i]))
            diverged += div is not None
            for k, m in enumerate(anchor.forced_margins(model, p, o)):
                per.append((m, names[i], k, div, gaps[i][div] if div is not None and div < len(gaps[i]) else None))
        m = torch.tensor([x for x, *_ in per])
        nonzero = Counter(round(x, 4) for x, *_ in per if x > 0)
        report["modes"][mode] = dict(
            tokens=len(per),
            sequences_diverged=f"{diverged}/{len(prompts)}",
            max_margin=round(float(m.max()), 4),
            n_gt_0=int((m > 0).sum()),
            n_gt_0_25=int((m > 0.25).sum()),
            n_gt_0_5=int((m > 0.5).sum()),
            nonzero_margins=dict(sorted(nonzero.items())),
            acceptance=acceptance,
            worst=[dict(margin=round(x, 4), prompt=n, pos=k, diverged_at=d, gap_at_divergence=g)
                   for x, n, k, d, g in sorted(per, key=lambda r: -r[0])[:8]],
        )
        worst_all = max(worst_all, float(m.max()))
        print(f"{mode}: {({k: v for k, v in report['modes'][mode].items() if k not in ('worst', 'nonzero_margins')})}"
              f" {round(time.time() - t0)} s", flush=True)

    report["max_margin"] = round(worst_all, 4)
    report["eps_rule"] = "max(0.5, 2 x max_margin)"
    report["eps_by_rule"] = max(0.5, 2 * round(worst_all, 4))
    report["seconds"] = round(time.time() - t0)
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"{report['device']} {report['model']} fused_ops={args.fused_ops} draft={args.spec_draft}: "
          f"max margin {report['max_margin']} -> eps by rule {report['eps_by_rule']} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
