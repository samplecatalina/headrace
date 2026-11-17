"""The correctness anchor for any registered model, as one command (a new model or a new device).

Over the anchor prompts of the test suite (``tests/prompts.py``), on this GPU:

1. the reference path against Hugging Face transformers: prefill logits bitwise
   equal (the longest prompt), greedy tokens identical on every prompt;
2. the engine (each prompt alone, then all at once; default settings) against the
   reference path, under the tolerance rules of ``tests/anchor.py``: a divergence
   only where the reference's top-1/top-2 gap is at most EPS, and every token the
   engine produced within EPS of the reference maximum, teacher-forced;
3. with ``--spec-draft``, the speculative engine (target + draft) under the same rules.

``tests/test_consistency.py`` runs (1) for Qwen3-0.6B inside pytest; this runs it for
any registered model and writes a JSON report. Exit status 1 on any failure.

    python -m miniserve.tools.anchor_check --model DR-Tulu-8B --spec-draft 0.6B --out anchor.json
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
from pathlib import Path

import torch

SEED = 0


def _load(name: str):
    path = Path(__file__).resolve().parents[2] / "tests" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"anchor_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_path(anchor, model, name: str, ours: list[int], ref: list[int], gaps: list[float], prompt: list[int]) -> dict:
    """One output of a non-reference path against the reference: divergence and margins."""
    out = dict(tokens=len(ours), diverge_at=None, gap_at_divergence=None, max_margin=None, ok=True, error="")
    try:
        pos = anchor.check_against_reference(name, ours, ref, gaps)
        out["diverge_at"] = pos
        if pos is not None:
            out["gap_at_divergence"] = round(gaps[pos], 4)
        out["max_margin"] = round(anchor.check_margins(name, model, prompt, ours), 4) if ours else 0.0
    except AssertionError as e:
        out["ok"], out["error"] = False, str(e)
    return out


@torch.inference_mode()
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="0.6B", help="registered model (miniserve/model/weights.py)")
    ap.add_argument("--spec-draft", default=None, help="registered draft model for the speculative path")
    ap.add_argument("--spec-gamma", type=int, default=4)
    ap.add_argument("--kv-pool-tokens", type=int, default=None, help="default: what the GPU memory allows")
    ap.add_argument("--attn-workspace-mb", type=int, default=None,
                    help="FlashInfer scratch buffer in MiB for both engines (default 128; an 8B model needs 512)")
    ap.add_argument("--eps", type=float, default=None,
                    help="tolerance for divergences and teacher-forced margins (default: tests/anchor.py's EPS, "
                         "measured on Qwen3-0.6B; a larger model is measured on its own GPU)")
    ap.add_argument("--out", required=True, help="JSON report")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from miniserve.engine.engine import Engine
    from miniserve.engine.request import SamplingParams
    from miniserve.model.generate import greedy_generate
    from miniserve.model.qwen3 import Qwen3Config, Qwen3ForCausalLM
    from miniserve.model.weights import load_config, load_weights, model_path, spec_for
    from miniserve.spec.engine import SpecEngine

    prompts_mod, anchor = _load("prompts"), _load("anchor")
    if args.eps is not None:
        anchor.EPS = args.eps  # read at call time by check_against_reference and check_margins
    spec = spec_for(args.model)
    path = model_path(spec, download=False)
    tok = AutoTokenizer.from_pretrained(str(path))
    torch.manual_seed(SEED)
    model = Qwen3ForCausalLM(Qwen3Config.from_dict(load_config(path)), load_weights(path))
    torch.manual_seed(SEED)
    hf = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.bfloat16).cuda().eval()
    eos = hf.generation_config.eos_token_id
    stop_ids = sorted(eos if isinstance(eos, list) else [eos])
    report: dict = dict(
        device=torch.cuda.get_device_name(),
        capability=list(torch.cuda.get_device_capability()),
        torch=torch.__version__,
        model=f"{spec.repo_id}@{spec.revision}",
        eps=anchor.EPS,
        stop_ids=stop_ids,
        prompts={},
    )
    failures = []

    # 1. reference path vs HF
    ids = {name: prompts_mod.encode(tok, p) for name, (p, _) in prompts_mod.PROMPTS.items()}
    longest = max(ids, key=lambda n: len(ids[n]))
    t = torch.tensor(ids[longest], device="cuda")
    ref_logits = hf(t[None]).logits[0]
    ours_logits = model.forward(t, torch.arange(len(t), device="cuda"), model.new_cache(len(t)), all_logits=True)
    bitwise = bool(torch.equal(ours_logits, ref_logits))
    report["prefill_logits"] = dict(prompt=longest, positions=len(t), bitwise_equal=bitwise,
                                    max_abs_diff=float((ours_logits.float() - ref_logits.float()).abs().max()))
    if not bitwise:
        failures.append(f"prefill logits of {longest!r} differ from HF")
    from transformers import GenerationConfig

    refs, gaps = {}, {}
    for name, (_, n) in prompts_mod.PROMPTS.items():
        torch.manual_seed(SEED)
        cfg = GenerationConfig(do_sample=False, max_new_tokens=n, eos_token_id=stop_ids, pad_token_id=stop_ids[0])
        x = torch.tensor([ids[name]], device="cuda")
        hf_out = hf.generate(x, attention_mask=torch.ones_like(x), generation_config=cfg)[0, len(ids[name]):].tolist()
        g: list[float] = []
        torch.manual_seed(SEED)
        refs[name] = greedy_generate(model, ids[name], n, stop_ids=stop_ids, top2_gaps=g)
        gaps[name] = g
        same = refs[name] == hf_out
        report["prompts"][name] = dict(prompt_tokens=len(ids[name]), reference_tokens=len(refs[name]), reference_equals_hf=same)
        if not same:
            failures.append(f"{name}: reference greedy differs from HF")
    del hf, ref_logits, ours_logits
    gc.collect()
    torch.cuda.empty_cache()

    # 2. engine, alone and together; 3. speculative engine
    stop = frozenset(stop_ids)

    def run_paths(eng, label: str) -> None:
        for name, (_, n) in prompts_mod.PROMPTS.items():
            [alone] = eng.generate([ids[name]], SamplingParams(n, stop))
            report["prompts"][name][f"{label}_alone"] = r = check_path(anchor, model, name, alone, refs[name], gaps[name], ids[name])
            if not r["ok"]:
                failures.append(f"{name}: {label} alone: {r['error']}")
        eng.runner.kv.set_radix(eng.runner.kv.radix)
        reqs = {name: eng.add_request(ids[name], SamplingParams(n, stop)) for name, (_, n) in prompts_mod.PROMPTS.items()}
        while eng.has_unfinished:
            eng.step()
        for name, rq in reqs.items():
            report["prompts"][name][f"{label}_together"] = r = check_path(
                anchor, model, name, rq.output_ids, refs[name], gaps[name], ids[name])
            if not r["ok"]:
                failures.append(f"{name}: {label} together: {r['error']}")

    eng = Engine(model, kv_pool_tokens=args.kv_pool_tokens, attn_workspace_mb=args.attn_workspace_mb)
    run_paths(eng, "engine")
    del eng
    gc.collect()
    torch.cuda.empty_cache()
    if args.spec_draft:
        dpath = model_path(spec_for(args.spec_draft), download=False)
        draft = Qwen3ForCausalLM(Qwen3Config.from_dict(load_config(dpath)), load_weights(dpath))
        eng = SpecEngine(model, draft, gamma=args.spec_gamma, kv_pool_tokens=args.kv_pool_tokens,
                         attn_workspace_mb=args.attn_workspace_mb)
        run_paths(eng, "spec")
        report["spec"] = dict(draft=f"{spec_for(args.spec_draft).repo_id}@{spec_for(args.spec_draft).revision}",
                              gamma=args.spec_gamma, acceptance=round(eng.acceptance, 4))

    paths = [k for p in report["prompts"].values() for k in p if k.endswith(("_alone", "_together"))]
    diverged = sum(p[k]["diverge_at"] is not None for p in report["prompts"].values() for k in p
                   if k.endswith(("_alone", "_together")))
    report["divergence_rate"] = f"{diverged}/{len(paths)}"
    report["ok"], report["failures"] = not failures, failures
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"{report['device']} {report['model']}: {'OK' if not failures else 'FAILED'}; "
          f"prefill logits bitwise {bitwise}; divergences {report['divergence_rate']} (eps {anchor.EPS}) -> {args.out}")
    for f in failures:
        print("  " + f)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
