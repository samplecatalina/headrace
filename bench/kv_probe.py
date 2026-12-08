"""Full KV pool of one engine configuration, and whether decode CUDA Graphs fit next to it.

The engine sizes its KV pool from the GPU memory left after the weights and one profiled
prefill (``ModelRunner._profile``), before it captures any graph; the graphs then live in
whatever memory the pool leaves. Every setting that moves the profiled peak or the graphs
moves the pool too (model, running cap, prefill budget, operator path, draft model, largest
graph bucket), so the full pool is measured per configuration, on the GPU that will run it.

This script builds the engine the way ``bench/offline.py`` builds it for the same flags and
runs no workload:

1. Pool as large as memory allows, graphs on. If the engine starts, its pool
   (``max_blocks`` blocks of 16 tokens) is both the full and the usable pool.
2. If that build runs out of GPU memory, the full pool is read from a build without
   graphs, and pools of each of ``--fractions`` of it (rounded down to whole blocks) are
   built with graphs on, in the order given; the first that starts is the usable pool.
   None starting is recorded (``tokens_usable`` null, ``startup_ok`` false), not raised.

Every build with graphs on is listed under ``attempts``; the build without graphs only
supplies the full pool. ``block_bytes``, ``free_bytes`` and ``peak_activation_bytes`` come
from the profile of the build that supplied ``max_blocks``.

The record names its configuration with the match keys of the calibration's ``p_full``
entries (``bench/m10_plan.py``). ``spec_draft``, ``attn_workspace_mb`` and ``spec_gamma`` are
recorded as given and null when the flag is left out (no draft, the engine's default workspace
of 128 MiB, its default of 4 proposals per round), which is how the registry's ``-`` reads.

With ``--spec-draft`` the pool is the target's, as the speculative engine sizes it (the
draft's pool holds as many tokens); the target captures no decode graphs there, so
``graph_bytes`` is the sum over the graphs of a round: the draft's decode and first-step
graphs and the verify pass.

Usage:
    python -m bench.kv_probe --model 0.6B --max-running 256 --max-prefill-tokens 8192 --out part.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys

import torch

from bench import sidecar
from miniserve.cache.backend import BACKENDS as BLOCK_BACKENDS
from miniserve.engine.cli import add_engine_args, add_spec_args, engine_kwargs
from miniserve.engine.engine import Engine
from miniserve.model.qwen3 import Qwen3Config, Qwen3ForCausalLM
from miniserve.model.weights import load_config, load_weights, model_path, spec_for
from miniserve.spec.engine import SpecEngine

BLOCK_SIZE = 16  # tokens per KV block: the engine's default, which no entry point changes
DEFAULT_FRACTIONS = "0.95,0.90,0.85"

FIELDS = (
    "kind", "model", "max_running", "max_prefill_tokens", "fused_ops", "spec_draft", "graph_max_bs",
    "attn_workspace_mb", "spec_gamma",
    "max_blocks", "tokens", "tokens_usable", "graph_bytes", "startup_ok", "attempts",
    "block_bytes", "free_bytes", "peak_activation_bytes",
)


# --------------------------------------------------------------------------- arguments


def _engine_defaults() -> argparse.Namespace:
    """The engine and speculative-decoding options at their defaults, from the same definitions
    ``bench/offline.py`` parses, so that an option left out here means what it means there."""
    ap = argparse.ArgumentParser(add_help=False)
    add_engine_args(ap)
    add_spec_args(ap)
    return ap.parse_args([])


def _fractions(text: str) -> list[float]:
    try:
        fs = [float(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a comma-separated list of numbers: {text!r}") from None
    if not fs or not all(0 < f < 1 for f in fs):
        raise argparse.ArgumentTypeError(f"every fraction must lie strictly between 0 and 1: {text!r}")
    return fs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    d = _engine_defaults()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="0.6B", help="target model: a pinned size (0.6B, 1.7B, 8B)")
    ap.add_argument("--max-running", type=int, default=d.max_running, help="max requests in the running batch")
    ap.add_argument("--max-prefill-tokens", type=int, default=d.max_prefill_tokens,
                    help="token budget of one prefill batch (the profiled prefill)")
    ap.add_argument("--fused-ops", action="store_true", help="the fused operator path")
    ap.add_argument("--spec-draft", default=d.spec_draft, metavar="MODEL",
                    help="speculative engine with this draft model (a pinned size, or 'same')")
    ap.add_argument("--spec-gamma", type=int, default=None,
                    help=f"proposals per round (default {d.spec_gamma}; recorded as null when left out)")
    ap.add_argument("--cuda-graph-max-bs", type=int, default=d.cuda_graph_max_bs,
                    help="largest decode batch captured in a CUDA Graph (default: --max-running)")
    ap.add_argument("--attn-workspace-mb", type=int, default=d.attn_workspace_mb,
                    help="FlashInfer scratch buffer in MiB (default 128; recorded as null when left out)")
    ap.add_argument("--block-backend", choices=BLOCK_BACKENDS, default=d.block_backend,
                    help="KV block bookkeeping: python (default) or cpp")
    ap.add_argument("--fractions", type=_fractions, default=DEFAULT_FRACTIONS,
                    help="fractions of the full pool to try with graphs on when the full pool leaves no room "
                         f"for them, in this order (default {DEFAULT_FRACTIONS})")
    ap.add_argument("--out", required=True, help="write the JSON record here (it is printed as well)")
    return ap.parse_args(argv)


# --------------------------------------------------------------------------- building


def load_models(args: argparse.Namespace) -> tuple[Qwen3ForCausalLM, Qwen3ForCausalLM | None]:
    """The target and the draft (None without ``--spec-draft``), loaded as ``bench/offline.py``
    loads them: 'same' proposes with the target itself."""
    path = model_path(spec_for(args.model), download=False)
    model = Qwen3ForCausalLM(Qwen3Config.from_dict(load_config(path)), load_weights(path))
    draft = None
    if args.spec_draft:
        draft = model
        if args.spec_draft != "same":
            dpath = model_path(spec_for(args.spec_draft), download=False)
            draft = Qwen3ForCausalLM(Qwen3Config.from_dict(load_config(dpath)), load_weights(dpath))
    return model, draft


def _engine_kwargs(args: argparse.Namespace, kv_pool_tokens: int | None, cuda_graph: bool) -> dict:
    """``engine_kwargs`` of the command line ``bench/offline.py`` would be given for this
    configuration, with the pool and the graphs set by the probe."""
    ns = _engine_defaults()
    for k in ("max_running", "max_prefill_tokens", "fused_ops", "cuda_graph_max_bs", "attn_workspace_mb",
              "block_backend"):
        setattr(ns, k, getattr(args, k))
    ns.kv_pool_tokens = kv_pool_tokens
    ns.disable_cuda_graph = not cuda_graph
    if args.spec_draft:
        # The speculative engine runs only with these two off (--disable-radix --disable-overlap).
        ns.disable_radix = ns.disable_overlap = True
    return engine_kwargs(ns)


def _construct(model, draft, args: argparse.Namespace, kv_pool_tokens: int | None, cuda_graph: bool):
    """Build the engine as ``bench/offline.py`` does."""
    kw = _engine_kwargs(args, kv_pool_tokens, cuda_graph)
    if draft is None:
        return Engine(model, **kw)
    kw.pop("cuda_graph_max_bs")
    gamma = _engine_defaults().spec_gamma if args.spec_gamma is None else args.spec_gamma
    return SpecEngine(model, draft, gamma=gamma, cuda_graph_max_bs=args.cuda_graph_max_bs, **kw)


def _release(after_failure: bool = False) -> None:
    """Give the memory of engines nobody references any more back to the device."""
    if after_failure:
        # torch.cuda.graph does not restore the current stream when ending a capture raises, so
        # a capture that failed part-way can leave its capture stream current; the next build
        # starts on the default stream, as in a fresh process.
        torch.cuda.set_stream(torch.cuda.default_stream())
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()


def oom_message(e: BaseException) -> str | None:
    """A short description of the CUDA out-of-memory error ``e`` is or was raised while handling
    (an allocation that fails inside a capture can surface as the error of ending the capture),
    or None if there is none in its chain."""
    seen: set[int] = set()
    cur: BaseException | None = e
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        text = str(cur)
        if isinstance(cur, torch.cuda.OutOfMemoryError) or (
            isinstance(cur, RuntimeError) and "out of memory" in text.lower()
        ):
            lines = text.strip().splitlines()
            return f"{type(cur).__name__}: {lines[0] if lines else ''}"[:300]
        cur = cur.__cause__ or cur.__context__
    return None


def _attempt(model, draft, args: argparse.Namespace, kv_pool_tokens: int | None):
    """Build with graphs on: (engine, None), or (None, error) if the build ran out of GPU memory.
    Any other error propagates."""
    try:
        return _construct(model, draft, args, kv_pool_tokens, cuda_graph=True), None
    except RuntimeError as e:
        error = oom_message(e)
        if error is None:
            raise
    # Past the except clause the exception is gone, and with its traceback the frames that
    # still held the half-built engine, so its memory can be returned.
    _release(after_failure=True)
    return None, error


def _check_block_size(eng) -> None:
    if eng.runner.allocator.block_size != BLOCK_SIZE:
        raise RuntimeError(f"the engine's blocks hold {eng.runner.allocator.block_size} tokens, expected {BLOCK_SIZE}")


def _graph_bytes(eng) -> int | None:
    """Memory the engine's graph captures allocated. A speculative engine's target captures no
    decode graphs; its graphs are those of a round (draft decode, draft first step, verify)."""
    if isinstance(eng, SpecEngine):
        sets = [g for g in (eng.draft.graphs, eng.draft.first_graphs, *eng._verify_graphs.values()) if g is not None]
        return sum(g.graph_bytes for g in sets) if sets else None
    return eng.runner.kv_profile.get("graph_bytes")


def floor_blocks(tokens: int) -> int:
    """``tokens`` rounded down to whole blocks."""
    return tokens // BLOCK_SIZE * BLOCK_SIZE


# --------------------------------------------------------------------------- the probe


def probe(args: argparse.Namespace, model, draft) -> dict:
    """The record for one configuration (see the module docstring), on models already loaded."""
    attempts = []
    eng, error = _attempt(model, draft, args, None)
    attempts.append(dict(kv_pool_tokens=None, ok=eng is not None, error=error))
    if eng is not None:
        _check_block_size(eng)
        prof = dict(eng.runner.kv_profile)
        graph_bytes = _graph_bytes(eng)
        del eng
        _release()
        tokens = prof["max_blocks"] * BLOCK_SIZE
        tokens_usable, startup_ok = tokens, True
    else:
        # The pool is sized before any capture, so a build without graphs sizes the same full pool.
        eng = _construct(model, draft, args, None, cuda_graph=False)
        _check_block_size(eng)
        prof = dict(eng.runner.kv_profile)
        del eng
        _release()
        tokens = prof["max_blocks"] * BLOCK_SIZE
        tokens_usable, graph_bytes, startup_ok = None, None, False
        for f in args.fractions:
            n = floor_blocks(int(f * prof["max_blocks"] * BLOCK_SIZE))
            eng, error = _attempt(model, draft, args, n)
            attempts.append(dict(kv_pool_tokens=n, ok=eng is not None, error=error))
            if eng is not None:
                tokens_usable, graph_bytes, startup_ok = n, _graph_bytes(eng), True
                del eng
                _release()
                break
    return dict(
        kind="p_full",
        model=args.model,
        max_running=args.max_running,
        max_prefill_tokens=args.max_prefill_tokens,
        fused_ops=bool(args.fused_ops),
        spec_draft=args.spec_draft,
        # What the engine captures up to: --cuda-graph-max-bs, or --max-running without it.
        graph_max_bs=args.cuda_graph_max_bs or args.max_running,
        attn_workspace_mb=args.attn_workspace_mb,
        spec_gamma=args.spec_gamma,
        max_blocks=prof["max_blocks"],
        tokens=tokens,
        tokens_usable=tokens_usable,
        graph_bytes=graph_bytes,
        startup_ok=startup_ok,
        attempts=attempts,
        block_bytes=prof["block_bytes"],
        free_bytes=prof["free_bytes"],
        peak_activation_bytes=prof["peak_activation_bytes"],
    )


def write_record(rec: dict, path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w") as f:
        json.dump(rec, f, indent=2)
        f.write("\n")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # The pool is sized from the free memory found after loading: nothing else may hold any.
    sidecar.preflight()
    model, draft = load_models(args)
    rec = probe(args, model, draft)
    write_record(rec, args.out)
    print(json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
