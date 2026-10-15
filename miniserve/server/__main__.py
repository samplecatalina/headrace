"""Run the OpenAI-compatible server.

Usage: ``python -m miniserve.server [--model NAME] --port 8000 [--kv-pool-tokens N]
[--request-log PATH] [--sampling-defaults openai|model] ...``
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from miniserve.engine.cli import add_engine_args, engine_kwargs
from miniserve.engine.describe import engine_description, runtime_description
from miniserve.engine.engine import Engine
from miniserve.model.qwen3 import Qwen3Config, Qwen3ForCausalLM
from miniserve.model.weights import MODELS, QWEN3_0_6B, ModelSpec, load_config, load_weights, model_path, spec_for
from miniserve.server.app import build_app
from miniserve.server.async_engine import AsyncEngine
from miniserve.server.request_log import RequestLog
from miniserve.server.tokenizer import ThreadPoolTokenizer

# Sampling fields of generation_config.json that can stand in for parameters a request leaves out.
_SAMPLING_FIELDS = ("temperature", "top_p", "top_k")


def stop_token_ids(path: Path) -> frozenset[int]:
    """End-of-sequence ids from ``generation_config.json`` (Qwen3: <|im_end|> and <|endoftext|>)."""
    eos = json.loads((path / "generation_config.json").read_text())["eos_token_id"]
    return frozenset(eos if isinstance(eos, list) else [eos])


def model_sampling_defaults(path: Path) -> dict:
    """temperature / top_p / top_k from the model's ``generation_config.json`` (those it sets)."""
    cfg = json.loads((path / "generation_config.json").read_text())
    return {k: cfg[k] for k in _SAMPLING_FIELDS if cfg.get(k) is not None}


def context_len(engine: Engine, cfg: dict) -> int:
    """Longest prompt + output one request may have: the model context, and the KV pool if there is one."""
    n = cfg["max_position_embeddings"]
    a = engine.runner.allocator
    return n if a is None else min(n, a.num_blocks * a.block_size)


def build_server(engine: Engine, path: Path, served_model_name: str, tokenizer_workers: int = 1,
                 spec: ModelSpec = QWEN3_0_6B, request_log: str | Path | None = None,
                 sampling_defaults: str = "openai"):
    """The FastAPI app for an engine over the model at ``path``.

    ``request_log``: append one JSON line per finished request there.
    ``sampling_defaults``: ``openai`` (temperature and top_p 1, no top-k) or ``model``
    (the model's generation_config.json) for parameters a request leaves out.
    """
    from transformers import AutoTokenizer

    if sampling_defaults not in ("openai", "model"):
        raise ValueError(f"sampling_defaults must be 'openai' or 'model', got {sampling_defaults!r}")
    defaults = model_sampling_defaults(Path(path)) if sampling_defaults == "model" else None
    tokenizer = ThreadPoolTokenizer(AutoTokenizer.from_pretrained(path), tokenizer_workers)
    # Read the configuration before the engine thread starts: afterwards the engine
    # belongs to that thread, and these values do not change while the server runs.
    info = dict(
        server="miniserve",
        model=dict(repo_id=spec.repo_id, revision=spec.revision, path=str(path)),
        engine=engine_description(engine),
        runtime=runtime_description(),
        sampling_defaults=dict(source=sampling_defaults, values=defaults),
        request_log=None if request_log is None else str(request_log),
    )
    return build_app(
        AsyncEngine(engine, tokenizer, RequestLog(request_log) if request_log is not None else None),
        model_name=served_model_name,
        context_len=context_len(engine, load_config(path)),
        stop_token_ids=stop_token_ids(path),
        server_info=info,
        sampling_defaults=defaults,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_engine_args(ap)
    g = ap.add_argument_group("server")
    g.add_argument("--model", default="0.6B", choices=sorted(MODELS), help="registered model to serve")
    g.add_argument("--host", default="127.0.0.1")
    g.add_argument("--port", type=int, default=8000)
    g.add_argument("--served-model-name", default=None, help="model name in responses (default: its repository)")
    g.add_argument("--request-log", default=None, help="append one JSON line per finished request to this file")
    g.add_argument("--sampling-defaults", default="openai", choices=("openai", "model"),
                   help="defaults for sampling parameters a request leaves out")
    g.add_argument("--tokenizer-workers", type=int, default=1, help="threads of the tokenizer pool")
    g.add_argument("--log-level", default="info")
    args = ap.parse_args()
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import uvicorn

    spec = spec_for(args.model)
    path = model_path(spec, download=False)
    model = Qwen3ForCausalLM(Qwen3Config.from_dict(load_config(path)), load_weights(path))
    engine = Engine(model, **engine_kwargs(args))
    app = build_server(engine, path, args.served_model_name or spec.repo_id, args.tokenizer_workers, spec,
                       request_log=args.request_log, sampling_defaults=args.sampling_defaults)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
