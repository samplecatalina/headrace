"""A stand-in server for the client-side floor of time to first token.

The HTTP routes, the OpenAI protocol, tokenization of the prompt, the engine
thread, the detokenizing pump and the server-sent events are the server's own
code (``build_app`` over an ``AsyncEngine``, with the same tokenizer pool,
logging and defaults as ``python -m miniserve.server``); only the engine is
replaced by ``FixedOutputEngine``, which runs no model and touches no GPU: every
request gets the same fixed output (256 tokens by default, fewer if the request
asks for fewer), all of it in the first engine step after the request arrives.

Measured with the same load generator and arguments as a real server, the time
to first token of this server is what the client, the HTTP layer and
tokenization cost before any engine work. A real server's time to first token
minus this floor is what its engine spends in queueing, prefill and the first
output. The floor is this engine's HTTP layer; another server's front end may
cost more or less.

The output is one word repeated (default " the"), which must be a single token
of the model's tokenizer, so the text re-tokenizes to the same number of tokens.

    python -m bench.ttft_stub --model 0.6B --port 8000 [--output-tokens 256]

The server package imports torch (through the engine modules), so this runs in
this engine's environment, though nothing here uses the GPU.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import platform
import subprocess
import sys

from bench.replay_stub import ScriptedEngine, _Batch
from miniserve.engine.request import Request, RequestState, SamplingParams

# The real server's defaults (miniserve/server/__main__.py), so that the floor is
# measured on the same front end as the server it is subtracted from.
DEFAULT_TOKENIZER_WORKERS = 1
DEFAULT_LOG_LEVEL = "info"


class FixedOutputEngine(ScriptedEngine):
    """The part of ``Engine`` the server uses, answering every request with the same output ids
    in one step: a request added before a step finishes in that step."""

    def __init__(self, output_ids: list[int], eos_id: int):
        super().__init__([[list(output_ids)]], eos_id)
        self.output_ids = list(output_ids)

    def add_request(self, prompt_ids: list[int], params: SamplingParams) -> Request:
        # No trajectories to match: every request gets the fixed output, cut to its max_tokens.
        req = Request(next(self._rids), list(prompt_ids), params)
        req.seed = 0
        self._plan[req.rid] = self.output_ids[: params.max_new_tokens]
        self.scheduler.running.append(req)
        return req

    def step(self) -> _Batch | None:
        batch = list(self.scheduler.running)
        if not batch:
            return None
        for r in batch:
            r.transition(RequestState.PREFILL)
            r.output_ids.extend(self._plan[r.rid])
            r.transition(RequestState.FINISHED)
            self._drop(r)
        return _Batch(batch)


def single_token(tokenizer, word: str) -> int:
    """The id of ``word``, which must be exactly one token."""
    ids = tokenizer.encode(word, add_special_tokens=False)
    if len(ids) != 1:
        raise SystemExit(f"{word!r} is {len(ids)} tokens of this tokenizer, not one; choose another --word")
    return ids[0]


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # a checkout is not always available
        return None


def runtime_description() -> dict:
    """The software of the front end (no model, no GPU), and the code it runs from."""

    def version(dist: str) -> str | None:
        try:
            return importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            return None

    return dict(
        python=platform.python_version(),
        fastapi=version("fastapi"),
        uvicorn=version("uvicorn"),
        transformers=version("transformers"),
        tokenizers=version("tokenizers"),
        gpu=None,
        git_commit=_git("rev-parse", "HEAD"),
        git_dirty=bool(_git("status", "--porcelain", "--untracked-files=no")),
    )


def build_stub_app(tokenizer, eos_ids: list[int], model: dict, context_len: int, word: str = " the",
                   output_tokens: int = 256, tokenizer_workers: int = DEFAULT_TOKENIZER_WORKERS):
    """The FastAPI app over a ``FixedOutputEngine``. ``model``: repository, revision and path of
    the tokenizer's snapshot, for ``/server_info``; ``eos_ids``: the model's end-of-sequence ids."""
    from miniserve.server.app import build_app
    from miniserve.server.async_engine import AsyncEngine
    from miniserve.server.tokenizer import ThreadPoolTokenizer

    tid = single_token(tokenizer, word)
    engine = FixedOutputEngine([tid] * output_tokens, eos_ids[0])
    info = dict(
        server="miniserve-ttft-stub",
        model=model,
        engine=dict(
            kind="fixed output: no model, no GPU",
            output_word=word,
            output_token_id=tid,
            output_tokens=output_tokens,
            steps_per_request=1,
            tokenizer_workers=tokenizer_workers,
        ),
        runtime=runtime_description(),
        sampling_defaults=dict(source="openai", values=None),
        request_log=None,
    )
    return build_app(
        AsyncEngine(engine, ThreadPoolTokenizer(tokenizer, tokenizer_workers)),
        model_name=model["repo_id"],
        context_len=context_len,
        stop_token_ids=frozenset(eos_ids),
        server_info=info,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="0.6B", help="registered model whose tokenizer the server uses")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--output-tokens", type=int, default=256, help="tokens of every output (fewer if a request asks for fewer)")
    ap.add_argument("--word", default=" the", help="the output is this word repeated; it must be one token")
    ap.add_argument("--tokenizer-workers", type=int, default=DEFAULT_TOKENIZER_WORKERS, help="threads of the tokenizer pool")
    ap.add_argument("--log-level", default=DEFAULT_LOG_LEVEL)
    a = ap.parse_args(argv)
    if a.output_tokens < 1:
        ap.error("--output-tokens must be at least 1")
    logging.basicConfig(level=a.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import uvicorn
    from transformers import AutoTokenizer

    from miniserve.model.weights import model_path, spec_for

    spec = spec_for(a.model)
    path = model_path(spec, weights=False)
    gen = json.loads((path / "generation_config.json").read_text())["eos_token_id"]
    eos_ids = gen if isinstance(gen, list) else [gen]
    context_len = json.loads((path / "config.json").read_text())["max_position_embeddings"]
    model = dict(repo_id=spec.repo_id, revision=spec.revision, path=str(path))
    app = build_stub_app(AutoTokenizer.from_pretrained(str(path)), eos_ids, model, context_len, a.word,
                         a.output_tokens, a.tokenizer_workers)
    uvicorn.run(app, host=a.host, port=a.port, log_level=a.log_level)
    return 0


if __name__ == "__main__":
    sys.exit(main())
