"""A stand-in server for rehearsing an agent against the real HTTP layer without a model.

The HTTP routes, the OpenAI protocol, the detokenizing pump, stop strings and the
request log are the server's own code (``build_app`` over an ``AsyncEngine``);
only the engine is replaced by ``ScriptedEngine``, which answers each call of a
trajectory with that call's output from a trace, one token per step. An agent
driven against it goes through the same requests, stop strings and
continuations as against the model, so the protocol and the recording pipeline
can be checked on a laptop, no GPU or weights needed.

Which trajectory a request belongs to: a request whose prompt starts with the
first prompt of a session (minus its last token, which re-tokenization may
merge with what follows) is that session's next call; any other request opens a
session with the next trajectory of the trace. Outputs that end a trajectory get
an end-of-sequence token appended; tool-call outputs end in a stop string, where
the server cuts them.

    python -m bench.replay_stub --trace traces/sft.trace.jsonl --model DR-Tulu-8B --port 8000 [--request-log PATH]
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import dataclass, field

from miniserve.engine.request import Request, RequestState, SamplingParams
from miniserve.engine.scheduler import Phase


@dataclass
class _Session:
    first_prompt: list[int]
    outputs: list[list[int]]
    served: int = 0


@dataclass
class _Batch:
    requests: list[Request]
    phase: Phase = Phase.DECODE
    preempted: list = field(default_factory=list)

    @property
    def num_decode(self) -> int:
        return len(self.requests)

    @property
    def extend_lens(self) -> list[int]:
        return [1] * len(self.requests)


class _Scheduler:
    def __init__(self):
        self.running: list[Request] = []
        self.waiting: list[Request] = []


class ScriptedEngine:
    """The part of ``Engine`` the server uses, answering from a list of scripted outputs per trajectory."""

    def __init__(self, scripts: list[list[list[int]]], eos_id: int):
        self.scripts = scripts  # per trajectory, per call: output ids
        self.eos_id = eos_id
        self.scheduler = _Scheduler()
        self.sessions: list[_Session] = []
        self._next_script = 0
        self._rids = itertools.count()
        self._plan: dict[int, list[int]] = {}  # rid -> output still to emit

    @property
    def has_unfinished(self) -> bool:
        return bool(self.scheduler.running)

    @property
    def requests(self) -> dict[int, Request]:
        return {r.rid: r for r in self.scheduler.running}

    def _session_of(self, prompt: list[int]) -> _Session:
        for s in self.sessions:
            head = s.first_prompt[:-1]
            if len(prompt) >= len(head) and prompt[: len(head)] == head:
                return s
        script = self.scripts[self._next_script % len(self.scripts)]
        self._next_script += 1
        s = _Session(list(prompt), script)
        self.sessions.append(s)
        return s

    def add_request(self, prompt_ids: list[int], params: SamplingParams) -> Request:
        s = self._session_of(prompt_ids)
        k = min(s.served, len(s.outputs) - 1)
        s.served += 1
        out = list(s.outputs[k])
        if k == len(s.outputs) - 1 and (not out or out[-1] != self.eos_id):
            out.append(self.eos_id)
        req = Request(next(self._rids), list(prompt_ids), params)
        req.seed = 0
        self._plan[req.rid] = out[: params.max_new_tokens]
        self.scheduler.running.append(req)
        return req

    def step(self) -> _Batch | None:
        batch = list(self.scheduler.running)
        if not batch:
            return None
        for r in batch:
            if r.state is RequestState.WAITING:
                r.transition(RequestState.PREFILL)
            r.output_ids.append(self._plan[r.rid].pop(0))
            if r.state is RequestState.PREFILL:
                r.transition(RequestState.DECODE)
            if not self._plan[r.rid] or r.output_ids[-1] in r.params.stop_token_ids:
                r.transition(RequestState.FINISHED)
                self._drop(r)
        return _Batch(batch)

    def abort(self, rid: int) -> None:
        for r in self.scheduler.running:
            if r.rid == rid:
                r.transition(RequestState.ABORTED)
                self._drop(r)
                return

    def _drop(self, r: Request) -> None:
        self.scheduler.running.remove(r)
        self._plan.pop(r.rid, None)


def scripts_from_trace(path: str) -> list[list[list[int]]]:
    from bench.trace import load_trace

    trajs, _ = load_trace(path)
    return [[c.output_ids for c in t.calls] for t in trajs]


def build_stub_app(scripts, tokenizer, eos_ids: list[int], model_name: str, request_log=None,
                   context_len: int = 40960):
    """``eos_ids``: the model's end-of-sequence ids, the first one appended to final outputs."""
    from miniserve.server.app import build_app
    from miniserve.server.async_engine import AsyncEngine
    from miniserve.server.request_log import RequestLog
    from miniserve.server.tokenizer import ThreadPoolTokenizer

    engine = ScriptedEngine(scripts, eos_ids[0])
    log = RequestLog(request_log) if request_log else None
    return build_app(
        AsyncEngine(engine, ThreadPoolTokenizer(tokenizer), log),
        model_name=model_name,
        context_len=context_len,
        stop_token_ids=frozenset(eos_ids),
        server_info=dict(server="miniserve-replay-stub", model=dict(repo_id=model_name), request_log=request_log),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--trace", required=True)
    ap.add_argument("--model", default="DR-Tulu-8B", help="registered model whose tokenizer the server uses")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--request-log", default=None)
    a = ap.parse_args(argv)

    import uvicorn
    from transformers import AutoTokenizer

    from miniserve.model.weights import model_path, spec_for

    spec = spec_for(a.model)
    path = model_path(spec, weights=False)
    eos = json.loads((path / "generation_config.json").read_text())["eos_token_id"]
    eos_ids = eos if isinstance(eos, list) else [eos]
    app = build_stub_app(scripts_from_trace(a.trace), AutoTokenizer.from_pretrained(str(path)), eos_ids,
                         spec.repo_id, a.request_log)
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
