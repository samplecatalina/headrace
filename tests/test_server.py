"""Server: incremental detokenization, OpenAI parameter mapping, the engine thread, and HTTP end to end.

CPU tests use the real Qwen3 tokenizer and the toy model runner of
``test_engine``. The end-to-end tests start a real uvicorn server on a
background thread and talk to it over HTTP.

What must hold:

- the text increments of a request concatenate to ``decode`` of its tokens
  (minus a final stop token), and no increment carries half a character;
- cancelling a request returns its KV blocks whether it is queued, decoding or
  requeued after a preemption, over the engine-thread API and over HTTP when
  the client disconnects;
- serving does not change output: a greedy request over HTTP returns exactly
  the text of the same request run offline on the same engine, both starting
  from an empty prefix cache.
"""

from __future__ import annotations

import asyncio
import json
import random
import threading
import time

import pytest

from miniserve.engine.request import RequestState, SamplingParams
from miniserve.server.async_engine import AsyncEngine, EngineDead
from miniserve.server.protocol import (
    ChatCompletionRequest,
    CompletionRequest,
    ProtocolError,
    sampling_params,
    stop_strings,
)
from miniserve.server.request_log import RequestLog
from miniserve.server.stop import StopMatcher
from miniserve.server.tokenizer import REPLACEMENT_CHAR, DetokenizeItem, IncrementalDetokenizer, ThreadPoolTokenizer
from test_engine import TOY_STOP, TOY_VOCAB, _toy_engine, _toy_generate

QWEN_STOP = frozenset({151645, 151643})


@pytest.fixture(scope="module")
def tokenizer(qwen3_path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(qwen3_path)


# --------------------------------------------------------------------------- incremental detokenization

TEXTS = {
    "zh": "长城是中国古代的军事防御工程，始建于春秋战国时期。",
    "emoji": "Deploy done 🚀🔥 — 테스트 통과 ✅, ставка 👍🏽!",
    "code": "def f(x):\n    return {'a': x ** 2}  # 平方\n",
    "en": "The capital of France is Paris. It is known for the Eiffel Tower.",
}


def _stream_text(tokenizer, ids, chunk=1) -> list[str]:
    d = IncrementalDetokenizer()
    out = []
    for i in range(0, len(ids), chunk):
        out.append(d.step(tokenizer, ids[i : i + chunk], finished=i + chunk >= len(ids)))
    return out


@pytest.mark.parametrize("name", list(TEXTS))
@pytest.mark.parametrize("chunk", [1, 3])
def test_detokenizer_concatenates_to_decode(tokenizer, name, chunk):
    ids = tokenizer(TEXTS[name]).input_ids
    parts = _stream_text(tokenizer, ids, chunk)
    assert "".join(parts) == tokenizer.decode(ids) == TEXTS[name]
    assert not any(REPLACEMENT_CHAR in p for p in parts)


def test_detokenizer_holds_back_partial_characters(tokenizer):
    # Characters split over several byte-level tokens, e.g. an emoji and a rare CJK character.
    ids = _split_char(tokenizer)
    text = tokenizer.decode(ids)
    d = IncrementalDetokenizer()
    emitted = [d.step(tokenizer, [t], finished=False) for t in ids]
    assert "" in emitted  # something was held back
    assert "".join(emitted) == text


def _split_char(tokenizer) -> list[int]:
    """Ids of a character that byte-level BPE splits over several tokens."""
    for ch in "龘𠀀🦩🫠鱻":
        ids = tokenizer(ch).input_ids
        if len(ids) > 1:
            return ids
    raise AssertionError("no split character found")


def test_detokenizer_flushes_truncated_character(tokenizer):
    cut = _split_char(tokenizer)[:-1]  # generation stopped mid-character
    parts = _stream_text(tokenizer, cut)
    assert "".join(parts) == tokenizer.decode(cut)
    assert parts[-1].endswith(REPLACEMENT_CHAR)


@pytest.mark.parametrize("seed", range(20))
def test_detokenizer_random_tokens(tokenizer, seed):
    rng = random.Random(seed)
    ids = [rng.randrange(151_643) for _ in range(rng.randint(1, 80))]
    assert "".join(_stream_text(tokenizer, ids, rng.choice([1, 2, 5]))) == tokenizer.decode(ids)


def test_thread_pool_backend_keys_and_cleanup(tokenizer):
    a, b = tokenizer("你好，世界").input_ids, tokenizer("hello world").input_ids

    async def run():
        backend = ThreadPoolTokenizer(tokenizer, num_workers=2)
        outs = {"a": [], "b": []}
        for i in range(max(len(a), len(b))):
            items = [
                DetokenizeItem(k, ids[i : i + 1], i + 1 >= len(ids)) for k, ids in (("a", a), ("b", b)) if i < len(ids)
            ]
            for it, text in zip(items, await backend.detokenize(items)):
                outs[it.key].append(text)
        assert backend.num_states == 0
        backend.close()
        return "".join(outs["a"]), "".join(outs["b"])

    assert asyncio.run(run()) == ("你好，世界", "hello world")


# --------------------------------------------------------------------------- OpenAI parameters


def _chat(**kw):
    return ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], **kw)


def test_openai_defaults():
    p = sampling_params(_chat(), 10, 100, QWEN_STOP)
    assert p.temperature == 1.0 and p.top_p == 1.0 and p.seed is None
    assert p.max_new_tokens == 90  # chat: the rest of the context
    assert p.stop_token_ids == QWEN_STOP
    assert sampling_params(CompletionRequest(prompt="x"), 10, 100, QWEN_STOP).max_new_tokens == 16


def test_openai_mapping():
    p = sampling_params(_chat(temperature=0, max_tokens=5, seed=-1, top_p=0.5), 10, 100, QWEN_STOP)
    assert p.is_greedy and p.max_new_tokens == 5 and p.seed == 2**32 - 1 and p.top_p == 0.5
    assert sampling_params(_chat(max_completion_tokens=7), 10, 100, QWEN_STOP).max_new_tokens == 7
    assert sampling_params(_chat(ignore_eos=True), 10, 100, QWEN_STOP).stop_token_ids == frozenset()
    # no-op values of unsupported parameters are accepted
    sampling_params(_chat(n=1, stop=[], presence_penalty=0, frequency_penalty=0, logprobs=False), 10, 100, QWEN_STOP)


def test_stop_strings_and_new_parameters():
    assert stop_strings(_chat(stop="</call>")) == ("</call>",)
    assert stop_strings(_chat(stop=["</call_tool>", "", "</call>", "</call_tool>"])) == ("</call_tool>", "</call>")
    assert stop_strings(_chat()) == () and stop_strings(_chat(stop=[])) == ()
    for bad in (dict(stop=[f"x{i}" for i in range(17)]), dict(stop=["x" * 513])):
        with pytest.raises(ProtocolError):
            stop_strings(_chat(**bad))
    # the agent's request: stop strings with include_stop_str_in_output, no top_k / penalty
    req = CompletionRequest(prompt="x", stop=["</call_tool>"], include_stop_str_in_output=True,
                            repetition_penalty=1.0, temperature=1.0, top_p=1.0)
    assert req.include_stop_str_in_output and sampling_params(req, 10, 100, QWEN_STOP).top_k == 0
    for k, want in ((None, 0), (0, 0), (-1, 0), (20, 20)):
        assert sampling_params(_chat(top_k=k), 10, 100, QWEN_STOP).top_k == want


def test_model_sampling_defaults():
    model = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
    p = sampling_params(_chat(), 10, 100, QWEN_STOP, model)
    assert (p.temperature, p.top_p, p.top_k) == (0.6, 0.95, 20)
    p = sampling_params(_chat(temperature=1.0, top_p=1.0), 10, 100, QWEN_STOP, model)  # given ones win
    assert (p.temperature, p.top_p, p.top_k) == (1.0, 1.0, 20)
    p = sampling_params(_chat(top_k=-1), 10, 100, QWEN_STOP, model)
    assert p.top_k == 0


# --------------------------------------------------------------------------- stop strings (text level)


def _feed_all(m: StopMatcher, parts):
    out, stop = [], None
    for i, part in enumerate(parts):
        text, stop = m.feed(part)
        out.append(text)
        if stop is not None:
            return "".join(out), stop, i
    return "".join(out) + m.flush(), None, None


@pytest.mark.parametrize("include", [False, True])
def test_stop_matcher_across_tokens(include):
    parts = ["Plan", ".</", "call", "_tool", ">\n", "more"]
    text, stop, i = _feed_all(StopMatcher(("</call_tool>",), include), parts)
    assert stop == "</call_tool>" and i == 4  # the token ">\n" completes it
    assert text == ("Plan.</call_tool>" if include else "Plan.")


def test_stop_matcher_holds_back_only_possible_starts():
    m = StopMatcher(("</call_tool>",), include=False)
    assert m.feed("a <") == ("a ", None)  # "<" might start the stop string
    assert m.feed("b") == ("<b", None)  # it did not
    assert m.feed("x</ca") == ("x", None)
    assert m.feed("t") == ("</cat", None)
    assert m.flush() == ""
    m = StopMatcher(("</call_tool>",), include=True)
    assert m.feed("x</ca") == ("x</ca", None)  # nothing held when the match is kept anyway


def test_stop_matcher_earliest_and_within_one_increment():
    m = StopMatcher(("</call_tool>", "</call>", "ab"), include=False)
    text, stop = m.feed('<call_tool name="g">q</call> then ab')
    assert (text, stop) == ('<call_tool name="g">q', "</call>")
    assert m.truncated_chars == len(" then ab")
    m = StopMatcher(("bc", "abcd"), include=True)  # "bc" ends first
    assert m.feed("xabcd") == ("xabc", "bc")
    m = StopMatcher(("ab", "xab"), include=True)  # same end: the longer one
    assert m.feed("xab") == ("xab", "xab")


def test_stop_matcher_never_matching_passes_text_through():
    parts = ["Hello", " <", "wor", "ld", "> <", "/"]
    text, stop, _ = _feed_all(StopMatcher(("</call_tool>", "</call>"), False), parts)
    assert stop is None and text == "".join(parts)


@pytest.mark.parametrize(
    "kw, prompt_len",
    [
        (dict(n=2), 10),
        (dict(repetition_penalty=1.1), 10),
        (dict(top_k=-2), 10),
        (dict(presence_penalty=0.5), 10),
        (dict(frequency_penalty=0.1), 10),
        (dict(logprobs=True), 10),
        (dict(top_logprobs=2), 10),
        (dict(max_tokens=91), 10),  # prompt + max_tokens > context
        (dict(max_tokens=0), 10),
        (dict(max_tokens=5, max_completion_tokens=5), 10),
        (dict(temperature=-1), 10),
        (dict(top_p=0), 10),
        (dict(), 0),  # empty prompt
        (dict(), 100),  # no room for a single token
    ],
)
def test_openai_rejections(kw, prompt_len):
    with pytest.raises(ProtocolError):
        sampling_params(_chat(**kw), prompt_len, 100, QWEN_STOP)


def test_chat_content_parts():
    req = ChatCompletionRequest(messages=[{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}])
    assert req.chat() == [{"role": "user", "content": "ab"}]
    with pytest.raises(ProtocolError):
        ChatCompletionRequest(messages=[{"role": "user", "content": [{"type": "image_url"}]}]).chat()


# --------------------------------------------------------------------------- engine thread (toy model)


class _ToyTokenizer:
    """A backend whose 'text' is one bracketed number per token; it keeps no state."""

    async def encode(self, prompt, chat_template_kwargs=None):
        return list(prompt)

    async def detokenize(self, items):
        return ["".join(f"<{t}>" for t in it.new_ids) for it in items]

    def close(self):
        pass


def _toy_async(num_blocks=64, block_size=4, **kw) -> AsyncEngine:
    kw.setdefault("max_running", 16)
    kw.setdefault("max_prefill_tokens", 48)
    return AsyncEngine(_toy_engine(num_blocks, block_size, **kw), _ToyTokenizer())


async def _drain(stream):
    ids, text, out = [], [], None
    while out is None or out.finish_reason is None:
        out = await stream.get()
        ids += out.token_ids
        text.append(out.text)
    return ids, "".join(text), out


async def _assert_idle_and_clean(ae: AsyncEngine):
    def state(eng):
        kv = eng.runner.kv
        kv.check_invariants()  # includes: nothing in the prefix cache is locked unless held
        locked = kv.tree.num_cached_blocks - kv.tree.num_evictable if kv.tree else 0
        return eng.has_unfinished, len(eng.requests) + locked, kv.num_idle_blocks(), kv.allocator.num_blocks

    busy, live, free, total = await ae.call(state)
    assert not busy and live == 0 and free == total, (busy, live, free, total)
    assert not ae._live and not ae._live_by_rid


def _toy_requests(rng, n, cap):
    out = []
    for _ in range(n):
        plen = rng.randint(1, 24)
        prompt = [rng.randrange(1, TOY_VOCAB) for _ in range(plen)]
        temperature = rng.choice([0.0, 4.0])
        out.append((prompt, SamplingParams(rng.randint(1, min(40, cap - plen)), frozenset({TOY_STOP}), temperature, 1.0, rng.randrange(2**32))))
    return out


@pytest.mark.parametrize("seed", range(3))
def test_async_engine_outputs_match_request_alone(seed):
    rng = random.Random(seed)

    async def run():
        ae = _toy_async(num_blocks=16)
        await ae.start()
        reqs = _toy_requests(rng, 24, 16 * 4)
        streams = []
        for prompt, params in reqs:
            streams.append(ae.submit(prompt, params))
            await asyncio.sleep(rng.choice([0, 0, 0.001]))
        results = await asyncio.gather(*(_drain(s) for s in streams))
        for (prompt, params), (ids, text, last) in zip(reqs, results):
            assert ids == _toy_generate(prompt, params, params.seed)
            text_ids = ids[:-1] if last.finish_reason == "stop" else ids
            assert text == "".join(f"<{t}>" for t in text_ids)
            assert last.finish_reason == ("stop" if ids[-1] == TOY_STOP else "length")
            assert last.num_output_tokens == len(ids) and last.num_prompt_tokens == len(prompt)
        preemptions = await ae.call(lambda eng: eng.scheduler.num_preemptions)
        await _assert_idle_and_clean(ae)
        await ae.stop()
        return preemptions

    assert asyncio.run(run()) > 0, "the small pool should force preemption"


def test_abort_waiting_request():
    async def run():
        ae = _toy_async(max_running=1)
        await ae.start()
        long = ae.submit([1, 2, 3], SamplingParams(40, frozenset(), 0.0))
        queued = ae.submit([4, 5, 6], SamplingParams(40, frozenset(), 0.0))
        ae.abort(queued)  # FIFO: handled right after its add, while it waits behind `long`
        ids, _, last = await _drain(queued)
        assert (ids, last.finish_reason, last.num_output_tokens) == ([], "abort", 0)
        await _drain(long)
        await _assert_idle_and_clean(ae)
        await ae.stop()

    asyncio.run(run())


def test_abort_decoding_and_preempted_requests():
    """Aborts issued from the step hook reach the engine before its next ``schedule()``, so the
    request is aborted in exactly the state the hook saw: decoding, or waiting after a preemption."""
    seen: dict[str, int] = {"decode": 0, "preempted_waiting": 0}

    def hook(ae, batch):
        for live in list(ae._live.values()):
            r = live.req
            if r.state is RequestState.WAITING and r.num_preemptions > 0 and not getattr(r, "_aborting", False):
                seen["preempted_waiting"] += 1
            elif r.state is RequestState.DECODE and len(r.output_ids) >= 3 and r.rid % 3 == 0 and not getattr(r, "_aborting", False):
                seen["decode"] += 1
            else:
                continue
            r._aborting = True
            ae.abort(live.stream)

    async def run():
        ae = _toy_async(num_blocks=8)
        ae.step_hook = hook
        await ae.start()
        rng = random.Random(0)
        reqs = _toy_requests(rng, 40, 8 * 4)
        streams = [ae.submit(p, sp) for p, sp in reqs]
        results = await asyncio.gather(*(_drain(s) for s in streams))
        for (prompt, params), (ids, _, last) in zip(reqs, results):
            if last.finish_reason == "abort":  # a prefix of what the request would have produced
                assert ids == _toy_generate(prompt, params, params.seed)[: len(ids)]
            else:
                assert ids == _toy_generate(prompt, params, params.seed)
        await _assert_idle_and_clean(ae)
        await ae.stop()
        return sum(last.finish_reason == "abort" for *_, last in results)

    aborted = asyncio.run(run())
    assert seen["decode"] > 0 and seen["preempted_waiting"] > 0, seen
    assert aborted == seen["decode"] + seen["preempted_waiting"]


def test_abort_is_idempotent_and_late_abort_is_noop():
    async def run():
        ae = _toy_async()
        await ae.start()
        s = ae.submit([1, 2], SamplingParams(5, frozenset(), 0.0))
        ids, _, last = await _drain(s)
        ae.abort(s)  # already finished
        ae.abort(s)
        assert last.finish_reason == "length" and len(ids) == 5
        await _assert_idle_and_clean(ae)
        await ae.stop()

    asyncio.run(run())


def test_call_propagates_exceptions():
    async def run():
        ae = _toy_async()
        await ae.start()
        assert await ae.call(lambda eng: eng.runner.allocator.num_blocks) == 64
        with pytest.raises(ZeroDivisionError):
            await ae.call(lambda eng: 1 / 0)
        await ae.stop()

    asyncio.run(run())


def test_engine_failure_ends_streams_and_refuses_new_requests():
    async def run():
        ae = _toy_async()
        forward = ae.engine.runner.forward
        calls = []

        def failing_forward(batch, fill=None):
            calls.append(1)
            if len(calls) == 3:
                raise RuntimeError("device lost")
            return forward(batch, fill)

        ae.engine.runner.forward = failing_forward
        await ae.start()
        s = ae.submit([1, 2, 3], SamplingParams(20, frozenset(), 0.0))
        _, _, last = await _drain(s)
        assert last.finish_reason == "error" and "device lost" in last.error
        with pytest.raises(EngineDead):
            ae.submit([1], SamplingParams(1))
        with pytest.raises(EngineDead):
            await ae.call(lambda eng: None)
        await ae.stop()

    asyncio.run(run())


# --------------------------------------------------------------------------- stop strings and the request log (toy model)


def _toy_text(ids) -> str:
    return "".join(f"<{t}>" for t in ids)


def _greedy(n=12):
    return SamplingParams(n, frozenset({TOY_STOP}))


def _cutting_stop(prompt, n=12, at=3):
    """A stop string that ends inside the text of the output token at index ``at``: '<x><y'."""
    ids = _toy_generate(prompt, _greedy(n))
    assert len(ids) > at + 1 and TOY_STOP not in ids[: at + 1], ids
    return ids, f"<{ids[at - 1]}><{ids[at]}"


@pytest.mark.parametrize("include", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
def test_stop_string_ends_the_request(include, overlap, tmp_path):
    prompt = [5, 9, 13, 2, 7]

    async def run():
        ae = _toy_async(overlap=overlap)
        ae.request_log = RequestLog(tmp_path / "req.jsonl")
        await ae.start()
        ids, stop = _cutting_stop(prompt, n=200)
        st = ae.submit(prompt, _greedy(200), stop=("never", stop), include_stop=include, record={"id": "r1"})
        got, text, last = await _drain(st)
        assert got == ids[:4] and last.num_output_tokens == 4
        assert (last.finish_reason, last.stop_reason) == ("stop", stop)
        full = _toy_text(ids[:4])
        assert text == (full[: full.index(stop) + len(stop)] if include else full[: full.index(stop)])
        # The abort was queued before this call, so the engine has dropped the request by now and
        # returned its blocks (with overlap, one launched step may still be waiting to be read back).
        dropped = await ae.call(lambda eng: (len(eng.requests), eng.runner.kv.num_idle_blocks()))
        assert dropped == (0, 64), dropped
        await asyncio.sleep(0.05)  # whatever the engine still sent for it must not reach the stream
        assert st._queue.empty()
        await _assert_idle_and_clean(ae)
        await ae.stop()
        rows = [json.loads(line) for line in (tmp_path / "req.jsonl").read_text().splitlines()]
        assert len(rows) == 1 and rows[0]["id"] == "r1"
        r = rows[0]
        assert r["prompt_ids"] == prompt and r["output_ids"] == ids[:4] and r["finish_reason"] == "stop"
        assert r["stop_reason"] == stop and r["truncated_chars"] == 1  # the '>' of the last token
        assert r["usage"] == {"prompt_tokens": 5, "completion_tokens": 4} and r["preemptions"] == 0
        assert r["t_arrival"] <= r["t_first_token"] <= r["t_finish"] and r["engine_sampling"]["seed"] is not None

    asyncio.run(run())


def test_stop_string_in_a_backlog_of_updates():
    """The pump merges a backlog of steps into one batch: once a stop string matched in
    one update of a request, its later updates in the same batch are dropped too."""
    from miniserve.server.async_engine import RequestStream, _Abort, _Update

    async def run():
        ae = _toy_async()
        ae._loop, ae._updates = asyncio.get_running_loop(), asyncio.Queue()
        pump = asyncio.create_task(ae._pump())
        st = RequestStream([1, 2], _greedy(10), stop=("<7><8",))
        ae._updates.put_nowait([_Update(st, [5, 7], None, 2), _Update(st, [8, 9], None, 4), _Update(st, [3], None, 5)])
        got, text, last = await _drain(st)
        await asyncio.sleep(0.01)
        assert not pump.done(), pump.exception()  # the pump survives the rest of the batch
        pump.cancel()
        aborts = []
        while (cmd := ae._get_nowait()) is not None:
            aborts.append(isinstance(cmd, _Abort) and cmd.stream is st)
        return got, text, last, st._queue.empty(), aborts

    got, text, last, empty, aborts = asyncio.run(run())
    assert got == [5, 7, 8] and text == "<5>" and (last.finish_reason, last.num_output_tokens) == ("stop", 3)
    assert empty and aborts == [True]


def test_stop_string_never_matching_changes_nothing():
    rng = random.Random(7)

    async def run():
        ae = _toy_async(num_blocks=16)
        await ae.start()
        reqs = _toy_requests(rng, 12, 16 * 4)
        streams = [ae.submit(p, params, stop=("<999>",)) for p, params in reqs]
        for (prompt, params), st in zip(reqs, streams):
            ids, text, last = await _drain(st)
            assert ids == _toy_generate(prompt, params, params.seed)
            text_ids = ids[:-1] if last.finish_reason == "stop" else ids
            assert text == _toy_text(text_ids) and last.stop_reason is None
        await _assert_idle_and_clean(ae)
        await ae.stop()

    asyncio.run(run())


def test_stop_string_on_the_last_token_and_before_eos():
    prompt = [5, 9, 13, 2, 7]
    ids = _toy_generate(prompt, _greedy(4))

    async def run():
        ae = _toy_async()
        await ae.start()
        # completed by the very token at the length limit: the engine ended it as well
        got, text, last = await _drain(ae.submit(prompt, _greedy(4), stop=(f"<{ids[3]}>",)))
        assert got == ids and (last.finish_reason, last.stop_reason) == ("stop", f"<{ids[3]}>")
        assert text == _toy_text(ids[:3])
        await _assert_idle_and_clean(ae)
        await ae.stop()

    asyncio.run(run())


def test_prefix_cache_keeps_a_stopped_request():
    """An agent's next call extends this call's prompt and output: aborting at the stop
    string must leave both in the prefix cache."""
    prompt = list(range(1, 25))  # 6 blocks of 4

    async def run():
        ae = _toy_async(num_blocks=64, block_size=4)
        await ae.start()
        ids, stop = _cutting_stop(prompt, n=20, at=10)
        got, _, _ = await _drain(ae.submit(prompt, _greedy(20), stop=(stop,)))
        assert got == ids[:11]
        _, _, last = await _drain(ae.submit(prompt + got + [3, 3], _greedy(2)))
        cached = await ae.call(lambda eng: eng.scheduler.stats)
        await ae.stop()
        return cached

    stats = asyncio.run(run())
    # the second request found more than the first one's prompt: blocks of its output too
    assert stats["first_cached"] > 24, stats


def test_request_log_rows_for_every_ending(tmp_path):
    async def run():
        ae = _toy_async(max_running=1)
        ae.request_log = RequestLog(tmp_path / "log.jsonl")
        await ae.start()
        a = ae.submit([1, 2, 3], _greedy(30), record={"id": "a"})
        b = ae.submit([4, 5, 6], _greedy(30), record={"id": "b"})  # waits behind a
        ae.abort(b)
        await _drain(a)
        _, _, lb = await _drain(b)
        assert lb.finish_reason == "abort"
        c = ae.submit([7, 8], _greedy(3))  # no record given: logged with what the pump knows
        await _drain(c)
        await ae.stop()
        return [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]

    rows = asyncio.run(run())
    assert sorted(r.get("id", "-") for r in rows) == ["-", "a", "b"]
    by = {r.get("id", "-"): r for r in rows}
    assert by["b"]["finish_reason"] == "abort" and by["b"]["output_ids"] == [] and by["b"]["t_first_token"] is None
    assert by["a"]["finish_reason"] in ("stop", "length") and by["a"]["output_ids"]


def test_no_request_log_no_records():
    async def run():
        ae = _toy_async()
        await ae.start()
        st = ae.submit([1, 2], _greedy(3), record={"id": "x"})
        await _drain(st)
        await ae.stop()
        return st.record

    assert asyncio.run(run()) is None


def test_replay_stub_answers_each_call_of_a_trajectory():
    from bench.replay_stub import ScriptedEngine

    scripts = [[[10, 11, 12], [13, 14]], [[20, 21]]]

    async def run():
        ae = AsyncEngine(ScriptedEngine(scripts, eos_id=TOY_STOP), _ToyTokenizer())
        await ae.start()
        stop = frozenset({TOY_STOP})
        a0 = await _drain(ae.submit([1, 2, 3], SamplingParams(50, stop), stop=("<12>",), include_stop=True))
        b0 = await _drain(ae.submit([7, 8], SamplingParams(50, stop)))
        a1 = await _drain(ae.submit([1, 2, 9, 9, 9], SamplingParams(50, stop)))  # continues session 0
        await ae.stop()
        return a0, b0, a1

    a0, b0, a1 = asyncio.run(run())
    assert a0[0] == [10, 11, 12] and a0[1] == "<10><11><12>" and a0[2].stop_reason == "<12>"
    assert b0[0] == [20, 21, TOY_STOP] and b0[2].finish_reason == "stop"  # last call of its trajectory
    assert a1[0] == [13, 14, TOY_STOP]


# --------------------------------------------------------------------------- HTTP end to end (GPU)

POOL_TOKENS = 1536  # small enough that 32 concurrent requests preempt


@pytest.fixture(scope="module")
def server(qwen3_path, tmp_path_factory):
    """A real uvicorn server on a free port, on a background thread. Yields (base_url, async_engine, tokenizer)."""
    import torch
    import uvicorn

    from miniserve.engine.engine import Engine
    from miniserve.model.qwen3 import Qwen3Config, Qwen3ForCausalLM
    from miniserve.model.weights import load_config, load_weights
    from miniserve.server.__main__ import build_server

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    model = Qwen3ForCausalLM(Qwen3Config.from_dict(load_config(qwen3_path)), load_weights(qwen3_path))
    engine = Engine(model, max_running=16, kv_pool_tokens=POOL_TOKENS)
    app = build_server(engine, qwen3_path, "test-model", request_log=tmp_path_factory.mktemp("log") / "requests.jsonl")
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 120
    while not srv.started:
        assert thread.is_alive() and time.monotonic() < deadline, "server did not start"
        time.sleep(0.05)
    port = srv.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}", app.state.engine, app.state.engine.tokenizer.tokenizer, srv
    srv.should_exit = True
    thread.join(timeout=60)


def _on_engine(server, fn):
    """Run ``fn(engine)`` on the engine thread from a test (the server runs its own event loop)."""
    _, ae, _, srv = server
    return asyncio.run_coroutine_threadsafe(ae.call(fn), ae._loop).result(timeout=300)


def _clear_prefix_cache(server):
    """Start from an empty prefix cache. With KV reuse, a request's computation (and so, at BF16
    near-ties, its output) depends on what is cached; comparisons need the same cache state."""
    _on_engine(server, lambda eng: eng.runner.kv.set_radix(eng.runner.kv.radix))


def _offline(server, prompt_ids, max_tokens):
    """The same request run alone on the same engine from an empty prefix cache, submitted directly
    (the server must be idle)."""
    params = SamplingParams(max_tokens, QWEN_STOP)
    _clear_prefix_cache(server)
    return _on_engine(server, lambda eng: eng.generate([prompt_ids], params)[0])


def _text_of(tokenizer, ids):
    return tokenizer.decode(ids[:-1] if ids and ids[-1] in QWEN_STOP else ids)


def _sse_events(lines):
    for line in lines:
        if line.startswith("data: "):
            data = line[len("data: ") :]
            yield data if data == "[DONE]" else json.loads(data)


@pytest.mark.gpu
@pytest.mark.slow
def test_http_completion_matches_offline(server):
    import httpx

    url, _, tok, _ = server
    prompt = "The capital of France is"
    _clear_prefix_cache(server)
    r = httpx.post(f"{url}/v1/completions", json=dict(prompt=prompt, max_tokens=64, temperature=0), timeout=120)
    assert r.status_code == 200, r.text
    body = r.json()
    ids = _offline(server, tok(prompt).input_ids, 64)
    assert body["choices"][0]["text"] == _text_of(tok, ids)
    assert body["choices"][0]["finish_reason"] == ("stop" if ids[-1] in QWEN_STOP else "length")
    assert body["usage"] == dict(prompt_tokens=len(tok(prompt).input_ids), completion_tokens=len(ids), total_tokens=len(tok(prompt).input_ids) + len(ids))


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("content", ["请用三句话介绍一下长城的历史。", "Explain what a KV cache is in one paragraph."])
def test_http_chat_stream_matches_offline(server, content):
    import httpx

    url, _, tok, _ = server
    messages = [{"role": "user", "content": content}]
    req = dict(
        messages=messages,
        max_tokens=128,
        temperature=0,
        stream=True,
        stream_options={"include_usage": True},
        chat_template_kwargs={"enable_thinking": False},
    )
    _clear_prefix_cache(server)
    with httpx.stream("POST", f"{url}/v1/chat/completions", json=req, timeout=120) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        events = list(_sse_events(r.iter_lines()))
    assert events[-1] == "[DONE]"
    chunks, usage = events[:-2], events[-2]
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert all(c["object"] == "chat.completion.chunk" and c["model"] == "test-model" for c in chunks)
    assert len({c["id"] for c in chunks}) == 1
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert not any(REPLACEMENT_CHAR in c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert len(chunks) > 10  # streamed, not one block
    prompt_ids = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=False)
    ids = _offline(server, prompt_ids, 128)
    assert text == _text_of(tok, ids)
    assert chunks[-1]["choices"][0]["finish_reason"] == ("stop" if ids[-1] in QWEN_STOP else "length")
    assert usage["choices"] == [] and usage["usage"]["completion_tokens"] == len(ids)
    assert usage["usage"]["prompt_tokens"] == len(prompt_ids)


@pytest.mark.gpu
@pytest.mark.slow
def test_http_seeded_sampling_reproducible(server):
    import httpx

    url, _, _, _ = server
    req = dict(prompt="Once upon a time", max_tokens=48, temperature=0.8, top_p=0.9, seed=1234)
    a, b = (httpx.post(f"{url}/v1/completions", json=req, timeout=120).json() for _ in range(2))
    greedy = httpx.post(f"{url}/v1/completions", json=req | dict(temperature=0), timeout=120).json()
    assert a["choices"][0]["text"] == b["choices"][0]["text"] != greedy["choices"][0]["text"]


def _first_completing(tok, ids, stop):
    """Number of tokens up to the one whose text completes ``stop`` (as streamed)."""
    for i in range(1, len(ids) + 1):
        if stop in _text_of(tok, ids[:i]):
            return i
    raise AssertionError(f"{stop!r} not in the output")


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("include", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_http_stop_string_matches_offline(server, include, stream):
    """The output equals the offline greedy output cut at the stop string, and the request
    log holds the ids up to the token that completed it."""
    import httpx

    url, ae, tok, _ = server
    prompt = "The three primary colors are"
    ids = _offline(server, tok(prompt).input_ids, 48)
    full = _text_of(tok, ids)
    words = full.split()
    stop = " " + words[len(words) // 2]  # a word in the middle of the output, with its leading space
    pos = full.index(stop)
    n = _first_completing(tok, ids, stop)
    req = dict(prompt=prompt, max_tokens=48, temperature=0, stop=[stop, "never seen"],
               include_stop_str_in_output=include, stream=stream)
    if stream:
        req["stream_options"] = {"include_usage": True}
    _clear_prefix_cache(server)
    if stream:
        with httpx.stream("POST", f"{url}/v1/completions", json=req, timeout=120) as r:
            events = list(_sse_events(r.iter_lines()))
        chunks, usage = events[:-2], events[-2]["usage"]
        text = "".join(c["choices"][0]["text"] for c in chunks)
        last = chunks[-1]["choices"][0]
    else:
        body = httpx.post(f"{url}/v1/completions", json=req, timeout=120).json()
        text, last, usage = body["choices"][0]["text"], body["choices"][0], body["usage"]
    assert text == (full[: pos + len(stop)] if include else full[:pos])
    assert (last["finish_reason"], last["stop_reason"]) == ("stop", stop)
    assert usage["completion_tokens"] == n
    # the request log is written by its own thread, right after the response
    log = ae.request_log
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        rows = [json.loads(x) for x in log.path.read_text().splitlines()]
        if rows and rows[-1]["request_sampling"]["stop"] == [stop, "never seen"] and \
                rows[-1]["request_sampling"]["include_stop_str_in_output"] == include:
            break
        time.sleep(0.05)
    r = rows[-1]
    assert r["output_ids"] == ids[:n] and r["prompt_ids"] == tok(prompt).input_ids and r["stop_reason"] == stop
    assert r["route"] == "/v1/completions" and r["finish_reason"] == "stop"
    # the server is idle and clean afterwards: the abort returned every block
    assert _on_engine(server, lambda eng: (eng.has_unfinished, len(eng.requests))) in ((False, 0), (True, 0))


@pytest.mark.gpu
@pytest.mark.slow
def test_http_server_info_names_the_model(server):
    import httpx

    url, ae, _, _ = server
    info = httpx.get(f"{url}/server_info").json()
    assert info["model"]["repo_id"] == "Qwen/Qwen3-0.6B" and len(info["model"]["revision"]) == 40
    assert info["sampling_defaults"] == {"source": "openai", "values": None}
    assert info["request_log"] == str(ae.request_log.path)


@pytest.mark.gpu
@pytest.mark.slow
def test_http_errors_and_metadata(server):
    import httpx

    url, _, _, _ = server
    assert httpx.get(f"{url}/health").json() == {"status": "ok"}
    models = httpx.get(f"{url}/v1/models").json()
    assert models["data"][0]["id"] == "test-model" and models["data"][0]["max_model_len"] == POOL_TOKENS
    for bad in [
        dict(prompt="x", n=2),
        dict(prompt="x", repetition_penalty=1.2),
        dict(prompt="x", stop=[f"s{i}" for i in range(17)]),
        dict(prompt="x", max_tokens=POOL_TOKENS),  # prompt + output exceed the pool
        dict(prompt="x", temperature="hot"),
        dict(max_tokens=3),  # no prompt
    ]:
        r = httpx.post(f"{url}/v1/completions", json=bad, timeout=30)
        assert r.status_code == 400 and "error" in r.json(), (bad, r.status_code, r.text)


@pytest.mark.gpu
@pytest.mark.slow
def test_http_disconnects_return_all_blocks(server):
    """32 concurrent requests under a small pool; clients disconnect at random points (some while
    still queued, some mid-stream, some non-streaming). Afterwards the engine is empty and every
    block is free; requests that were not cancelled completed normally."""
    import httpx

    url, _, _, _ = server
    aborted_states: list[tuple[str, int]] = []

    def record_aborts(eng):
        original = eng.abort

        def abort(rid):
            req = eng.requests.get(rid)
            if req is not None:
                aborted_states.append((req.state.name, req.num_preemptions))
            original(rid)

        eng.abort = abort
        return eng.scheduler.num_preemptions

    preemptions_before = _on_engine(server, record_aborts)
    rng = random.Random(0)

    async def client(i, http):
        stream = rng.random() < 0.75
        cut = rng.choice(["queued", "after_chunks", "never", "never"])
        req = dict(prompt=f"Request {i}: write a long story about the number {i}.", max_tokens=rng.randint(192, 512), temperature=0, ignore_eos=True, stream=stream)
        if not stream:
            timeout = 0.05 if cut == "queued" else (1.0 if cut == "after_chunks" else 300)
            try:
                r = await http.post(f"{url}/v1/completions", json=req, timeout=timeout)
                return "done" if r.status_code == 200 else f"status {r.status_code}"
            except httpx.TimeoutException:
                return "cut"
        async with http.stream("POST", f"{url}/v1/completions", json=req, timeout=300) as r:
            if cut == "queued":
                return "cut"  # headers arrive before the first token: close while the request may still wait
            n = 0
            async for line in r.aiter_lines():
                if line.startswith("data: "):
                    n += 1
                    if cut == "after_chunks" and n >= rng.randint(2, 30):
                        return "cut"
                    if line == "data: [DONE]":
                        return "done"
        return "ended"

    async def run():
        async with httpx.AsyncClient(limits=httpx.Limits(max_connections=64)) as http:
            return await asyncio.gather(*(client(i, http) for i in range(32)))

    outcomes = asyncio.run(run())
    assert "ended" not in outcomes and all(o in ("cut", "done") for o in outcomes), outcomes

    def idle_state(eng):
        kv = eng.runner.kv
        kv.check_invariants()
        locked = kv.tree.num_cached_blocks - kv.tree.num_evictable if kv.tree else 0
        return eng.has_unfinished, len(eng.requests) + locked, kv.num_idle_blocks(), kv.allocator.num_blocks, eng.scheduler.num_preemptions

    deadline = time.monotonic() + 120
    while (state := _on_engine(server, idle_state))[0] and time.monotonic() < deadline:
        time.sleep(0.2)
    busy, live, free, total, preemptions = state
    assert not busy and live == 0 and free == total, state
    print(f"\noutcomes: {outcomes.count('cut')} cut, {outcomes.count('done')} done; "
          f"preemptions {preemptions - preemptions_before}; aborted in states {aborted_states}")
    states = {s for s, _ in aborted_states}
    assert {"WAITING", "DECODE"} <= states, aborted_states
    assert preemptions > preemptions_before, "the small pool should force preemption"


@pytest.mark.gpu
@pytest.mark.slow
def test_stats_reports_the_batch_the_engine_formed(server):
    """A benchmark reads the running batch from here: its own view is the concurrency it
    offered, which against a pool smaller than that concurrency is a queue, not a batch."""
    import httpx

    url, ae, _, _ = server
    before = httpx.get(f"{url}/stats", timeout=30).json()
    body = dict(model="test-model", prompt="The capital of France is", max_tokens=8, temperature=0)
    with httpx.Client(timeout=120) as c:
        for _ in range(8):
            c.post(f"{url}/v1/completions", json=body).raise_for_status()
    after = httpx.get(f"{url}/stats", timeout=30).json()

    assert after["steps"] > before["steps"]
    assert after["decode_steps"] + after["mixed_steps"] > before["decode_steps"] + before["mixed_steps"]
    assert after["prefill_tokens"] > before["prefill_tokens"]
    # Never more than the engine was allowed to run at once, and never negative.
    assert 0 < after["running_batch_mean"] <= 16
    assert after["waiting"] == 0 and after["running"] == 0  # everything finished
