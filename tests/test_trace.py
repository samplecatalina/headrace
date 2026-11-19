"""Agent workload traces: format, labels and the dataset-derived sources.

Everything here runs on synthetic data and toy token pieces: no download, no GPU.
The two tests that need the real tokenizer are marked slow and skip when it is not
in the cache (``python -m miniserve.tools.fetch_weights --tokenizer-only DR-Tulu-8B``).
"""

from __future__ import annotations

import copy
import json
import random

import pytest

from bench import trace as tr
from bench import trace_labels as tl
from bench.trace_from_chat import ChatError, chat_calls, take_until_total
from bench.trace_from_log import group, to_rows
from bench.trace_from_sft import SplitError, pick_by_ids, row_parts, split_assistant, synth_gaps
from bench.trace_questions import decrypt, encrypt, split_counts
from bench.trace_stats import summarize

# ---------------------------------------------------------------- format


def calls_with_seam():
    """Three calls; between the first two the re-tokenized prompt merges the last
    prompt token with the first output token (common prefix 3 of 4 prompt tokens)."""
    p0, o0 = [1, 2, 3, 4], [5, 6]
    p1, o1 = [1, 2, 3, 9, 10, 11], [12]
    p2, o2 = p1 + o1 + [13], [14, 15]
    return [
        {"prompt_ids": p0, "output_ids": o0, "stop_reason": "tool_call", "gap_after_s": 1.5},
        {"prompt_ids": p1, "output_ids": o1, "stop_reason": "tool_call", "gap_after_s": 0.0},
        {"prompt_ids": p2, "output_ids": o2, "stop_reason": "answer"},
    ]


def valid_row():
    return tr.encode_trajectory("t0", "test", "q0", calls_with_seam(), task_class="long")


def test_common_prefix_len():
    assert tr.common_prefix_len([1, 2, 3], [1, 2, 4]) == 2
    assert tr.common_prefix_len([1, 2], [1, 2, 3]) == 2
    assert tr.common_prefix_len([], [1]) == 0


def test_encode_decode_roundtrip_with_seam():
    row = valid_row()
    assert [c["common_prefix_with_prev"] for c in row["calls"]] == [0, 3, 7]
    assert row["calls"][1]["suffix_ids"] == [9, 10, 11]
    assert row["calls"][2]["suffix_ids"] == [13]
    t = tr.decode_trajectory(json.loads(json.dumps(row)))
    for c, src in zip(t.calls, calls_with_seam()):
        assert c.prompt_ids == src["prompt_ids"] and c.output_ids == src["output_ids"]
    assert [c.kind for c in t.calls] == ["continue"] * 3
    assert t.calls[-1].gap_after_s is None and t.calls[0].gap_after_s == 1.5


def test_answer_fallback_call():
    calls = calls_with_seam()[:2]
    calls[1]["gap_after_s"] = 0.2
    calls.append({"prompt_ids": [1, 2, 7, 7], "output_ids": [8], "kind": "answer_fallback"})
    row = tr.encode_trajectory("t1", "test", "q1", calls)
    assert row["calls"][2]["common_prefix_with_prev"] == 2
    assert tr.decode_trajectory(row).calls[2].prompt_ids == [1, 2, 7, 7]


def _set(path, value):
    def mutate(row):
        node = row
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value

    return mutate


@pytest.mark.parametrize(
    "mutate, match",
    [
        (_set(("calls", 1, "k"), 5), "k is 5"),
        (_set(("calls", 1, "prompt_len"), 7), "prompt_len"),
        (_set(("calls", 1, "common_prefix_with_prev"), 7), "longer than the previous context"),
        (_set(("calls", 1, "common_prefix_with_prev"), 2), "prompt_len"),
        (_set(("calls", 1, "kind"), "resume"), "kind"),
        (_set(("calls", 0, "kind"), "answer_fallback"), "first call"),
        (_set(("calls", 0, "stop_reason"), "stop_string"), "stop_reason"),
        (_set(("ids",), "guessed"), "ids must be"),
        (_set(("calls", 2, "gap_after_s"), 1.0), "last call has no gap"),
        (_set(("calls", 0, "gap_after_s"), None), "gap_after_s"),
        (_set(("calls", 0, "gap_after_s"), -0.1), "gap_after_s"),
        (_set(("calls", 0, "output_len"), 3), "output_len"),
        (_set(("calls", 0, "output_ids"), [5, "6"]), "list of ints"),
        (_set(("calls", 0, "suffix_ids"), [1, 2, 3, -4]), "outside"),
        (_set(("calls", 0, "segments"), [{"label": "think", "start": 0, "end": 1}]), "cover 1 of 2"),
        (_set(("calls", 0, "segments"), [{"label": "thinking", "start": 0, "end": 2}]), "no known label"),
        (_set(("calls", 0, "segments"), [{"label": "think", "start": 1, "end": 2}]), "contiguously"),
        (_set(("calls", 0, "t_submit"), 0.0), "both set or both null"),
        (_set(("num_calls",), 2), "num_calls"),
        (_set(("trajectory",), ""), "trajectory must be"),
    ],
)
def test_validation_rejects(mutate, match):
    row = copy.deepcopy(valid_row())
    mutate(row)
    with pytest.raises(tr.TraceError, match=match):
        tr.decode_trajectory(row)


def test_validation_rejects_non_maximal_prefix():
    row = valid_row()
    # call 2 shares 7 tokens; claiming 6 with the 7th moved into the suffix must fail
    c = row["calls"][2]
    c["common_prefix_with_prev"] = 6
    c["suffix_ids"] = [12] + c["suffix_ids"]
    with pytest.raises(tr.TraceError, match="not the longest"):
        tr.decode_trajectory(row)


def test_validation_times_and_vocab():
    calls = calls_with_seam()
    for c, (ts, td) in zip(calls, [(0.0, 1.0), (2.5, 3.0), (3.0, 4.0)]):
        c["t_submit"], c["t_done"] = ts, td
    tr.decode_trajectory(tr.encode_trajectory("t", "s", "q", calls))
    calls[1]["t_submit"] = 2.0  # 2.0 - 1.0 != gap 1.5
    with pytest.raises(tr.TraceError, match="t_submit"):
        tr.encode_trajectory("t", "s", "q", calls)
    with pytest.raises(tr.TraceError, match="outside"):
        tr.decode_trajectory(valid_row(), vocab_size=15)


def test_write_load_roundtrip(tmp_path):
    path = tmp_path / "x.trace.jsonl"
    rows = [valid_row(), tr.encode_trajectory("t9", "test", "q9", calls_with_seam())]
    meta = tr.write_trace(path, rows, {"source": "test"})
    assert tr.meta_path(path).name == "x.trace.meta.json"
    assert meta["trajectories"] == 2 and meta["calls"] == 6 and meta["schema_version"] == tr.SCHEMA_VERSION
    assert meta["jsonl_sha256"] == tr.file_sha256(path)
    trajs, m = tr.load_trace(path)
    assert [t.trajectory for t in trajs] == ["t0", "t9"] and m["source"] == "test"
    path.write_text(path.read_text().replace('"q9"', '"qX"'))
    with pytest.raises(tr.TraceError, match="SHA-256"):
        tr.load_trace(path)
    assert tr.load_trace(path, check_sha=False)[0][1].question_id == "qX"
    with pytest.raises(tr.TraceError, match="duplicate"):
        tr.write_trace(tmp_path / "y.trace.jsonl", [valid_row(), valid_row()], {})
    with pytest.raises(ValueError):
        tr.meta_path(tmp_path / "x.trace.json")


# ---------------------------------------------------------------- labels


def b(*pieces: str) -> list[bytes]:
    return [p.encode() for p in pieces]


def test_regions_think_tool_call_past_end():
    pieces = b("\n", "<think>", "plan", "</think>", "\n", "<", "call", "_tool", " name", '="', "g", '">',
               "q", "</", "call", "_tool", ">\n", "junk")
    want = ["other", "think", "think", "think", "other"] + ["tool_call"] * 12 + ["past_end"]
    assert tl.region_labels(b"", pieces) == want


def test_regions_answer_cite_and_alternative_stop():
    pieces = b("\n", "<", "answer", ">", "A", " ", "<c", "ite", ' id="S1">', "fact", "</", "cite", ">",
               " done", "</", "answer", ">", "x")
    want = ["other"] + ["answer"] * 5 + ["cite"] * 7 + ["answer"] * 4 + ["past_end"]
    assert tl.region_labels(b"", pieces) == want
    pieces = b("<", "call", "_tool", ' name="x">', "q", "</", "call", ">", "more")
    assert tl.region_labels(b"", pieces) == ["tool_call"] * 8 + ["past_end"]


def test_regions_unclosed_and_prefix():
    assert tl.region_labels(b"", b("<think>", "a", "b")) == ["think"] * 3
    # an answer fallback call: the generation prefix <answer> is the end of the prompt
    prefix = b"<|im_start|>assistant\n<answer>"
    assert tl.region_labels(prefix, b("The", " end", "</", "answer", ">", "\n")) == ["answer"] * 5 + ["past_end"]
    # a closed tool call in the prompt does not end this output
    prefix = b'<call_tool name="a">q</call_tool><tool_output>t</tool_output>'
    assert tl.region_labels(prefix, b("\n", "<think>", "x", "</think>")) == ["other", "think", "think", "think"]


class ToyVocab:
    def __init__(self):
        self.ids: dict[str, int] = {}

    def __call__(self, pieces: list[str]) -> tuple[list[int], list[bytes]]:
        return [self.ids.setdefault(p, len(self.ids)) for p in pieces], b(*pieces)


def _prompt(vocab, body: list[str], system: list[str] = ()):
    return vocab(["<|im_start|>", "system", *system, "<|im_end|>", "<|im_start|>", "user", "Q", "<|im_end|>", *body])


def test_copied_detector():
    v = ToyVocab()
    run = list("abcdefghij")
    pids, ppieces = _prompt(v, ["<tool_output>", *run, "</tool_output>"])
    # 8 tokens copied inside reasoning, then 7 tokens that are too short a run
    oids, opieces = v(["<think>", *run[2:10], "Z", *run[:7], "</think>"])
    regions, copied = tl.label_tokens(oids, opieces, prompt_ids=pids, prompt_pieces=ppieces)
    assert copied == [False] + [True] * 8 + [False] * 9
    assert tl.final_labels(regions, copied) == ["think"] + ["copied"] * 8 + ["think"] * 9


def test_copied_ignores_text_outside_tool_outputs_and_the_system_prompt():
    v = ToyVocab()
    run = list("abcdefghij")
    pids, ppieces = _prompt(v, [*run, "<tool_output>", "x", "</tool_output>"], system=["<tool_output>", *run, "</tool_output>"])
    oids, opieces = v(run)
    _, copied = tl.label_tokens(oids, opieces, prompt_ids=pids, prompt_pieces=ppieces)
    assert not any(copied)


def test_copied_from_any_tool_output_but_not_past_end():
    v = ToyVocab()
    r1, r2 = list("abcdefgh"), list("stuvwxyz")
    pids, ppieces = _prompt(v, ["<tool_output>", *r1, "</tool_output>", "<tool_output>", *r2, "</tool_output>"])
    oids, opieces = v(["<", "answer", ">", *r2, *r1, "</", "answer", ">", *r1])
    regions, copied = tl.label_tokens(oids, opieces, prompt_ids=pids, prompt_pieces=ppieces)
    labels = tl.final_labels(regions, copied)
    assert labels == ["answer"] * 3 + ["copied"] * 16 + ["answer"] * 3 + ["past_end"] * 8


def test_segments():
    labs = ["think", "think", "copied", "other", "other", "other"]
    assert tl.segments(labs) == [
        {"label": "think", "start": 0, "end": 2},
        {"label": "copied", "start": 2, "end": 3},
        {"label": "other", "start": 3, "end": 6},
    ]
    with pytest.raises(ValueError):
        tl.segments(["thinking"])


def test_byte_pieces_maps_byte_level_bpe():
    class FakeTok:
        added_tokens_decoder = {100: "<think>"}
        table = {1: "Ġthe", 2: "Ċ", 3: "a", 100: "<think>", 4: "一"}

        def convert_ids_to_tokens(self, ids):
            return [self.table.get(i) for i in ids]  # None past the vocabulary, as transformers does

    assert tl.byte_pieces(FakeTok(), [1, 2, 3, 100]) == [b" the", b"\n", b"a", b"<think>"]
    assert tl.byte_pieces(FakeTok(), [1, 151700, 3]) == [b" the", b"", b"a"]
    with pytest.raises(ValueError, match="byte-level"):
        tl.byte_pieces(FakeTok(), [4])


# ---------------------------------------------------------------- sources


def test_split_assistant():
    text = ('<think>p</think>\n<call_tool name="g">q</call_tool>\n<tool_output>\n<snippet id=a>t</snippet>\n'
            '</tool_output>\n<think>ok</think>\n<answer>\\boxed{1}</answer>')
    calls = split_assistant(text)
    assert calls == [
        ('<think>p</think>\n<call_tool name="g">q</call_tool>', "\n<tool_output>\n<snippet id=a>t</snippet>\n</tool_output>"),
        ("\n<think>ok</think>\n<answer>\\boxed{1}</answer>", ""),
    ]
    assert "".join(o + a for o, a in calls) == text
    alt = split_assistant('<call_tool name="g">q</call><tool_output>t</tool_output><answer>a</answer>')
    assert alt[0][0].endswith("</call>")


@pytest.mark.parametrize(
    "text, reason",
    [
        ('<call_tool name="g">q</call_tool>\n<think>x</think><answer>a</answer>', "no_tool_output_after_call"),
        ('<call_tool name="g">q</call_tool><tool_output>t', "unclosed_tool_output"),
        ('<call_tool name="g">q</call_tool><tool_output>t</tool_output>\n', "ends_after_tool_output"),
        ("<think>x</think>no answer", "no_answer"),
        ("<tool_output>x</tool_output><answer>a</answer>", "tool_output_in_output"),
    ],
)
def test_split_assistant_rejects(text, reason):
    with pytest.raises(SplitError, match=reason):
        split_assistant(text)


def sft_row(rid, assistant, source="taskcraft", roles=("system", "user", "assistant")):
    contents = {"system": "s", "user": "u", "assistant": assistant}
    return {"id": rid, "source": source, "question": "q", "conversations": [{"role": r, "content": contents[r]} for r in roles]}


def test_pick_by_ids():
    ok = '<call_tool name="g">q</call_tool><tool_output>t</tool_output><answer>a</answer>'
    two_calls = '<call_tool name="g">q</call_tool><tool_output>t</tool_output>' * 2 + "<answer>a</answer>"
    rows = [
        sft_row("a", "<think>no answer</think>"),  # first row with id a is unusable, the second is taken
        sft_row("b", ok, source="openscholar"),
        sft_row("a", ok),
        sft_row("a", two_calls),  # a later row with an id already taken is ignored
        sft_row("c", ok, roles=("user", "assistant")),
        sft_row("d", two_calls),
    ]
    got = pick_by_ids(rows, ["a", "b", "a"])
    assert [r["id"] for r, _ in got] == ["a", "b"]  # order asked, duplicates once
    assert got[0][0] is rows[2] and len(got[0][1]) == 2
    assert len(pick_by_ids(rows, ["d"])[0][1]) == 3
    with pytest.raises(ValueError, match=r"d \(over_tool_call_cap\)"):
        pick_by_ids(rows, ["d"], max_tool_calls=1)
    with pytest.raises(ValueError, match=r"c \(roles\); x \(not in the data\)"):
        pick_by_ids(rows, ["b", "c", "x"])
    with pytest.raises(SplitError, match="no_answer"):
        row_parts(rows[0], 10)


def toy_render(msgs):
    return "".join(f"<{m['role']}>{m['content']}<|im_end|>" for m in msgs) + "<assistant>"


def test_chat_calls():
    msgs = [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"}, {"role": "assistant", "content": "a2"}]
    calls = chat_calls(msgs, toy_render)
    assert calls == [("<user>u1<|im_end|><assistant>", "a1<|im_end|>"),
                     ("<user>u1<|im_end|><assistant>a1<|im_end|><user>u2<|im_end|><assistant>", "a2<|im_end|>")]

    def drops_history(ms):
        return toy_render([m for m in ms if m["role"] == "user"])

    with pytest.raises(ChatError, match="continuation"):
        chat_calls(msgs, drops_history)
    with pytest.raises(ChatError, match="roles"):
        chat_calls(msgs[1:], toy_render)
    with pytest.raises(ChatError, match="empty"):
        chat_calls([{"role": "user", "content": " "}, {"role": "assistant", "content": "a"}], toy_render)


def test_synth_gaps_and_selection():
    g1 = synth_gaps(random.Random("0|t"), 2001)
    assert g1 == synth_gaps(random.Random("0|t"), 2001)
    assert all(x > 0 for x in g1)
    assert 2.7 < sorted(g1)[1000] < 3.3
    assert take_until_total([("a", 5), ("b", 5), ("c", 5)], 7) == ["a", "b"]
    assert take_until_total([("a", 5)], 0) == []


def test_questions_helpers():
    assert decrypt(encrypt("Which year? ünïcode", "canary"), "canary") == "Which year? ünïcode"
    assert split_counts(100) == {"long": 34, "arena": 33, "browse": 33}


class PieceVocab:
    """Ids for text pieces; decoding joins the pieces."""

    def __init__(self):
        self.pieces: list[str] = []

    def __call__(self, *pieces: str) -> list[int]:
        out = []
        for p in pieces:
            if p not in self.pieces:
                self.pieces.append(p)
            out.append(self.pieces.index(p))
        return out

    def decode(self, ids) -> str:
        return "".join(self.pieces[i] for i in ids)


def test_trace_from_log_groups_by_text():
    v = PieceVocab()
    eos = v("<|im_end|>")[0]
    sys_, ua, ub, asst = "<|im_start|>system\nS<|im_end|>\n", "<|im_start|>user\nQA<|im_end|>\n", "<|im_start|>user\nQB<|im_end|>\n", "<|im_start|>assistant\n"

    def rec(prompt, output, t0, t1, finish="stop", stop=None, cut=0):
        return dict(prompt_ids=prompt, output_ids=output, t_arrival=t0, t_finish=t1, finish_reason=finish,
                    stop_reason=stop, truncated_chars=cut)

    a0 = rec(v(sys_, ua, asst), v("<think>p</think>", "<call_tool>q", "</call_tool>z"), 0.0, 1.0, stop="</call_tool>", cut=1)
    b0 = rec(v(sys_, ub, asst), v("<answer>b</answer>", "<|im_end|>"), 0.5, 2.0)
    # the seam: the next prompt tokenizes the joined text differently
    a1 = rec(v(sys_, ua, asst, "<think>p</think><call_tool>q</call_tool><tool_output>r</tool_output>"),
             v("\nmore", "<|im_end|>"), 3.0, 4.0)
    retry = rec(v(sys_, ua, "<|im_start|>assistant\nx<|im_end|>\n", "<|im_start|>user\nanswer<|im_end|>\n", asst, "<answer>"),
                v("x"), 3.5, 3.6, finish="abort")
    a2 = rec(v(sys_, ua, "<|im_start|>assistant\nx<|im_end|>\n", "<|im_start|>user\nanswer<|im_end|>\n", asst, "<answer>"),
             v("42</answer>", "<|im_end|>"), 5.0, 6.0)
    trajs, skipped = group([a2, retry, a1, b0, a0], v.decode, frozenset({eos}))
    assert skipped == {"abort": 1}
    assert [len(t.records) for t in trajs] == [3, 1] and trajs[0].kinds == ["continue", "continue", "answer_fallback"]
    rows = to_rows(trajs, "test")
    a = tr.decode_trajectory(rows[0])
    assert [c.stop_reason for c in a.calls] == ["tool_call", "eos", "answer"]
    assert a.calls[1].common_prefix_with_prev == 3  # the seam: text continues, ids do not
    assert a.calls[0].gap_after_s == 2.0 and a.calls[1].t_submit == 3.0 and a.ids == "exact"


# ---------------------------------------------------------------- statistics


def test_summarize():
    t = tr.decode_trajectory(valid_row())
    s = summarize([t])
    assert s["calls"] == 3 and s["C"] == round((4 + 6 + 8) / 3, 1)
    p = s["prefix"]
    # call 1 keeps 3 of 4 previous prompt tokens (seam), call 2 keeps all 6 and the output
    assert p["continuation_calls"] == 2
    assert p["vs_prev_prompt_full"] == 0.5 and p["vs_prev_context_full"] == 0.5
    assert p["seam_shortfall_tokens"]["max"] == 1
    assert s["appended"]["min"] == 0 and s["appended"]["max"] == 1
    assert s["uncached"]["p50"] == 3


# ---------------------------------------------------------------- real tokenizer


@pytest.fixture(scope="module")
def dr_tulu_tokenizer():
    from transformers import AutoTokenizer

    from miniserve.model.weights import DR_TULU_8B, model_path

    try:
        path = model_path(DR_TULU_8B, download=False, weights=False)
    except Exception as e:
        pytest.skip(f"DR-Tulu-8B tokenizer not cached ({e})")
    return AutoTokenizer.from_pretrained(str(path))


@pytest.mark.slow
def test_byte_pieces_match_decode(dr_tulu_tokenizer):
    tok = dr_tulu_tokenizer
    text = '<think>Plan 计划 ✓</think>\n<call_tool name="google_search">q</call_tool><tool_output>t</tool_output>'
    ids = tok(text).input_ids
    assert b"".join(tl.byte_pieces(tok, ids)).decode() == tok.decode(ids) == text


@pytest.mark.slow
def test_dr_tulu_vocabulary_is_qwen3(dr_tulu_tokenizer, qwen3_path):
    from transformers import AutoTokenizer

    assert dr_tulu_tokenizer.get_vocab() == AutoTokenizer.from_pretrained(str(qwen3_path)).get_vocab()
