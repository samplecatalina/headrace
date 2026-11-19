"""Label each output token of an agent call by what the agent is writing there.

Speculative decoding accepts a draft token when the target would have produced it,
so acceptance is expected to depend on the kind of text: free-form reasoning, the
syntax of a tool call, the answer, citation markup, or a passage copied from a tool
output that is already in the prompt. The labels:

``think``      inside ``<think>...</think>``
``tool_call``  ``<call_tool ...>...</call_tool>`` (or the alternative stop ``</call>``)
``answer``     ``<answer>...</answer>``
``cite``       ``<cite ...>...</cite>`` (inside an answer)
``copied``     the token belongs to a run of at least ``n`` tokens (default 8) that
               occurs verbatim between ``<tool_output>`` and ``</tool_output>`` in the prompt
``past_end``   after the first ``</answer>``, ``</call_tool>`` or ``</call>`` that closes
               inside this output: a fixed-length replay keeps decoding there, the
               agent never would
``other``      anything else (whitespace between blocks, untagged text)

Precedence: ``past_end`` over ``copied`` over the region labels, and among regions
``cite`` over ``tool_call`` over ``answer`` over ``think``. A token belongs to the
region of its first byte, so a token that straddles a closing tag (``>\\n``) stays
in the region the tag closes. Regions are found on the output text preceded by the
tail of the prompt, so a tag the prompt opened (the ``<answer>`` prefix of an answer
fallback call) carries into the output.

The tags are ordinary BPE pieces, not special tokens, so regions are found on bytes:
``byte_pieces`` maps each id of a byte-level BPE tokenizer to the bytes it decodes to.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Sequence

from bench.trace import LABELS

REGION_ORDER = ("cite", "tool_call", "answer", "think")  # highest precedence first
_OPEN_CLOSE = {
    "think": (rb"<think>", rb"</think>"),
    "tool_call": (rb"<call_tool\b", rb"</call_tool>|</call>"),
    "answer": (rb"<answer>", rb"</answer>"),
    "cite": (rb"<cite\b", rb"</cite>"),
}
_END_OF_TURN = re.compile(rb"</answer>|</call_tool>|</call>")
_TOOL_OUTPUT = re.compile(rb"<tool_output>(.*?)(?:</tool_output>|\Z)", re.DOTALL)


@lru_cache(maxsize=1)
def _byte_decoder() -> dict[str, int]:
    """Inverse of the GPT-2 byte-to-unicode table used by byte-level BPE vocabularies."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def byte_pieces(tokenizer, ids: Sequence[int]) -> list[bytes]:
    """The bytes each id decodes to (byte-level BPE; added tokens decode to their content).

    ``b"".join(byte_pieces(tok, ids)).decode()`` equals ``tok.decode(ids)`` whenever the
    ids form whole UTF-8 characters; a single piece can be part of a character. An id the
    tokenizer has no piece for (the model's embedding rows beyond the vocabulary, which a
    sampled call can produce and which decode to nothing) is an empty piece.
    """
    added = {i: str(t) for i, t in tokenizer.added_tokens_decoder.items()}
    dec = _byte_decoder()
    out = []
    for i, tok in zip(ids, tokenizer.convert_ids_to_tokens(list(ids))):
        if i in added:
            out.append(added[i].encode("utf-8"))
            continue
        if tok is None:
            out.append(b"")
            continue
        try:
            out.append(bytes(dec[ch] for ch in tok))
        except KeyError:
            raise ValueError(f"token {i} ({tok!r}) is not a byte-level BPE piece") from None
    return out


def _regions(text: bytes) -> list[tuple[int, int, str]]:
    """(start, end, region) byte intervals: each opening tag to the next closing tag of its kind."""
    out = []
    for name, (open_re, close_re) in _OPEN_CLOSE.items():
        close = re.compile(close_re)
        for m in re.finditer(open_re, text):
            c = close.search(text, m.end())
            out.append((m.start(), c.end() if c else len(text), name))
    return out


def region_labels(prefix: bytes, pieces: Sequence[bytes]) -> list[str]:
    """The region of each output token (``think`` ... ``other`` or ``past_end``)."""
    base = len(prefix)
    text = prefix + b"".join(pieces)
    starts = []
    pos = base
    for p in pieces:
        starts.append(pos)
        pos += len(p)
    end_of_turn = None
    for m in _END_OF_TURN.finditer(text):
        if m.end() > base:
            end_of_turn = m.end()
            break
    regions = _regions(text)
    rank = {name: i for i, name in enumerate(REGION_ORDER)}
    labels = []
    for s in starts:
        if end_of_turn is not None and s >= end_of_turn:
            labels.append("past_end")
            continue
        best = None
        for a, b, name in regions:
            if a <= s < b and (best is None or rank[name] < rank[best]):
                best = name
        labels.append(best or "other")
    return labels


def tool_output_ngrams(
    prompt_ids: Sequence[int],
    prompt_pieces: Sequence[bytes],
    n: int = 8,
    skip_until: bytes | None = None,
) -> set[tuple[int, ...]]:
    """Every run of ``n`` prompt ids lying inside a tool output (tags excluded).

    Text up to the first occurrence of ``skip_until`` is ignored: a system prompt
    that shows the format with example tool outputs is not a tool output.
    """
    text = b"".join(prompt_pieces)
    starts = []
    pos = 0
    for p in prompt_pieces:
        starts.append(pos)
        pos += len(p)
    begin = 0
    if skip_until:
        at = text.find(skip_until)
        begin = at + len(skip_until) if at >= 0 else 0
    grams: set[tuple[int, ...]] = set()
    for m in _TOOL_OUTPUT.finditer(text, begin):
        a, b = m.start(1), m.end(1)
        # tokens that begin and end inside the content
        idx = [i for i, s in enumerate(starts) if s >= a and s + len(prompt_pieces[i]) <= b]
        run: list[int] = []
        for j, i in enumerate(idx):
            if j and i != idx[j - 1] + 1:
                run = []
            run.append(prompt_ids[i])
            if len(run) >= n:
                grams.add(tuple(run[-n:]))
    return grams


def copied_mask(output_ids: Sequence[int], ngrams: set[tuple[int, ...]], n: int = 8) -> list[bool]:
    """True for output positions covered by an ``n``-gram that occurs in a tool output.

    Coverage by matching ``n``-grams equals coverage by verbatim runs of length >= ``n``.
    """
    mask = [False] * len(output_ids)
    if not ngrams:
        return mask
    for i in range(len(output_ids) - n + 1):
        if tuple(output_ids[i : i + n]) in ngrams:
            for j in range(i, i + n):
                mask[j] = True
    return mask


def label_tokens(
    output_ids: Sequence[int],
    output_pieces: Sequence[bytes],
    *,
    prompt_ids: Sequence[int] = (),
    prompt_pieces: Sequence[bytes] = (),
    prefix_bytes: int = 256,
    n: int = 8,
    skip_until: bytes | None = b"<|im_end|>",
) -> tuple[list[str], list[bool]]:
    """(region of each output token, whether it is copied from a tool output in the prompt).

    ``skip_until`` defaults to the end of the first chat turn (the system prompt).
    """
    if len(output_ids) != len(output_pieces) or len(prompt_ids) != len(prompt_pieces):
        raise ValueError("ids and pieces differ in length")
    prefix = b"".join(prompt_pieces)[-prefix_bytes:] if prefix_bytes else b""
    regions = region_labels(prefix, output_pieces)
    grams = tool_output_ngrams(prompt_ids, prompt_pieces, n, skip_until)
    copied = copied_mask(output_ids, grams, n)
    return regions, copied


def final_labels(regions: Sequence[str], copied: Sequence[bool]) -> list[str]:
    """One label per token: ``past_end`` over ``copied`` over the region."""
    return [r if r == "past_end" else ("copied" if c else r) for r, c in zip(regions, copied)]


def segments(labels: Sequence[str]) -> list[dict]:
    """Run-length encoding of per-token labels as ``{"label", "start", "end"}``."""
    out: list[dict] = []
    for i, lab in enumerate(labels):
        if lab not in LABELS:
            raise ValueError(f"unknown label {lab!r}")
        if out and out[-1]["label"] == lab:
            out[-1]["end"] = i + 1
        else:
            out.append({"label": lab, "start": i, "end": i + 1})
    return out
