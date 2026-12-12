"""The chat workload beyond its 512 distinct questions (bench/offline.py ``chat_prompts``).

A workload scaled to a large pool asks for more chat requests than there are questions; every
prompt must still be distinct (identical prompts would share a cached prefix), and nothing a
smaller workload sees may change: the first 512 prompts and the random stream after them.
"""

from __future__ import annotations

import random

from bench.offline import chat_prompts


def test_beyond_the_questions_every_prompt_is_distinct_and_the_first_ones_unchanged():
    base, stop_base = chat_prompts("0.6B", 512, random.Random(7))
    more, stop_more = chat_prompts("0.6B", 1200, random.Random(7))
    assert len(more) == 1200
    assert more[:512] == base
    assert len({tuple(p) for p in more}) == 1200
    assert stop_more == stop_base


def test_the_random_stream_does_not_depend_on_the_count():
    small, large = random.Random(3), random.Random(3)
    chat_prompts("0.6B", 100, small)
    chat_prompts("0.6B", 900, large)
    assert small.random() == large.random()
