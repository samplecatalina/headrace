"""KV block counting for the memory-traffic diagnostics: standard library only, no torch.

Two diagnostics infer where decode attention reads its KV from timing alone, without hardware
counters, and both need the same bookkeeping, kept here so that it can be tested without a GPU:

* ``bench/decode_sharing.py`` compares a layout whose sequences share prefix blocks with an
  unshared layout of the same number of distinct bytes (``distinct-dedup``). How many sequences
  that unshared layout needs is :func:`dedup_num_seqs`.
* ``bench/offline.py --step-kv-log`` writes, for every batch with decode rows, the KV the
  attention kernel reads logically (the sum of the rows' lengths) and the distinct physical
  blocks behind it (the union of the rows' block tables) -- :class:`StepKvLog`. A regression of
  per-step attention time (``bench/nsys_window.py --per-step``) on either count shows which of the
  two the time follows; that is an inference from timing, not a measurement of cache traffic.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable
from typing import Any


# --------------------------------------------------------------------------- decode_sharing layouts


def shared_unique_blocks(num_seqs: int, seq_blocks: int, prefix_blocks: int, groups: int) -> int:
    """Distinct blocks of the ``shared`` layout: ``groups`` prefixes of ``prefix_blocks`` (no more
    groups than sequences are ever formed), plus every sequence's own ``seq_blocks - prefix_blocks``."""
    if not 0 <= prefix_blocks <= seq_blocks or num_seqs < 1 or groups < 1:
        raise ValueError(f"bad layout: {num_seqs} sequences of {seq_blocks} blocks, prefix {prefix_blocks}, "
                         f"{groups} groups")
    return min(groups, num_seqs) * prefix_blocks + num_seqs * (seq_blocks - prefix_blocks)


def dedup_num_seqs(num_seqs: int, seq_blocks: int, prefix_blocks: int, groups: int) -> int:
    """Sequences of ``seq_blocks`` blocks each, none shared, whose distinct blocks come nearest to
    the ``shared`` layout's at the same arguments (rounded half up; at least one). Equal only when
    the shared layout's count is a multiple of ``seq_blocks``; callers report both counts."""
    unique = shared_unique_blocks(num_seqs, seq_blocks, prefix_blocks, groups)
    return max(1, (2 * unique + seq_blocks) // (2 * seq_blocks))


# --------------------------------------------------------------------------- per-step KV counts


def decode_kv_counts(tables: Iterable[Any], block_size: int) -> dict[str, int]:
    """Counts over the block tables of one batch's decode rows (objects with ``num_tokens`` and
    ``blocks``, as ``miniserve.cache.block_table.BlockTable`` and its C++ twin have).

    ``logical_kv_tokens``: the sum of the rows' lengths -- what the attention kernel reads if
    nothing is shared. ``distinct_blocks``: the size of the union of their blocks; a block that
    several rows share (a cached prefix) counts once. ``distinct_kv_tokens``: that times the
    block size (whole blocks, so it can exceed the logical count by the rows' unfilled tails)."""
    rows = logical = 0
    distinct: set[int] = set()
    for t in tables:
        rows += 1
        logical += t.num_tokens
        distinct.update(t.blocks)
    return dict(decode_rows=rows, logical_kv_tokens=logical, distinct_blocks=len(distinct),
                distinct_kv_tokens=len(distinct) * block_size)


class StepKvLog:
    """One row per launched batch that has decode rows, recorded while an engine runs.

    :meth:`install` wraps the engine's ``step`` on the instance (to number the steps) and sets its
    ``logits_hook``, which the engine calls for every batch it launches, after the batch's KV has
    been reserved and before sampling. Counting at launch, not at return, matters with overlap
    scheduling: ``step()`` then returns the batch launched one step earlier, while the GPU work a
    profiler attributes to a step's host range is that of the batch launched in it. Steps are
    numbered from 0 at :meth:`install`, so with the hook installed right where the profiled range
    opens, ``step`` here is the index of the step range in that capture.

    Read-only: the wrapper calls the engine's method unchanged and the hook only reads block
    tables, so the engine's outputs are the same with and without it (it adds host time per step).
    The caller sets ``run``, ``arm`` and ``policy`` before each run; ``rows`` collects the output.
    """

    FIELDS = ("run_id", "run", "arm", "schedule_policy", "step", "phase", "rows", "decode_rows",
              "logical_kv_tokens", "distinct_blocks", "distinct_kv_tokens")

    def __init__(self, block_size: int, run_id: str = ""):
        self.block_size = block_size
        self.run_id = run_id
        self.run: int | None = None
        self.arm = ""
        self.policy = ""
        self.step = -1  # index of the step in progress
        self.rows: list[dict] = []

    def record(self, batch) -> None:
        nd = batch.num_decode
        if not nd:
            return
        counts = decode_kv_counts((r.cache for r in batch.requests[:nd]), self.block_size)
        self.rows.append(dict(run_id=self.run_id, run=self.run, arm=self.arm, schedule_policy=self.policy,
                              step=self.step, phase=batch.phase.value, rows=len(batch.requests), **counts))

    def install(self, eng) -> Callable[[], None]:
        """Start counting on ``eng``; returns the function that stops it and restores the engine."""
        step = eng.step
        previous = eng.logits_hook

        @functools.wraps(step)
        def counted_step(*args, **kwargs):
            self.step += 1
            return step(*args, **kwargs)

        def hook(batch, logits):
            if previous is not None:
                previous(batch, logits)
            self.record(batch)

        eng.step = counted_step
        eng.logits_hook = hook

        def remove() -> None:
            del eng.step  # the instance attribute goes; the class method shows again
            eng.logits_hook = previous

        return remove
