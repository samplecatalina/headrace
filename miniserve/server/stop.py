"""Stop strings, matched on the text a request has produced so far.

The engine stops on token ids; a stop string is text, and it can end in the
middle of a token, span several tokens, or be completed by a token whose text
was held back until a character was whole. So matching runs on the event loop
side, on the text increments of a request, one token at a time: the token whose
increment completes a stop string is the last token of the output, and the
server aborts the request in the engine there.

Text that might be the beginning of a stop string is held back until the next
increments decide (a streamed response cannot take text back). With
``include_stop_str_in_output`` nothing needs holding: everything before the end
of a match is part of the output anyway.

Matching keeps only a window of the text (the longest stop string minus one
character before the new increment), so each increment costs O(its length +
the longest stop string), whatever the length of the output.
"""

from __future__ import annotations


class StopMatcher:
    def __init__(self, stops: tuple[str, ...], include: bool):
        if not stops or not all(stops):
            raise ValueError("stop strings must be non-empty")
        self.stops = stops
        self.include = include
        self._longest = max(len(s) for s in stops)
        self._seen = 0  # characters received so far
        self._carry = ""  # the last (longest - 1) characters received
        self._pending = ""  # received, not emitted yet
        self.matched: str | None = None
        self.truncated_chars = 0  # characters received after the end of the match

    def feed(self, text: str) -> tuple[str, str | None]:
        """Take the text increment of one token; return (text to emit now, matched stop string or None)."""
        if self.matched is not None:
            raise RuntimeError("feed after a match")
        base = self._seen - len(self._carry)  # absolute position of the window's start
        window = self._carry + text
        best = None  # (end, -length, start, stop): the earliest end, the longest string on a tie
        for s in self.stops:
            i = window.find(s)
            if i >= 0:
                cand = (i + len(s), -len(s), i, s)
                if best is None or cand < best:
                    best = cand
        emitted_to = self._seen - len(self._pending)  # absolute end of what has been emitted
        self._seen += len(text)
        unemitted = self._pending + text
        if best is not None:
            end, _, start, s = best
            end_abs, start_abs = base + end, base + start
            cut = end_abs if self.include else start_abs
            self.matched = s
            self.truncated_chars = self._seen - end_abs
            self._pending = ""
            return unemitted[: max(0, cut - emitted_to)], s
        hold = 0 if self.include else self._held(unemitted)
        self._pending = unemitted[len(unemitted) - hold :]
        self._carry = (self._carry + text)[-(self._longest - 1) :] if self._longest > 1 else ""
        return unemitted[: len(unemitted) - hold], None

    def flush(self) -> str:
        """The request ended for another reason: release the held text."""
        out, self._pending = self._pending, ""
        return out

    def _held(self, text: str) -> int:
        """Length of the longest suffix of ``text`` that a stop string starts with."""
        for k in range(min(len(text), self._longest - 1), 0, -1):
            tail = text[-k:]
            if any(s.startswith(tail) for s in self.stops):
                return k
        return 0
