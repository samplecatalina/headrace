"""The subset of the OpenAI API the server accepts, and its mapping to engine sampling parameters.

Defaults follow OpenAI, not the engine: ``temperature`` defaults to 1.0 (the
engine's ``SamplingParams`` defaults to 0, greedy), ``max_tokens`` defaults to
16 for completions and to the rest of the context for chat completions.
Parameters the engine does not implement are rejected rather than silently
ignored, since ignoring them would return output the client did not ask for.

Stop strings are matched on the text, not by the engine: generation ends at
the token that completes the first one. ``include_stop_str_in_output`` (vLLM)
keeps the matched string in the returned text; by default it is cut off, as in
the OpenAI API.

Extensions shared with vLLM and SGLang: ``ignore_eos`` (generate exactly
``max_tokens`` tokens, as benchmarks with fixed output lengths need),
``chat_template_kwargs`` (e.g. ``{"enable_thinking": false}`` for Qwen3),
``include_stop_str_in_output`` and ``top_k`` (0 or -1: no limit). Sampling
parameters a client leaves out take the OpenAI defaults, or, if the server is
started with the model's defaults, the model's ``generation_config.json``.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from miniserve.engine.request import SamplingParams


class ProtocolError(ValueError):
    """A request the server cannot serve as asked; answered with HTTP 400."""


MAX_STOP_STRINGS = 16
MAX_STOP_CHARS = 512
# Defaults of sampling parameters a request leaves out (OpenAI's).
OPENAI_SAMPLING_DEFAULTS = {"temperature": 1.0, "top_p": 1.0, "top_k": 0}


class StreamOptions(BaseModel):
    include_usage: bool = False


class _GenerationRequest(BaseModel):
    model: str | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None
    top_k: int | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    ignore_eos: bool = False
    stop: str | list[str] | None = None
    include_stop_str_in_output: bool = False
    # Accepted only at their no-op values.
    n: int | None = None
    repetition_penalty: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    logprobs: bool | int | None = None


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[dict] | None = None

    def text(self) -> str:
        if self.content is None or isinstance(self.content, str):
            return self.content or ""
        parts = []
        for part in self.content:
            if part.get("type") != "text":
                raise ProtocolError(f"unsupported content part type {part.get('type')!r}")
            parts.append(part.get("text", ""))
        return "".join(parts)


class ChatCompletionRequest(_GenerationRequest):
    messages: list[ChatMessage]
    max_completion_tokens: int | None = None  # newer name of max_tokens
    chat_template_kwargs: dict | None = None
    top_logprobs: int | None = None

    def chat(self) -> list[dict]:
        return [{"role": m.role, "content": m.text()} for m in self.messages]

    def requested_max_tokens(self) -> int | None:
        if self.max_tokens is not None and self.max_completion_tokens is not None:
            raise ProtocolError("give max_tokens or max_completion_tokens, not both")
        return self.max_completion_tokens if self.max_completion_tokens is not None else self.max_tokens


class CompletionRequest(_GenerationRequest):
    prompt: str | list[int]

    def requested_max_tokens(self) -> int | None:
        return 16 if self.max_tokens is None else self.max_tokens  # the OpenAI default for completions


def check_supported(req: _GenerationRequest) -> None:
    unsupported = []
    if req.n not in (None, 1):
        unsupported.append("n > 1")
    if req.repetition_penalty not in (None, 1):
        unsupported.append("repetition_penalty")
    if req.presence_penalty not in (None, 0):
        unsupported.append("presence_penalty")
    if req.frequency_penalty not in (None, 0):
        unsupported.append("frequency_penalty")
    if req.logprobs not in (None, False, 0) or getattr(req, "top_logprobs", None) not in (None, 0):
        unsupported.append("logprobs")
    if unsupported:
        raise ProtocolError(f"not supported: {', '.join(unsupported)}")


def stop_strings(req: _GenerationRequest) -> tuple[str, ...]:
    """The request's stop strings: empty ones dropped, duplicates removed, order kept."""
    stop = [req.stop] if isinstance(req.stop, str) else list(req.stop or [])
    out = tuple(dict.fromkeys(s for s in stop if s))
    if len(out) > MAX_STOP_STRINGS:
        raise ProtocolError(f"at most {MAX_STOP_STRINGS} stop strings, got {len(out)}")
    if any(len(s) > MAX_STOP_CHARS for s in out):
        raise ProtocolError(f"a stop string may have at most {MAX_STOP_CHARS} characters")
    return out


def sampling_params(
    req: ChatCompletionRequest | CompletionRequest,
    num_prompt_tokens: int,
    context_len: int,
    stop_token_ids: frozenset[int],
    defaults: dict | None = None,
) -> SamplingParams:
    """Engine parameters of a request whose prompt is ``num_prompt_tokens`` long.

    ``context_len`` bounds prompt + output: the smaller of the model's context
    and the KV pool, so an accepted request always fits the pool on its own.
    ``defaults``: temperature / top_p / top_k for parameters the request leaves
    out (OpenAI's when None).
    """
    d = OPENAI_SAMPLING_DEFAULTS | (defaults or {})
    check_supported(req)
    if num_prompt_tokens == 0:
        raise ProtocolError("empty prompt")
    room = context_len - num_prompt_tokens
    if room < 1:
        raise ProtocolError(f"prompt of {num_prompt_tokens} tokens leaves no room in a context of {context_len}")
    max_tokens = req.requested_max_tokens()
    if max_tokens is None:
        max_tokens = room
    elif max_tokens < 1:
        raise ProtocolError(f"max_tokens must be >= 1, got {max_tokens}")
    elif max_tokens > room:
        raise ProtocolError(
            f"prompt ({num_prompt_tokens} tokens) + max_tokens ({max_tokens}) exceeds the context of {context_len}"
        )
    top_k = d["top_k"] if req.top_k is None else req.top_k
    if top_k < -1:
        raise ProtocolError(f"top_k must be >= 1, or 0 / -1 for no limit, got {top_k}")
    try:
        return SamplingParams(
            max_new_tokens=max_tokens,
            stop_token_ids=frozenset() if req.ignore_eos else stop_token_ids,
            temperature=d["temperature"] if req.temperature is None else req.temperature,
            top_p=d["top_p"] if req.top_p is None else req.top_p,
            seed=None if req.seed is None else req.seed & 0xFFFFFFFF,  # OpenAI seeds are any integer
            top_k=max(top_k, 0),
        )
    except ValueError as e:
        raise ProtocolError(str(e)) from None
