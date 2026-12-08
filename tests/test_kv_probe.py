"""The KV pool probe (``bench/kv_probe.py``).

On the GPU: the full pool it reports for a small Qwen3-0.6B configuration is the one a
``ModelRunner`` built directly with the same arguments sizes, and its record has every field.
Without a GPU: the fallback taken when graph capture runs out of memory, driven by stand-in
builds, since a real out-of-memory capture cannot be arranged on demand.
"""

from __future__ import annotations

import gc
import json
from types import SimpleNamespace

import pytest
import torch

from bench import kv_probe

KEYS = {
    "kind", "model", "max_running", "max_prefill_tokens", "fused_ops", "spec_draft", "graph_max_bs",
    "attn_workspace_mb", "spec_gamma", "max_blocks", "tokens", "tokens_usable", "graph_bytes", "startup_ok", "attempts",
    "block_bytes", "free_bytes", "peak_activation_bytes",
}
SMALL = ["--model", "0.6B", "--max-running", "8", "--max-prefill-tokens", "512", "--cuda-graph-max-bs", "8"]


# --------------------------------------------------------------------------- GPU


@pytest.mark.gpu
@pytest.mark.slow
def test_full_pool_matches_model_runner(qwen3_path, tmp_path):
    from miniserve.engine.model_runner import ModelRunner
    from miniserve.model.qwen3 import Qwen3Config, Qwen3ForCausalLM
    from miniserve.model.weights import load_config, load_weights

    model = Qwen3ForCausalLM(Qwen3Config.from_dict(load_config(qwen3_path)), load_weights(qwen3_path))
    args = kv_probe.parse_args([*SMALL, "--out", str(tmp_path / "p_full.json")])
    # A first probe loads the kernels and library workspaces the builds below use. They take
    # device memory outside PyTorch's allocator, which the free memory a pool is sized from
    # would count before the first build of the process and not before the second.
    kv_probe.probe(args, model, None)

    runner = ModelRunner(model, max_prefill_tokens=512, max_running=8, cuda_graph_max_bs=8)
    expected = runner.kv_profile["max_blocks"]
    del runner
    gc.collect()
    torch.cuda.empty_cache()

    rec = kv_probe.probe(args, model, None)
    assert set(rec) == KEYS
    # The pool follows free memory at the moment of profiling, which moves by a few blocks between
    # builds in one process (allocator and library workspaces); M9 saw 37 blocks between processes.
    assert abs(rec["max_blocks"] - expected) <= max(16, expected // 200)
    assert rec["tokens"] == rec["max_blocks"] * 16 == rec["tokens_usable"]
    assert rec["startup_ok"] is True
    assert rec["attempts"] == [{"kv_pool_tokens": None, "ok": True, "error": None}]
    assert rec["kind"] == "p_full" and rec["model"] == "0.6B" and rec["spec_draft"] is None
    assert rec["max_running"] == 8 and rec["max_prefill_tokens"] == 512 and rec["graph_max_bs"] == 8
    assert rec["fused_ops"] is False
    # left at their defaults: recorded as null, as the calibration registry writes '-'
    assert rec["attn_workspace_mb"] is None and rec["spec_gamma"] is None
    assert isinstance(rec["graph_bytes"], int) and rec["graph_bytes"] > 0
    assert rec["block_bytes"] > 0 and rec["free_bytes"] > 0 and rec["peak_activation_bytes"] > 0

    kv_probe.write_record(rec, args.out)
    with open(args.out) as f:
        assert json.load(f) == rec

    del model
    gc.collect()
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------- fallback, no GPU


def _engine(max_blocks: int, graph_bytes: int | None = None):
    """A stand-in for a built engine: what the probe reads off one."""
    prof = dict(max_blocks=max_blocks, block_bytes=1_835_008, free_bytes=7 << 30, peak_activation_bytes=1 << 28)
    if graph_bytes is not None:
        prof["graph_bytes"] = graph_bytes
    return SimpleNamespace(runner=SimpleNamespace(kv_profile=prof, allocator=SimpleNamespace(block_size=16)))


def _probe(monkeypatch, outcomes: dict, fractions: str = "0.95,0.9"):
    """Run the probe with every build replaced by ``outcomes[(kv_pool_tokens, cuda_graph)]``
    (an engine stand-in, or an exception to raise); returns the record and the builds made."""
    calls = []

    def construct(model, draft, args, kv_pool_tokens, cuda_graph):
        calls.append((kv_pool_tokens, cuda_graph))
        out = outcomes[(kv_pool_tokens, cuda_graph)]
        if isinstance(out, BaseException):
            raise out
        return out

    monkeypatch.setattr(kv_probe, "_construct", construct)
    monkeypatch.setattr(kv_probe, "_release", lambda after_failure=False: None)
    args = kv_probe.parse_args([*SMALL, "--fractions", fractions, "--out", "unused.json"])
    return kv_probe.probe(args, None, None), calls


def _oom() -> torch.cuda.OutOfMemoryError:
    return torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB.")


def test_fallback_finds_the_first_pool_that_starts(monkeypatch):
    p95, p90 = kv_probe.floor_blocks(int(0.95 * 1000 * 16)), kv_probe.floor_blocks(int(0.9 * 1000 * 16))
    rec, calls = _probe(monkeypatch, {
        (None, True): _oom(),
        (None, False): _engine(1000),
        (p95, True): RuntimeError("CUDA error: out of memory"),
        (p90, True): _engine(1000, graph_bytes=123),
    })
    assert calls == [(None, True), (None, False), (p95, True), (p90, True)]
    assert set(rec) == KEYS
    assert rec["max_blocks"] == 1000 and rec["tokens"] == 16_000
    assert rec["tokens_usable"] == p90 and rec["tokens_usable"] % 16 == 0
    assert rec["graph_bytes"] == 123 and rec["startup_ok"] is True
    assert [(a["kv_pool_tokens"], a["ok"]) for a in rec["attempts"]] == [(None, False), (p95, False), (p90, True)]
    assert rec["attempts"][0]["error"].startswith("OutOfMemoryError: CUDA out of memory")
    assert rec["attempts"][1]["error"] == "RuntimeError: CUDA error: out of memory"
    assert rec["attempts"][2]["error"] is None


def test_fallback_records_a_configuration_that_never_starts(monkeypatch):
    p95, p90 = kv_probe.floor_blocks(int(0.95 * 1000 * 16)), kv_probe.floor_blocks(int(0.9 * 1000 * 16))
    rec, _ = _probe(monkeypatch, {(None, True): _oom(), (None, False): _engine(1000), (p95, True): _oom(),
                                  (p90, True): _oom()})
    assert rec["max_blocks"] == 1000 and rec["tokens"] == 16_000
    assert rec["tokens_usable"] is None and rec["graph_bytes"] is None and rec["startup_ok"] is False
    assert [a["ok"] for a in rec["attempts"]] == [False, False, False]


def test_workspace_and_gamma_are_recorded_as_given(monkeypatch):
    monkeypatch.setattr(kv_probe, "_construct", lambda model, draft, args, kv_pool_tokens, cuda_graph: _engine(1000, 1))
    monkeypatch.setattr(kv_probe, "_release", lambda after_failure=False: None)
    given = kv_probe.parse_args([*SMALL, "--attn-workspace-mb", "512", "--spec-gamma", "6", "--out", "unused.json"])
    rec = kv_probe.probe(given, None, None)
    assert rec["attn_workspace_mb"] == 512 and rec["spec_gamma"] == 6
    left_out = kv_probe.probe(kv_probe.parse_args([*SMALL, "--out", "unused.json"]), None, None)
    assert left_out["attn_workspace_mb"] is None and left_out["spec_gamma"] is None


def test_other_errors_are_not_taken_for_a_full_gpu(monkeypatch):
    with pytest.raises(ValueError):
        _probe(monkeypatch, {(None, True): ValueError("kv_pool_tokens does not fit")})
    with pytest.raises(RuntimeError, match="illegal memory access"):
        _probe(monkeypatch, {(None, True): RuntimeError("CUDA error: an illegal memory access was encountered")})


def test_oom_message_follows_the_exception_chain():
    assert kv_probe.oom_message(RuntimeError("CUBLAS_STATUS_EXECUTION_FAILED")) is None
    try:
        try:
            raise _oom()
        except RuntimeError:
            raise RuntimeError("operation failed due to a previous error during capture")
    except RuntimeError as e:
        assert kv_probe.oom_message(e).startswith("OutOfMemoryError: CUDA out of memory")
