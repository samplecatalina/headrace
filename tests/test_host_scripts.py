"""Smoke tests of the host timing scripts (bench/host_breakdown.py, bench/radix_host.py).

Each script runs as a subprocess with small arguments (``engine`` mode patches
engine classes in place, so it must not run inside the test process) and must
write its JSON with the expected keys and positive timings.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]

HOST_KEYS = {
    "schedule", "ids_pos", "reserve", "slots", "graph_stage", "plan_pack", "plan_to_device",
    "launch_bookkeeping", "process_writeback",
}
SCALE_KEYS = {"prefix_len_us", "match_us", "match_lock_unlock_us", "evict_1_us", "insert_us"}


def _backend(name: str) -> str:
    if name.startswith("cpp"):
        pytest.importorskip("miniserve.cache._minicore")
    return name


def _run(module: str, *args: str, timeout: int = 120) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", module, *args], cwd=REPO, capture_output=True, text=True, timeout=timeout
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_host_breakdown(tmp_path, backend):
    out = tmp_path / "host.json"
    _run("bench.host_breakdown", "--batches", "4", "8", "--ctx", "64", "--steps", "20",
         "--block-backend", _backend(backend), "--json", str(out))
    data = json.loads(out.read_text())
    assert set(data) == {"4", "8"}
    expected = HOST_KEYS | ({"flashinfer_plan"} if torch.cuda.is_available() else set())
    for batch in data.values():
        assert set(batch) == expected | {"blocks_per_request"}
        assert batch["blocks_per_request"] > 0
        assert all(batch[k] > 0 for k in expected)


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_host_breakdown_micro(tmp_path, backend):
    out = tmp_path / "micro.json"
    _run("bench.host_breakdown", "--micro", "--block-backend", _backend(backend), "--json", str(out))
    data = json.loads(out.read_text())
    assert set(data) == {"backend", "per_pair_us", "loop_us"}
    assert data["backend"] == backend and data["per_pair_us"] > 0 and data["loop_us"] > 0


@pytest.mark.parametrize("backend", ["python", "cpp", "cpp-walk"])
def test_radix_host_scale(tmp_path, backend):
    out = tmp_path / "scale.json"
    _run("bench.radix_host", "scale", "--block-backend", _backend(backend), "--num-blocks", "1024",
         "--out", str(out))
    data = json.loads(out.read_text())
    assert set(data) == {"num_blocks", "tree", "shapes", "git_commit", "argv"}
    assert data["tree"] == backend and set(data["shapes"]) == {"unique", "chat", "fine"}
    for res in data["shapes"].values():
        assert res["nodes"] > 0 and res["cached_blocks"] > 0
        assert all(res[k] > 0 for k in SCALE_KEYS)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_radix_host_engine(tmp_path, qwen3_path, backend):
    out = tmp_path / "engine.json"
    _run("bench.radix_host", "engine", "--block-backend", _backend(backend), "--workloads", "m2_1_shared",
         "--policies", "cache", "--reps", "1", "--out", str(out), timeout=300)
    data = json.loads(out.read_text())
    assert set(data) == {"workloads", "git_commit", "argv"}
    (rep,) = data["workloads"]["m2_1_shared/cache"]["reps"]
    assert rep["steps"] > 0 and rep["engine_step_total_ms"] > 0 and rep["output_tok_s"] > 0
    assert rep["radix_share_of_step"] > 0 and rep["max_nodes"] > 0
    for op in ("engine.step", "scheduler.schedule", "kv.acquire", "kv.commit", "tree.match", "radix_total"):
        assert rep["ops"][op]["total_ms"] > 0, op
