"""The merge-gate verdict and the open-file limit in the environment every sidecar records
(``bench/sidecar.py``)."""

from __future__ import annotations

from bench import sidecar


def test_gate_verdict_is_recorded(monkeypatch):
    monkeypatch.setenv("MINISERVE_GATE", "inconclusive")
    assert sidecar.build_environment()["gate"] == "inconclusive"


def test_gate_is_empty_when_no_gate_ran(monkeypatch):
    monkeypatch.delenv("MINISERVE_GATE", raising=False)
    assert sidecar.build_environment()["gate"] == ""


def test_open_files_limit_is_this_process_soft_limit():
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    assert sidecar.build_environment()["open_files_limit"] == soft
    lower = max(soft - 1, 1)
    resource.setrlimit(resource.RLIMIT_NOFILE, (lower, hard))
    try:
        assert sidecar.open_files_limit() == lower
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
