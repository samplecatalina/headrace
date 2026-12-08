"""The merge-gate verdict in the environment every sidecar records (``bench/sidecar.py``)."""

from __future__ import annotations

from bench import sidecar


def test_gate_verdict_is_recorded(monkeypatch):
    monkeypatch.setenv("MINISERVE_GATE", "inconclusive")
    assert sidecar.build_environment()["gate"] == "inconclusive"


def test_gate_is_empty_when_no_gate_ran(monkeypatch):
    monkeypatch.delenv("MINISERVE_GATE", raising=False)
    assert sidecar.build_environment()["gate"] == ""
