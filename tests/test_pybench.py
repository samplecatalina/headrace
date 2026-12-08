"""The interpreter micro-benchmark: kernels, facts, alternation and the fixed verdict thresholds.

The verdict is only worth something if its thresholds cannot move after the numbers are seen and
if a noisy measurement refuses to give one; both are checked here with synthetic numbers. The
measurement paths run at a tiny scale, so these tests say nothing about speed.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from bench import pybench

PYBENCH = Path(pybench.__file__).resolve()
TINY = 0.002


def test_run_yields_every_kernel_and_the_facts():
    result = pybench.measure(rounds=2, scale=TINY)
    assert set(result["kernels"]) == set(pybench.KERNEL_NAMES)
    for name, _, count in pybench.KERNELS:
        kernel = result["kernels"][name]
        assert kernel["iterations"] == max(1, round(count * TINY))
        assert kernel["ns_per_iter"] > 0 and len(kernel["pass_s"]) == 2
        assert isinstance(kernel["checksum"], int)
    facts = result["interpreter"]
    assert set(pybench.FACT_KEYS) <= set(facts)
    assert set(pybench.CONFIG_VARS) == set(facts["sysconfig"])
    assert facts["executable"] == sys.executable


def test_checksums_are_deterministic():
    first = {name: fn(1000) for name, fn, _ in pybench.KERNELS}
    second = {name: fn(1000) for name, fn, _ in pybench.KERNELS}
    assert first == second
    assert len(set(first.values())) == len(first)  # no kernel collapses to a trivial value


def test_run_as_an_isolated_script():
    done = subprocess.run([sys.executable, "-I", str(PYBENCH), "run", "--rounds", "1", "--scale", str(TINY)],
                          capture_output=True, text=True, cwd="/")
    assert done.returncode == 0, done.stderr
    assert set(json.loads(done.stdout)["kernels"]) == set(pybench.KERNEL_NAMES)


@pytest.mark.parametrize("ratio, max_range, expected", [
    (1.60, 0.01, "interpreter"),
    (1.40, 0.01, "interpreter"),  # the boundary belongs to the upper band
    (1.39, 0.01, "both"),
    (1.16, 0.05, "both"),  # a range of exactly 5% is still readable
    (1.15, 0.01, "not_interpreter"),
    (0.90, 0.00, "not_interpreter"),
    (1.60, 0.051, "noisy"),
    (1.00, 0.20, "noisy"),
])
def test_verdict_thresholds(ratio, max_range, expected):
    assert pybench.verdict(ratio, max_range) == expected


def synthetic(medians: dict[str, dict[str, float]], ranges: dict[str, float]) -> dict:
    return {"kernels": {label: {k: {"median": m, "range": ranges.get(label, 0.0)} for k, m in per.items()}
                        for label, per in medians.items()}}


def test_judge_uses_the_geometric_mean_and_both_sides_ranges():
    medians = {"U": {"a": 100.0, "b": 200.0}, "P": {"a": 200.0, "b": 200.0}}  # ratios 2.0 and 1.0
    assert pybench.geomean_ratio(medians, "P", "U") == pytest.approx(2 ** 0.5)
    clean = pybench.judge(synthetic(medians, {}), "P", "U")
    assert clean["ratio"] == pytest.approx(1.4142, abs=1e-4) and clean["verdict"] == "interpreter"
    noisy_den = pybench.judge(synthetic(medians, {"U": 0.08}), "P", "U")
    assert noisy_den["verdict"] == "noisy" and noisy_den["max_range"] == pytest.approx(0.08)
    other_label = synthetic({**medians, "Q": {"a": 1.0, "b": 1.0}}, {"Q": 0.5})
    assert pybench.judge(other_label, "P", "U")["verdict"] == "interpreter"  # a third label's noise does not count


def test_compare_alternates_and_agrees(tmp_path):
    out = tmp_path / "cmp.json"
    code = pybench.main(["compare", "--interp", f"A={sys.executable}", "--interp", f"B={sys.executable}",
                         "--rounds", "2", "--scale", "0.02", "--judge", "B/A", "--out", str(out)])
    assert code == 0
    result = json.loads(out.read_text())
    assert result["order"] == [["A", "B"], ["B", "A"]]
    assert result["checksums_agree"] is True
    assert set(result["kernels"]) == {"A", "B"}
    for label in ("A", "B"):
        for name in pybench.KERNEL_NAMES:
            kernel = result["kernels"][label][name]
            assert len(kernel["ns_per_iter"]) == 2 and kernel["median"] > 0 and kernel["range"] >= 0
    assert 0.67 < result["ratios"]["B/A"] < 1.5  # the same interpreter twice
    assert set(result["interpreters"]["A"]) >= set(pybench.FACT_KEYS)
    assert set(result["host"]) == set(pybench.HOST_KEYS)
    assert result["judge"]["num"] == "B" and result["judge"]["verdict"] in {"noisy", "not_interpreter", "both",
                                                                            "interpreter"}


def test_compare_flags_disagreeing_checksums():
    def fake(path: str, scale: float) -> dict:
        kernels = {k: {"ns_per_iter": 10.0, "checksum": 1, "iterations": 1} for k in pybench.KERNEL_NAMES}
        if path == "odd":
            kernels["dict_churn"]["checksum"] = 2
        return {"kernels": kernels, "interpreter": {"executable": path}}

    result = pybench.compare([("A", "even"), ("B", "odd")], rounds=3, runner=fake)
    assert result["checksums_agree"] is False
    assert result["order"] == [["A", "B"], ["B", "A"], ["A", "B"]]
    assert result["ratios"]["B/A"] == pytest.approx(1.0)
