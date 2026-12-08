"""The pre-merge gate: the rules that decide pass from fail.

The gate's value is that it says no. These cover the cases where it has to,
without a GPU: a drop past the threshold, a gain large enough that the
reference is the stale side, a session too unsteady to judge, and the order
and checkout that make the comparison fair in the first place. For the H800
caliber also: the choice by device, the refusal without a named reference,
arm subsets, a current side from its own checkout, and the record's fields.
"""

from __future__ import annotations

import subprocess

import pytest

from bench import gate


def process(tok_s: float, runs=None) -> dict:
    runs = runs or [tok_s, tok_s, tok_s]
    return {"tok_s": tok_s, "runs": runs, "spread": 0.0, "commit": "0123456789ab",
            "args": gate.ARMS["unique"]}


def sides(ref: float, cur: float, ref_second: float | None = None) -> dict:
    """Two reference processes around two current ones, as ORDER runs them."""
    second = ref if ref_second is None else ref_second
    return {"reference": [process(ref), process(second)], "current": [process(cur), process(cur)]}


def test_a_small_drop_passes():
    verdict, line = gate.judge("unique", sides(3500.0, 3400.0))
    assert verdict == "pass" and "ok" in line


def test_a_drop_past_the_threshold_fails():
    # 5% is the threshold, so just past it must fail.
    verdict, line = gate.judge("unique", sides(3500.0, 3500.0 * 0.949))
    assert verdict == "fail" and "REGRESSED" in line


def test_the_threshold_itself_is_not_a_failure():
    verdict, _ = gate.judge("unique", sides(3500.0, 3500.0 * 0.951))
    assert verdict == "pass"


def test_a_large_gain_fails_so_the_reference_gets_refreshed():
    verdict, line = gate.judge("unique", sides(3500.0, 3500.0 * 1.2))
    assert verdict == "fail" and "--update" in line


def test_a_session_that_moves_more_than_half_the_threshold_is_inconclusive():
    # The two reference processes disagree by 3%: a 5% verdict has no margin
    # left, whichever way the current commit lands.
    verdict, line = gate.judge("unique", sides(3500.0, 3300.0, ref_second=3500.0 * 0.97))
    assert verdict == "inconclusive" and "INCONCLUSIVE" in line


def test_the_verdict_uses_every_run_of_each_side():
    # Medians over all runs, not over the per-process medians: one process
    # with an outlier run does not decide it.
    s = {"reference": [process(3500.0, [3490.0, 3500.0, 3510.0]), process(3500.0, [3495.0, 3500.0, 3505.0])],
         "current": [process(3300.0, [3300.0, 3310.0, 3320.0]), process(3310.0, [3290.0, 3310.0, 3330.0])]}
    verdict, line = gate.judge("unique", s)
    assert verdict == "fail" and "3310.0 vs 3500.0" in line


def test_drift_against_the_recorded_number_is_reported_not_judged():
    # The reference reads 4% below what was recorded on another day; the
    # current commit matches the reference, so the verdict is pass.
    verdict, line = gate.judge("unique", sides(3360.0, 3360.0), recorded={"tok_s": 3500.0})
    assert verdict == "pass" and "recorded 3500.0: -4.0%" in line


def test_the_reference_brackets_the_current_commit():
    calls = []

    def fake(arm, out_dir, extra, tree=None):
        calls.append("reference" if tree else "current")
        return process(3500.0)

    got = gate.run_abba("unique", "/tmp/x", [], "/tmp/ref", run=fake)
    assert calls == ["reference", "current", "current", "reference"]
    assert len(got["reference"]) == 2 and len(got["current"]) == 2


def test_the_reference_runs_from_its_own_checkout(monkeypatch, tmp_path):
    seen = {}

    def fake_run(argv, cwd=None, env=None, **kw):
        seen.update(cwd=cwd, pythonpath=(env or {}).get("PYTHONPATH"))
        out = argv[argv.index("--results-dir") + 1]
        (tmp_path / "gate_unique.csv").write_text("output_tok_s,git_commit\n3500.0,abc\n")
        assert out == str(tmp_path)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(gate.subprocess, "run", fake_run)
    m = gate.measure("unique", str(tmp_path), [], tree="/tmp/ref")
    assert seen == {"cwd": "/tmp/ref", "pythonpath": "/tmp/ref"}
    assert m["tok_s"] == 3500.0 and m["commit"] == "abc"


def test_the_checkout_is_removed_even_when_the_measurement_fails(monkeypatch):
    commands = []

    def fake_run(argv, **kw):
        commands.append(argv[:3])
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(gate.subprocess, "run", fake_run)
    monkeypatch.setattr(gate, "resolve_commit", lambda revision: revision)
    with pytest.raises(SystemExit):
        with gate.checkout("abc123", "/tmp/ref"):
            raise SystemExit("the arm did not complete")
    assert commands == [["git", "worktree", "add"], ["git", "worktree", "remove"]]


def test_both_arms_are_measured():
    # One arm cannot see a prefix-cache regression, the other cannot see a
    # decode regression as clearly; the gate is only as wide as this dict.
    assert set(gate.ARMS) == {"unique", "shared"}
    assert "--workload" in gate.ARMS["shared"]
    assert gate.ARMS["shared"][gate.ARMS["shared"].index("--workload") + 1] == "shared"


def test_the_caliber_is_fixed_not_taken_from_the_command_line():
    import inspect

    src = inspect.getsource(gate.main)
    for flag in ("--workload", "--rounds", "--groups", "--output-len", "--prefix-len"):
        assert f'"{flag}"' not in src, f"{flag} must not be settable on the gate"


def test_uncommitted_changes_are_refused_before_anything_runs(monkeypatch, tmp_path):
    import json

    base = {"device": "dev", "tolerance": gate.TOLERANCE, "reference_commit": "abc",
            "arms": {arm: process(3500.0) | {"args": gate.ARMS[arm]} for arm in gate.ARMS}}
    path = tmp_path / "gate_baseline.json"
    path.write_text(json.dumps(base))

    class Profile:
        results_dir = str(tmp_path)

    monkeypatch.setattr(gate.sidecar, "device_profile", lambda: ("dev", Profile()))
    monkeypatch.setattr(gate, "uncommitted", lambda: True)
    monkeypatch.setattr(gate, "checkout", lambda *a: pytest.fail("nothing may run on dirty code"))
    monkeypatch.setattr(gate.sys, "argv", ["gate"])
    assert gate.main() == 2


# ---------------------------------------------------------------------------- the H800 caliber


class H800:
    results_dir = "results/h800"


def h800_main(monkeypatch, tmp_path, argv, measured=None, checkouts=None, dirty=False):
    """main() under the H800 caliber with every process and checkout replaced by a stub.

    ``measured`` collects (arm, tree, args) per process; ``checkouts`` (commit, dest) per worktree;
    ``dirty``: what the working tree's check says."""
    import contextlib

    measured = [] if measured is None else measured
    checkouts = [] if checkouts is None else checkouts

    @contextlib.contextmanager
    def fake_checkout(commit, dest):
        checkouts.append((commit, dest))
        yield dest

    def fake_measure(arm, out_dir, extra, tree=None, arms=None):
        measured.append((arm, tree, arms[arm]))
        return process(3500.0) | {"args": arms[arm]}

    monkeypatch.setattr(gate.sidecar, "device_profile", lambda: ("NVIDIA H800 PCIe", H800()))
    monkeypatch.setattr(gate, "resolve_commit", lambda revision: {"HEAD": "f" * 40}.get(revision, revision))
    monkeypatch.setattr(gate, "uncommitted", lambda: dirty)
    monkeypatch.setattr(gate, "checkout", fake_checkout)
    monkeypatch.setattr(gate, "measure", fake_measure)
    monkeypatch.setattr(gate.sys, "argv", ["gate", *argv])
    return gate.main()


def test_the_caliber_follows_the_device():
    from bench import sidecar

    for name, profile in sidecar.DEVICES.items():
        want = "h800" if "H800" in name else "rtx4060"
        assert gate.caliber_of(profile) == want, name
    assert gate.CALIBERS["rtx4060"] is gate.ARMS
    assert set(gate.CALIBERS["h800"]) == {"h800_06b_unique", "h800_06b_shared", "h800_8b_fused"}


def test_the_h800_arms_are_fixed():
    # The three paths: host and scheduling, the radix path, the fused GPU path; pinned pools.
    arms = gate.H800_ARMS

    def value(arm, flag):
        return arms[arm][arms[arm].index(flag) + 1]

    assert value("h800_06b_unique", "--workload") == "unique"
    assert value("h800_06b_shared", "--workload") == "shared"
    assert value("h800_06b_shared", "--prefix-len") == "512"
    assert "--fused-ops" in arms["h800_8b_fused"] and value("h800_8b_fused", "--model") == "8B"
    assert [value(a, "--kv-pool-tokens") for a in arms] == ["335000", "335000", "200000"]
    assert all(value(a, "--rounds") == "3" for a in arms)


def test_the_h800_caliber_refuses_to_run_without_a_reference(monkeypatch, tmp_path):
    def nothing(*a, **k):
        pytest.fail("nothing may run without a reference")

    monkeypatch.setattr(gate.sidecar, "device_profile", lambda: ("NVIDIA H800 PCIe", H800()))
    monkeypatch.setattr(gate, "checkout", nothing)
    monkeypatch.setattr(gate, "measure", nothing)
    monkeypatch.setattr(gate.sys, "argv", ["gate"])
    assert gate.main() == 2
    # nor with the laptop's baseline file
    monkeypatch.setattr(gate.sys, "argv", ["gate", "--reference", "abc", "--update"])
    assert gate.main() == 2


def test_the_laptop_caliber_refuses_the_h800_options(monkeypatch, tmp_path):
    class Laptop:
        results_dir = str(tmp_path)

    monkeypatch.setattr(gate.sidecar, "device_profile", lambda: ("dev", Laptop()))
    monkeypatch.setattr(gate, "checkout", lambda *a: pytest.fail("nothing may run"))
    for extra in (["--reference", "abc"], ["--arms", "unique"], ["--record", "x.json"], ["--shrink", "16"]):
        monkeypatch.setattr(gate.sys, "argv", ["gate", *extra])
        assert gate.main() == 2, extra


def test_the_h800_caliber_runs_every_arm_against_the_named_reference(monkeypatch, tmp_path):
    measured, checkouts = [], []
    assert h800_main(monkeypatch, tmp_path, ["--reference", "e7efe4d"], measured, checkouts) == 0
    assert [c for c, _ in checkouts] == ["e7efe4d"]
    assert [m[0] for m in measured] == [a for a in gate.H800_ARMS for _ in gate.ORDER]
    # the reference from its checkout, the current side from the working tree
    ref_tree = checkouts[0][1]
    assert [m[1] for m in measured[:4]] == [ref_tree, None, None, ref_tree]


def test_only_the_named_arms_run(monkeypatch, tmp_path):
    measured = []
    assert h800_main(monkeypatch, tmp_path, ["--reference", "abc", "--arms", "h800_8b_fused"], measured) == 0
    assert {m[0] for m in measured} == {"h800_8b_fused"} and len(measured) == len(gate.ORDER)
    measured.clear()
    argv = ["--reference", "abc", "--arms", "h800_06b_shared,h800_06b_unique"]
    assert h800_main(monkeypatch, tmp_path, argv, measured) == 0
    assert [m[0] for m in measured[::4]] == ["h800_06b_unique", "h800_06b_shared"]   # the caliber's order
    assert h800_main(monkeypatch, tmp_path, ["--reference", "abc", "--arms", "unique"]) == 2


def test_the_current_side_runs_from_its_own_worktree(monkeypatch, tmp_path):
    measured, checkouts = [], []
    argv = ["--reference", "abc", "--current", "1n1ec7", "--arms", "h800_06b_unique"]
    # The working tree is not measured, so its uncommitted changes do not matter.
    assert h800_main(monkeypatch, tmp_path, argv, measured, checkouts, dirty=True) == 0
    assert [c for c, _ in checkouts] == ["abc", "1n1ec7"]
    ref_tree, cur_tree = (d for _, d in checkouts)
    assert [m[1] for m in measured] == [ref_tree, cur_tree, cur_tree, ref_tree]


def test_the_record_holds_instance_commits_every_run_and_the_verdict(monkeypatch, tmp_path):
    import json

    monkeypatch.setenv("MINISERVE_INSTANCE", "D")
    monkeypatch.setenv("MINISERVE_INJECT", "gpu")
    path = tmp_path / "rec" / "m10_1_gate_x.json"
    argv = ["--reference", "abc", "--current", "def", "--arms", "h800_8b_fused", "--record", str(path)]
    assert h800_main(monkeypatch, tmp_path, argv) == 0
    rec = json.loads(path.read_text())
    assert rec["caliber"] == "h800" and rec["device"] == "NVIDIA H800 PCIe" and rec["instance"] == "D"
    assert (rec["reference_commit"], rec["current_commit"], rec["current_from"]) == ("abc", "def", "worktree")
    assert rec["inject"] == "gpu" and rec["verdict"] == "pass" and rec["exit_code"] == 0
    arm = rec["arms"]["h800_8b_fused"]
    assert arm["args"] == gate.H800_ARMS["h800_8b_fused"]
    assert len(arm["reference"]["processes"]) == 2 and len(arm["current"]["processes"]) == 2
    assert arm["reference"]["processes"][0]["runs"] == [3500.0, 3500.0, 3500.0]
    assert arm["reference"]["median_tok_s"] == 3500.0 and arm["ratio"] == 1.0
    assert arm["reference_moved"] == 0.0 and rec["max_deviation"] == 0.0
    assert {"host_before", "host_after", "started", "elapsed_s", "tolerance"} <= set(rec)


def test_the_record_keeps_a_failing_verdict(monkeypatch, tmp_path):
    import contextlib
    import json

    def slower(arm, out_dir, extra, tree=None, arms=None):
        return process(3500.0 if tree == "/ref" else 3000.0)

    @contextlib.contextmanager
    def fake_checkout(commit, dest):
        yield "/ref"

    path = tmp_path / "rec.json"
    monkeypatch.setattr(gate.sidecar, "device_profile", lambda: ("NVIDIA H800 PCIe", H800()))
    monkeypatch.setattr(gate, "resolve_commit", lambda revision: revision)
    monkeypatch.setattr(gate, "uncommitted", lambda: False)
    monkeypatch.setattr(gate, "checkout", fake_checkout)
    monkeypatch.setattr(gate, "measure", slower)
    monkeypatch.setattr(gate.sys, "argv", ["gate", "--reference", "abc", "--record", str(path)])
    assert gate.main() == 1
    rec = json.loads(path.read_text())
    assert rec["verdict"] == "fail" and rec["exit_code"] == 1
    assert all(a["verdict"] == "fail" for a in rec["arms"].values())
    assert rec["max_deviation"] == round(1 - 3000.0 / 3500.0, 4)


def test_uncommitted_changes_are_refused_under_the_h800_caliber_too(monkeypatch, tmp_path):
    monkeypatch.setattr(gate.sidecar, "device_profile", lambda: ("NVIDIA H800 PCIe", H800()))
    monkeypatch.setattr(gate, "resolve_commit", lambda revision: revision)
    monkeypatch.setattr(gate, "uncommitted", lambda: True)
    monkeypatch.setattr(gate, "checkout", lambda *a: pytest.fail("nothing may run on dirty code"))
    monkeypatch.setattr(gate.sys, "argv", ["gate", "--reference", "abc"])
    assert gate.main() == 2


def test_a_shrunk_gate_cuts_requests_and_rounds_only(monkeypatch, tmp_path):
    measured = []
    assert h800_main(monkeypatch, tmp_path, ["--reference", "abc", "--shrink", "16"], measured) == 0
    for arm, _, args in measured:
        full = gate.H800_ARMS[arm]
        assert int(args[args.index("--groups") + 1]) * 16 == int(full[full.index("--groups") + 1])
        assert args[args.index("--rounds") + 1] == "1"
        changed = [i for i, (a, b) in enumerate(zip(args, full)) if a != b]
        assert len(args) == len(full) and len(changed) == 2
    assert h800_main(monkeypatch, tmp_path, ["--reference", "abc", "--shrink", "5"]) == 2
