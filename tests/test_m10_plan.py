"""Load parameters from a calibration: lookups, the registry check, building a calibration from parts.

The formulas that size the M10 workloads read every constant through this module, so a lookup
that matches the wrong configuration, or a check that calls a gap present, would silently change
what is measured. Standard library only, no GPU.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from bench import m10_plan
from bench.m10_plan import PlanError

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "autodl" / "m10_calibration.example.json"


def calibration(**overrides) -> dict:
    cal = {
        "example": False, "instance": "X", "commit": "abc", "boot_id": "b", "created": "t",
        "l2_bytes": 52428800,
        "p_full": [
            {"model": "0.6B", "max_running": 256, "max_prefill_tokens": 8192, "fused_ops": False,
             "spec_draft": None, "graph_max_bs": 256, "max_blocks": 39829, "tokens": 637264,
             "tokens_usable": 637264, "graph_bytes": 1, "startup_ok": True, "from": "a"},
            {"model": "0.6B", "max_running": 1024, "max_prefill_tokens": 8192, "fused_ops": False,
             "spec_draft": None, "graph_max_bs": 1024, "max_blocks": 39000, "tokens": 624000,
             "tokens_usable": None, "graph_bytes": None, "startup_ok": True, "from": "b"},
            {"model": "8B", "max_running": 8, "max_prefill_tokens": 8192, "fused_ops": True,
             "spec_draft": "0.6B", "graph_max_bs": 8, "max_blocks": 13125, "tokens": 210000,
             "tokens_usable": 199984, "graph_bytes": None, "startup_ok": True, "from": "c"},
        ],
        "decode_step_ms": [{"model": "8B", "fused_ops": False, "batch": 32, "decode_step_ms": 16.91,
                            "run_id": "r1", "from": "x.csv"}],
        "prefill_ms": [{"model": "8B", "fused_ops": False, "prompt_len": 4096, "ttft_ms": None, "from": "y"}],
        "capacity": [{"name": "chat", "req_per_s": 12.5, "run_id": "r2", "from": "z.csv"}],
        "engines": [{"name": "sglang", "model": "0.6B", "max_total_num_tokens": 600000, "from": "s"},
                    {"name": "minisgl", "model": "0.6B", "tokens": None, "from": "m"}],
        "pybench": None,
    }
    cal.update(overrides)
    return cal


def write_json(path: Path, obj) -> Path:
    path.write_text(json.dumps(obj))
    return path


def run_cli(*args, cwd=ROOT):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-m", "bench.m10_plan", *map(str, args)], cwd=cwd, env=env,
                          capture_output=True, text=True)


# --- loading and lookups ---------------------------------------------------------------------


def test_formal_mode_refuses_the_example(tmp_path):
    path = write_json(tmp_path / "c.json", calibration(example=True))
    assert m10_plan.load(path)["example"] is True
    with pytest.raises(PlanError, match="measured calibration"):
        m10_plan.load(path, formal=True)
    assert m10_plan.load(write_json(tmp_path / "m.json", calibration()), formal=True)["instance"] == "X"


def test_the_shipped_example_is_marked_and_refused(tmp_path):
    cal = m10_plan.load(EXAMPLE)
    assert cal["example"] is True
    with pytest.raises(PlanError):
        m10_plan.load(EXAMPLE, formal=True)
    # every measured p_full entry is whole blocks and names its source
    for entry in cal["p_full"]:
        assert entry["tokens"] == entry["max_blocks"] * 16 == m10_plan.floor16(entry["tokens"])
        assert entry["from"]


def test_floor16():
    assert m10_plan.floor16(0) == 0
    assert m10_plan.floor16(15) == 0
    assert m10_plan.floor16(16) == 16
    assert m10_plan.floor16(637279) == 637264
    assert m10_plan.floor16(637264 * 0.97) == 618144  # a float pool fraction rounds down as well


def test_p_full_match_miss_and_null():
    cal = calibration()
    assert m10_plan.p_full(cal, "0.6B", 256, 8192, graph_max_bs=256) == 637264
    assert m10_plan.p_full(cal, "0.6B", 256, 8192) == 637264  # graph_max_bs compared only when given
    assert m10_plan.p_full(cal, "8B", 8, 8192, fused_ops=True, spec_draft="0.6B", graph_max_bs=8) == 199984
    with pytest.raises(PlanError, match="no entry for model=8B,max_running=8,max_prefill_tokens=8192,fused_ops=0"):
        m10_plan.p_full(cal, "8B", 8, 8192, spec_draft="0.6B")  # same shape, reference operators
    with pytest.raises(PlanError, match="no entry"):
        m10_plan.p_full(cal, "0.6B", 256, 8192, graph_max_bs=128)
    with pytest.raises(PlanError, match="tokens_usable is null"):
        m10_plan.p_full(cal, "0.6B", 1024, 8192, graph_max_bs=1024)


def test_lookup_normalizes_and_refuses_ambiguity():
    cal = calibration()
    entry = m10_plan.lookup(cal, "decode_step_ms", model="8B", fused_ops="0", batch="32")
    assert entry["decode_step_ms"] == 16.91
    assert m10_plan.lookup(cal, "decode_step_ms", model="8B", fused_ops=True, batch=32) is None
    assert m10_plan.lookup(cal, "p_full", model="8B", spec_draft="0.6B")["from"] == "c"
    with pytest.raises(PlanError, match="2 entries match"):
        m10_plan.lookup(cal, "p_full", model="0.6B")
    with pytest.raises(PlanError, match="unknown keys"):
        m10_plan.lookup(cal, "capacity", workload="chat")
    with pytest.raises(PlanError, match="not a list kind"):
        m10_plan.lookup(cal, "l2_bytes")


def test_engine_pool():
    cal = calibration()
    assert m10_plan.engine_pool(cal, "sglang", "0.6B") == 600000
    with pytest.raises(PlanError, match="tokens is null"):
        m10_plan.engine_pool(cal, "minisgl", "0.6B")
    with pytest.raises(PlanError, match="no entry"):
        m10_plan.engine_pool(cal, "sglang", "8B")


def test_m10_0_piece_and_missing_l2():
    cal = calibration()
    assert m10_plan.PIECES["m10_0"](cal) == {"L2_BYTES": 52428800, "P_FULL_06B_256": 637264}
    with pytest.raises(PlanError, match="no l2_bytes"):
        m10_plan.plan(calibration(l2_bytes=None), "m10_0")
    with pytest.raises(PlanError, match="unknown piece"):
        m10_plan.plan(cal, "m10_99")


# --- the registry ----------------------------------------------------------------------------

REGISTRY = (
    "# kind\tkeys\tregistered_by\n"
    "\n"
    "p_full\tmodel=0.6B,max_running=256,max_prefill_tokens=8192,fused_ops=0,spec_draft=-,graph_max_bs=256\tm10_0\n"
    "p_full\tmodel=8B,max_running=8,max_prefill_tokens=8192,fused_ops=1,spec_draft=0.6B,graph_max_bs=8\tm10_9\n"
    "decode_step_ms\tmodel=8B,fused_ops=false,batch=32\tm10_8\n"
    "capacity\tname=chat\tm10_8\t--workload shared --groups 8 --per-group 32\n"
    "engine\tname=sglang,model=0.6B\tm10_2\t--mem-fraction-static 0.88\n"
    "l2_bytes\t-\tm10_11\n"
)


def test_registry_parsing(tmp_path):
    path = tmp_path / "r.tsv"
    path.write_text(REGISTRY)
    items = m10_plan.parse_registry(path)
    assert [i.kind for i in items] == ["p_full", "p_full", "decode_step_ms", "capacity", "engine", "l2_bytes"]
    first = items[0]
    assert first.keys == {"model": "0.6B", "max_running": 256, "max_prefill_tokens": 8192, "fused_ops": False,
                          "spec_draft": None, "graph_max_bs": 256}
    assert first.registered_by == "m10_0" and first.line == 3 and first.args == ""
    assert items[2].keys["fused_ops"] is False
    capacity = items[3]
    assert capacity.keys == {"name": "chat"}  # the fourth field is arguments, not keys
    assert capacity.args == "--workload shared --groups 8 --per-group 32"
    assert items[4].keys == {"name": "sglang", "model": "0.6B"}
    assert items[5].keys == {} and items[5].registered_by == "m10_11"


@pytest.mark.parametrize("line, message", [
    ("p_full\tmodel=0.6B,max_running=256\tm10_0", "takes keys"),
    ("capacity\tname=chat,extra=1\tm10_8", "takes keys"),
    ("decode_step_ms\tmodel=8B,fused_ops=2,batch=32\tm10_8", "fused_ops"),
    ("decode_step_ms\tmodel=8B,fused_ops=0,batch=x\tm10_8", "batch"),
    ("engine\tname=vllm,model=8B\tm10_2", "unknown engine"),
    ("throughput\tname=chat\tm10_8", "unknown kind"),
    ("capacity\tname=chat", "tab-separated fields"),
])
def test_registry_rejects_malformed_lines(tmp_path, line, message):
    path = tmp_path / "r.tsv"
    path.write_text("# header\n" + line + "\n")
    with pytest.raises(PlanError, match=message) as err:
        m10_plan.parse_registry(path)
    assert ":2:" in str(err.value)


def test_check_reports_missing_and_passes_when_present(tmp_path):
    registry = tmp_path / "r.tsv"
    registry.write_text(REGISTRY)
    items = m10_plan.parse_registry(registry)
    cal = calibration()
    assert m10_plan.missing(cal, items) == []

    gappy = calibration(l2_bytes=None, capacity=[], engines=[])
    gappy["decode_step_ms"][0]["decode_step_ms"] = None
    gaps = m10_plan.missing(gappy, items)
    assert [(g.kind, g.registered_by) for g in gaps] == [
        ("decode_step_ms", "m10_8"), ("capacity", "m10_8"), ("engine", "m10_2"), ("l2_bytes", "m10_11")]

    ok = run_cli("check", "--calib", write_json(tmp_path / "ok.json", cal), "--registry", registry)
    assert ok.returncode == 0 and ok.stdout.startswith("ok: all 6 registry items present")
    bad = run_cli("check", "--calib", write_json(tmp_path / "bad.json", gappy), "--registry", registry)
    assert bad.returncode == 1
    lines = bad.stdout.splitlines()
    assert "missing: capacity name=chat (registered by m10_8, " in lines[1]
    assert "--workload" not in bad.stdout
    assert lines[-1].startswith("4 of 6 registry items missing")


def test_check_matches_every_registry_key(tmp_path):
    # an engine registered for 8B is not satisfied by the 0.6B entry
    registry = tmp_path / "r.tsv"
    registry.write_text("engine\tname=sglang,model=8B\tm10_12\n")
    assert [i.keys["model"] for i in m10_plan.missing(calibration(), m10_plan.parse_registry(registry))] == ["8B"]


# --- parts and assembly ----------------------------------------------------------------------

CSV = (
    "run_id,run,arm,target_model,overlap,decode_step_ms,requests,span_s,fused_ops\n"
    "R1,0,overlap_on,8B,True,16.90,256,20.0,False\n"
    "R1,0,overlap_off,8B,False,17.40,256,21.0,False\n"
    "R1,1,overlap_on,8B,True,16.92,256,25.0,False\n"
    "R2,0,overlap_on,8B,True,16.91,256,32.0,False\n"
    "R2,0,overlap_on,0.6B,True,6.67,256,10.0,False\n"
)


def test_part_median_where_and_ratio(tmp_path):
    csv_path = tmp_path / "x.csv"
    csv_path.write_text(CSV)
    out = m10_plan.part("decode_step_ms", str(csv_path), "decode_step_ms",
                        {"overlap": "True", "target_model": "8B"},
                        {"model": "8B", "fused_ops": False, "batch": 32})
    assert out["decode_step_ms"] == pytest.approx(16.91)
    assert out["rows"] == 3 and out["run_id"] == "R1,R2" and out["from"] == str(csv_path)
    assert out["kind"] == "decode_step_ms" and out["batch"] == 32

    ratio = m10_plan.part("capacity", str(csv_path), "requests/span_s", {"arm": "overlap_on", "target_model": "8B"},
                          {"name": "chat"})
    assert ratio["req_per_s"] == pytest.approx(256 / 25.0)  # median of 12.8, 10.24, 8.0

    assert m10_plan.part("capacity", str(csv_path), "requests", {"arm": "nope"}, {"name": "chat"}) is None
    with pytest.raises(PlanError, match="no column"):
        m10_plan.part("capacity", str(csv_path), "requests", {"missing_col": "1"}, {"name": "chat"})
    with pytest.raises(PlanError, match="needs --set for batch"):
        m10_plan.part("decode_step_ms", str(csv_path), "decode_step_ms", {}, {"model": "8B", "fused_ops": False})


def test_part_cli(tmp_path):
    csv_path = tmp_path / "x.csv"
    csv_path.write_text(CSV)
    out = tmp_path / "p.json"
    done = run_cli("part", "--kind", "decode_step_ms", "--csv", csv_path, "--field", "decode_step_ms",
                   "--where", "overlap=True", "--where", "target_model=0.6B",
                   "--set", "model=0.6B", "--set", "fused_ops=0", "--set", "batch=32", "--out", out)
    assert done.returncode == 0, done.stderr
    part = json.loads(out.read_text())
    assert part == {"kind": "decode_step_ms", "model": "0.6B", "fused_ops": False, "batch": 32,
                    "decode_step_ms": 6.67, "rows": 1, "run_id": "R2", "from": str(csv_path)}
    none = run_cli("part", "--kind", "capacity", "--csv", csv_path, "--field", "requests",
                   "--where", "arm=nope", "--set", "name=chat", "--out", tmp_path / "q.json")
    assert none.returncode == 1 and not (tmp_path / "q.json").exists()


def test_assemble_round_trip(tmp_path):
    parts = tmp_path / "parts"
    parts.mkdir()
    write_json(parts / "p2.json", {"kind": "p_full", "model": "8B", "max_running": 8, "max_prefill_tokens": 8192,
                                   "fused_ops": False, "spec_draft": None, "graph_max_bs": 8, "max_blocks": 25294,
                                   "tokens": 404704, "tokens_usable": 404704, "graph_bytes": 2,
                                   "startup_ok": True, "from": "probe"})
    write_json(parts / "p1.json", {"kind": "p_full", "model": "0.6B", "max_running": 256, "max_prefill_tokens": 8192,
                                   "fused_ops": False, "spec_draft": None, "graph_max_bs": 256, "max_blocks": 39829,
                                   "tokens": 637264, "tokens_usable": 618144, "graph_bytes": 3,
                                   "startup_ok": True, "from": "probe"})
    write_json(parts / "d.json", {"kind": "decode_step_ms", "model": "8B", "fused_ops": False, "batch": 32,
                                  "decode_step_ms": 16.91, "rows": 3, "run_id": "R1", "from": "x.csv"})
    write_json(parts / "l2.json", {"kind": "l2_bytes", "value": 52428800})
    write_json(parts / "e2.json", {"kind": "engine", "name": "sglang", "model": "8B",
                                   "max_total_num_tokens": 380000, "from": "server_info"})
    write_json(parts / "e1.json", {"kind": "engine", "name": "minisgl", "model": "0.6B", "tokens": 600000,
                                   "from": "probe"})
    write_json(parts / "py.json", {"kind": "pybench", "ratios": {"P12/U": 1.1}})
    out = tmp_path / "cal.json"
    done = run_cli("assemble", "--parts", parts, "--out", out, "--meta", "instance=D", "--meta", "commit=abc123")
    assert done.returncode == 0, done.stderr

    cal = m10_plan.load(out, formal=True)
    assert cal["example"] is False and cal["instance"] == "D" and cal["commit"] == "abc123" and cal["boot_id"] == ""
    assert [e["model"] for e in cal["p_full"]] == ["0.6B", "8B"]  # sorted, not in file order
    assert all("kind" not in e for key in ("p_full", "decode_step_ms", "engines") for e in cal[key])
    assert cal["prefill_ms"] == [] and cal["capacity"] == []
    assert [(e["name"], e["model"]) for e in cal["engines"]] == [("minisgl", "0.6B"), ("sglang", "8B")]
    assert cal["l2_bytes"] == 52428800 and cal["pybench"] == {"ratios": {"P12/U": 1.1}}
    assert m10_plan.p_full(cal, "0.6B", 256, 8192, graph_max_bs=256) == 618144
    assert m10_plan.engine_pool(cal, "sglang", "8B") == 380000
    assert m10_plan.plan(cal, "m10_0") == ["export L2_BYTES=52428800", "export P_FULL_06B_256=618144"]

    write_json(parts / "e3.json", {"kind": "engine", "name": "sglang", "model": "8B",
                                   "max_total_num_tokens": 1, "from": "again"})
    with pytest.raises(PlanError, match="two parts"):
        m10_plan.assemble(parts)
    (parts / "e3.json").unlink()
    write_json(parts / "z.json", {"kind": "throughput"})
    with pytest.raises(PlanError, match="unknown kind"):
        m10_plan.assemble(parts)


# --- the command line ------------------------------------------------------------------------


def test_plan_cli_prints_valid_shell(tmp_path):
    cal = calibration(p_full=[{**calibration()["p_full"][0], "tokens_usable": 618144}])
    done = run_cli("plan", "--calib", write_json(tmp_path / "c.json", cal), "--formal", "m10_0")
    assert done.returncode == 0, done.stderr
    words = [shlex.split(line) for line in done.stdout.splitlines()]
    assert words == [["export", "L2_BYTES=52428800"], ["export", "P_FULL_06B_256=618144"]]


def test_plan_cli_on_the_example():
    done = run_cli("plan", "--calib", EXAMPLE, "m10_0")
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == ["export L2_BYTES=50000000", "export P_FULL_06B_256=637264"]
    formal = run_cli("plan", "--calib", EXAMPLE, "--formal", "m10_0")
    assert formal.returncode == 2 and formal.stdout == "" and "measured calibration" in formal.stderr


def test_plan_cli_quotes_and_fails_cleanly(tmp_path):
    m10_plan.PIECES["_test_quote"] = lambda cal: {"NAME": "a b;c", "RATE": 0.5}
    try:
        lines = m10_plan.plan(calibration(), "_test_quote")
    finally:
        del m10_plan.PIECES["_test_quote"]
    assert [shlex.split(line) for line in lines] == [["export", "NAME=a b;c"], ["export", "RATE=0.5"]]

    gap = run_cli("plan", "--calib", write_json(tmp_path / "c.json", calibration(l2_bytes=None)), "m10_0")
    assert gap.returncode == 2 and gap.stdout == "" and "no l2_bytes" in gap.stderr
    listed = run_cli("plan", "--list")
    assert listed.returncode == 0 and "m10_0" in listed.stdout.split()
