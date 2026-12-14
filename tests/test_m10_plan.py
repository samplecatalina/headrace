"""Load parameters from a calibration: lookups, the registry check, building a calibration from parts.

The formulas that size the M10 workloads read every constant through this module, so a lookup
that matches the wrong configuration, or a check that calls a gap present, would silently change
what is measured. Standard library only, no GPU.
"""

from __future__ import annotations

import ast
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
                          "spec_draft": None, "graph_max_bs": 256, "attn_workspace_mb": None, "spec_gamma": None}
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
    for name in sorted(m10_plan.PIECES):
        done = run_cli("plan", "--calib", EXAMPLE, name)
        assert done.returncode == 0 and done.stdout, (name, done.stderr)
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


# --- the two optional p_full keys ------------------------------------------------------------


def test_new_p_full_keys_default_to_the_engine_default(tmp_path):
    path = tmp_path / "r.tsv"
    path.write_text(
        "p_full\tmodel=0.6B,max_running=256,max_prefill_tokens=8192,fused_ops=0,spec_draft=-,graph_max_bs=256\tm10_0\n"
        "p_full\tmodel=8B,max_running=256,max_prefill_tokens=8192,fused_ops=1,spec_draft=0.6B,graph_max_bs=256,"
        "attn_workspace_mb=512,spec_gamma=6\tm10_5\n")
    old, new = m10_plan.parse_registry(path)
    assert old.keys["attn_workspace_mb"] is None and old.keys["spec_gamma"] is None
    assert new.keys["attn_workspace_mb"] == 512 and new.keys["spec_gamma"] == 6

    entry = {"model": "8B", "max_running": 8, "max_prefill_tokens": 8192, "fused_ops": False, "spec_draft": None,
             "graph_max_bs": 8, "attn_workspace_mb": 512, "tokens_usable": 400000}
    cal = calibration(p_full=[entry])
    with pytest.raises(PlanError, match="attn_workspace_mb=-,spec_gamma=-"):
        m10_plan.p_full(cal, "8B", 8, 8192, graph_max_bs=8)  # left out = the default, not "any"
    assert m10_plan.p_full(cal, "8B", 8, 8192, graph_max_bs=8, attn_workspace_mb=512) == 400000
    with pytest.raises(PlanError, match="no entry"):
        m10_plan.p_full(cal, "8B", 8, 8192, graph_max_bs=8, attn_workspace_mb=512, spec_gamma=6)


def test_an_old_style_registry_line_still_matches(tmp_path):
    path = tmp_path / "r.tsv"
    path.write_text("p_full\tmodel=0.6B,max_running=256,max_prefill_tokens=8192,fused_ops=0,spec_draft=-,"
                    "graph_max_bs=256\tm10_0\n")
    items = m10_plan.parse_registry(path)
    written_before = calibration()  # entries without the two keys
    assert m10_plan.missing(written_before, items) == []
    probed = calibration(p_full=[{**calibration()["p_full"][0], "attn_workspace_mb": None, "spec_gamma": None}])
    assert m10_plan.missing(probed, items) == []  # what the probe now writes: explicit nulls
    other = calibration(p_full=[{**calibration()["p_full"][0], "attn_workspace_mb": 512}])
    assert len(m10_plan.missing(other, items)) == 1  # a different configuration


@pytest.mark.parametrize("lines, message", [
    (["p_full\tmodel=0.6B,max_running=256,max_prefill_tokens=8192,fused_ops=0,spec_draft=-,graph_max_bs=256,"
      "workspace=512\tm10_2"], "takes keys"),
    (["p_full\tmodel=0.6B,max_running=256,max_prefill_tokens=8192,fused_ops=0,spec_draft=-,graph_max_bs=256,"
      "spec_gamma=x\tm10_5"], "spec_gamma"),
    # the same item written old-style and with explicit '-': one item, registered twice
    (["p_full\tmodel=0.6B,max_running=256,max_prefill_tokens=8192,fused_ops=0,spec_draft=-,graph_max_bs=256\tm10_0",
      "p_full\tmodel=0.6B,max_running=256,max_prefill_tokens=8192,fused_ops=false,spec_draft=-,graph_max_bs=256,"
      "attn_workspace_mb=-,spec_gamma=-\tm10_4"], "same item as line 1"),
])
def test_registry_rejects_bad_optional_keys_and_duplicates(tmp_path, lines, message):
    path = tmp_path / "r.tsv"
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(PlanError, match=message):
        m10_plan.parse_registry(path)


def test_the_probe_records_every_match_key():
    tree = ast.parse((ROOT / "bench" / "kv_probe.py").read_text())
    fields = next(ast.literal_eval(node.value) for node in tree.body
                  if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "FIELDS" for t in node.targets))
    assert set(m10_plan.KEYS["p_full"]) <= set(fields)


def test_the_shipped_registry_against_the_example():
    items = m10_plan.parse_registry(ROOT / "autodl" / "m10_calib.tsv")  # parses, no item twice
    assert {i.registered_by for i in items} >= {"m10_0", "m10_2", "m10_3", "m10_4", "m10_5", "m10_6", "m10_8", "m10_9"}
    assert m10_plan.missing(m10_plan.load(EXAMPLE), items) == []


# --- the pieces' formulas, hand-computed ------------------------------------------------------


def pf(model, max_running, prefill, fused, graph, usable, draft=None, ws=None, gamma=None) -> dict:
    tokens = usable
    return {"model": model, "max_running": max_running, "max_prefill_tokens": prefill, "fused_ops": fused,
            "spec_draft": draft, "graph_max_bs": graph, "attn_workspace_mb": ws, "spec_gamma": gamma,
            "max_blocks": tokens // 16, "tokens": tokens, "tokens_usable": usable, "from": "test"}


def test_m10_2_pools():
    cal = calibration(
        p_full=[pf("0.6B", 1024, 16384, False, 512, 600000), pf("0.6B", 1024, 16384, True, 512, 590000),
                pf("8B", 1024, 16384, False, 512, 400000, ws=512), pf("8B", 1024, 16384, True, 512, 410000, ws=512),
                pf("8B", 1024, 16384, False, 512, 1)],  # default workspace: not the configuration served
        engines=[{"name": "sglang", "model": "0.6B", "max_total_num_tokens": 610000},
                 {"name": "sglang", "model": "8B", "max_total_num_tokens": 395000}])
    # 0.99 x min(600000, 590000, 610000) = 584100 -> 584096; 0.99 x min(400000, 410000, 395000) = 391050 -> 391040
    assert m10_plan.PIECES["m10_2"](cal) == {"POOL_06B": 584096, "POOL_8B": 391040}


def test_m10_3_pools():
    cal = calibration(p_full=[pf("0.6B", 1024, 8192, False, 512, 620000), pf("8B", 1024, 8192, False, 512, 390000, ws=512),
                              pf("0.6B", 1024, 8192, False, 1024, 1)])  # another graph bucket
    # 0.99 x 620000 = 613800 -> 613792; 0.99 x 390000 = 386100 -> 386096
    assert m10_plan.PIECES["m10_3"](cal) == {"POOL3_06B": 613792, "POOL3_8B": 386096}


def m10_4_calibration(p1024: int) -> dict:
    return calibration(p_full=[pf("0.6B", 256, 8192, False, 256, 637264), pf("0.6B", 512, 8192, False, 512, 625000),
                               pf("0.6B", 1024, 8192, False, 512, p1024)])


def test_m10_4_parameters():
    # POOL4_256 = floor16(630891.36) = 630880, PREFIX4_256 = floor(0.978 x 630880 / 256) - 288 = 2410 - 288;
    # POOL4_512 = floor16(618750) = 618736, floor(1181.88) - 288; POOL4_1024 = floor16(613800) = 613792,
    # floor(586.22) - 288; GROUPS4_EVICT = round(1024 x 630880 / 335000) = round(1928.42); 630880 / 16 = 39430
    assert m10_plan.PIECES["m10_4"](m10_4_calibration(620000)) == {
        "POOL4_256": 630880, "PREFIX4_256": 2122, "POOL4_512": 618736, "PREFIX4_512": 893,
        "POOL4_1024": 613792, "PREFIX4_1024": 298,
        "POOL4_EVICT": 630880, "GROUPS4_EVICT": 1928, "NUM_BLOCKS_BIG": 39430}


def test_m10_4_refuses_a_prefix_too_small():
    # POOL4_1024 = floor16(297000) = 296992; floor(0.978 x 296992 / 1024) - 288 = 283 - 288 = -5
    with pytest.raises(PlanError, match="PREFIX4_1024 .* = -5, under 16"):
        m10_plan.plan(m10_4_calibration(300000), "m10_4")


def test_m10_5_pools():
    spec = dict(draft="0.6B", ws=1024, gamma=6)
    cal = calibration(p_full=[pf("8B", 256, 8192, False, 256, 200000, **spec), pf("8B", 256, 8192, True, 256, 199000, **spec),
                              pf("8B", 256, 8192, True, 256, 1, draft="0.6B", ws=512, gamma=6),  # 512 MiB: not used
                              pf("8B", 256, 8192, True, 256, 2, draft="0.6B", ws=1024),  # gamma left at the default
                              pf("8B", 32, 8192, True, 32, 185000, draft="same", ws=512, gamma=6)])
    # 0.99 x min(200000, 199000) = 197010 -> 197008; 0.99 x 185000 = 183150 -> 183136
    assert m10_plan.PIECES["m10_5"](cal) == {"POOL5": 197008, "POOL5_SELF": 183136}


def test_m10_6_scale_and_round_half_to_even():
    cal = calibration(p_full=[pf("0.6B", 1024, 8192, False, 512, 640000), pf("0.6B", 1024, 8192, True, 512, 650000)],
                      engines=[{"name": "minisgl", "model": "0.6B", "tokens": 600954}])
    # POOL6 = floor16(0.99 x 600954 = 594944.46) = 594944; SCALE6 = 594944 / 32768 = 18.15625;
    # 16 x SCALE6 = 290.5 rounds to the even 290, 32 x SCALE6 = 581
    assert m10_plan.PIECES["m10_6"](cal) == {"POOL6": 594944, "SCALE6": "18.1562", "G6_UNIQUE": 290, "G6_CHAT": 581,
                                             "G6_MIXED": 290, "LONG6_MIXED": 581, "G6_COLD": 290}


def test_pieces_on_the_example():
    cal = m10_plan.load(EXAMPLE)
    # 0.6B: placeholders 618144 for every cap-1024 build with graphs to 512, sglang 600000 -> floor16(594000);
    # 8B: 392512 and 380000
    assert m10_plan.PIECES["m10_2"](cal) == {"POOL_06B": 594000, "POOL_8B": 376192}
    assert m10_plan.PIECES["m10_6"](cal) == {"POOL6": 594000, "SCALE6": "18.1274", "G6_UNIQUE": 290, "G6_CHAT": 580,
                                             "G6_MIXED": 290, "LONG6_MIXED": 580, "G6_COLD": 290}
    assert m10_plan.PIECES["m10_4"](cal)["POOL4_EVICT"] == m10_plan.floor16(637264 * 99 // 100) == 630880
    # placeholders: decode step 5.4 ms at batch 8; prefill 48.05 ms at 4096 (8.9 steps), 96.09 ms at 8192 (17.79)
    m10_8 = m10_plan.PIECES["m10_8"](cal)
    assert (m10_8["L8"], m10_8["STALL8"], m10_8["STALL8_REACHED"]) == (8192, "17.79", 1)


def test_m10_7_groups():
    cal = calibration(p_full=[pf("0.6B", 1024, 8192, False, 512, 620000), pf("0.6B", 1024, 8192, True, 512, 1)])
    # POOL7 = floor16(0.99 x 620000 = 613800) = 613792; groups = round(rho x 613792 / (248 x 8 = 1984)):
    # 5.24 -> 1621.10, 3.93 -> 1215.83, 2.75 -> 850.77, 1.97 -> 609.46, 1.50 -> 464.06, 1.10 -> 340.31, 0.32 -> 99.00;
    # the extra loads 0.60 -> 185.62, 0.80 -> 247.50 (247.497)
    assert m10_plan.PIECES["m10_7"](cal) == {
        "POOL7": 613792, "RHOS7": "R524 R393 R275 R197 R150 R110 R032",
        "G7_R524": 1621, "G7_R393": 1216, "G7_R275": 851, "G7_R197": 609, "G7_R150": 464, "G7_R110": 340,
        "G7_R032": 99, "RHOS7_EXTRA": "R060 R080", "G7_R060": 186, "G7_R080": 247}
    # a tiny pool: floor16(0.99 x 2000) = 1968; 1.50 -> 1.49 and 0.32 -> 0.32 still give one group
    tiny = m10_plan.PIECES["m10_7"](calibration(p_full=[pf("0.6B", 1024, 8192, False, 512, 2000)]))
    assert [tiny[f"G7_{t}"] for t in tiny["RHOS7"].split()] == [5, 4, 3, 2, 1, 1, 1]
    assert (tiny["G7_R060"], tiny["G7_R080"]) == (1, 1)


def m10_8_calibration(prefill: dict[int, float], **capacities) -> dict:
    caps = {"r1_radix_on": 250.0, "r3_short": 120.5, **capacities}
    return calibration(
        p_full=[pf("0.6B", 1024, 8192, False, 512, 620000)],
        decode_step_ms=[{"model": "0.6B", "fused_ops": False, "batch": 8, "decode_step_ms": 5.4},
                        {"model": "0.6B", "fused_ops": False, "batch": 32, "decode_step_ms": 1.0}],
        prefill_ms=[{"model": "0.6B", "fused_ops": False, "prompt_len": n, "ttft_ms": ms} for n, ms in prefill.items()]
        + [{"model": "0.6B", "fused_ops": True, "prompt_len": 2048, "ttft_ms": 1000.0}],
        capacity=[{"name": name, "req_per_s": value} for name, value in caps.items() if value is not None])


def test_m10_8_parameters_stall_reached():
    # 59.4 / 5.4 is exactly 11 (in floating point 10.999999999999998): reached at 8192. 16384 and
    # 32768 are not in the calibration and not needed.
    cal = m10_8_calibration({2048: 21.6, 4096: 43.2, 8192: 59.4})
    # POOL8 = 613792; G8_R1 = round(2.25 x 613792 / 1152 / 8 = 149.85) = 150; G8_R1S = round(0.8 x 613792 / 9216
    # = 53.28) = 53, CAP8_R1S = 8 x 53 = 424; RATE8_R2 = 0.172 x 250.0 = 43; RATE8_R3 = 0.53 x 120.5 = 63.865
    assert m10_plan.PIECES["m10_8"](cal) == {
        "POOL8": 613792, "G8_R1": 150, "G8_R1S": 53, "CAP8_R1S": 424, "RATE8_R2": "43.000",
        "L8": 8192, "STALL8": "11.00", "STALL8_REACHED": 1, "RATE8_R3": "63.865",
        "POOL8_R3": 613792}  # L8 within the 8192 budget: the same pool


def test_m10_8_stall_never_reached():
    # ratios 2048: 1.0, 4096: 2.0, 8192: 4.0, 16384: 8.0, 32768: 54 / 5.4 = 10.0 -- never 11
    cal = m10_8_calibration({2048: 5.4, 4096: 10.8, 8192: 21.6, 16384: 43.2, 32768: 54.0})
    # L8 above the 8192 budget: the long-prompt row needs the pool of a 32768-token prefill budget
    with pytest.raises(PlanError, match="p_full: the calibration has no entry for model=0.6B,max_running=1024,max_prefill_tokens=32768"):
        m10_plan.PIECES["m10_8"](cal)
    cal["p_full"].append(pf("0.6B", 1024, 32768, False, 512, 500000))
    out = m10_plan.PIECES["m10_8"](cal)
    assert (out["L8"], out["STALL8"], out["STALL8_REACHED"]) == (32768, "10.00", 0)
    assert out["POOL8_R3"] == 494992  # floor16(0.99 x 500000)
    # every length up to the answer is read: a gap there is an error, not a skipped length
    with pytest.raises(PlanError, match="prefill_ms: the calibration has no entry for model=0.6B,fused_ops=0,prompt_len=16384"):
        m10_plan.plan(m10_8_calibration({2048: 5.4, 4096: 10.8, 8192: 21.6, 32768: 54.0}), "m10_8")


def test_m10_8_needs_both_capacities_and_the_decode_step():
    with pytest.raises(PlanError, match="capacity: the calibration has no entry for name=r3_short"):
        m10_plan.plan(m10_8_calibration({2048: 59.4}, r3_short=None), "m10_8")
    with pytest.raises(PlanError, match="capacity: the calibration has no entry for name=r1_radix_on"):
        m10_plan.plan(m10_8_calibration({2048: 59.4}, r1_radix_on=None), "m10_8")
    nulled = m10_8_calibration({2048: 59.4})
    nulled["capacity"][0]["req_per_s"] = None
    with pytest.raises(PlanError, match="req_per_s is null"):
        m10_plan.plan(nulled, "m10_8")
    zero = m10_8_calibration({2048: 59.4})
    zero["decode_step_ms"][0]["decode_step_ms"] = 0
    with pytest.raises(PlanError, match="batch=8 is 0, not a positive number"):
        m10_plan.plan(zero, "m10_8")


def m10_9_calibration(p8b: int) -> dict:
    return calibration(p_full=[pf("0.6B", 1024, 8192, False, 1024, 600000), pf("8B", 1024, 8192, False, 1024, p8b, ws=512),
                               pf("8B", 1024, 8192, False, 1024, 1),  # default workspace: not the configuration run
                               pf("0.6B", 1024, 8192, False, 512, 1)])  # graphs to 512: not either


def test_m10_9_prefixes():
    # POOL9_06B = floor16(0.99 x 600000) = 594000; floor(0.95 x 594000 / n) - 288: n = 512 -> 1102 - 288 = 814
    # (480), n = 1024 -> 551 - 288 = 263. POOL9_8B = floor16(0.99 x 400000) = 396000: n = 256 -> 1469 - 288
    # = 1181 (480), n = 512 -> 734 - 288 = 446, n = 1024 -> 367 - 288 = 79
    out = m10_plan.PIECES["m10_9"](m10_9_calibration(400000))
    caps = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
    assert out == {"POOL9_06B": 594000, **{f"PREFIX9_06B_{n}": 480 for n in caps[:-1]}, "PREFIX9_06B_1024": 263,
                   "POOL9_8B": 396000, **{f"PREFIX9_8B_{n}": 480 for n in caps[:-2]}, "PREFIX9_8B_512": 446,
                   "PREFIX9_8B_1024": 79}


def test_m10_9_refuses_a_prefix_too_small():
    # POOL9_8B = floor16(0.99 x 300000 = 297000) = 296992; floor(0.95 x 296992 / 1024) - 288 = 275 - 288 = -13
    with pytest.raises(PlanError, match="PREFIX9_8B_1024 .* = -13, under 16"):
        m10_plan.plan(m10_9_calibration(300000), "m10_9")
