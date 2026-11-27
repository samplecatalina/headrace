"""bench/nsys_window.py on a hand-made SQLite export: the attribution arithmetic, no profiler."""

from __future__ import annotations

import sqlite3

import pytest

from bench.nsys_window import analyse, category

MS = 1_000_000  # nanoseconds


def make_db(path, *, graph_level=False):
    db = sqlite3.connect(path)
    db.execute("create table StringIds (id integer, value text)")
    db.execute("create table NVTX_EVENTS (start int, end int, text text, textId int, globalTid int, eventType int)")
    db.execute("create table CUPTI_ACTIVITY_KIND_KERNEL (start int, end int, correlationId int, shortName int, demangledName int)")
    db.execute("create table CUPTI_ACTIVITY_KIND_RUNTIME (start int, end int, correlationId int, globalTid int)")
    db.execute("create table CUPTI_ACTIVITY_KIND_GRAPH_TRACE (start int, end int, correlationId int)")
    names = {1: "nvjet_tst_128x64", 2: "BatchDecodeWithPagedKVCacheKernel", 3: "vectorized_elementwise_kernel"}
    db.executemany("insert into StringIds values (?, ?)", names.items())
    T = 7  # the engine thread
    nvtx = [
        (0, 100 * MS, "window", T), (10 * MS, 12 * MS, "step", T), (10.5 * MS, 11 * MS, "evict", T),
        (30 * MS, 31 * MS, "step", T), (50 * MS, 52 * MS, "step", T),
    ]
    db.executemany("insert into NVTX_EVENTS values (?, ?, ?, null, ?, 59)", nvtx)
    db.executemany("insert into NVTX_EVENTS values (?, null, ?, null, ?, 34)",
                   [(12.5 * MS, "decode 4 w3", T), (31.5 * MS, "decode 4 w0", T), (52.5 * MS, "prefill 1 w0", T)])
    # launches: step 1 -> corr 1, 2; step 2 -> corr 3; another thread -> corr 9 (busy, unattributed)
    db.executemany("insert into CUPTI_ACTIVITY_KIND_RUNTIME values (?, ?, ?, ?)",
                   [(11 * MS, 11.1 * MS, 1, T), (11.5 * MS, 11.6 * MS, 2, T), (30.5 * MS, 30.6 * MS, 3, T),
                    (60 * MS, 60.1 * MS, 9, 99)])
    if graph_level:
        db.executemany("insert into CUPTI_ACTIVITY_KIND_GRAPH_TRACE values (?, ?, ?)", [(12 * MS, 22 * MS, 1)])
        db.executemany("insert into CUPTI_ACTIVITY_KIND_KERNEL values (?, ?, ?, ?, ?)",
                       [(31 * MS, 35 * MS, 3, 3, 3), (61 * MS, 62 * MS, 9, 3, 3)])
    else:
        db.executemany("insert into CUPTI_ACTIVITY_KIND_KERNEL values (?, ?, ?, ?, ?)",
                       [(12 * MS, 20 * MS, 1, 1, 1), (20 * MS, 22 * MS, 2, 2, 2), (31 * MS, 35 * MS, 3, 3, 3),
                        (61 * MS, 62 * MS, 9, 3, 3)])
    db.commit()
    db.close()


def test_category():
    assert category("nvjet_tst_128x64") == "gemm" and category("sm90_xmma_gemm_bf16") == "gemm"
    assert category("BatchDecodeWithPagedKVCacheKernel") == "attention"
    assert category("RMSNormKernel", "cutlass::foo") == "other"
    assert category("vectorized_elementwise_kernel") == "other"


def test_node_level_attribution(tmp_path):
    p = str(tmp_path / "t.sqlite")
    make_db(p)
    r = analyse(p)
    assert r["window"] == "window" and r["wall_ms"] == 100 and r["node_level"]
    assert r["gpu_busy_pct"] == pytest.approx(15.0)  # 8 + 2 + 4 + 1 ms of 100
    d = r["steps"]["decode 4"]
    assert d["n"] == 2
    # step 1: GPU 10 ms launched, span 10, period 20 (10 -> 30), busy 10 of it
    # step 2: GPU 4 ms, period 20 (30 -> 50), busy 4 of it
    assert d["gpu_median_ms"] == pytest.approx(7.0) and d["period_median_ms"] == pytest.approx(20.0)
    assert d["gpu_span_median_ms"] == pytest.approx(7.0)
    assert d["busy_pct"] == pytest.approx(100 * 14 / 40)
    assert d["gpu_ms_per_step_by_class"] == {"gemm": 4.0, "other": 2.0, "attention": 1.0}
    w = r["steps_by_waiting"]
    assert w["waiting"]["all"]["n"] == 1 and w["waiting"]["all"]["busy_pct"] == pytest.approx(50.0)
    assert w["none_waiting"]["all"]["n"] == 2  # step 2 and the prefill step
    hr = r["host_ranges"]
    assert hr["step"]["n"] == 3 and hr["evict"]["n"] == 1 and hr["evict"]["total_ms"] == pytest.approx(0.5)
    assert hr["step"]["gpu_median_ms"] == pytest.approx(4.0)  # 10, 4, 0
    assert r["kernel_classes"]["gemm"]["total_ms"] == 8 and r["kernel_classes"]["other"]["n"] == 2
    gaps = r["gpu_idle_gaps"]
    assert sum(v["n"] for v in gaps.values()) == 4  # before, between x2, after
    assert gaps["1-10ms"]["n"] == 1 and gaps["10-100ms"]["n"] == 3  # 9 ms; 12, 26, 38 ms


def test_graph_level_counts_the_replay(tmp_path):
    p = str(tmp_path / "g.sqlite")
    make_db(p, graph_level=True)
    r = analyse(p)
    assert not r["node_level"]
    assert r["kernel_classes"]["graph"]["total_ms"] == 10
    assert r["steps"]["decode 4"]["gpu_ms_per_step_by_class"]["graph"] == 5.0
