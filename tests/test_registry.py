"""
Unit tests for doctor/registry.py.
"""
from doctor.registry import get_all_modules, get_module


def test_registry_lists_all_planned_modules():
    modules = get_all_modules()
    module_ids = [m.id for m in modules]

    expected = ["nulls", "duplicates", "types", "outliers", "imbalance", "imbalance_advisor", "leakage"]
    for exp in expected:
        assert exp in module_ids

    # All completed modules are gate_passed
    completed = [
        "nulls",
        "split_eval",
        "nulls_advisor",
        "duplicates",
        "types",
        "outliers",
        "outliers_advisor",
        "imbalance",
        "imbalance_advisor",
        "leakage",
        "leakage_advisor",
        "pipeline",
        "quality_assessment",
        "multi_model",
        "error_analysis",
        "explainability",
        "sdk_cli",
        "manifest",
        "mcp",
    ]
    for m in modules:
        if m.id in completed:
            assert m.status in ["built", "gate_passed"]
        else:
            assert m.status == "not_built"


def test_get_specific_module():
    nulls_mod = get_module("nulls")
    assert nulls_mod is not None
    assert nulls_mod.name == "Null / Missing Values"
    assert nulls_mod.phase == 2

    imb_mod = get_module("imbalance")
    assert imb_mod is not None
    assert imb_mod.phase == 9


def test_bench_does_not_credit_a_stale_pass_for_an_unimplemented_gate(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    import numpy as np
    from doctor import bench

    old_result = SimpleNamespace(id="missing_gate", name="Missing gate", phase=np.int64(999), status="gate_passed")
    summary = tmp_path / "bench.json"
    monkeypatch.setattr(bench, "get_all_modules", lambda: [old_result])
    monkeypatch.setattr(bench, "BENCH_RESULTS_FILE", summary)
    assert bench.run_benchmark() is False
    result = json.loads(summary.read_text(encoding="utf-8"))["results"]["missing_gate"]
    assert result["result"] == "SKIPPED"
    assert result["phase"] == 999
