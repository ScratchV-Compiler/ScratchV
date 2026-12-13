"""Offline inference reports keep timing, generated tokens and numerical checks distinct."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from probes.profile_data import read_profile
from probes.visualize_profile import main, render_html


def test_legacy_cached_result_preserves_measured_and_missing_fields():
    report = {
        "schema_version": 1, "status": "PASS", "kv_cache": True, "cores": 4,
        "result": {"generated_text": " Paris.", "generated_token_ids": [31, 13]},
        "session": {"startup_s": 1.5},
        "generation_timings": {"total_s": 6.0},
        "runs": [
            {"kind": 1, "passed": True},
            {"kind": 2, "passed": True, "committed_after": 5, "forward_s": 3.9, "total_s": 4.0},
            {"kind": 3, "passed": True, "committed_after": 6, "total_s": 0.5},
        ],
        "numeric_steps": [
            {"max_abs_error": 0, "greedy_equal": True, "valid_length": 5},
            {"max_abs_error": 1e-5, "greedy_equal": True, "valid_length": 6},
        ],
    }
    group, = read_profile(report)["groups"]
    case, = group["cases"]
    first, second = case["steps"]
    assert (case["generated_text"], case["generated_token_ids"]) == (" Paris.", [31, 13])
    assert (case["generation_total_s"], case["session_start_s"]) == (6.0, 1.5)
    assert (first["phase"], first["max_abs"], first["request_passed"]) == ("prefill", 0, True)
    assert first["field_sources"]["max_abs"] == "$.numeric_steps[0].max_abs_error"
    assert first["passed"] is None and "atol" not in first
    assert (second["phase"], second["max_abs"]) == ("decode", 1e-5)
    assert "forward_s" not in second and "ort_token_id" not in second


@pytest.mark.parametrize("reference_suite", [False, True], ids=["chat", "reference-suite"])
def test_uncached_global_runs_match_case_local_numeric_steps(reference_suite):
    cases = [
        {"name": "turn-0", "generated_token_ids": [11, 12]},
        {"name": "turn-1", "generated_token_ids": [21]},
    ]
    if reference_suite:
        for case in cases:
            case["forward_count"] = len(case["generated_token_ids"])
    report = {
        "schema_version": 1, "status": "PASS", "mode": "raw" if reference_suite else "chat",
        "qemu_forwards": 3, "cases": cases,
        "runs": [
            {"step": 0, "valid_length": 3, "forward_wall_s": 4.5, "qemu_wall_s": 5.0},
            {"step": 1, "valid_length": 4, "forward_wall_s": 5.5, "qemu_wall_s": 6.0},
            {"step": 2, "valid_length": 8, "forward_wall_s": 6.5, "qemu_wall_s": 7.0},
        ],
        "numeric_steps": [
            {"case": "turn-0", "step": 0, "valid_length": 3, "qemu_token_id": 11, "passed": True},
            {"case": "turn-0", "step": 1, "valid_length": 4, "qemu_token_id": 12, "passed": True},
            {"case": "turn-1", "step": 0, "valid_length": 8, "qemu_token_id": 21, "passed": True},
        ],
    }
    first, second = read_profile(report)["groups"][0]["cases"]
    assert [step["qemu_token_id"] for step in first["steps"]] == [11, 12]
    step, = second["steps"]
    assert (step["step"], step["phase"], step["qemu_token_id"]) == (0, "forward", 21)
    assert (step["total_s"], step["forward_s"], step["passed"]) == (7.0, 6.5, True)
    assert step["source"] == "$.runs[2]"
    assert step["numeric_source"] == "$.numeric_steps[2]"


def test_w6_named_requests_exclude_reset_and_close_from_generated_steps():
    report = {
        "schema_version": 1, "status": "PASS", "comparisons": [],
        "groups": {"kv-optimized-suite": {
            "cases": [{"name": "france", "comparison_wall_s": 20.0}, {"name": "japan"}],
            "cli_elapsed_s": 38.0,
            "memory": {"status": "PARTIAL", "samples": 78, "read_errors": 2, "combined_peak_bytes": 1230000000},
            "run_records": [
                {"kind": 1, "request": 1},
                {"kind": 2, "request": 2, "case": "france", "total_s": 8.0},
                {"kind": 3, "request": 3, "case": "france", "total_s": 1.0},
                {"kind": 1, "request": 4},
                {"kind": 2, "request": 5, "case": "japan", "total_s": 9.0},
                {"kind": 4, "request": 6},
            ],
            "numeric_steps": [
                {"case": "france", "step": 0, "phase": "prefill", "max_abs": 1e-6},
                {"case": "france", "step": 1, "phase": "decode", "max_abs": 2e-6},
                {"case": "japan", "step": 0, "phase": "prefill", "max_abs": 3e-6},
            ],
        }},
    }
    group, = read_profile(report)["groups"]
    france, japan = group["cases"]
    assert [row["request"] for row in group["controls"]] == [1, 4, 6]
    assert (group["cli_elapsed_s"], france["comparison_wall_s"]) == (38.0, 20.0)
    assert [(s["phase"], s["max_abs"]) for s in france["steps"]] == [("prefill", 1e-6), ("decode", 2e-6)]
    step, = japan["steps"]
    assert (step["step"], step["total_s"], step["max_abs"]) == (0, 9.0, 3e-6)
    assert step["field_sources"]["total_s"] == '$.groups["kv-optimized-suite"].run_records[4].total_s'
    page = render_html(report)
    assert "采样不完整" in page and "1.23" in page
    assert "40.00%" in page and "20.000" in page and "38.000" in page


@pytest.mark.parametrize("status", ["BUILD_ONLY", "FAIL"])
def test_reports_without_requests_have_no_inferred_generation(status):
    profile = read_profile({"schema_version": 1, "kv_cache": True, "status": status, "numeric_steps": []})
    group, = profile["groups"]
    assert profile["status"] == group["status"] == status
    assert group["cases"] == [] and group["controls"] == []


def test_failed_chat_attempt_is_not_assigned_to_previous_completed_turn():
    report = {
        "schema_version": 1, "mode": "chat", "status": "FAIL",
        "cases": [{"name": "turn-0", "generated_token_ids": [11]}],
        "runs": [
            {"step": 0, "valid_length": 3, "passed": True, "qemu_wall_s": 1.0},
            {"step": 1, "valid_length": 8, "passed": False},
        ],
    }
    group, = read_profile(report)["groups"]
    case, partial = group["cases"]
    assert len(case["steps"]) == 1 and case["steps"][0]["request_passed"] is True
    assert partial["name"] != case["name"]
    failed, = partial["steps"]
    assert failed["source"] == "$.runs[1]" and failed["request_passed"] is False
    assert failed["passed"] is None and "total_s" not in failed


@pytest.mark.parametrize("version", [{"schema_version": 2}, {"schema": "unrelated.v1", "schema_version": 1}])
def test_unknown_schema_is_rejected_even_with_familiar_keys(version):
    with pytest.raises(ValueError):
        read_profile({**version, "kv_cache": True, "status": "PASS", "runs": [], "cases": []})


def test_cli_renders_checked_in_archive_offline(tmp_path):
    root = Path(__file__).resolve().parents[1]
    report = root / "docs/llm-deploy-v1.0/kv-cache-performance/measurements.json"
    output = tmp_path / "example/profile.html"
    subprocess.run([sys.executable, "-B", str(root / "probes/visualize_profile.py"),
                    "--report", str(report), "--output", str(output)], cwd=tmp_path, check=True)
    page = output.read_text(encoding="utf-8")
    assert "304.887" in page and "236.473" in page and "236.458" in page
    assert "0.00024414" in page and "0.00002027" in page
    assert page.count('class="bar-col"') == 3
    assert "$.full_qwen3_0_6b.stages.qemu.max_abs" in page
    assert "http://" not in page and "https://" not in page


def test_render_keeps_startup_and_forward_out_of_decode_speed():
    data = {
        "schema_version": 1, "status": "PASS", "kv_cache": True,
        "result": {"generated_text": "</script><img>", "generated_token_ids": [1, 2, 3]},
        "generation_timings": {"total_s": 10.0},
        "session": {"startup_s": 20.0, "command": ["/private/path"]},
        "runs": [
            {"kind": 2, "total_s": 6.0, "forward_s": 5.0, "passed": True},
            {"kind": 3, "total_s": 1.5, "forward_s": 1.0, "passed": True},
            {"kind": 3, "total_s": 2.5, "forward_s": 2.0, "passed": True},
        ],
    }
    page = render_html(data)
    assert "60.00%" in page and "40.00%" in page
    assert "0.500" in page and "平均 0.3 token/s" in page
    assert "&lt;/script&gt;&lt;img&gt;" in page and "/private/path" not in page
    assert "未记录" in page and "步校验通过" not in page


@pytest.mark.parametrize("failure", [
    {"passed": True, "error": "BrokenPipeError: /private/log"},
    {"passed": False},
    {"session": {"passed": False}},
    {"session": {"exit_code": 7}},
])
def test_conflicting_pass_never_shows_success_or_speed(failure):
    page = render_html({
        "schema_version": 1, "status": "PASS", "kv_cache": True, **failure,
        "result": {"generated_token_ids": [1, 2]}, "generation_timings": {"total_s": 2.5},
        "runs": [{"kind": 2, "passed": True, "total_s": 2.0},
                 {"kind": 3, "passed": True, "total_s": 0.5}],
    })
    assert "运行失败" in page and "运行通过" not in page
    assert "token/s" not in page and "/private/log" not in page


def test_failed_prefill_shows_request_time_without_claiming_first_token():
    page = render_html({
        "schema_version": 1, "status": "FAIL", "kv_cache": True,
        "runs": [{"kind": 2, "total_s": 2.0, "passed": False}],
    })
    assert "首次请求用时" in page and "请求失败" in page
    assert "第 1 个 token" not in page and "token/s" not in page


@pytest.mark.parametrize(("status", "result", "numeric"), [
    ("FAIL", {"generated_token_ids": [1, 2]}, []),
    ("PASS", None, []),
    ("PASS", {"generated_token_ids": [1]}, []),
    ("PASS", {"generated_token_ids": [1, 2]}, [{"case": "turn-0", "step": 1, "passed": False}]),
])
def test_decode_speed_requires_matching_successful_result(status, result, numeric):
    report = {
        "schema_version": 1, "status": status, "kv_cache": True,
        "cases": [{"name": "turn-0", **result}] if result is not None else [],
        "runs": [{"kind": 2, "case": "turn-0", "passed": True, "total_s": 2.0},
                 {"kind": 3, "case": "turn-0", "passed": True, "total_s": 0.5}],
        "numeric_steps": numeric,
    }
    page = render_html(report)
    assert "后续请求用时" in page and "第 2 步请求" in page
    assert "后续生成速度" not in page and "token/s" not in page


def test_cancelled_session_shows_exit_code_without_blame():
    page = render_html({
        "schema_version": 1, "status": "CANCELLED", "kv_cache": True,
        "session": {"exit_code": -15, "qemu_reaped": True}, "runs": [],
    })
    assert "已取消" in page and "QEMU 退出码为 -15" in page
    assert "QEMU 异常退出" not in page


def test_successful_request_can_fail_validation():
    page = render_html({
        "schema_version": 1, "status": "FAIL", "harts": 4, "qemu_forwards": 1,
        "cases": [], "runs": [{"step": 0, "qemu_wall_s": 3.0, "passed": True}],
        "numeric_steps": [{"case": "france", "step": 0, "max_abs": 0.003272, "passed": False}],
    })
    assert "4 核" in page and "运行失败" in page and "0.003272" in page
    assert "<details open>" in page and "未通过" in page


def test_unsupported_report_keeps_existing_output(tmp_path):
    report, output = tmp_path / "unknown.json", tmp_path / "profile.html"
    report.write_text(json.dumps({"schema_version": 99}), encoding="utf-8")
    output.write_text("previous", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["--report", str(report), "--output", str(output)])
    assert exc.value.code == 2 and output.read_text(encoding="utf-8") == "previous"
