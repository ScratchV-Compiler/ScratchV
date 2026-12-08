"""Bounded AI review coverage and failure accounting; no external API calls."""
import http.client
import importlib.util
import json
from pathlib import Path
import urllib.error

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("ai_code_review", ROOT / "scripts/ai_code_review.py")
review = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(review)


def file(name="a.py", **overrides):
    return {"filename": name, "status": "modified", "patch": "@@ -1 +1 @@\n-old\n+new",
            "additions": 1, "deletions": 1, **overrides}


def plan(count=1):
    return review.make_plan({"repository": "owner/repo", "pr_number": 104, "head": "abc", "head_after": "abc",
                             "changed_files": count, "files": [file(f"{i}.py") for i in range(count)]})


def ok(*_args):
    return "No concrete issue found.", 200, ""


def reviewed_batch(number=0, names=("0.py",)):
    return {"head": "abc", "batch": number, "files": [
        {"filename": name, "status": "reviewed", "review": "No concrete issue found."} for name in names]}


def workflow():
    return yaml.load((ROOT / ".github/workflows/ai-code-review.yml").read_text(), Loader=yaml.BaseLoader)


def test_workflow_uses_paginated_api_and_trusted_checkout():
    jobs = workflow()["jobs"]
    assert "pull_request_target" in workflow()["on"]
    assert workflow()["on"]["workflow_dispatch"]["inputs"]["pr_number"]["required"] == "true"
    scripts = [s.get("with", {}).get("script", "") for s in jobs["prepare"]["steps"]]
    fetch = next(s for s in scripts if "pulls.listFiles" in s)
    assert "github.paginate(github.rest.pulls.listFiles" in fetch
    assert "per_page: 100" in fetch
    assert "before.changed_files" in fetch and "data.head_after = after.head.sha" in fetch
    for job in jobs.values():
        checkout = next(s for s in job["steps"] if s.get("uses") == "actions/checkout@v4")
        assert checkout["with"] == {"persist-credentials": "false"}
        assert "pull_request.head" not in json.dumps(job)
    assert jobs["review"]["strategy"]["max-parallel"] == "1"
    assert jobs["review"]["strategy"]["fail-fast"] == "false"


def test_workflow_keeps_failed_batch_artifacts_and_checks_staleness():
    jobs = workflow()["jobs"]
    for name in jobs:
        upload = next(s for s in jobs[name]["steps"] if s.get("uses") == "actions/upload-artifact@v4")
        assert upload["if"] == "always()"
        assert upload["with"]["overwrite"] == "true"
        assert upload["with"]["if-no-files-found"] == "error"
    summary = jobs["ai-code-review"]
    assert summary["if"] == "always()" and set(summary["needs"]) == {"prepare", "review"}
    post = next(s["with"]["script"] for s in summary["steps"] if s.get("uses") == "actions/github-script@v7")
    assert "github.paginate(github.rest.issues.listComments" in post
    assert "pr.head.sha !== summary.head" in post
    assert "summary.complete = false" in post
    assert "summary.errors.push('PR head changed" in post
    assert summary["steps"][-1]["run"].endswith("gate --summary review-summary/summary.json")


def test_more_than_100_files_are_partitioned_without_global_truncation(tmp_path):
    p = plan(103)
    batches = [review.run_batch(p, i, "trusted prompt", tmp_path / f"batch-{i}.json", "test-key",
                               request=ok, sleep=lambda _: None) for i in range(p["batches"])]
    summary = review.summarize(p, batches)
    assert summary["complete"] and summary["counts"] == {"reviewed": 103, "failed": 0, "unreviewable": 0}
    assert [r["filename"] for r in summary["files"]] == [f"{i}.py" for i in range(103)]


@pytest.mark.parametrize("mutate", [
    lambda raw: raw.update(changed_files=3),
    lambda raw: raw.update(head_after="different"),
    lambda raw: raw.update(files=[file(), file()], changed_files=2),
    lambda raw: raw.update(files=[{"filename": None}], changed_files=1),
    lambda raw: raw.update(files="not a list"),
])
def test_incomplete_or_stale_fetch_fails_closed(mutate):
    raw = {"head": "abc", "head_after": "abc", "changed_files": 1, "files": [file()]}
    mutate(raw)
    p = review.make_plan(raw)
    assert p["errors"]
    assert not review.summarize(p, [])["complete"]


def test_github_3000_file_limit_is_not_reported_as_complete():
    raw = {"head": "abc", "head_after": "abc", "changed_files": 3001,
           "files": [file(f"{i}.py") for i in range(3000)]}
    assert review.make_plan(raw)["errors"]


@pytest.mark.parametrize("overrides", [{"patch": None}, {"patch": ""}, {"additions": 2}, {"deletions": 0}])
def test_missing_or_partial_patch_remains_explicitly_unreviewable(overrides):
    record = review.review_file(file(**overrides), "prompt", "test-key", request=lambda *_: pytest.fail("API called"))
    assert record["status"] == "unreviewable"
    assert record["attempts"] == 0


def test_filename_quotes_and_newlines_are_data():
    named = file('a "quoted"\nfile.py')
    calls = []
    def request(payload, _key):
        calls.append(payload)
        return ok()
    record = review.review_file(named, "prompt", "test-key", request=request)
    assert record["filename"] == named["filename"] and record["status"] == "reviewed"
    assert json.loads(calls[0]["messages"][1]["content"].split("\n", 1)[1])["filename"] == named["filename"]


@pytest.mark.parametrize("first", [(429, "999"), (503, "")])
def test_transient_failure_retries_once_and_records_attempts(first):
    requests, sleeps = [], []
    def request(*_):
        requests.append(1)
        if len(requests) == 1:
            if isinstance(first, Exception):
                raise first
            return "", *first
        return ok()
    result = review.review_file(file(), "prompt", "test-key", request=request, sleep=sleeps.append)
    assert result["status"] == "reviewed" and result["attempts"] == 2
    assert len(sleeps) == 1 and 1 <= sleeps[0] <= 30


@pytest.mark.parametrize("status,expected_attempts", [(429, 2), (503, 2), (401, 1), (400, 1)])
def test_http_failure_is_not_silently_skipped(status, expected_attempts):
    result = review.review_file(file(), "prompt", "test-key",
                                request=lambda *_: ("", status, ""), sleep=lambda _: None)
    assert result["status"] == "failed" and result["attempts"] == expected_attempts
    assert result["reason"] == f"HTTP {status}"


def test_timeout_is_accounted_without_leaking_exception_text():
    def request(*_):
        raise TimeoutError("the-secret-key")
    result = review.review_file(file(), "prompt", "test-key", request=request, sleep=lambda _: None)
    assert result["status"] == "failed" and result["attempts"] == 1
    assert "the-secret-key" not in json.dumps(result)


def test_missing_api_key_is_a_failure_for_each_reviewable_file():
    result = review.review_file(file(), "prompt", "", request=lambda *_: pytest.fail("API called"))
    assert result["status"] == "failed" and result["attempts"] == 0


@pytest.mark.parametrize("body", [b"not json", b"{}", b"[]", b'{"choices":[{"finish_reason":"length","message":{"content":"partial review"}}]}', b'{"choices":[null]}', b'{"choices":[{"message":null}]}', b'{"choices":[]}',
                                 b'{"choices":[{"message":{"content":""}}]}',
                                 b'{"choices":[{"message":{"content":null}}]}'])
def test_malformed_or_empty_api_body_is_not_success(monkeypatch, body):
    class Response:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *_): return None
        def read(self, _): return body
    monkeypatch.setattr(review.urllib.request, "urlopen", lambda *_, **__: Response())
    result = review.review_file(file(), "prompt", "test-key", sleep=lambda _: None)
    assert result["status"] == "failed" and result["attempts"] == 2


def test_http_error_adapter_does_not_publish_api_body(monkeypatch):
    def fail(*_, **__):
        raise urllib.error.HTTPError(review.API_URL, 429, "secret", {"Retry-After": "3"}, None)
    monkeypatch.setattr(review.urllib.request, "urlopen", fail)
    assert review.request_review({}, "test-key") == ("", 429, "3")


def test_interrupted_batch_keeps_completed_and_pending_records(tmp_path):
    p = plan(2)
    calls = []
    def interrupted(*_):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return ok()
    output = tmp_path / "batch.json"
    with pytest.raises(KeyboardInterrupt):
        review.run_batch(p, 0, "prompt", output, "test-key", request=interrupted, sleep=lambda _: None)
    result = json.loads(output.read_text())
    assert [r["status"] for r in result["files"]] == ["reviewed", "pending"]
    summary = review.summarize(p, [result])
    assert not summary["complete"] and summary["counts"]["failed"] == 1


def test_missing_job_and_pending_record_fail_accounting():
    p = plan(6)
    batch = reviewed_batch(names=tuple(f"{i}.py" for i in range(4)))
    batch["files"].append({"filename": "4.py", "status": "pending"})
    summary = review.summarize(p, [batch])
    assert summary["counts"] == {"reviewed": 4, "failed": 2, "unreviewable": 0}
    assert not summary["complete"]


@pytest.mark.parametrize("batches", [
    [reviewed_batch(), reviewed_batch()],
    [dict(reviewed_batch(), head="different")],
    [dict(reviewed_batch(), batch=999)],
    [reviewed_batch(names=("not-in-plan.py",))],
])
def test_wrong_duplicate_or_foreign_batch_cannot_pass(batches):
    result = review.summarize(plan(), batches)
    assert not result["complete"] and result["errors"]


def test_current_head_must_match_plan():
    summary = review.summarize(plan(), [reviewed_batch()], current_head="new-head")
    assert not summary["complete"] and "stale" in summary["errors"][0]


def test_empty_success_text_cannot_count_as_a_review():
    batch = reviewed_batch()
    batch["files"][0]["review"] = " "
    summary = review.summarize(plan(), [batch])
    assert not summary["complete"] and summary["counts"]["failed"] == 1


def test_comment_is_bounded_and_full_report_is_not_truncated():
    p = plan(100)
    for item in p["files"]:
        item["filename"] += "文" * 1000
    summary = review.summarize(p, [])
    report, comment = review.render_report(summary, "https://example.test/run")
    assert len(comment.encode()) < 65000 and "List truncated" in comment
    assert summary["files"][-1]["filename"] in report
    assert "failed/missing: **100**" in comment


def test_cli_publishes_partial_coverage_without_failing_gate(tmp_path):
    download = tmp_path / "download"
    review.write_json(download / "plan.json", plan(2))
    review.write_json(download / "batch-0.json", reviewed_batch())
    out = tmp_path / "summary"
    assert review.main(["summarize", "--directory", str(download), "--output", str(out),
                        "--run-url", "https://example.test/run"]) == 0
    assert (out / "review_output.md").exists() and (out / "review_comment.md").exists()
    assert review.main(["gate", "--summary", str(out / "summary.json")]) == 0


def test_cli_missing_plan_is_reported(tmp_path, capsys):
    out = tmp_path / "summary"
    assert review.main(["summarize", "--directory", str(tmp_path / "missing"),
                        "--output", str(out), "--run-url", "https://example.test/run"]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert not summary["complete"] and summary["errors"]
    assert review.main(["gate", "--summary", str(out / "summary.json")]) == 1
    assert "::error title=AI review gate::" in capsys.readouterr().out


def test_failed_fetch_still_writes_plan_and_matrix(tmp_path, monkeypatch):
    output = tmp_path / "github-output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    result = review.main(["plan", "--input", str(tmp_path / "not-found.json"), "--output", str(tmp_path / "plan.json")])
    assert result == 1 and (tmp_path / "plan.json").exists()
    assert json.loads(output.read_text().split("=", 1)[1]) == {"include": [{"batch": 0}]}

def test_large_pr_reports_matrix_limit_without_generating_invalid_matrix():
    assert plan(1280)["batches"] == 256
    p = plan(1281)
    assert p["errors"] and p["batches"] == 1
    assert "256-job" in p["errors"][0] and "5 files per batch" in p["errors"][0]


@pytest.mark.parametrize("invalid", [[], None, {"head": "abc", "batch": 0, "files": [None]},
                                   {"head": "abc", "batch": 0, "files": [{"filename": {}}]}])
def test_malformed_batch_remains_an_explicit_failed_review(invalid):
    summary = review.summarize(plan(), [invalid])
    assert not summary["complete"] and summary["errors"]
    assert summary["counts"]["failed"] == 1


@pytest.mark.parametrize("text", ["bad json", "[]", '{"files": "invalid"}'])
def test_corrupt_plan_keeps_failure_summary(tmp_path, text):
    download = tmp_path / "download"
    download.mkdir()
    (download / "plan.json").write_text(text)
    out = tmp_path / "summary"
    assert review.main(["summarize", "--directory", str(download), "--output", str(out),
                        "--run-url", "https://example.test/run"]) == 0
    assert not json.loads((out / "summary.json").read_text())["complete"]
    assert (out / "review_output.md").exists()

@pytest.mark.parametrize("invalid", [[], {}])
def test_nonstring_status_keeps_failure_summary(invalid):
    batch = reviewed_batch()
    batch["files"][0]["status"] = invalid
    summary = review.summarize(plan(), [batch])
    assert not summary["complete"] and summary["counts"]["failed"] == 1


def test_one_failed_file_does_not_abandon_remaining_batch(tmp_path):
    requests = []
    def request(*_):
        requests.append(1)
        if len(requests) <= 2:
            raise ValueError("bad response")
        return ok()
    result = review.run_batch(plan(2), 0, "prompt", tmp_path / "batch.json", "test-key",
                              request=request, sleep=lambda _: None)
    assert [r["status"] for r in result["files"]] == ["failed", "reviewed"]
    summary = review.summarize(plan(2), [result])
    assert summary["counts"] == {"failed": 1, "reviewed": 1, "unreviewable": 0}
    assert not summary["complete"]


def test_longer_request_window_uses_smaller_batches_with_job_margin(monkeypatch):
    calls = []
    class Response:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *_): return None
        def read(self, _):
            return b'{"choices":[{"finish_reason":"stop","message":{"content":"No issue."}}]}'
    def urlopen(request, *, timeout):
        calls.append(timeout)
        return Response()
    monkeypatch.setattr(review.urllib.request, "urlopen", urlopen)
    assert review.request_review({}, "test-key") == ("No issue.", 200, "")
    assert calls == [180]
    p = plan(47)
    assert p["batch_size"] == 5 and p["batches"] == 10
    # Nominal socket timeout windows plus maximal backoff leave setup/upload margin.
    nominal_seconds = p["batch_size"] * (2 * calls[0] + 30) + p["batch_size"] - 1
    job_seconds = int(workflow()["jobs"]["review"]["timeout-minutes"]) * 60
    assert nominal_seconds <= job_seconds - 300


@pytest.mark.parametrize("first", [(429, "3"), (503, ""), ConnectionResetError("private API key/body")])
def test_each_request_records_sanitized_duration_and_outcome(first):
    ticks = iter((0.0, 10.0, 12.25, 30.0, 33.5))
    calls = []
    def request(*_):
        calls.append(1)
        if len(calls) == 1:
            if isinstance(first, Exception):
                raise first
            return "private API body", *first
        return ok()
    record = review.review_file(file(), "private prompt", "private-key", request=request,
                                sleep=lambda _: None, clock=ticks.__next__)
    outcome = type(first).__name__ if isinstance(first, Exception) else f"HTTP {first[0]}"
    assert record["request_attempts"] == [
        {"attempt": 1, "outcome": outcome, "elapsed_seconds": 2.25},
        {"attempt": 2, "outcome": "HTTP 200", "elapsed_seconds": 3.5},
    ]
    assert record["status"] == "reviewed" and "reason" not in record
    assert record["elapsed"] == 33.5
    assert "private" not in json.dumps(record)


@pytest.mark.parametrize("wrapped", [False, True])
def test_terminal_timeout_records_one_sanitized_attempt_without_retry(wrapped):
    ticks = iter((0.0, 0.0, 180.0))
    def request(*_):
        error = TimeoutError("private API key/body")
        raise urllib.error.URLError(error) if wrapped else error
    record = review.review_file(file(), "prompt", "test-key", request=request,
                                sleep=lambda _: pytest.fail("timeout must not retry"),
                                clock=ticks.__next__)
    assert record["status"] == "failed" and record["attempts"] == 1
    assert record["request_attempts"] == [
        {"attempt": 1, "outcome": "URLError" if wrapped else "TimeoutError", "elapsed_seconds": 180.0},
    ]
    assert record["elapsed"] == 180.0
    assert "private" not in json.dumps(record)


def test_saved_ten_file_plan_keeps_run_and_cli_summary_boundaries(tmp_path):
    old = plan(11)
    old.update(batch_size=10, batches=2)
    download = tmp_path / "download"
    review.write_json(download / "plan.json", old)
    batches = [review.run_batch(old, number, "prompt", download / f"batch-{number}.json", "test-key",
                               request=ok, sleep=lambda _: None) for number in range(2)]
    assert [[r["filename"] for r in batch["files"]] for batch in batches] == [
        [f"{i}.py" for i in range(10)], ["10.py"],
    ]
    assert review.summarize(old, batches)["complete"]
    out = tmp_path / "summary"
    assert review.main(["summarize", "--directory", str(download), "--output", str(out),
                        "--run-url", "https://example.test/run"]) == 0
    result = json.loads((out / "summary.json").read_text())
    assert result["complete"] and result["counts"] == {"reviewed": 11, "failed": 0, "unreviewable": 0}
    assert review.main(["gate", "--summary", str(out / "summary.json")]) == 0


@pytest.mark.parametrize("invalid", [0, -1, 6, 11, True, "10", None])
def test_invalid_saved_batch_size_fails_closed(tmp_path, invalid):
    saved = plan(1)
    saved["batch_size"] = invalid
    with pytest.raises(ValueError, match="batch size"):
        review.run_batch(saved, 0, "prompt", tmp_path / "batch.json", "test-key", request=ok)
    summary = review.summarize(saved, [reviewed_batch()])
    assert not summary["complete"] and summary["counts"]["failed"] == 1
    rebuilt = review.make_plan({**saved, "head_after": saved["head"]})
    assert rebuilt["errors"] and not review.summarize(rebuilt, [reviewed_batch()])["complete"]


@pytest.mark.parametrize("batch_size,timeout_seconds", [(5, 180), (10, 90)])
def test_real_adapter_keeps_each_plan_timeout_budget(tmp_path, monkeypatch, batch_size, timeout_seconds):
    calls = []
    class Response:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *_): return None
        def read(self, _):
            return b'{"choices":[{"finish_reason":"stop","message":{"content":"No issue."}}]}'
    def urlopen(request, *, timeout):
        calls.append(timeout)
        return Response()
    monkeypatch.setattr(review.urllib.request, "urlopen", urlopen)
    saved = plan(1)
    saved["batch_size"] = batch_size
    result = review.run_batch(saved, 0, "prompt", tmp_path / "batch.json", "test-key")
    assert result["files"][0]["status"] == "reviewed"
    assert calls == [timeout_seconds]


def write_review_inputs(tmp_path, p, prompt="prompt"):
    plan_path = tmp_path / "plan.json"
    prompt_path = tmp_path / "prompt.md"
    review.write_json(plan_path, p)
    prompt_path.write_text(prompt)
    return plan_path, prompt_path


def test_review_payload_uses_ecnu_plus_without_thinking():
    payloads = []
    def request(payload, _key):
        payloads.append(payload)
        return ok()
    assert review.review_file(file(), "prompt", "test-key", request=request)["status"] == "reviewed"
    assert payloads[0]["model"] == review.MODEL == "ecnu-plus"
    assert payloads[0]["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in payloads[0]
    assert payloads[0]["max_tokens"] == 8192


def test_truncated_response_is_a_file_failure_not_a_crash():
    def request(*_):
        raise http.client.IncompleteRead(b"partial", 10)
    result = review.review_file(file(), "prompt", "test-key", request=request, sleep=lambda _: None)
    assert result["status"] == "failed" and result["attempts"] == 2
    assert "IncompleteRead" in result["reason"]


def test_urlerror_wrapped_timeout_is_not_retried():
    def request(*_):
        raise urllib.error.URLError(TimeoutError("connect timed out"))
    result = review.review_file(file(), "prompt", "test-key", request=request, sleep=lambda _: None)
    assert result["status"] == "failed" and result["attempts"] == 1


def test_non_timeout_transport_error_retries_once():
    calls = []
    def request(*_):
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionResetError("reset")
        return ok()
    result = review.review_file(file(), "prompt", "test-key", request=request, sleep=lambda _: None)
    assert result["status"] == "reviewed" and result["attempts"] == 2


def test_elapsed_is_recorded_with_injected_clock():
    result = review.review_file(file(), "prompt", "test-key", request=ok, sleep=lambda _: None,
                                clock=iter([0.0, 0.0, 12.5]).__next__)
    assert result["status"] == "reviewed" and result["elapsed"] == 12.5
    skipped = review.review_file(file(patch=None, additions=0, deletions=0), "prompt", "test-key",
                                 request=ok, sleep=lambda _: None, clock=iter([5.0, 5.0]).__next__)
    assert skipped["status"] == "unreviewable" and skipped["elapsed"] == 0.0


def test_missing_key_warns_only_for_reviewable_files(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ECNU_API_KEY", raising=False)
    monkeypatch.delenv("SENSENOVA_API_KEY", raising=False)
    p = review.make_plan({"repository": "owner/repo", "pr_number": 1, "head": "abc", "head_after": "abc",
                          "changed_files": 3,
                          "files": [file("a.py"), file("b.py"),
                                    file("weights.bin", patch=None, additions=0, deletions=0)]})
    plan_path, prompt_path = write_review_inputs(tmp_path, p)
    assert review.main(["review", "--plan", str(plan_path), "--batch", "0",
                        "--prompt", str(prompt_path), "--output", str(tmp_path / "batch.json")]) == 0
    out = capsys.readouterr().out
    assert out.count("::warning title=AI review incomplete::") == 2
    assert "weights.bin" not in out


def test_annotation_escapes_untrusted_filename(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ECNU_API_KEY", raising=False)
    monkeypatch.delenv("SENSENOVA_API_KEY", raising=False)
    name = "100%\r\nodd.py"
    p = review.make_plan({"repository": "owner/repo", "pr_number": 1, "head": "abc", "head_after": "abc",
                          "changed_files": 1, "files": [file(name)]})
    plan_path, prompt_path = write_review_inputs(tmp_path, p)
    assert review.main(["review", "--plan", str(plan_path), "--batch", "0",
                        "--prompt", str(prompt_path), "--output", str(tmp_path / "batch.json")]) == 0
    out = capsys.readouterr().out
    warning = next(line for line in out.splitlines() if "AI review incomplete" in line)
    assert "%25" in warning and "%0D" in warning and "%0A" in warning
    assert "\r" not in out and all(line.startswith("::") for line in out.splitlines())


def test_batch_with_no_success_emits_error_and_still_exits_zero(tmp_path, monkeypatch, capsys):
    def failing(item, *_args, **_kwargs):
        return {"filename": item["filename"], "status": "failed", "attempts": 1,
                "reason": "HTTP 401", "elapsed": 1.0}
    monkeypatch.setattr(review, "review_file", failing)
    plan_path, prompt_path = write_review_inputs(tmp_path, plan(2))
    assert review.main(["review", "--plan", str(plan_path), "--batch", "0",
                        "--prompt", str(prompt_path), "--output", str(tmp_path / "batch.json")]) == 0
    out = capsys.readouterr().out
    assert "::error title=AI review batch failed::" in out
    assert out.count("::warning title=AI review incomplete::") == 2


@pytest.mark.parametrize("batch_size,timeout_seconds", [(5, 180), (10, 90)])
def test_slow_successful_file_warns_with_plan_budget(tmp_path, monkeypatch, capsys, batch_size, timeout_seconds):
    monkeypatch.setattr(review, "review_file", lambda item, *_a, **_k: {
        "filename": item["filename"], "status": "reviewed", "attempts": 1,
        "review": "ok", "elapsed": 61.0})
    saved = plan(1)
    saved["batch_size"] = batch_size
    plan_path, prompt_path = write_review_inputs(tmp_path, saved)
    assert review.main(["review", "--plan", str(plan_path), "--batch", "0",
                        "--prompt", str(prompt_path), "--output", str(tmp_path / "batch.json")]) == 0
    warning = capsys.readouterr().out
    assert "::warning title=AI review slow::" in warning
    assert f"{timeout_seconds}s budget" in warning


def test_summarize_tracks_batch_visibility_and_slowest():
    p = plan(6)
    batch = reviewed_batch(names=tuple(f"{i}.py" for i in range(5)))
    for index, record in enumerate(batch["files"]):
        record["elapsed"] = float(index)
    summary = review.summarize(p, [batch])
    assert summary["batches_planned"] == 2 and summary["batches_seen"] == 1
    assert summary["slowest"] == 4.0


def test_gate_warns_when_batch_artifacts_are_missing(tmp_path, capsys):
    p = plan(6)
    summary = review.summarize(p, [reviewed_batch(names=tuple(f"{i}.py" for i in range(5)))])
    path = tmp_path / "summary.json"
    review.write_json(path, summary)
    assert review.main(["gate", "--summary", str(path)]) == 0
    assert "::warning title=AI review incomplete::" in capsys.readouterr().out


def test_gate_failure_only_reacts_to_systemic_problems():
    assert review.gate_failure(review.summarize(plan(2), [reviewed_batch()])) is None
    assert review.gate_failure(review.summarize(plan(), []))
    assert review.gate_failure({"errors": ["boom"], "counts": {"reviewed": 1, "unreviewable": 0},
                                "expected_files": 1})
    unreviewable = review.make_plan({"repository": "owner/repo", "pr_number": 1, "head": "abc",
                                     "head_after": "abc", "changed_files": 1,
                                     "files": [file(patch=None, additions=0, deletions=0)]})
    batch = {"head": "abc", "batch": 0,
             "files": [{"filename": "a.py", "status": "unreviewable", "elapsed": 0.0}]}
    assert review.gate_failure(review.summarize(unreviewable, [batch])) is None
    assert review.gate_failure({}) and review.gate_failure({"errors": None})


def test_gate_fails_closed_when_summary_is_unreadable(tmp_path, capsys):
    (tmp_path / "bad.json").write_text("not json")
    for name in ("missing.json", "bad.json"):
        assert review.main(["gate", "--summary", str(tmp_path / name)]) == 1
    assert capsys.readouterr().out.count("::error title=AI review gate::") == 2


def test_partial_coverage_comment_explains_green_is_not_full_coverage():
    _, comment = review.render_report(review.summarize(plan(2), [reviewed_batch()]),
                                      "https://example.test/run")
    assert "Coverage: **INCOMPLETE**" in comment and "not full coverage" in comment


def test_review_refuses_a_plan_with_systemic_errors(tmp_path):
    plan_path, prompt_path = write_review_inputs(
        tmp_path, review.make_plan({"errors": ["PR head changed while fetching files."]}))
    with pytest.raises(ValueError):
        review.main(["review", "--plan", str(plan_path), "--batch", "0",
                     "--prompt", str(prompt_path), "--output", str(tmp_path / "batch.json")])
