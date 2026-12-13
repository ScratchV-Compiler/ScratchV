"""Read existing inference reports. Timing and validation come from independent records."""

import json
from collections import Counter


def _rows(data, key):
    rows = data.get(key, [])
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{key} 应为记录列表")
    return rows


def _obj(data, key):
    value = data.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"{key} 应为对象")
    return value


def _field(target, name, obj, key, path):
    if obj.get(key) is not None:
        target[name] = obj[key]
        target["field_sources"][name] = f"{path}.{key}"


def _case(row, path):
    case = {"name": row.get("name", "本次生成"), "source": path, "steps": [], "field_sources": {}}
    for key in ("prompt", "generated_text", "generated_token_ids", "stop_reason",
                "forward_count", "reference_passed", "max_abs",
                "comparison_wall_s", "steady_generation_and_validation_s", "session_start_s", "ort_s",
                "prefill_requests_s"):
        _field(case, key, row, key, path)
    timings = _obj(row, "timings")
    _field(case, "steady_generation_and_validation_s", timings, "generation_and_validation_s", path + ".timings")
    _field(case, "comparison_wall_s", timings, "first_case_with_session_start_s", path + ".timings")
    _field(case, "ort_s", timings, "ort_s", path + ".timings")
    return case


def _owners(cases, records, numeric, cached, active_case):
    """Uncached requests use global indices. Each numerical check uses a case-local step."""
    names = [c["name"] for c in cases] + [r["case"] for r in records + numeric if r.get("case") is not None]
    if any(not isinstance(name, str) for name in names) or (active_case is not None and not isinstance(active_case, str)):
        raise ValueError("用例名称应为字符串")
    by_name = {case["name"]: case for case in cases}
    if len(by_name) != len(cases):
        raise ValueError("报告含有重名用例，无法按名称关联请求")
    explicit_names = set(names)
    if active_case:
        explicit_names.add(active_case)
    sole_name = next(iter(explicit_names)) if len(explicit_names) == 1 else None
    positional_owners = []
    default_owner = sole_name
    if not cached:
        for case in cases:
            count = case.get("forward_count")
            if count is None and isinstance(case.get("generated_token_ids"), list):
                # Completed uncached turns emit one ID per forward, including EOS.
                count = len(case["generated_token_ids"])
            if type(count) is not int or count < 0:
                break
            positional_owners.extend([case["name"]] * min(count, len(records) - len(positional_owners)))
        else:
            # A failed or cancelled turn can leave additional runs after the last
            # completed result. It never extends the preceding turn.
            pending = explicit_names.difference(by_name)
            default_owner = next(iter(pending)) if len(pending) == 1 else None

    return by_name, sole_name, positional_owners, default_owner


def _steps(cases, records, records_path, numeric, numeric_path, *, cached, active_case=None):
    by_name, sole_name, positional_owners, default_owner = _owners(cases, records, numeric, cached, active_case)
    checks = {}
    for i, row in enumerate(numeric):
        name = row.get("case") or sole_name
        step = row.get("step", i if name == sole_name else None)
        if type(step) is not int or step < 0:
            raise ValueError("数值校验步号应为非负整数")
        key = (name, step)
        if key in checks:
            raise ValueError("数值校验记录存在重复的用例和步号")
        checks[key] = (row, f"{numeric_path}[{i}]")

    next_step = Counter()
    controls = []
    for i, row in enumerate(records):
        source = f"{records_path}[{i}]"
        if cached:
            kind = row.get("kind")
            phase = {2: "prefill", 3: "decode"}.get(kind) if type(kind) is int else None
            if kind is None and row.get("phase") in ("prefill", "decode"):
                phase = row["phase"]
            if not phase:
                controls.append({"kind": kind, "request": row.get("request"), "source": source,
                                 "passed": row.get("passed"), "total_s": row.get("total_s")})
                continue
        else:
            phase = "forward"
        name = row.get("case")
        if not name and i < len(positional_owners):
            name = positional_owners[i]
        name = name or default_owner or "未归属请求"
        if name not in by_name:
            case = _case({"name": name}, source)
            by_name[name] = case
            cases.append(case)
        step_index = next_step[name]
        next_step[name] += 1
        step = {"phase": phase, "source": source, "field_sources": {}, "passed": None,
                "step": step_index, "request_passed": row.get("passed")}
        _field(step, "total_s", row, "total_s" if cached else "qemu_wall_s", source)
        _field(step, "forward_s", row, "forward_s" if cached else "forward_wall_s", source)
        check, path = checks.get((name, step_index), ({}, None))
        valid_length = row.get("committed_after" if cached else "valid_length")
        if (path and check.get("phase", phase) == phase
                and (cached or row.get("step", i) == i)
                and (valid_length is None or check.get("valid_length", valid_length) == valid_length)):
            step["numeric_source"] = path
            for key in ("qemu_token_id", "ort_token_id", "atol", "greedy_equal", "elements_compared"):
                _field(step, key, check, key, path)
            error_key = "max_abs" if "max_abs" in check else "max_abs_error"
            _field(step, "max_abs", check, error_key, path)
            if isinstance(check.get("passed"), bool):
                _field(step, "passed", check, "passed", path)
        by_name[name]["steps"].append(step)
    for case in cases:
        prefill = [s for s in case["steps"] if s["phase"] == "prefill"]
        if len(prefill) == 1 and "prefill_requests_s" not in case:
            _field(case, "prefill_requests_s", prefill[0], "total_s", prefill[0]["source"])
    return controls


def _raw(data):
    cached = data.get("kv_cache") is True
    session = _obj(data, "session")
    status = data["status"]
    # Older KV reports could record PASS before writing the generated text to stdout.
    if status == "PASS" and (data.get("error") or data.get("passed") is False
                             or session.get("passed") is False or session.get("exit_code")):
        status = "FAIL"
    group = {"key": "run", "title": "使用 KV 缓存" if cached else "不使用 KV 缓存", "cached": cached,
             "status": status, "source": "$", "memory": {}, "field_sources": {}}
    _field(group, "cli_elapsed_s", data, "elapsed_seconds", "$")
    cases = [_case(row, f"$.cases[{i}]") for i, row in enumerate(_rows(data, "cases"))]
    if not cases and isinstance(data.get("result"), dict):
        case = _case(data["result"], "$.result")
        case["name"] = data["result"].get("name", data.get("active_case") or "本次生成")
        cases.append(case)
    timings = _obj(data, "timings")
    _field(group, "session_start_s", timings, "session_start_s", "$.timings")
    if "session_start_s" not in group:
        _field(group, "session_start_s", session, "startup_s", "$.session")
    if len(cases) == 1 and "result" in data:
        _field(cases[0], "generation_total_s", _obj(data, "generation_timings"), "total_s", "$.generation_timings")
    if cases and "session_start_s" in group:
        if len(cases) == 1 or "comparison_wall_s" in cases[0]:
            cases[0]["session_start_s"] = group["session_start_s"]
            cases[0]["field_sources"]["session_start_s"] = group["field_sources"]["session_start_s"]
    if "runs" in data:
        runs, path = _rows(data, "runs"), "$.runs"
    else:
        runs, path = _rows(session, "requests"), "$.session.requests"
    numeric = _rows(data, "numeric_steps")
    if not cases and not data.get("active_case") and (runs or numeric):
        if not any(row.get("case") for row in runs + numeric):
            cases.append(_case({}, path if runs else "$.numeric_steps"))
    group["controls"] = _steps(cases, runs, path, numeric, "$.numeric_steps", cached=cached,
                                active_case=data.get("active_case"))
    group["cases"] = cases
    build = _obj(data, "build")
    env = {"cores": data.get("cores", data.get("harts")), "qemu": _obj(build, "versions").get("qemu"),
           "arithmetic": data.get("arithmetic") or data.get("dtype"), "model": data.get("model")}
    return {"status": status, "environment": {k: v for k, v in env.items() if v is not None},
            "groups": [group]}


def _summary(data):
    groups = []
    for key, group in _obj(data, "groups").items():
        if not isinstance(group, dict):
            raise ValueError("运行组应为对象")
        path = f"$.groups[{json.dumps(key, ensure_ascii=False)}]"
        cases = [_case(row, f"{path}.cases[{i}]") for i, row in enumerate(_rows(group, "cases"))]
        actual = {row.get("name"): (row, f"{path}.actual_results[{i}]")
                  for i, row in enumerate(_rows(group, "actual_results"))}
        for case in cases:
            row, where = actual.get(case["name"], ({}, ""))
            for field in ("prompt", "forward_count", "reference_passed"):
                _field(case, field, row, field, where)
        runs = _rows(group, "run_records")
        cached = any("kind" in run for run in runs) or any("prefill_requests_s" in c for c in cases)
        controls = _steps(cases, runs, path + ".run_records", _rows(group, "numeric_steps"),
                          path + ".numeric_steps", cached=cached)
        groups.append({"key": key, "cached": cached, "title": group.get("title", key), "status": group.get("status"),
                       "source": path, "cli_elapsed_s": group.get("cli_elapsed_s"),
                       "memory": _obj(group, "memory"),
                       "controls": controls, "cases": cases})
    return {"status": data["status"], "environment": _obj(data, "environment"), "groups": groups}


def _archive(data):
    full = _obj(data, "full_qwen3_0_6b")
    qemu = _obj(full, "qemu")
    validation = _obj(_obj(full, "stages"), "qemu")
    status = validation.get("status")
    if not full or not qemu or not isinstance(status, str):
        raise ValueError("KV 归档缺少完整模型 QEMU 运行或状态")
    path = "$.full_qwen3_0_6b"
    case = _case(qemu, path + ".qemu")
    for key, raw_key in (("comparison_wall_s", "validation_stage_s"), ("session_start_s", "startup_s"),
                         ("max_logits_abs", "max_logits_abs"), ("max_valid_kv_abs", "max_valid_kv_abs")):
        _field(case, key, qemu, raw_key, path + ".qemu")
    _field(case, "max_abs", validation, "max_abs", path + ".stages.qemu")
    _field(case, "atol", full, "atol", path)
    _field(case, "generation_total_s", _obj(full, "generation_timings"), "total_s", path + ".generation_timings")
    cases = [case]
    controls = _steps(cases, _rows(qemu, "requests"), path + ".qemu.requests", [], "", cached=True)
    env = {"cores": qemu.get("cores"), "arithmetic": _obj(full, "model_source").get("dtype"),
           "qemu": _obj(_obj(full, "compiler"), "versions").get("qemu"), "model": full.get("model")}
    group = {"key": "full_qwen3_0_6b", "cached": True, "title": "使用 KV 缓存", "status": status,
             "source": path, "memory": {}, "cases": cases, "controls": controls}
    return {"status": status, "environment": {k: v for k, v in env.items() if v is not None}, "groups": [group]}


def read_profile(data: dict) -> dict:
    """Recognize supported report shapes, with an explicit error for other versions."""
    if isinstance(data, dict) and data.get("schema") == "scratchv.kv-cache-performance-report.v1":
        return _archive(data)
    if (isinstance(data, dict) and "schema" not in data
            and type(data.get("schema_version")) is int and data["schema_version"] == 1
            and isinstance(data.get("status"), str)):
        if isinstance(data.get("groups"), dict) and ("comparisons" in data or "measurement_kind" in data):
            return _summary(data)
        is_kv = data.get("kv_cache") is True and any(
            key in data for key in ("result", "numeric_steps", "cases", "runs", "session", "build", "stage", "execution"))
        is_uncached = "cases" in data and "runs" in data and (
            "qemu_forwards" in data or data.get("mode") in ("chat", "raw"))
        if is_kv or is_uncached:
            return _raw(data)
    raise ValueError("不支持的报告格式或版本。支持推理 report.json、W6 KV 集成报告和 KV 完整模型归档。")
