"""Render a ScratchV inference report as a standalone, offline HTML file."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from html import escape
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from probes.profile_data import read_profile
from probes.w3_common import atomic_text


COUNTRIES = {"france": "法国", "germany": "德国", "japan": "日本"}
IMPLEMENTATIONS = {
    "uncached-france": "不使用 KV 缓存",
    "kv-original-france": "原版 KV 缓存",
    "kv-optimized-suite": "W6 优化版 KV 缓存",
}
STATUS = {
    "PASS": "运行通过", "FAIL": "运行失败", "CANCELLED": "已取消",
    "RUNNING": "运行中", "BUILD_ONLY": "仅完成编译", "NOT_RUN": "未运行",
    "PARTIAL": "采样不完整", "COMPLETE": "采样完整",
}
OPERATORS = {
    "entry_checks": "输入检查", "matmul_dense": "全连接层矩阵乘法",
    "attention_fused": "融合注意力计算", "attention_qk": "注意力分数",
    "attention_pv": "注意力加权求和", "matmul_other": "其他矩阵乘法",
    "transpose_concat": "转置与拼接", "softmax": "归一化（Softmax）",
    "lm_head": "词表输出层", "other_ops": "其他运算", "output_checks": "输出检查",
    "output_copy": "复制输出", "unclassified": "未分类",
}


def text(value):
    return "—" if value is None else escape(str(value))


def number(value, digits=3):
    if value is None:
        return "—"
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("耗时、速度和误差需要有效的数字")
    if value and abs(value) < 10 ** -digits:
        return f"{value:.3g}"
    return f"{value:,.{digits}f}"


def error_text(value):
    if value is None:
        return "—"
    # Show small errors as decimals. Keep the original precision available on hover.
    shown = number(value, 8)
    if "e" not in shown:
        shown = shown.rstrip("0").rstrip(".")
    return f'<span title="{text(value)}">{shown}</span>'


def source(path):
    return f'<small class="ref">{text(path)}</small>' if path else ""


def table(labels, rows):
    head = "".join(f"<th>{label}</th>" for label in labels)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def metric(label, value, unit, detail, path, *, accent=False):
    color = " accent" if accent else ""
    return f"""<div class="metric"><div class="label">{label}</div>
        <div class="value{color}">{value}<small>{unit}</small></div>
        <small>{detail}</small>{source(path)}</div>"""


def case_metrics(case, group, total_key, decode):
    paths = case["field_sources"]
    total = case.get(total_key)
    tokens = case.get("generated_token_ids")
    steps = case["steps"]
    checks = [s for s in steps if s.get("max_abs") is not None]
    has_result = (group["status"] == "PASS" and bool(tokens) and case.get("reference_passed") is not False
                  and all(s["request_passed"] is not False and s["passed"] is not False
                          and s.get("greedy_equal") is not False for s in steps))
    cards = []
    if total is not None:
        scope = "生成与校验用时" if "max_abs" in case or checks else "生成用时"
        if group["key"] == "full_qwen3_0_6b":
            scope = "整轮验证用时"
        note = "含模拟器启动" if total_key == "comparison_wall_s" and case.get("session_start_s") else ""
        if has_result and total > 0:
            note = f'{len(tokens)} 个 token · 平均 {len(tokens) / total:.3g} token/s'
        cards.append(metric(scope, number(total), "秒", note, paths[total_key]))
    elif case["steps"] and all(s.get("total_s") is not None for s in case["steps"]):
        requests = sum(s["total_s"] for s in case["steps"])
        cards.append(metric("本例请求合计", number(requests), "秒", "只统计下方各步请求", "逐步明细中的请求用时之和"))
    if not group["cached"] and tokens is not None:
        cards.append(metric("生成长度", str(len(tokens)), "个 token", "每一步都重新计算全部输入",
                            paths["generated_token_ids"]))
    if "prefill_requests_s" in case:
        cards.append(metric("处理提示词", number(case["prefill_requests_s"]), "秒",
                            "首次请求用时", paths["prefill_requests_s"]))
    if (has_result and decode and steps[0]["phase"] == "prefill" and len(tokens) == len(steps) == len(decode) + 1
            and all(s["request_passed"] is True for s in steps) and all(s.get("total_s") is not None for s in decode)):
        elapsed = sum(s["total_s"] for s in decode)
        if elapsed > 0:
            cards.append(metric("后续生成速度", number(len(decode) / elapsed), "token/s",
                                f"每个 token 的平均请求用时 {number(elapsed / len(decode))} 秒",
                                "后续请求数 ÷ 后续请求总秒数，见逐步明细", accent=True))
    worst = max(checks, key=lambda s: s["max_abs"], default=None)
    error = case.get("max_abs", worst["max_abs"] if worst else None)
    if error is not None:
        path = paths.get("max_abs") or worst["field_sources"]["max_abs"]
        limit = worst.get("atol") if worst else case.get("atol")
        detail = f"误差阈值 {error_text(limit)}" if limit is not None else "与参考结果对比"
        cards.append(metric("最大绝对误差", error_text(error), "", detail, path))
    else:
        cards.append(metric("数值校验", "未记录", "", "报告未给出误差", ""))
    return '<div class="metrics">' + "".join(cards) + "</div>"


def time_breakdown(case, total_key, cached):
    """Only use disjoint parts of the selected wall time. Never add forward to request."""
    total = case.get(total_key)
    if not total or total <= 0:
        return ""
    steps = case["steps"]
    parts = []
    if cached and "prefill_requests_s" in case:
        parts.append(("处理提示词", case["prefill_requests_s"], "mint"))
    phase = "decode" if cached else "forward"
    runs = [s for s in steps if s["phase"] == phase]
    if runs and all(s.get("total_s") is not None for s in runs):
        parts.append(("后续请求" if cached else "QEMU 运行", sum(s["total_s"] for s in runs), "blue"))
    if case.get("ort_s"):
        parts.append(("参考计算", case["ort_s"], "gold"))
    if total_key == "comparison_wall_s" and case.get("session_start_s"):
        parts.append(("启动模拟器", case["session_start_s"], "purple"))
    if not parts:
        return ""
    remainder = total - sum(value for _, value, _ in parts)
    if remainder < -1e-7 or any(value < 0 for _, value, _ in parts):
        return '<div class="panel">各项用时合计超过总时间，请核对报告的计时范围。</div>'
    if remainder > 1e-7:
        parts.append(("其他用时", remainder, "muted"))
    legend, stops = [], []
    position = 0
    for label, value, color in parts:
        fraction = 100 * value / total
        stops.append(f"var(--{color}) {position}% {position + fraction}%")
        position += fraction
        legend.append(f"""<div class="key"><i class="dot" style="--color:var(--{color})"></i>
            <span>{label}</span><b>{number(value)} 秒</b><small>{fraction:.2f}%</small></div>""")
    biggest, seconds, _ = max(parts, key=lambda part: part[1])
    refs = [case["field_sources"][key] for key in (total_key, "prefill_requests_s", "ort_s", "session_start_s")
            if key in case["field_sources"]]
    notes = []
    if case.get("ort_s"):
        notes.append("参考计算用于核对模型输出。")
    if remainder > 1e-7:
        notes.append("总用时减去已列各项，剩余时间归入“其他”。")
    return f"""<section class="panel chart"><h2>时间花在哪</h2>
        <div class="chart-body">
          <div class="ring" style="background:conic-gradient({','.join(stops)})">
            <div class="center"><strong>{seconds / total:.2%}</strong><small>{biggest}</small></div>
          </div>
          <div class="legend">{''.join(legend)}</div>
        </div>
        <p class="note">{''.join(notes)}</p>{source(' · '.join(refs) + ' · 请求用时见逐步明细')}</section>"""


def step_chart(steps, cached):
    timed = [s["total_s"] for s in steps if s.get("total_s") is not None]
    if not timed:
        return ""
    # Four equally spaced intervals, with room for a label above the tallest bar.
    interval = (max(timed) or 1) / 4
    scale = 10 ** math.floor(math.log10(interval))
    interval = math.ceil(interval * 1.08 / scale * 2) * scale / 2
    top = 4 * interval
    ticks = "".join(f"<span>{interval * i:g}</span>" for i in range(4, -1, -1))
    bars = []
    for step in steps:
        seconds = step.get("total_s")
        index = step["step"] + 1
        label = number(seconds, 2) if seconds is None or seconds >= .1 else f"{seconds:.3g}"
        height = 100 * seconds / top if seconds is not None else 0
        title = f"第 {index} 步请求 · {number(seconds)} 秒"
        bars.append(f"""<div class="bar-col" tabindex="0" title="{title}">
            <div class="bar" style="height:{height}%"><span>{label}</span></div>
            <small>#{index}</small></div>""")
    heading = "后续请求用时" if cached else "每一步的请求用时"
    note = ("图中只列出处理提示词之后的请求。" if cached else
            "每一步都启动 QEMU，重新计算已有的全部输入。")
    return f"""<section class="panel chart">
        <div class="section-title"><h2>{heading}</h2><small>单位 · 秒</small></div>
        <div class="plot"><div class="axis">{ticks}</div>
        <div class="scroll"><div class="bars">{''.join(bars)}</div></div></div>
        <p class="note">{note}</p>{source('每步请求用时，见逐步明细')}</section>"""


def step_details(case, cached):
    phases = {"prefill": "处理提示词", "decode": "后续请求", "forward": "完整前向"}
    rows = []
    tokens = case.get("generated_token_ids", [])
    for s in case["steps"]:
        i = s["step"]
        token = s.get("qemu_token_id", tokens[i] if i < len(tokens) else None)
        result = "未记录"
        if s["request_passed"] is False:
            result = '<span class="fail">请求失败</span>'
        elif s["passed"] is False or s.get("greedy_equal") is False:
            result = '<span class="fail">未通过</span>'
        elif s["passed"] is True:
            result = '<span class="pass">通过</span>'
        elif s.get("greedy_equal") is True:
            result = "选词一致"
        rows.append([str(i + 1) + source(s["source"]) + source(s.get("numeric_source")), phases[s["phase"]],
                     number(s.get("total_s")), number(s.get("forward_s")), text(token),
                     text(s.get("ort_token_id")), error_text(s.get("max_abs")), result])
    if not rows:
        return ""
    grid = table(["顺序", "阶段", "请求用时（秒）", "其中前向用时（秒）", "模型选词 ID", "参考 ID", "最大绝对误差", "校验"], rows)
    passed = sum(s["passed"] is True for s in case["steps"])
    info = f" · {passed}/{len(rows)} 步校验通过" if any(s["passed"] is not None for s in case["steps"]) else ""
    bad = any(s["passed"] is False or s["request_passed"] is False or s.get("greedy_equal") is False
              for s in case["steps"])
    start = "发出计算请求" if cached else "启动 QEMU"
    sizes = {s["elements_compared"] for s in case["steps"] if "elements_compared" in s}
    scope = ""
    if len(sizes) == 1:
        count = sizes.pop()
        where = "当前位置" if cached else "全部位置"
        scope = f"每步校验{where}的 {count:,} 个输出分数。"
    return f"""<details {'open' if bad else ''}><summary>逐步明细{info}</summary>{grid}
        <p class="note">前向用时从{start}算到收到完成信号，已包含在请求用时内。{scope}
        ID 是每个 token 在词表中的编号。横线表示报告未记录该项。</p></details>"""


def case_view(case, group):
    steps = case["steps"]
    cached = group["cached"]
    decode = [s for s in steps if s["phase"] == "decode"]
    total_key = next((key for key in ("comparison_wall_s", "steady_generation_and_validation_s", "generation_total_s")
                      if key in case), None)
    metrics = case_metrics(case, group, total_key, decode)
    stages = time_breakdown(case, total_key, cached)
    chart = step_chart(decode if cached else steps, cached)
    charts = f'<div class="charts">{stages}{chart}</div>' if chart or stages else ""
    stop = {"max_new_tokens": "已达到设定的生成长度", "eos": "遇到结束标记",
            "capacity": "上下文已满"}.get(case.get("stop_reason"), case.get("stop_reason"))
    examples = []
    for key, label in (("prompt", "输入"), ("generated_text", "生成内容")):
        if key in case:
            examples.append(f'<div class="sample"><small>{label}</small><p>{text(case[key])}</p>'
                            f'{source(case["field_sources"][key])}</div>')
    example = f'<div class="pair">{"".join(examples)}</div>' if examples else ""
    hint = ""
    if case.get("reference_passed") is False:
        hint = '<p class="fail">生成结果与预期不一致，请核对文字、token 编号和停止原因。</p>'
    note = ""
    if group["key"] == "full_qwen3_0_6b":
        note = (f'<p class="note">模型输出分数的最大误差为 {error_text(case.get("max_logits_abs"))}，'
                f'有效 KV 缓存的最大误差为 {error_text(case.get("max_valid_kv_abs"))}。</p>'
                + source("$.full_qwen3_0_6b.qemu · max_logits_abs / max_valid_kv_abs"))
    if cached and total_key:
        startup = "包含" if total_key == "comparison_wall_s" and case.get("session_start_s") else "不含"
        note += f'<p class="note">本例总用时{startup}模拟器启动时间。一个 token 是模型一次输出的一小段文字，也可能只是标点。</p>'
    return f"""{metrics}{charts}<section class="panel">
        <div class="section-title"><h2>生成结果</h2><small>{text(stop) if stop else ''}</small></div>
        {hint}{example}{note}{step_details(case, cached)}{source(case['source'])}</section>"""


def group_name(group):
    return text(IMPLEMENTATIONS.get(group["key"], group["title"]))


def comparison_view(data, groups):
    comparisons = data.get("comparisons")
    if not comparisons:
        return ""
    names = {g["key"]: group_name(g) for g in groups}
    times, rows = {}, []
    for i, row in enumerate(comparisons):
        before, after = row["baseline"], row["candidate"]
        if row.get("status") != "PASS":
            continue
        times[before] = row["baseline_wall_s"]
        times[after] = row["candidate_wall_s"]
        rows.append([text(row["comparison"]) + source(f"$.comparisons[{i}]"),
                     number(times[before]), number(times[after]), f'{number(row["speedup"])} 倍',
                     f'{number(row["reduction_percent"], 2)}%'])
    if not rows:
        return ""
    bars = []
    colors = {"uncached-france": "muted", "kv-original-france": "blue", "kv-optimized-suite": "mint"}
    for key, elapsed in times.items():
        width = 100 * elapsed / max(times.values())
        bars.append(f"""<div class="compare"><span>{names[key]}</span>
            <div class="track"><i style="width:{width}%;--color:var(--{colors.get(key, 'blue')})"></i></div>
            <b>{number(elapsed)} 秒</b></div>""")
    grid = table(["优化内容", "优化前（秒）", "优化后（秒）", "加速倍数", "用时减少"], rows)
    france = next((c for g in groups for c in g["cases"] if c["name"] == "france"), None)
    description = ""
    if france and "generated_token_ids" in france:
        description = f'法国用例 · 生成 {len(france["generated_token_ids"])} 个 token · '
    return f"""<section class="panel" id="compare"><h2>性能对比</h2>
        <p class="note">{description}包括模拟器启动和结果校验，编译单独计时。</p>
        {''.join(bars)}{grid}
        <p class="note">启用 KV 缓存后，模型会复用之前的计算结果。此次还复用了模拟器进程，并缩小了输出范围。</p>
        </section>"""


def operator_view(data):
    profile = data.get("operator_profile") or {}
    charts = []
    for phase, name, color in (("prefill", "处理提示词", "mint"), ("decode", "后续生成", "blue")):
        stats = profile.get("phases", {}).get(phase)
        if not stats:
            continue
        parts = sorted(stats["groups_fraction"].items(), key=lambda item: item[1], reverse=True)
        lines = []
        for key, ratio in parts:
            if ratio == 0:
                continue
            value = stats["groups_mean_s"].get(key)
            lines.append(f"""<div class="rank"><span>{text(OPERATORS.get(key, key))}</span>
                <div class="track"><i style="width:{ratio:.5%};--color:var(--{color})"></i></div>
                <small>{number(value)} 秒</small><b>{ratio:.2%}</b></div>""")
        charts.append(f"""<div><div class="section-title"><h3>{name}</h3>
            <small>{text(stats['calls'])} 次 · 平均 {number(stats['guest_model_mean_s'])} 秒</small></div>
            {''.join(lines)}{source(f'$.operator_profile.phases.{phase} · groups_mean_s / groups_fraction')}</div>""")
    if not charts:
        return ""
    scope = "以下数据来自单独的计时实验。"
    if "France 2 tokens" in profile.get("scope", ""):
        scope = "单独计时的法国用例只生成了 2 个 token。"
    return f"""<section class="panel" id="ops"><h2>算子耗时</h2>
        <p class="note">{scope}每列按该阶段的总用时计算占比。</p>
        <div class="columns">{''.join(charts)}</div></section>"""


def resource_view(data, groups):
    rows = []
    for group in groups:
        mem = group["memory"]
        if not mem:
            continue
        status = mem.get("status")
        quality = text(STATUS.get(status, status))
        if status == "PARTIAL":
            quality = f'<span class="warn">{quality}</span>'
        peak = mem.get("combined_peak_bytes")
        rows.append([group_name(group) + source(group["source"] + ".memory"), str(len(group["cases"])),
                     number(group["cli_elapsed_s"]), number(peak / 1e9, 2) if peak is not None else "—",
                     text(mem.get("samples")), text(mem.get("read_errors")), text(mem.get("exit_races")), quality])
    sections = []
    if rows:
        grid = table(["运行方式", "用例数", "程序总用时（秒）", "内存峰值（GB）", "采样次数", "读取失败", "进程已退出", "采样情况"], rows)
        sections.append(f"""<h2>整次运行的内存和用时</h2>{grid}
            <p class="note">峰值取同一时刻主程序和 QEMU 的常驻内存之和，共享内存可能重复计入。各组用例数不同，峰值仅供参考。</p>""")
    session = data.get("session") or data.get("full_qwen3_0_6b", {}).get("qemu", {})
    peak = session.get("sampled_peak_qemu_rss_bytes")
    if peak is not None or session.get("qemu_rss_availability"):
        where = "$.session" if "session" in data else "$.full_qwen3_0_6b.qemu"
        samples = session.get("qemu_rss_observed_samples")
        errors = session.get("qemu_rss_sample_errors")
        detail = f"共采样 {text(samples)} 次，读取失败 {text(errors)} 次。" if samples is not None else ""
        if session.get("qemu_rss_availability") == "partial":
            detail += '<span class="warn">采样不完整。</span>'
        result = f"QEMU 常驻内存的采样峰值为 {number(peak / 1e9, 2)} GB。" if peak is not None else "未采集到内存峰值。"
        sections.append(f"""<h2>模拟器内存</h2><p>{result}{detail}</p>
            {source(where + '.sampled_peak_qemu_rss_bytes')}""")
    builds = data.get("builds", {})
    if data.get("build"):
        builds = {"build": data["build"]}
    if "full_qwen3_0_6b" in data:
        builds = {"full_qwen3_0_6b.compiler": data["full_qwen3_0_6b"].get("compiler", {})}
    labels = {"kv-original-build": "原版 KV 缓存", "kv-optimized-build": "W6 优化版 KV 缓存"}
    rows = []
    for key, entry in builds.items():
        if entry.get("compile_seconds") is None:
            continue
        path = f"$.builds.{key}" if "builds" in data else f"$.{key}"
        row = [labels.get(key, "模型程序") + source(path), number(entry["compile_seconds"])]
        for name in ("prefill_workspace_bytes", "decode_workspace_bytes"):
            size = entry.get(name)
            row.append(number(size / 2**20, 2) if size is not None else "—")
        rows.append(row)
    if rows:
        labels = ["构建", "编译与链接（秒）", "处理提示词（MiB）", "后续生成（MiB）"]
        if all(row[2:] == ["—", "—"] for row in rows):
            sections.append(f'<h2>编译用时</h2>{table(labels[:2], [row[:2] for row in rows])}')
        else:
            sections.append(f"""<h2>编译用时与临时内存</h2>{table(labels, rows)}
                <p class="note">工作区是模型计算时预留的临时内存。复用已编译的程序时可以跳过编译。</p>""")
    if not sections:
        return ""
    return '<section id="resources" class="stack">' + "".join(f'<div class="panel">{s}</div>' for s in sections) + '</section>'


def case_name(case):
    name = case["name"]
    if re.fullmatch(r"turn-\d+", name):
        return f"第 {int(name[5:]) + 1} 轮"
    return text(COUNTRIES.get(name, name))


def group_view(group):
    cases = group["cases"]
    failures = []
    for control in group["controls"]:
        if control["passed"] is False:
            action = {1: "重置缓存", 4: "关闭模拟器"}.get(control["kind"], "会话操作")
            failures.append(f'<p class="fail">{action}失败。{source(control["source"])}</p>')
    alerts = "".join(failures)
    if not cases:
        notice = "仅完成编译，尚未运行推理。" if group["status"] == "BUILD_ONLY" else "本次运行没有生成记录。"
        return f'<section class="group panel">{alerts}{notice}</section>'
    controls = ""
    if len(cases) > 1:
        buttons = "".join(f'<button type="button" aria-pressed="{str(i == 0).lower()}">{case_name(c)}</button>'
                          for i, c in enumerate(cases))
        controls = f'<div class="tabs" role="group" aria-label="选择用例">{buttons}</div>'
    elif cases[0]["name"] != "本次生成":
        controls = f'<span class="muted">{case_name(cases[0])}</span>'
    views = "".join(f'<div class="stack case" {"" if i == 0 else "hidden"}>{case_view(case, group)}</div>'
                    for i, case in enumerate(cases))
    if group["key"] == "run" and group.get("cli_elapsed_s") is not None:
        elapsed = number(group["cli_elapsed_s"])
        controls += f'<small>整个程序用时 {elapsed} 秒{source("$.elapsed_seconds")}</small>'
    choices = f'<div class="choices between">{controls}</div>' if controls else ""
    return f'<div class="group stack">{alerts}{choices}{views}</div>'


def failure_message(data, status):
    if status not in ("FAIL", "CANCELLED"):
        return ""
    session = data.get("session") or {}
    if session.get("exit_code"):
        if status == "CANCELLED":
            return f'<p class="warn">运行已取消。QEMU 退出码为 {text(session["exit_code"])}。{source("$.session.exit_code")}</p>'
        return f'<p class="fail">QEMU 异常退出，退出码为 {text(session["exit_code"])}。{source("$.session.exit_code")}</p>'
    if data.get("status") == "PASS":
        return '<p class="fail">报告中的通过标记与错误记录不一致。请检查原报告，本次不显示生成速度。</p>'
    stages = {
        "prepare": "准备模型", "build": "编译模型", "oracle_prepare": "准备参考结果",
        "session_start": "启动模拟器", "generation": "生成文字", "reference_contract": "检查固定用例",
        "conversation_prepare": "准备对话", "fma_preflight": "检查浮点计算",
    }
    stage = stages.get(data.get("stage"))
    if stage:
        return f'<p class="warn">程序在{stage}时停止，具体原因见原报告的 error 字段。</p>'
    return ""


SCRIPT = """
const selector = document.getElementById('implementation');
const groups = document.querySelectorAll('.group');
function selectGroup() {
  groups.forEach((group, i) => group.hidden = i !== selector.selectedIndex);
}
if (selector) {
  selector.addEventListener('change', selectGroup);
  selectGroup();
}
for (const group of groups) {
  const buttons = group.querySelectorAll('.tabs button');
  const cases = group.querySelectorAll('.case');
  buttons.forEach((button, i) => button.addEventListener('click', () => {
    buttons.forEach((tab, j) => tab.setAttribute('aria-pressed', i === j));
    cases.forEach((view, j) => view.hidden = i !== j);
  }));
}
const fields = document.getElementById('fields');
fields.addEventListener('click', () => {
  const shown = document.body.classList.toggle('show-fields');
  fields.setAttribute('aria-pressed', shown);
  fields.textContent = shown ? '隐藏原始字段' : '显示原始字段';
});
"""


def render_html(data, filename="report.json"):
    profile = read_profile(data)
    groups, env = profile["groups"], profile["environment"]
    if not groups:
        raise ValueError("报告中没有运行记录")
    status = profile["status"]
    state = "pass" if status == "PASS" else "fail" if status == "FAIL" else ""
    model = env.get("model")
    if not model and "kv-optimized-suite" in data.get("groups", {}):
        model = "Qwen3-0.6B"
    heading = (text(str(model).split("/")[-1]) + " " if model else "") + "推理性能"
    meta = []
    if env.get("qemu"):
        version = re.search(r"\d+\.\d+[.\d]*", str(env["qemu"]))
        meta.append(f"QEMU {version.group()}" if version else "QEMU")
    if env.get("cores"):
        meta.append(f'{text(env["cores"])} 核')
    if env.get("arithmetic"):
        meta.append(text(env["arithmetic"]).upper().replace("FLOAT32", "FP32"))
    if "measurement_kind" in data or "full_qwen3_0_6b" in data:
        meta.append("历史实测")
    selector = ""
    if len(groups) > 1:
        options = "".join(f'<option {"selected" if g["key"] == "kv-optimized-suite" else ""}>{group_name(g)}</option>'
                          for g in groups)
        selector = f'<select id="implementation" aria-label="选择运行方式">{options}</select>'
    else:
        meta.append(group_name(groups[0]))
    compare = comparison_view(data, groups)
    operators = operator_view(data)
    resources = resource_view(data, groups)
    nav = '<a href="#overview">运行概览</a>'
    for anchor, label, section in (("compare", "性能对比", compare), ("ops", "算子耗时", operators),
                                   ("resources", "资源用量", resources)):
        if section:
            nav += f'<a href="#{anchor}">{label}</a>'
    views = "".join(group_view(g) for g in groups)
    css = Path(__file__).with_name("profile.css").read_text(encoding="utf-8")
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{heading} · ScratchV</title><style>{css}</style></head>
<body><header><div class="wrap flex between">
  <div class="flex"><a class="brand" href="#overview"><span class="logo" aria-hidden="true"><i></i><i></i><i></i></span>ScratchV</a>
    <nav>{nav}</nav></div>
  <button id="fields" type="button" aria-pressed="false">显示原始字段</button>
</div></header>
<main class="wrap" id="overview"><div class="title">
  <div><div class="flex"><h1>{heading}</h1><span class="status {state}">{text(STATUS.get(status, status))}</span></div>
  <p class="meta">{'　·　'.join(meta)}</p></div>{selector}
</div><div class="stack">{failure_message(data, status)}{views}{compare}{operators}{resources}</div>
<footer>数据来源　{text(filename)}</footer></main><script>{SCRIPT}</script></body></html>
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description="把 ScratchV 推理报告转换成离线 HTML。")
    parser.add_argument("--report", type=Path, required=True, help="输入的推理报告 JSON")
    parser.add_argument("--output", type=Path, required=True, help="生成的 HTML 文件")
    args = parser.parse_args(argv)
    if args.output.suffix.lower() != ".html" or args.report.resolve() == args.output.resolve():
        parser.error("输出应是独立的 .html 文件")
    try:
        data = json.loads(args.report.read_text(encoding="utf-8"))
        page = render_html(data, args.report.name)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_text(args.output, page)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, ZeroDivisionError) as exc:
        parser.error(f"未能生成报告，请检查文件和数据格式。{exc}")
    print(f"已生成 {args.output}")


if __name__ == "__main__":
    main()
