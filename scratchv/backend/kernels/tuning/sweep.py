# -*- coding: utf-8 -*-
"""扫参的公共小工具：解析 ``--set`` / ``--sweep``、打印、排序。"""

from __future__ import annotations


def parse_overrides(items: list[str], fields) -> dict:
    out = {}
    for item in items:
        key, sep, val = item.partition('=')
        if not sep:
            raise SystemExit(f'--set 要写成 名字=值，收到 {item!r}')
        key = key.strip()
        if key not in fields:
            raise SystemExit(f'未知开关 {key!r}；可用：{", ".join(fields)}')
        try:
            out[key] = int(val)
        except ValueError:
            raise SystemExit(f'--set {item!r} 的值必须是整数')
    return out


def parse_grid(items: list[str], fields) -> dict:
    out = {}
    for item in items:
        key, sep, val = item.partition('=')
        if not sep:
            raise SystemExit(f'--sweep 要写成 名字=值1,值2,…，收到 {item!r}')
        key = key.strip()
        if key not in fields:
            raise SystemExit(f'未知开关 {key!r}；可用：{", ".join(fields)}')
        try:
            out[key] = [int(v) for v in val.split(',') if v.strip()]
        except ValueError:
            raise SystemExit(f'--sweep {item!r} 里有非整数')
    return out


def emit_command(problem: str, config: dict, defaults: dict) -> str:
    """按一组配置拼出生成 .s 的命令；只写和默认值不同的开关。"""
    changed = [f'--set {key}={value}' for key, value in config.items()
               if value != defaults[key]]
    tail = (' ' + ' '.join(changed)) if changed else ''
    return (f'python -m scratchv.backend.kernels.{problem}_tune '
            f'--emit {problem}.s{tail}')


def print_rows(labels: list[str], rows: dict) -> None:
    print('  用例                                  instr      d_miss  i_miss  cost')
    for label in labels:
        r = rows[label]
        if r['ok']:
            print(f'  {label:<36} {r["instructions"]:<10} {r["d_miss"]:<7} '
                  f'{r["i_miss"]:<7} {r["cost"]}')
        else:
            print(f'  {label:<36} 失败：{r["error"]}')


def rank_records(records: list[dict], labels: list[str]) -> list[dict]:
    """按「总相对损失 → 最坏一个用例」排序。

    每个用例取本次扫描里的最小 cost 当假想榜首，算各配置的相对损失。
    总分是各点之和，所以先比总相对损失，再比最坏一个用例作为稳健性兜底。
    """
    usable = [r for r in records if all(r['rows'][label]['ok'] for label in labels)]
    if not usable:
        return []
    best = {label: min(r['rows'][label]['cost'] for r in usable)
            for label in labels}
    for r in usable:
        rel = [r['rows'][label]['cost'] / best[label] for label in labels]
        r['sum_rel'] = sum(rel)
        r['worst_rel'] = max(rel)
        r['total_cost'] = sum(r['rows'][label]['cost'] for label in labels)
    return sorted(usable, key=lambda r: (r['sum_rel'], r['worst_rel']))
