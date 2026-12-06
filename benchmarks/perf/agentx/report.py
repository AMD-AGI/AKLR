# SPDX-License-Identifier: MIT
"""Render target reports and planned sites."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from html import escape
from pathlib import Path

from perf_utils.gh import repo_url
from perf_utils.git_history import landed

from agentx.performance_analysis import (
    X,
    Y,
    compare,
    compare_aklr,
    frontiers,
    measured,
)
from agentx.utils import (
    REPO_ROOT,
    complete_measurement,
    read_json,
    utc_now,
    validated_results,
    write_json,
)

ARM_COLORS = ("#2563eb", "#ea580c", "#16a34a", "#9333ea", "#0891b2")
BASELINE_COLOR = "#9ca3af"
# Keep the published InferenceX CSV labels in both report languages.
X_LABEL = "P90 Interactivity (tok/s/user)"
Y_LABEL = "Throughput/Chip (tok/s)"
# Highlight threshold, not a significance test.
NOTABLE = 0.03
# TEMPORARILY DISABLED: hides the "Week over week" and "AKLR changes since the previous run"
# sections, plus the notice text that refers to them. The comparison and history are still
# computed and written to report.json; set this back to True to restore them.
SHOW_BASELINE_SECTIONS = False
LANGS = ("en", "zh")
COMPARED_BASELINE = "compared-baseline.json"
ZH_MESSAGES = [
    (r"no valid successful measurement points to compare", "没有可用于比较的有效成功测量点"),
    (r"source is dirty or its state is unknown", "源码包含未提交改动或状态未知，不计算周环比"),
    (r"point selection policy or selected recipes changed", "选点策略或选中的配置已变化"),
    (r"model identity differs or is missing", "模型标识不同或缺失"),
    (r"target identity differs or is missing", "测试目标标识不同或缺失"),
    (r"AKLR modes have different or missing model identities\.", "两种 AKLR 模式的模型标识不同或缺失。"),
    (r"AKLR modes have different or missing target identities\.", "两种 AKLR 模式的测试目标标识不同或缺失。"),
    (r"AKLR off/on execution records are required\.", "需要 AKLR 开启和关闭两种模式的执行记录。"),
    (
        r"AKLR measurement point records are invalid or duplicated\.",
        "AKLR 测量点记录无效或存在重复。",
    ),
    (
        r"No successful points with matching settings in both AKLR modes\.",
        "两种 AKLR 模式之间没有成功完成且配置匹配的测量点对。",
    ),
    (
        r"AKLR modes have different or unverified execution identities\.",
        "两种 AKLR 模式的执行身份不同或未经验证。",
    ),
    (
        r"AKLR modes do not belong to the same source and execution attempt\.",
        "两种 AKLR 模式并非来自相同源码和同一次执行。",
    ),
    (r"AKLR mode labels are missing or invalid\.", "AKLR 模式标签缺失或无效。"),
    (r"AKLR modes selected different points\.", "两种 AKLR 模式选择的数据点不同。"),
    (r"AKLR mode switches do not match their labels\.", "AKLR 模式开关与标签不符。"),
    (
        r"Settings other than the AKLR switches differ between modes\.",
        "两种模式除 AKLR 开关外还有其他配置差异。",
    ),
    (
        r"measurement settings changed \(weights, launch, workload or selected points\)",
        "测量设置已变化（权重、启动配置、工作负载或所选数据点）",
    ),
    (r"point measurement settings differ", "该点的测量配置不一致"),
    (r"point measurement settings are missing or unverified", "该点的测量配置缺失或未经验证"),
    (r"arm absent from the baseline", "上次运行没有这个实验组"),
    (r"serving config changed \(arm (\S+) → (\S+)\)", r"服务配置已变化（实验组 \1 → \2）"),
    (r"no previous run", "没有上次运行"),
    (r"previous run is (\S+), this one is (\S+)", r"上次是 \1 模式，本次是 \2 模式"),
    (r"run image changed", "运行镜像已变化"),
    (r"concurrency grid changed", "并发网格已变化"),
    (r"execution identity is missing or unverified", "执行身份缺失或未经验证"),
    (
        r"execution image, client source, dependencies or hardware changed",
        "执行镜像、客户端源码、依赖或硬件已变化",
    ),
    (r"point selection policy or selected recipes changed", "选点策略或所选 recipe 已变化"),
    (r"baseline predates recipe files", "基线来自 recipe 文件格式切换之前"),
    (r"combined frontier", "合并前沿"),
]


def tr(lang: str, en: str, zh: str) -> str:
    return zh if lang == "zh" else en


def status_label(lang: str, status: str) -> str:
    labels = {
        "ok": ("OK", "成功"),
        "partial": ("Partial success", "部分成功"),
        "failed": ("Failed", "失败"),
        "not-measured": ("No result (run stopped early)", "无结果（运行提前中止）"),
        "resolve-failed": ("Resolve failed", "解析失败"),
        "not-run": ("Not selected", "本轮未选择"),
    }
    return tr(lang, *labels[status]) if status in labels else status


def localize(lang: str, message: str) -> str:
    if lang == "zh":
        for pattern, zh in ZH_MESSAGES:
            match = re.fullmatch(pattern, message)
            if match:
                return match.expand(zh)
    return message


def missing_points(results: dict) -> list[dict]:
    """Selected points with no recorded result, e.g. when the run was killed mid-sweep."""
    selection = results["run"].get("selection") or {}
    recorded = {(p["arm"], p["conc"]) for p in results["points"]}
    missing = []
    for planned in selection.get("points") or []:
        arm, _, conc = str(planned).rpartition(":")
        if arm and conc.isdigit() and (arm, int(conc)) not in recorded:
            missing.append({"arm": arm, "conc": int(conc)})
    return sorted(missing, key=lambda p: (p["arm"], p["conc"]))


def missing_summary(results: dict, lang: str) -> str:
    """One sentence per AKLR mode naming the selected points that have no result."""
    modes = [(results, results["run"].get("aklr_mode"))]
    if "control" in results:
        modes.append((results["control"], "disabled"))
    parts = []
    for data, mode in modes:
        missing = missing_points(data)
        if not missing:
            continue
        names = ", ".join(f"{p['arm']} c{p['conc']}" for p in missing)
        label = {
            "enabled": tr(lang, "AKLR on", "开启 AKLR"),
            "disabled": tr(lang, "AKLR off", "关闭 AKLR"),
        }.get(mode, "")
        prefix = label + tr(lang, ": ", "：") if label else ""
        parts.append(
            prefix
            + tr(
                lang,
                f"{len(missing)} selected points have no result ({names}); the run stopped before they finished.",
                f"{len(missing)} 个选中的点没有结果（{names}），运行在这些点完成前中止。",
            )
        )
    return " ".join(parts)


def text_width(text: str) -> float:
    return sum(12.0 if ord(ch) >= 0x2E80 else 6.8 for ch in text)


def arm_color(arm: str, arms: list[str]) -> str:
    return ARM_COLORS[arms.index(arm) % len(ARM_COLORS)]


def nice_ticks(high: float, count: int = 5) -> list[float]:
    raw = high / count
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw)
    return [i * step for i in range(int(high / step) + 2)]


def _monotone_slope(x0: float, y0: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """Interior tangent of d3.curveMonotoneX (Steffen), including its zero-width handling."""
    h0, h1 = x1 - x0, x2 - x1

    def secant(dy: float, h: float, other: float) -> float:
        if h:
            return dy / h
        return math.nan if dy == 0 else math.copysign(math.inf, dy) * (-1 if other < 0 else 1)

    s0, s1 = secant(y1 - y0, h0, h1), secant(y2 - y1, h1, h0)
    p = (s0 * h1 + s1 * h0) / (h0 + h1) if h0 + h1 else math.nan
    sign = (-1 if s0 < 0 else 1) + (-1 if s1 < 0 else 1)
    bound = min(abs(s0), abs(s1), 0.5 * abs(p)) if not math.isnan(p + s0 + s1) else math.nan
    slope = sign * bound
    return 0.0 if math.isnan(slope) or not slope else slope


def monotone_path(points: list[tuple[float, float]]) -> str:
    """SVG path equivalent to d3.line().curve(d3.curveMonotoneX), as drawn by InferenceX."""
    points = [p for i, p in enumerate(points) if i == 0 or p != points[i - 1]]
    path = f"M{points[0][0]:.1f},{points[0][1]:.1f}"
    if len(points) < 3:
        return path + "".join(f"L{x:.1f},{y:.1f}" for x, y in points[1:])
    tangents = (
        [0.0] + [_monotone_slope(*a, *b, *c) for a, b, c in zip(points, points[1:], points[2:])] + [0.0]
    )
    for i, end in ((0, 1), (-1, -2)):
        (xa, ya), (xb, yb) = points[i], points[i + (1 if i == 0 else -1)]
        h = abs(xb - xa)
        tangents[i] = (3 * (yb - ya) / (xb - xa) - tangents[end]) / 2 if h else tangents[end]
    for (x0, y0), (x1, y1), t0, t1 in zip(points, points[1:], tangents, tangents[1:]):
        dx = (x1 - x0) / 3
        path += f"C{x0 + dx:.1f},{y0 + dx * t0:.1f} {x1 - dx:.1f},{y1 - dx * t1:.1f} {x1:.1f},{y1:.1f}"
    return path


def svg_chart(title: str, series: list[dict], lang: str, width: int = 620, height: int = 380) -> str:
    """Render scatter points and the monotone curve through each series."""
    left, right, bottom = 64, 16, 52
    legend_rows: list[list[tuple[dict, float]]] = [[]]
    row_x = 0.0
    for s in series:
        item_w = 26 + text_width(s["label"])
        if legend_rows[-1] and row_x + item_w > width - left - right:
            legend_rows.append([])
            row_x = 0.0
        legend_rows[-1].append((s, row_x))
        row_x += item_w + 16
    top = 40 + 18 * len(legend_rows)
    height += 18 * (len(legend_rows) - 1)
    extent = [
        point
        for chart_series in series
        for point in [*chart_series["points"], *(chart_series.get("line") or [])]
    ]
    xs = [point[X] for point in extent] or [1.0]
    ys = [point[Y] for point in extent] or [1.0]
    x_ticks, y_ticks = nice_ticks(max(xs) * 1.08), nice_ticks(max(ys) * 1.08)
    x_max, y_max = x_ticks[-1], y_ticks[-1]
    plot_w, plot_h = width - left - right, height - top - bottom

    def sx(v: float) -> float:
        return left + v / x_max * plot_w

    def sy(v: float) -> float:
        return top + plot_h - v / y_max * plot_h

    out = [
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="{escape(title)}">',
        f'<text x="{left}" y="22" class="chart-title">{escape(title)}</text>',
    ]
    for t in x_ticks:
        out.append(f'<line x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{top}" y2="{top + plot_h}" class="grid"/>')
        out.append(
            f'<text x="{sx(t):.1f}" y="{top + plot_h + 16}" class="tick" text-anchor="middle">{t:g}</text>'
        )
    for t in y_ticks:
        out.append(f'<line x1="{left}" x2="{left + plot_w}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" class="grid"/>')
        out.append(f'<text x="{left - 8}" y="{sy(t) + 4:.1f}" class="tick" text-anchor="end">{t:g}</text>')
    out.append(
        f'<text x="{left + plot_w / 2}" y="{height - 12}" class="axis" text-anchor="middle">{X_LABEL}</text>'
    )
    out.append(
        f'<text transform="translate(16 {top + plot_h / 2}) rotate(-90)" class="axis" '
        'text-anchor="middle">'
        f"{Y_LABEL}</text>"
    )
    for s in series:
        line = s.get("line") or []
        if len(line) > 1:
            path = monotone_path([(sx(p[X]), sy(p[Y])) for p in line])
            dash = ' stroke-dasharray="6 4"' if s.get("dashed") else ""
            out.append(f'<path d="{path}" fill="none" stroke="{s["color"]}" stroke-width="2"{dash}/>')
        for p in s["points"]:
            fill = "white" if s.get("hollow") else s["color"]
            mode = {
                "enabled": tr(lang, "AKLR enabled", "开启 AKLR"),
                "disabled": tr(lang, "AKLR disabled", "关闭 AKLR"),
            }.get(s.get("aklr_mode"))
            label = f"{s['label']} · {mode}" if mode else s["label"]
            tip = (
                f"{tr(lang, 'Configuration', '配置')}: {p.get('arm', s['label'])}\n"
                f"{label} · c{p['conc']}\n"
                f"{Y_LABEL}: {p[Y]:.1f}\n"
                f"{X_LABEL}: {p[X]:.1f}"
            )
            out.append(
                f'<circle cx="{sx(p[X]):.1f}" cy="{sy(p[Y]):.1f}" r="4.5" fill="{fill}" '
                f'stroke="{s["color"]}" stroke-width="1.6" tabindex="0" role="img" '
                f'aria-label="{escape(tip)}" aria-describedby="point-tooltip" data-point-tooltip="{escape(tip)}"/>'
            )
    for i, row in enumerate(legend_rows):
        y = 44 + i * 18
        for s, offset in row:
            x = left + offset
            dash = ' stroke-dasharray="6 4"' if s.get("dashed") else ""
            out.append(
                f'<line x1="{x:.1f}" x2="{x + 18:.1f}" y1="{y - 4}" y2="{y - 4}" stroke="{s["color"]}" stroke-width="2"{dash}/>'
            )
            out.append(f'<text x="{x + 24:.1f}" y="{y}" class="legend">{escape(s["label"])}</text>')
    out.append("</svg>")
    return "\n".join(out)


def pct(r: float | None) -> str:
    return "—" if r is None else f"{(r - 1) * 100:+.1f}%"


def delta_class(r: float | None) -> str:
    if r is None or abs(r - 1) < NOTABLE:
        return ""
    return "good" if r > 1 else "bad"


def num(value) -> str:
    return "—" if value is None else f"{value:.1f}"


def short(sha: str) -> str:
    return sha[:10]


def through_all(points: list[dict]) -> list[dict]:
    """Every point in interactivity order, so the curve connects them all as InferenceX does."""
    return sorted(points, key=lambda p: (p[X], p[Y]))


def charts(results: dict, baseline: dict | None, comparison: dict, lang: str) -> str:
    control = results.get("control")
    if control is not None:
        title = tr(lang, "AKLR enabled vs disabled", "开启与关闭 AKLR")
        series = []
        for data, enabled in ((control, False), (results, True)):
            points = measured(data)
            series.append(
                {
                    "label": tr(lang, "AKLR enabled", "开启 AKLR")
                    if enabled
                    else tr(lang, "AKLR disabled", "关闭 AKLR"),
                    "color": "#16a34a" if enabled else "#64748b",
                    "points": points,
                    "line": through_all(points),
                    "dashed": not enabled,
                    "hollow": not enabled,
                }
            )
    else:
        title = tr(lang, "All arms", "全部实验组")
        arms = sorted({p["arm"] for p in results["points"]})
        series = [
            {
                "label": tr(lang, f"{arm} (this run)", f"{arm}（本次）"),
                "color": arm_color(arm, arms),
                "aklr_mode": results["run"].get("aklr_mode"),
                "points": measured(results, arm),
                "line": through_all(measured(results, arm)),
            }
            for arm in arms
        ]
    previous_frontier = (comparison.get("combined") or {}).get("baseline_frontier") or []
    curve = comparison.get("method") in ("curve", "mixed")
    if baseline is not None and comparison["status"] == "ok" and previous_frontier:
        series.append(
            {
                "label": tr(
                    lang,
                    "AKLR enabled · previous run frontier"
                    if curve
                    else "AKLR enabled · previous run (matched points)",
                    "开启 AKLR · 上次前沿" if curve else "开启 AKLR · 上次运行（匹配点）",
                )
                if control is not None
                else tr(
                    lang,
                    "previous run frontier" if curve else "previous run frontier (matched points)",
                    "上次前沿" if curve else "上次前沿（匹配点）",
                ),
                "color": BASELINE_COLOR,
                "points": [],
                "line": previous_frontier,
                "dashed": True,
            }
        )
    chart = svg_chart(title, series, lang, width=1000, height=380)
    return f'<div class="card">{chart}</div>'


def aklr_section(results: dict, lang: str) -> str:
    control = results.get("control")
    if control is None:
        return ""
    comparison = compare_aklr(results)
    out = [
        f"<h2>{tr(lang, 'AKLR performance impact', 'AKLR 性能收益')}</h2>",
        '<p class="muted">'
        + tr(
            lang,
            "Same run, image, hardware, weights and pinned trace dataset. Short runs can sample different requests. "
            "Disabled mode runs first. Higher and farther right is better. "
            "Deltas use only arm/concurrency pairs that succeeded in both modes with matching settings. "
            "They are not interpolated comparisons at equal interactivity; no statistical significance is implied.",
            "同一次运行，使用相同镜像、硬件、权重和固定的请求轨迹数据集。短时运行可能覆盖不同请求。"
            "先关闭再开启 AKLR。曲线越靠右上越好。"
            "增幅只对两种模式均成功完成且配置一致的相同实验组和并发点计算，"
            "不代表相同交互速度下的插值对比，也不代表统计显著性。",
        )
        + "</p>",
    ]
    if comparison["status"] != "ok":
        out.append(
            '<p class="notes">'
            + tr(
                lang,
                "Paired comparison unavailable. Curves show available successful measurements.",
                "暂不计算成对增幅。曲线展示已获得的成功测量点。",
            )
            + f' <span class="muted">{escape(localize(lang, comparison["reason"]))}</span></p>'
        )
        return "\n".join(out)
    gain = comparison["tput_geomean_ratio"]
    out.append(
        '<p class="card">'
        + tr(
            lang,
            "Throughput geomean over matched pairs, enabled / disabled: ",
            "匹配点对的吞吐几何平均，开启 / 关闭：",
        )
        + f'<strong class="{delta_class(gain)}" style="font-size:24px">{gain:.3f}× ({pct(gain)})</strong>'
        + tr(
            lang,
            f" · {len(comparison['points'])} matched pairs",
            f" · {len(comparison['points'])} 对匹配测量点",
        )
        + "</p>"
    )
    rows = []
    for row in comparison["points"]:
        on, off = row["enabled"], row["disabled"]
        rows.append(
            f"<tr><td>{escape(row['arm'])}</td><td>{row['conc']}</td>"
            f"<td>{num(off[Y])}</td><td>{num(on[Y])}</td>"
            f'<td class="{delta_class(row["tput_ratio"])}">{pct(row["tput_ratio"])}</td>'
            f"<td>{num(off[X])}</td><td>{num(on[X])}</td>"
            f'<td class="{delta_class(row["intvty_ratio"])}">{pct(row["intvty_ratio"])}</td></tr>'
        )
    out.append(
        '<div class="card" style="overflow-x:auto"><table><thead><tr>'
        + "".join(
            f"<th>{label}</th>"
            for label in (
                tr(lang, "Arm", "实验组"),
                tr(lang, "Concurrency", "并发"),
                tr(lang, "Off total tok/s/GPU", "关闭 总 tok/s/GPU"),
                tr(lang, "On total tok/s/GPU", "开启 总 tok/s/GPU"),
                tr(lang, "Throughput Δ", "吞吐变化"),
                tr(lang, "Off P90 tok/s/user", "关闭 P90 tok/s/user"),
                tr(lang, "On P90 tok/s/user", "开启 P90 tok/s/user"),
                tr(lang, "Interactivity Δ", "交互速度变化"),
            )
        )
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )
    return "\n".join(out)


def curve_table(view: dict, lang: str) -> str:
    """Render a frontier comparison: throughput ratios at shared interactivity positions."""
    if view["status"] != "curve":
        return (
            '<p class="muted">'
            + tr(
                lang,
                "The two frontiers share no interactivity range; only the chart compares them.",
                "两条前沿的交互速度区间没有重叠，只在图上对比。",
            )
            + "</p>"
        )
    rows = "".join(
        f"<tr><td>{num(row['intvty'])}</td><td>{num(row['current'])}</td><td>{num(row['baseline'])}</td>"
        f"<td class='{delta_class(row['tput_ratio'])}'>{pct(row['tput_ratio'])}</td></tr>"
        for row in view["positions"]
    )
    low, high = view["overlap"]
    geo, worst, best = view["tput_geomean_ratio"], view["tput_ratio_min"], view["tput_ratio_max"]
    previous = tr(lang, "previous", "上次")
    return (
        f"<table class='compact'><thead><tr><th>{tr(lang, 'P90 tok/s/user', 'P90 tok/s/user')}</th>"
        f"<th>{tr(lang, 'Total tok/s/GPU', '总 tok/s/GPU')}</th><th>{previous}</th><th>Δ</th></tr></thead><tbody>"
        + rows
        + "</tbody></table><p class='muted'>"
        + tr(
            lang,
            f"Interpolated in log(interactivity) over the shared range {num(low)}–{num(high)} tok/s/user. "
            "Throughput geomean vs previous: ",
            f"在共同交互速度区间 {num(low)}–{num(high)} tok/s/user 内按 log(交互速度) 插值。吞吐几何平均相对上次：",
        )
        + f"<span class='{delta_class(geo)}'>{pct(geo)}</span>"
        + tr(lang, " · range ", " · 范围 ")
        + f"<span class='{delta_class(worst)}'>{pct(worst)}</span> … "
        + f"<span class='{delta_class(best)}'>{pct(best)}</span></p>"
    )


def comparison_tables(comparison: dict, lang: str) -> str:
    if comparison["status"] != "ok":
        reason = escape(localize(lang, comparison["reason"]))
        return (
            '<p class="muted">'
            + tr(lang, f"No week-over-week comparison: {reason}.", f"没有周环比：{reason}。")
            + "</p>"
        )
    out = []
    if comparison["notes"]:
        items = "".join(f"<li>{escape(localize(lang, n))}</li>" for n in comparison["notes"])
        out.append(f'<ul class="notes">{items}</ul>')
    curve_note = tr(
        lang,
        "frontiers compared at equal interactivity",
        "在相同交互速度下比较前沿",
    )
    views = list(comparison["arms"].items())
    if comparison.get("combined"):
        views.append((tr(lang, "Combined frontier", "合并前沿"), comparison["combined"]))
    for arm, view in views:
        badge_class = view["status"]
        reason = localize(lang, view.get("reason", ""))
        badge = {
            "comparable": (
                tr(lang, "comparable", "可比"),
                tr(lang, "comparing successful points with matching settings", "比较成功完成且配置匹配的点"),
            ),
            "curve": (tr(lang, "curve comparison", "曲线比较"), f"{curve_note} · {reason}"),
            "curve-no-overlap": (tr(lang, "curve comparison", "曲线比较"), f"{curve_note} · {reason}"),
            "new-arm": (tr(lang, "new arm", "新实验组"), reason),
        }[view["status"]]
        if view["status"] == "comparable" and not any(
            row.get("tput_ratio") is not None for row in view["points"]
        ):
            badge_class = "no-baseline"
            badge = (
                tr(lang, "no comparable points", "无可比点"),
                tr(
                    lang,
                    "no points succeeded in both runs with matching settings",
                    "本次与上次没有均成功完成且配置匹配的点",
                ),
            )
        head = f'<h3>{escape(arm)} <span class="badge {badge_class}">{badge[0]}</span> <span class="muted">{escape(badge[1])}</span></h3>'
        if view["status"] in ("curve", "curve-no-overlap"):
            changed = ""
            if view.get("changed_concs"):
                concs = ", ".join(f"c{c}" for c in view["changed_concs"])
                changed = (
                    '<p class="muted">'
                    + tr(lang, f"Points whose settings changed: {concs}.", f"配置变化的点：{concs}。")
                    + "</p>"
                )
            out.append(head + changed + curve_table(view, lang))
            continue
        if view["status"] != "comparable":
            out.append(head)
            continue
        rows = []
        for row in view["points"]:
            cur, old = row["current"], row["baseline"] or {}
            t, i = row.get("tput_ratio"), row.get("intvty_ratio")
            status = (
                localize(lang, row["reason"])
                if row.get("reason")
                else (
                    status_label(lang, cur["status"])
                    if cur["status"] != "ok"
                    else (tr(lang, "no baseline", "无基线") if not old or old.get("status") != "ok" else "")
                )
            )
            rows.append(
                f"<tr><td>c{row['conc']}</td>"
                f"<td>{num(cur.get(Y))}</td><td>{num(old.get(Y))}</td><td class='{delta_class(t)}'>{pct(t)}</td>"
                f"<td>{num(cur.get(X))}</td><td>{num(old.get(X))}</td><td class='{delta_class(i)}'>{pct(i)}</td>"
                f"<td class='muted'>{escape(status)}</td></tr>"
            )
        geo = view.get("tput_geomean_ratio")
        previous = tr(lang, "previous", "上次")
        out.append(
            head + f"<table class='compact'><thead><tr><th>{tr(lang, 'conc', '并发')}</th>"
            f"<th>{tr(lang, 'Total tok/s/GPU', '总 tok/s/GPU')}</th><th>{previous}</th><th>Δ</th>"
            f"<th>{tr(lang, 'P90 tok/s/user', 'P90 tok/s/user')}</th><th>{previous}</th><th>Δ</th><th></th></tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table><p class='muted'>"
            + tr(
                lang,
                "Throughput geomean vs previous (matched successful points only): ",
                "吞吐几何平均相对上次（仅匹配成功点）：",
            )
            + f"<span class='{delta_class(geo)}'>{pct(geo)}</span></p>"
        )
    return "\n".join(out)


def commit_link(sha: str, repo_url: str) -> str:
    return f'<a href="{escape(repo_url)}/commit/{escape(sha)}"><code>{short(sha)}</code></a>'


def history_section(history: dict | None, this: str, repo_url: str, lang: str) -> str:
    if history is None:
        link = commit_link(this, repo_url)
        return (
            "<p>"
            + tr(
                lang,
                f"This run {link} · first run, no previous run to compare with.",
                f"本次 {link} · 首次运行，没有可比较的上次运行。",
            )
            + "</p>"
        )
    base, head = history["base"], history["head"]
    compare_url = f"{repo_url}/compare/{base}...{head}"
    line = (
        f"<p>{tr(lang, 'Previous run', '上次')} {commit_link(base, repo_url)} → "
        f"{tr(lang, 'this run', '本次')} "
        f"{commit_link(head, repo_url)} · "
        f'<a href="{escape(compare_url)}">{tr(lang, "compare on GitHub", "在 GitHub 上对比")}</a> · '
        f'<span class="muted">git log --first-parent {short(base)}..{short(head)}</span></p>'
    )
    if history["error"]:
        return (
            line
            + f'<p class="bad">{tr(lang, "History unavailable: ", "无法获取历史：")}'
            + f"{escape(history['error'])}</p>"
        )
    if not history["entries"]:
        return (
            line
            + '<p class="muted">'
            + tr(lang, "Nothing landed on main in this range.", "这段区间内 main 上没有新合入。")
            + "</p>"
        )
    items = []
    for e in history["entries"]:
        if e["kind"] == "pr":
            ref = f'<a href="{escape(e["url"])}">#{e["number"]}</a>'
        else:
            ref = (
                f'<a href="{escape(e["commit_url"])}"><code>{short(e["sha"])}</code></a> '
                f'<span class="badge new-arm">{tr(lang, "direct commit", "直接提交")}</span>'
            )
        items.append(
            f'<li>{ref} {escape(e["title"])} <span class="muted">{escape(e["author"])} · {escape(e["date"])}</span></li>'
        )
    prs = sum(e["kind"] == "pr" for e in history["entries"])
    direct = len(history["entries"]) - prs
    count = (
        '<p class="muted">'
        + tr(lang, f"{prs} PRs, {direct} direct commits.", f"{prs} 个 PR，{direct} 个直接提交。")
        + "</p>"
    )
    return line + f'<ul class="prs">{"".join(items)}</ul>{count}'


def points_table(results: dict, lang: str) -> str:
    rows = [
        (
            f"<tr><td>{escape(p['arm'])}</td><td>c{p['conc']}</td><td><code>{escape(p['exp_name'])}</code></td>"
            f"<td class='{'' if p['status'] == 'ok' else 'bad'}'>{escape(status_label(lang, p['status']))}</td>"
            f"<td>{num(p.get(Y))}</td><td>{num(p.get(X))}</td>"
            f"<td><code>{p['serve_spec_sha256'][:12]}</code></td>"
            f"<td class='muted'>{escape(p.get('error') or '')}</td></tr>",
            (p["arm"], p["conc"]),
        )
        for p in sorted(results["points"], key=lambda p: (p["arm"], p["conc"]))
    ]
    rows += [
        (
            f"<tr><td>{escape(p['arm'])}</td><td>c{p['conc']}</td><td>—</td>"
            f"<td class='bad'>{escape(status_label(lang, 'not-measured'))}</td>"
            f"<td>{num(None)}</td><td>{num(None)}</td><td>—</td>"
            f"<td class='muted'>{tr(lang, 'no result recorded', '没有记录到结果')}</td></tr>",
            (p["arm"], p["conc"]),
        )
        for p in missing_points(results)
    ]
    rows = "".join(row for row, _ in sorted(rows, key=lambda row: row[1]))
    return (
        f"<table><thead><tr><th>{tr(lang, 'arm', '实验组')}</th><th>{tr(lang, 'conc', '并发')}</th>"
        f"<th>{tr(lang, 'point', '数据点')}</th><th>{tr(lang, 'status', '状态')}</th>"
        f"<th title='{tr(lang, 'Input + output throughput per GPU', '单 GPU 输入+输出吞吐')}'>{tr(lang, 'Total tok/s/GPU', '总 tok/s/GPU')}</th>"
        f"<th title='{tr(lang, 'P90 interactivity (full response)', 'P90 完整响应交互速度')}'>{tr(lang, 'P90 tok/s/user', 'P90 tok/s/user')}</th>"
        f"<th>{tr(lang, 'serve spec', '服务配置')}</th><th></th></tr></thead><tbody>"
        + rows
        + "</tbody></table>"
    )


# Dark console theme: the stylesheet alone, the markup is unchanged. The palette and language switch are
# copied in .github/scripts/build_site.py (the home page, which cannot import this package); keep the two
# in sync. The chart's series colors are SVG attributes, remapped here for the dark panels.
STYLE = """
:root { color-scheme:dark; --fg:#e6edf7; --muted:#8a97ad; --line:#1e2a40; --edge:#2b3d5c; --bg:#070b14; --panel:#0e1525; --panel2:#121b2e; --cyan:#22d3ee; --ok:#34d399; --warn:#fbbf24; --bad:#f87171; }
* { box-sizing: border-box; }
body { margin:0; min-height:100vh; font:14px/1.55 "Inter",ui-sans-serif,system-ui,-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif; color:var(--fg); background:radial-gradient(1200px 500px at 15% -10%,#123a5a55,transparent 60%) no-repeat,radial-gradient(900px 400px at 100% 0,#3b1d6a44,transparent 60%) no-repeat,var(--bg); }
html[data-lang="en"] .page:not([data-page="en"]), html[data-lang="zh"] .page:not([data-page="zh"]) { display:none; }
a { color:var(--cyan); text-decoration:none; } a:hover { text-decoration:underline; }
header { max-width:1320px; margin:0 auto; padding:28px 32px 18px; border-bottom:1px solid var(--line); }
header .top { display:flex; justify-content:space-between; align-items:flex-start; gap:16px; }
header h1 { margin:0 0 6px; font-size:26px; font-weight:650; letter-spacing:-.02em; background:linear-gradient(90deg,#fff,#9fb4d6); -webkit-background-clip:text; background-clip:text; color:transparent; }
header .meta { color:var(--muted); font-size:13px; }
header a { color:var(--cyan); }
.lang-switch { display:flex; flex:none; border:1px solid var(--edge); border-radius:999px; padding:3px; }
.lang-switch button { background:none; color:var(--muted); border:0; padding:3px 12px; border-radius:999px; font:inherit; font-size:12px; cursor:pointer; }
.lang-switch button[aria-pressed="true"] { background:var(--cyan); color:#04111a; font-weight:700; }
main { max-width:1320px; margin:0 auto; padding:24px 32px 48px; }
main > p { color:#c4d0e3; }
h2 { font-size:17px; margin:28px 0 12px; }
h3 { font-size:15px; margin:18px 0 8px; }
.card { background:linear-gradient(180deg,var(--panel2),var(--panel)); border:1px solid var(--line); border-radius:14px; padding:12px 16px; box-shadow:0 8px 24px #0006; }
.chart { width:100%; height:auto; }
.chart-title { font-size:14px; font-weight:600; fill:var(--fg); }
.grid { stroke:var(--line); } .tick { font-size:11px; fill:var(--muted); }
.axis { font-size:12px; fill:#c4d0e3; } .legend { font-size:12px; fill:#c4d0e3; }
.chart [data-point-tooltip] { cursor:help; }
.chart [data-point-tooltip]:focus { outline:2px solid var(--cyan); outline-offset:3px; }
.chart [fill="white"] { fill:var(--panel); }
.chart [stroke="#2563eb"] { stroke:#60a5fa; } .chart [fill="#2563eb"] { fill:#60a5fa; }
.chart [stroke="#ea580c"] { stroke:#fb923c; } .chart [fill="#ea580c"] { fill:#fb923c; }
.chart [stroke="#16a34a"] { stroke:#34d399; } .chart [fill="#16a34a"] { fill:#34d399; }
.chart [stroke="#9333ea"] { stroke:#c084fc; } .chart [fill="#9333ea"] { fill:#c084fc; }
.chart [stroke="#0891b2"] { stroke:#22d3ee; } .chart [fill="#0891b2"] { fill:#22d3ee; }
.chart [stroke="#64748b"] { stroke:#cbd5e1; } .chart [fill="#64748b"] { fill:#cbd5e1; }
.chart [stroke="#9ca3af"] { stroke:#7c8aa5; } .chart [fill="#9ca3af"] { fill:#7c8aa5; }
.point-tooltip { position:fixed; z-index:10; max-width:min(420px,calc(100vw - 24px)); padding:10px 12px; border-radius:8px; background:var(--panel2); color:var(--fg); border:1px solid var(--edge); box-shadow:0 8px 24px #000a; font-size:12px; white-space:pre-line; overflow-wrap:anywhere; pointer-events:none; }
table { border-collapse:collapse; width:100%; background:var(--panel); border:1px solid var(--line); border-radius:10px; overflow:hidden; }
.card table { background:transparent; border:0; }
table.compact { width:auto; min-width:640px; } table.compact th, table.compact td { padding:6px 16px; }
th, td { padding:8px 12px; border-bottom:1px solid var(--line); text-align:left; font-variant-numeric:tabular-nums; }
tr:last-child td { border-bottom:0; } tbody tr:hover td { background:#ffffff05; }
th { background:#0a101c; color:var(--muted); font-weight:600; font-size:12px; letter-spacing:.02em; }
.muted { color:var(--muted); } .good { color:var(--ok); font-weight:600; } .bad { color:var(--bad); font-weight:600; }
.badge { display:inline-block; font-size:12px; padding:1px 8px; border-radius:999px; vertical-align:middle; border:1px solid transparent; }
.badge.comparable { background:#34d3991a; border-color:#34d39955; color:#6ee7b7; } .badge.new-segment { background:#fbbf241a; border-color:#fbbf2455; color:#fcd34d; }
.badge.new-arm { background:#818cf81f; border-color:#818cf866; color:#c7d2fe; }
.badge.no-baseline { background:#94a3b81a; border-color:#94a3b855; color:#cbd5e1; }
.badge.curve, .badge.curve-no-overlap { background:#818cf81f; border-color:#818cf866; color:#c7d2fe; }
.warn { background:#fbbf2412; border:1px solid #fbbf2466; color:#fde68a; border-radius:10px; padding:10px 14px; }
.warn li, .notes li { margin:2px 0; }
code { font:12px "JetBrains Mono",ui-monospace,SFMono-Regular,Menlo,monospace; color:#c4d0e3; }
dl { display:grid; grid-template-columns:fit-content(32%) 1fr; gap:4px 16px; margin:0; }
dt { color:var(--muted); overflow-wrap:anywhere; } dd { margin:0; min-width:0; overflow-wrap:anywhere; }
@media (max-width:760px) { header, main { padding-left:16px; padding-right:16px; } header h1 { font-size:21px; } }
"""

SCRIPT = """
(function () {
  var root = document.documentElement, titles = %s;
  function syncButtons() {
    document.querySelectorAll("[data-set-lang]").forEach(function (button) {
      button.setAttribute("aria-pressed", String(button.dataset.setLang === root.dataset.lang));
    });
  }
  function set(lang, save) {
    hidePoint();
    root.dataset.lang = lang;
    root.lang = lang === "zh" ? "zh-CN" : "en";
    document.title = titles[lang];
    syncButtons();
    if (save) {
      try { localStorage.setItem("agentx-lang", lang); } catch (e) {}
      try {
        var url = new URL(location.href);
        url.searchParams.set("lang", lang);
        history.replaceState(null, "", url);
      } catch (e) {}
    }
  }
  var asked = new URLSearchParams(location.search).get("lang"), saved = null;
  try { saved = localStorage.getItem("agentx-lang"); } catch (e) {}
  function valid(lang) { return lang === "en" || lang === "zh"; }
  set(valid(asked) ? asked : valid(saved) ? saved : "en", false);
  document.addEventListener("DOMContentLoaded", syncButtons);
  document.addEventListener("click", function (event) {
    var button = event.target.closest("[data-set-lang]");
    if (button && valid(button.dataset.setLang)) { set(button.dataset.setLang, true); }
  });
  var activePoint = null;
  function hidePoint() {
    var tooltip = document.getElementById("point-tooltip");
    if (tooltip) { tooltip.hidden = true; }
    activePoint = null;
  }
  function showPoint(point, x, y) {
    var tooltip = document.getElementById("point-tooltip");
    activePoint = point;
    tooltip.textContent = point.dataset.pointTooltip;
    tooltip.hidden = false;
    var box = tooltip.getBoundingClientRect();
    tooltip.style.left = Math.max(12, Math.min(x + 14, innerWidth - box.width - 12)) + "px";
    tooltip.style.top = Math.max(12, y + box.height + 26 > innerHeight ? y - box.height - 14 : y + 14) + "px";
  }
  document.addEventListener("pointerover", function (event) {
    var point = event.target.closest("[data-point-tooltip]");
    if (point) { showPoint(point, event.clientX, event.clientY); }
  });
  document.addEventListener("pointermove", function (event) {
    if (activePoint && event.target === activePoint) {
      showPoint(activePoint, event.clientX, event.clientY);
    }
  });
  document.addEventListener("pointerout", function (event) {
    if (event.target === activePoint) { hidePoint(); }
  });
  document.addEventListener("focusin", function (event) {
    var point = event.target.closest("[data-point-tooltip]");
    if (point) {
      var box = point.getBoundingClientRect();
      showPoint(point, box.right, box.bottom);
    }
  });
  document.addEventListener("focusout", function (event) {
    if (event.target === activePoint) { hidePoint(); }
  });
  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape") { hidePoint(); }
  });
  window.addEventListener("scroll", hidePoint, true);
  window.addEventListener("resize", hidePoint);
})();
"""


def language_switch(lang: str) -> str:
    buttons = "".join(
        f'<button type="button" data-set-lang="{code}" aria-pressed="{str(code == lang).lower()}">{label}</button>'
        for code, label in (("en", "EN"), ("zh", "中文"))
    )
    return (
        f'<div class="lang-switch" role="group" aria-label="{tr(lang, "Language", "语言")}">{buttons}</div>'
    )


def render_document(titles: dict[str, str], pages: str) -> str:
    titles_json = json.dumps(titles, ensure_ascii=False).replace("<", r"\u003c")
    return f"""<!doctype html>
<html lang="en" data-lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(titles["en"])}</title><style>{STYLE}</style>
<script>{SCRIPT % titles_json}</script></head>
<body>
{pages}
<div id="point-tooltip" class="point-tooltip" role="tooltip" hidden></div>
</body></html>
"""


def render(
    results: dict,
    baseline: dict | None,
    comparison: dict,
    history: dict | None,
    repo_url: str,
    notice: str | dict[str, str] | None = None,
) -> str:
    generated = utc_now()
    titles = {
        lang: tr(lang, "AgentX weekly", "AgentX 周报")
        + " · "
        + results.get("model", {}).get("display_name", "AgentX")
        + " · "
        + results.get("target", {}).get("id", "unknown")
        + " · "
        + results.get("framework", {}).get("id", "unknown")
        for lang in LANGS
    }
    pages = "\n".join(
        page(results, baseline, comparison, history, repo_url, lang, generated, notice) for lang in LANGS
    )
    return render_document(titles, pages)


def page(
    results: dict,
    baseline: dict | None,
    comparison: dict,
    history: dict | None,
    repo_url: str,
    lang: str,
    generated: str,
    notice: str | dict[str, str] | None = None,
) -> str:
    run = results["run"]
    source, client = run["source"], run["client"]
    aklr_link = f'<a href="{repo_url}/commit/{run["aklr_sha"]}">{short(run["aklr_sha"])}</a>'
    message = notice.get(lang) if isinstance(notice, dict) else notice
    warn = f'<div class="warn">{escape(message)}</div>' if message else ""
    arms = "".join(
        f"<dt>{escape(name)}</dt><dd>c{', c'.join(map(str, arm['concs']))} · "
        f"<code>{arm['arm_serve_sha256'][:16]}</code></dd>"
        for name, arm in results["serving"]["arms"].items()
    )
    sources = "".join(
        f"<dt>{escape(path.removeprefix('inferencex-e2e/')).replace('/', '/<wbr>')}</dt><dd><code>{blob[:12]}</code></dd>"
        for path, blob in (source.get("files") or source.get("sources") or {}).items()
    )
    baseline_line = (
        tr(
            lang,
            f"previous run {escape(baseline['run']['id'])} ({escape(baseline['run']['finished_at'][:10])})",
            f"上次运行 {escape(baseline['run']['id'])}（{escape(baseline['run']['finished_at'][:10])}）",
        )
        if baseline
        else tr(lang, "no previous run", "没有上次运行")
    )
    ok = sum(p["status"] == "ok" for p in results["points"])
    total = run["points_expected"]
    progress = tr(lang, f"{ok}/{total} points ok", f"{ok}/{total} 个点成功")
    control_table = ""
    if "control" in results:
        control = results["control"]
        off_ok = sum(p["status"] == "ok" for p in control["points"])
        off_total = control["run"]["points_expected"]
        progress = tr(
            lang,
            f"AKLR on {ok}/{total} · off {off_ok}/{off_total}",
            f"开启 AKLR {ok}/{total} · 关闭 AKLR {off_ok}/{off_total}",
        )
        control_table = f"<h3>{tr(lang, 'AKLR disabled points', '关闭 AKLR 数据点')}</h3>" + points_table(
            control, lang
        )
    baseline_sections = ""
    if SHOW_BASELINE_SECTIONS:
        baseline_sections = f"""<h2>{tr(lang, "Week over week", "周环比")}</h2>
<p class="muted">{
            tr(
                lang,
                "Comparisons use only points that succeeded in both runs at the same arm and concurrency "
                "with matching serving and measurement settings. "
                f"Deltas are colored beyond ±{NOTABLE * 100:.0f}% (no noise model yet).",
                "周环比仅比较本次与上次均成功、服务与测量配置一致的相同实验组和并发点。"
                f"变化超过 ±{NOTABLE * 100:.0f}% 才着色（暂无噪声模型）。",
            )
        }</p>
{comparison_tables(comparison, lang)}
<h2>{tr(lang, "AKLR changes since the previous run", "上次运行以来的 AKLR 改动")}</h2>
{history_section(history, run["aklr_sha"], repo_url, lang)}
"""
    return f"""<div class="page" data-page="{lang}" lang="{tr(lang, "en", "zh-CN")}">
<header>
<div class="top"><h1>{tr(lang, "AgentX weekly", "AgentX 周报")} · {
        escape(results.get("model", {}).get("display_name", "AgentX"))
    } · {escape(results.get("target", {}).get("id", "unknown"))} · {
        escape(results.get("framework", {}).get("id", "unknown"))
    }</h1>
{language_switch(lang)}</div>
<div class="meta">{tr(lang, "run", "运行")} {escape(run["id"])} · {escape(run["finished_at"])} · {
        tr(lang, "host", "主机")
    } {escape(run["host"])} ·
AKLR {aklr_link} · {tr(lang, "client", "客户端")} {source_ref(client)} · {progress} · {baseline_line}</div>
</header>
<main>
{warn}
{selection_section(results, lang)}
<h2>{tr(lang, "Throughput vs interactivity", "吞吐与交互速度")}</h2>
<p class="muted">{
        tr(
            lang,
            "Throughput counts input + output tokens. P90 interactivity matches the InferenceX CSV: "
            "1 / P90(full-response ITL), using the exported ITL in seconds. "
            "It excludes time to first token and includes the time from the final content chunk to HTTP completion.",
            "吞吐统计输入与输出 token 总量。P90 交互速度与 InferenceX CSV 口径一致："
            "1 / P90（完整响应 ITL），使用导出的秒单位 ITL。"
            "不包含首 token 等待时间，包含最后内容块到 HTTP 响应结束的收尾时间。",
        )
    }</p>
{charts(results, baseline, comparison, lang)}
{aklr_section(results, lang)}
{baseline_sections}<h2>{tr(lang, "Points", "数据点")}</h2>
{points_table(results, lang)}
{control_table}
<h2>{tr(lang, "Provenance", "来源信息")}</h2>
<div class="card"><dl>
<dt>{tr(lang, "model id", "模型标识")}</dt><dd>{escape(results.get("model", {}).get("id", "unknown"))}</dd>
<dt>{tr(lang, "target id", "测试目标标识")}</dt><dd>{
        escape(results.get("target", {}).get("id", "unknown"))
    }</dd>
<dt>{tr(lang, "framework", "框架")}</dt><dd>{escape(results.get("framework", {}).get("id", "unknown"))}</dd>
<dt>{tr(lang, "weights", "权重")}</dt><dd>{escape(run.get("weights", {}).get("repo", "unknown"))} @ {
        escape(run.get("weights", {}).get("revision", "unknown"))
    }</dd>
<dt>{tr(lang, "planned image", "计划镜像")}</dt><dd><code>{escape(run["image"]["run"])}</code></dd>
<dt>{tr(lang, "verified image ID", "已验证镜像 ID")}</dt><dd><code>{
        escape(run.get("execution", {}).get("image_id", tr(lang, "unverified", "未经验证")))
    }</code></dd>
<dt>{tr(lang, "recipe source", "recipe 来源")}</dt><dd>{escape(source.get("kind", ""))} · {
        source_ref(source)
    }</dd>
<dt>{tr(lang, "client", "客户端")}</dt><dd>{source_ref(client)}</dd>
{sources}{arms}
<dt>{tr(lang, "generated", "生成时间")}</dt><dd>{generated}</dd>
</dl></div>
</main>
</div>
"""


def source_ref(source: dict) -> str:
    """Link a repo@sha source, or show its URL and ref, then its config_key."""
    repo, sha = source.get("repo"), source.get("sha")
    parts = []
    if repo and sha:
        parts.append(
            f'{escape(repo)} <a href="https://github.com/{escape(repo)}/commit/{escape(sha)}">{short(sha)}</a>'
        )
    elif source.get("url") or repo:
        text = escape(str(source.get("url") or repo))
        if source.get("ref"):
            text += f" @ {escape(str(source['ref']))}"
        parts.append(text)
    if source.get("config_key"):
        parts.append(f"<code>{escape(str(source['config_key']))}</code>")
    return " · ".join(parts) or "-"


def selection_section(results: dict, lang: str) -> str:
    selection = results["run"].get("selection")
    if not selection:
        return ""
    selected = len(selection["points"])
    successful = sum(p["status"] == "ok" for p in results["points"])
    paragraphs = [
        escape(
            tr(
                lang,
                f"Upstream Pareto frontier: {selected} points selected; {successful}/{selected} succeeded. "
                "This validates the selected points, not the full grid.",
                f"上游 Pareto 前沿选点：选中 {selected} 个，成功 {successful}/{selected}。"
                "本次只验证选中的点，不代表完整并发矩阵。",
            )
        ),
        tr(lang, "Selection", "选点")
        + f" <code>{escape(selection['selection_sha256'][:12])}</code> · "
        + tr(
            lang,
            "the chart below connects every successful point of this run by its full-response interactivity.",
            "下图按本次实测的完整响应交互速度，把每个成功的点连成曲线。",
        ),
    ]
    return '<div class="card">' + "".join(f"<p>{p}</p>" for p in paragraphs) + "</div>"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m agentx report", description=__doc__)
    parser.add_argument(
        "--plan", type=Path, help="Plan manifest; enables plan validation and baseline management"
    )
    parser.add_argument(
        "--results", type=Path, required=True, help="results.json, or results root with --plan"
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--baseline", type=Path, help="Previous results file, without --plan")
    source.add_argument("--baseline-dir", type=Path, help="Previous site directory, with --plan")
    source.add_argument("--baseline-url", help="Previous site URL, with --plan")
    parser.add_argument("--out", type=Path, required=True, help="site directory")
    parser.add_argument(
        "--git-dir",
        type=Path,
        default=REPO_ROOT,
        help="AKLR checkout whose first-parent history lists the changes",
    )
    args = parser.parse_args(argv)
    if args.plan is not None and args.baseline is not None:
        parser.error(
            "--baseline requires single-result mode; use --baseline-dir or --baseline-url with --plan"
        )
    if args.plan is None and (args.baseline_dir is not None or args.baseline_url is not None):
        parser.error("--baseline-dir and --baseline-url require --plan")
    try:
        if args.plan is not None:
            from agentx.report_all import build

            build(
                args.plan,
                args.results,
                args.out,
                git_dir=args.git_dir,
                baseline_dir=args.baseline_dir,
                baseline_url=args.baseline_url,
            )
        else:
            results = read_json(args.results)
            baseline = read_json(args.baseline) if args.baseline and args.baseline.is_file() else None
            write_report(results, baseline, args.out, repo_url(), args.git_dir)
    except (OSError, ValueError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    # CI checks target failures separately.
    return 0


def write_report(
    results: dict,
    baseline: dict | None,
    out: Path,
    repo_url: str,
    git_dir: Path,
    notice: str | dict[str, str] | None = None,
) -> dict:
    """Archive the supplied records unchanged; normalize a separate report view."""
    archive, baseline_archive = results, baseline
    results = validated_results(results)
    if baseline is not None:
        baseline = validated_results(baseline)
    notices = {}
    for lang in LANGS:
        message = notice.get(lang) if isinstance(notice, dict) else notice
        messages = [message] if message else []
        if not complete_measurement(results):
            if SHOW_BASELINE_SECTIONS:
                messages.append(
                    tr(
                        lang,
                        "Incomplete measurement or failed points; week-over-week comparisons use only points "
                        "that succeeded in both this run and the baseline with matching settings.",
                        "测量未完成或有失败点；周环比只对本次与基线中均成功完成且配置一致的点计算。",
                    )
                )
            else:
                messages.append(
                    tr(lang, "Incomplete measurement or failed points.", "测量未完成或有失败点。")
                )
            if summary := missing_summary(results, lang):
                messages.append(summary)
        if results["run"].get("source_dirty") is not False:
            messages.append(
                tr(
                    lang,
                    "Source dirty or unknown; baseline promotion disabled.",
                    "源码包含未提交改动或状态未知；不更新基线。",
                )
            )
        notices[lang] = " ".join(messages)
    if results["run"].get("mode") != "live":
        raise ValueError("only live measurement results are supported")
    if baseline is not None and baseline["run"].get("mode") != "live":
        baseline = None
    comparison = compare(results, baseline)
    history = None
    if baseline is not None:
        base, head = baseline["run"]["aklr_sha"], results["run"]["aklr_sha"]
        history = landed(base, head, git_dir, repo_url)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(render(results, baseline, comparison, history, repo_url, notices))
    write_json(out / "results.json", archive)
    if baseline is not None:
        write_json(out / COMPARED_BASELINE, baseline_archive)
    else:
        (out / COMPARED_BASELINE).unlink(missing_ok=True)
    write_json(
        out / "report.json",
        {
            "model": results.get("model", {}),
            "target": results.get("target", {}),
            "framework": results.get("framework", {}),
            "axes": {"x": X, "y": Y},
            "frontiers": frontiers(results),
            "comparison": comparison,
            "history": history,
            "aklr_comparison": compare_aklr(results),
            "disabled_frontiers": frontiers(results["control"]) if "control" in results else None,
        },
    )
    print(f"wrote {out / 'index.html'} ({comparison['status']})")
    return comparison
