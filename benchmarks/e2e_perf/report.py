# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Render the index of groups and one page per measured group, AKLR on against off at each workload point."""

from __future__ import annotations

import argparse
import shutil
import sys
from html import escape
from pathlib import Path

from utils.files import read_json, utc_now, write_json
from utils.frameworks import framework_name, framework_order
from utils.gh import repo_url
from utils.report import HOME, LANGS, commit_link, header, render_document, run_link, tr

from e2e_perf.model_config import DEFAULT_CONFIG, group_key, group_path, load_config
from e2e_perf.utils import INTERACTIVITY, SCHEMA, THROUGHPUT, pair

NOTABLE = 0.03
TITLE = {"en": "Daily end-to-end performance", "zh": "端到端性能"}


def status_label(lang: str, status: str) -> str:
    labels = {
        "ok": ("OK", "全部成功"),
        "partial": ("Partial success", "部分成功"),
        "failed": ("Failed", "失败"),
        "not-completed": ("Not completed", "未完成"),
    }
    return tr(lang, *labels[status]) if status in labels else status


def pct(r: float | None) -> str:
    return "—" if r is None else f"{(r - 1) * 100:+.1f}%"


def delta_class(r: float | None) -> str:
    """Color a change once its shown percentage reaches the threshold, so +3.0% is always colored."""
    if r is None or round(abs(r - 1) * 100, 1) < NOTABLE * 100:
        return ""
    return "delta good" if r > 1 else "delta bad"


def num(value) -> str:
    return "—" if value is None else f"{value:.1f}"


def generated_meta(lang: str, generated: str) -> str:
    return f"{tr(lang, 'generated', '生成于')} {escape(generated)}"


def times(r: float | None) -> str:
    return "—" if r is None else f"{r:.3f}×"


def td(content: str, cls: str = "") -> str:
    return f'<td class="{cls}">{content}</td>' if cls else f"<td>{content}</td>"


def attempt_note(lang: str, row: dict) -> str:
    """For a row that kept its numbers over a later incomplete attempt, whose status it shows: that attempt's run
    and the run the numbers are still from."""
    attempt = row.get("last_attempt")
    if not attempt:
        return ""
    tried = run_link(lang, attempt.get("run_id"), attempt.get("run_url"))
    tried_at = escape(str(attempt.get("at") or "")[:10])
    shown = run_link(lang, row.get("run_id"), row.get("run_url"))
    measured = escape((row.get("measured_at") or "")[:10])
    note = tr(
        lang,
        f"{tried} ({tried_at}); the numbers are still from {shown} ({measured})",
        f"{tried}（{tried_at}）；数据仍来自 {measured} 的{shown}",
    )
    return f'<br><span class="muted">{note}</span>'


def entry(item: dict, results: dict | None, run_url: str | None) -> dict:
    """One group's row for the site manifest and latest.json."""
    ids = (item["model"]["id"], item["target"]["id"], item["framework"]["id"])
    row = {
        "key": group_key(*ids),
        "model": item["model"],
        "target": item["target"],
        "framework": item["framework"],
        "run_key": item.get("run_key"),
        "complete": False,
        "status": "failed",
        "matched": 0,
        "expected": None,
        "tput_geomean_ratio": None,
        "intvty_geomean_ratio": None,
        "disabled_tput_geomean": None,
        "enabled_tput_geomean": None,
        "disabled_intvty_geomean": None,
        "enabled_intvty_geomean": None,
        "min_ratio": None,
        "max_ratio": None,
        "measured_at": None,
        "aklr_sha": None,
        "run_id": None,
        "run_url": run_url,
        "error": item.get("error"),
        "gpus": item.get("gpus"),
        "image": None,
        "host": None,
        "gpu": None,
        "report": False,
    }
    if results is None:
        row["error"] = row["error"] or "the sweep saved no results"
        return row
    run = results["run"]
    comparison = pair(results)
    devices = (run.get("hardware") or {}).get("devices") or []
    row.update(
        {key: comparison[key] for key in ("complete", "status", "matched", "expected")},
        tput_geomean_ratio=comparison["tput_geomean_ratio"],
        intvty_geomean_ratio=comparison["intvty_geomean_ratio"],
        disabled_tput_geomean=comparison["disabled_tput_geomean"],
        enabled_tput_geomean=comparison["enabled_tput_geomean"],
        disabled_intvty_geomean=comparison["disabled_intvty_geomean"],
        enabled_intvty_geomean=comparison["enabled_intvty_geomean"],
        min_ratio=comparison["min_ratio"],
        max_ratio=comparison["max_ratio"],
        measured_at=run.get("finished_at"),
        aklr_sha=run.get("aklr_sha"),
        run_id=run.get("id"),
        error=run.get("error"),
        gpus=run.get("gpus"),
        image=(run.get("image") or {}).get("run"),
        host=run.get("host"),
        gpu=devices[0]["name"] if devices else None,
        report=True,
    )
    return row


def index_page(
    entries: list[dict], lang: str, repo_url: str, workloads: list[dict], generated: str, home: str
) -> str:
    rows: dict[str, list[str]] = {}
    for row in entries:
        ids = (row["model"]["id"], row["target"]["id"], row["framework"]["id"])
        label = escape(row["model"]["display_name"])
        if row.get("report"):
            label = f'<a href="{group_path(*ids).as_posix()}/index.html?lang={lang}">{label}</a>'
        parallel = f" · TP{row['gpus']}" if row.get("gpus") else ""
        detail = f'<br><span class="muted">{escape(row["target"]["id"])} · {escape(row["framework"]["id"])}{parallel}</span>'
        # A row kept over an incomplete attempt shows that attempt's status and its own numbers greyed.
        attempt = row.get("last_attempt")
        status = (attempt or row)["status"]
        error = str((attempt or row).get("error") or "")
        error_line = f'<br><span class="muted">{escape(error[:300])}{"…" if len(error) > 300 else ""}</span>'
        span = (
            f"{times(row['min_ratio'])} – {times(row['max_ratio'])}"
            if row.get("min_ratio") is not None
            else "—"
        )
        gain = row.get("tput_geomean_ratio")
        intvty = row.get("intvty_geomean_ratio")
        measured = escape((row.get("measured_at") or "—")[:10])
        link = run_link(lang, row.get("run_id"), row.get("run_url"))
        grey = "muted" if attempt else ""
        matched = f"{row.get('matched', 0)}/{row.get('expected') or '—'}"
        rows.setdefault(row["framework"]["id"], []).append(
            f"<tr><td>{label}{detail}</td>"
            f"<td>{escape(status_label(lang, status))}{error_line if error else ''}{attempt_note(lang, row)}</td>"
            f"{td(matched, grey)}"
            f"{td(num(row.get('disabled_tput_geomean')), grey)}{td(num(row.get('enabled_tput_geomean')), grey)}"
            f"{td(times(gain), grey or delta_class(gain))}"
            f"{td(num(row.get('disabled_intvty_geomean')), grey)}{td(num(row.get('enabled_intvty_geomean')), grey)}"
            f"{td(times(intvty), grey or delta_class(intvty))}{td(span, grey)}"
            f"<td>{measured}{'<br>' + link if link else ''}</td>"
            f"<td>{commit_link(row.get('aklr_sha'), repo_url)}</td></tr>"
        )
    headers = (
        tr(lang, "Model", "模型"),
        tr(lang, "Status", "状态"),
        tr(lang, "Matched", "匹配点"),
        tr(lang, "Off tok/s/GPU geomean", "关闭 tok/s/GPU 几何平均"),
        tr(lang, "On tok/s/GPU geomean", "开启 tok/s/GPU 几何平均"),
        tr(lang, "Throughput geomean", "吞吐几何平均"),
        tr(lang, "Off P90 tok/s/user geomean", "关闭 P90 tok/s/user 几何平均"),
        tr(lang, "On P90 tok/s/user geomean", "开启 P90 tok/s/user 几何平均"),
        tr(lang, "P90 tok/s/user geomean", "P90 tok/s/user 几何平均"),
        tr(lang, "Range", "范围"),
        tr(lang, "Measured", "测量时间"),
        "main",
    )
    shapes = ", ".join(
        f"{escape(workload['id'])} (ISL {workload['isl']} / OSL {workload['osl']})" for workload in workloads
    )
    lead = tr(
        lang,
        f"Random input, workloads {shapes}. Total tok/s/GPU counts input + output throughput; "
        "P90 tok/s/user is 1 / P90 TPOT. Off and On geomeans are those of AKLR off and on total tok/s/GPU and "
        "P90 tok/s/user over the matched points of every workload and concurrency. Throughput geomean and "
        "P90 tok/s/user geomean are AKLR on / off over the same points; Range is that of throughput.",
        f"随机输入，负载 {shapes}。总 tok/s/GPU 为输入+输出吞吐，P90 tok/s/user 为 1 / P90 TPOT。"
        "关闭 / 开启几何平均为所有负载与并发下匹配测量点上 AKLR 关闭 / 开启时总 tok/s/GPU 与 P90 tok/s/user 的"
        "几何平均；"
        "吞吐几何平均与 P90 tok/s/user 几何平均为同一组测量点上 AKLR 开启 / 关闭之比；范围指吞吐之比的范围。",
    )
    empty = f'<tr><td colspan="12" class="muted">{tr(lang, "No results yet.", "暂无结果。")}</td></tr>'
    head = f"<thead><tr>{''.join(f'<th>{h}</th>' for h in headers)}</tr></thead>"
    tables = (
        "\n".join(
            f"<h2>{escape(framework_name(framework))}</h2>\n"
            f'<div class="card" style="overflow-x:auto"><table>{head}<tbody>{"".join(rows[framework])}</tbody></table></div>'
            for framework in framework_order(rows)
        )
        or f'<div class="card" style="overflow-x:auto"><table>{head}<tbody>{empty}</tbody></table></div>'
    )
    return f"""<div class="page" data-page="{lang}" lang="{tr(lang, "en", "zh-CN")}">
{header(lang, TITLE[lang], home, HOME[lang], generated_meta(lang, generated))}
<main><p>{lead}</p>
{tables}</main></div>"""


def render_index(
    entries: list[dict], repo_url: str, workloads: list[dict], home: str = "../index.html"
) -> str:
    generated = utc_now()
    pages = "\n".join(index_page(entries, lang, repo_url, workloads, generated, home) for lang in LANGS)
    return render_document(dict(TITLE), pages)


def cell(point: dict | None, metric: str, lang: str) -> str:
    if point and point.get("status") == "ok":
        return num(point.get(metric))
    status = point["status"] if point else "not-completed"
    error = (point or {}).get("error") or ""
    return f'<span class="muted" title="{escape(error)}">{escape(status_label(lang, status))}</span>'


def group_page(results: dict, row: dict, lang: str, repo_url: str, generated: str) -> str:
    comparison = pair(results)
    run = results["run"]
    gain = comparison["tput_geomean_ratio"]
    summary = (
        tr(
            lang,
            "Throughput geomean over matched pairs, enabled / disabled: ",
            "匹配点对的吞吐几何平均，开启 / 关闭：",
        )
        + (
            f'<strong class="{delta_class(gain)}" style="font-size:24px">{gain:.3f}× ({pct(gain)})</strong>'
            if gain is not None
            else "<strong>—</strong>"
        )
        + tr(
            lang,
            f" · {comparison['matched']}/{comparison['expected']} matched pairs",
            f" · {comparison['matched']}/{comparison['expected']} 对匹配测量点",
        )
    )
    rows = []
    for item in comparison["rows"]:
        off, on = item["disabled"], item["enabled"]
        rows.append(
            f"<tr><td>{escape(str(item['workload']))}</td><td>{item['conc']}</td>"
            f"<td>{cell(off, THROUGHPUT, lang)}</td><td>{cell(on, THROUGHPUT, lang)}</td>"
            f'<td class="{delta_class(item["tput_ratio"])}">{pct(item["tput_ratio"])}</td>'
            f"<td>{cell(off, INTERACTIVITY, lang)}</td><td>{cell(on, INTERACTIVITY, lang)}</td>"
            f'<td class="{delta_class(item["intvty_ratio"])}">{pct(item["intvty_ratio"])}</td></tr>'
        )
    headers = (
        tr(lang, "Workload", "负载"),
        tr(lang, "Concurrency", "并发"),
        tr(lang, "Off total tok/s/GPU", "关闭 总 tok/s/GPU"),
        tr(lang, "On total tok/s/GPU", "开启 总 tok/s/GPU"),
        tr(lang, "Throughput Δ", "吞吐变化"),
        tr(lang, "Off P90 tok/s/user", "关闭 P90 tok/s/user"),
        tr(lang, "On P90 tok/s/user", "开启 P90 tok/s/user"),
        tr(lang, "Interactivity Δ", "交互速度变化"),
    )
    error = run.get("error")
    warn = f'<div class="warn">{escape(str(error))}</div>' if error else ""
    machine = " · ".join(escape(str(value)) for value in (row.get("host"), row.get("gpu")) if value)
    footer = " · ".join(
        part
        for part in (
            escape((row.get("measured_at") or "—")[:10]),
            f"AKLR {commit_link(run.get('aklr_sha'), repo_url)}",
            f"<code>{escape(row.get('image') or '—')}</code>",
            machine,
            run_link(lang, run.get("id"), row.get("run_url")),
        )
        if part
    )
    title = f"{results['model']['display_name']} · {results['framework']['id']} · {TITLE[lang]}"
    return f"""<div class="page" data-page="{lang}" lang="{tr(lang, "en", "zh-CN")}">
{header(lang, title, "../" * 6 + "index.html", TITLE[lang], generated_meta(lang, generated))}
<main>{warn}
<p class="card">{summary}</p>
<div class="card" style="overflow-x:auto"><table><thead><tr>{"".join(f"<th>{h}</th>" for h in headers)}</tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
<p class="muted">{footer}</p></main></div>"""


def render_group(results: dict, row: dict, repo_url: str) -> str:
    generated = utc_now()
    titles = {
        lang: f"{results['model']['display_name']} · {results['framework']['id']} · {TITLE[lang]}"
        for lang in LANGS
    }
    return render_document(
        titles, "\n".join(group_page(results, row, lang, repo_url, generated) for lang in LANGS)
    )


def mismatch(results: dict, item: dict, run_id: str) -> str | None:
    """Why results do not belong to this run's plan of this group, or None if they do."""
    run = results["run"]
    for part in ("model", "target", "framework"):
        if results[part]["id"] != item[part]["id"]:
            return f"results are for {part} {results[part]['id']!r}, not {item[part]['id']!r}"
    if str(run.get("id")) != str(run_id):
        return f"results are from run {run.get('id')!r}, not {run_id!r}"
    if run.get("run_key") != item.get("run_key"):
        return "results were measured for another run key"
    return None


def build(plan: Path, results_dir: Path, out: Path, run_url: str | None, config: Path) -> dict:
    """Write site/<group>/index.html and results.json for each measured group, the index and manifest.json."""
    loaded = load_config(config)
    repo = repo_url()
    manifest = read_json(plan)
    entries = []
    for item in manifest["groups"]:
        if item["status"] == "skipped":
            continue
        relative = group_path(item["model"]["id"], item["target"]["id"], item["framework"]["id"])
        source = results_dir / relative / "results.json"
        results = None
        if item["status"] == "planned" and source.is_file():
            try:
                results = read_json(source)
                pair(results)
                if reason := mismatch(results, item, manifest["run_id"]):
                    raise ValueError(reason)
            except (OSError, ValueError, KeyError, TypeError) as error:
                item = {**item, "error": f"unreadable results: {type(error).__name__}: {error}"}
                results = None
        row = entry(item, results, run_url)
        if results is not None:
            (out / relative).mkdir(parents=True, exist_ok=True)
            (out / relative / "index.html").write_text(render_group(results, row, repo))
            shutil.copyfile(source, out / relative / "results.json")
        entries.append(row)
    site = {"schema": SCHEMA, "run_id": manifest["run_id"], "generated_at": utc_now(), "groups": entries}
    write_json(out / "manifest.json", site)
    (out / "index.html").write_text(render_index(entries, repo, loaded["workloads"]))
    return site


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m e2e_perf report", description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="the plan's manifest.json")
    parser.add_argument("--results", type=Path, required=True, help="the sweeps' results, by group path")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run-url")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    try:
        site = build(args.plan, args.results, args.out, args.run_url, args.config)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    for row in site["groups"]:
        print(f"{row['key']}: {row['status']}, {row['matched']}/{row['expected'] or '—'} matched")
    return 0
