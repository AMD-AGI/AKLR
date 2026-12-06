# SPDX-License-Identifier: MIT
"""Render the index of groups and one page per measured group, AKLR on against off at each workload point."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from datetime import timedelta
from html import escape
from pathlib import Path

from perf_utils.gh import repo_url

from e2e_perf.history import WINDOW_DAYS, latest_segment, parse, segment_starts, window
from e2e_perf.model_config import DEFAULT_CONFIG, group_key, group_path, load_config
from e2e_perf.utils import INTERACTIVITY, SCHEMA, THROUGHPUT, pair, read_json, utc_now, write_json

NOTABLE = 0.03
LANGS = ("en", "zh")
TITLE = {"en": "Daily end-to-end performance", "zh": "端到端性能"}
HOME = {"en": "AKLR Dashboard", "zh": "AKLR 看板"}


def tr(lang: str, en: str, zh: str) -> str:
    return zh if lang == "zh" else en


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


def times(r: float | None) -> str:
    return "—" if r is None else f"{r:.3f}×"


# The stylesheet and language script are copied from benchmarks/perf/agentx/report.py, which
# .github/scripts/build_site.py copies too; keep the three in sync.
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
tbody tr td.delta.good { background:#34d3991f; } tbody tr td.delta.bad { background:#f871711f; }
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


def render_document(titles: dict[str, str], pages: str, head: str = "") -> str:
    titles_json = json.dumps(titles, ensure_ascii=False).replace("<", r"\u003c")
    return f"""<!doctype html>
<html lang="en" data-lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(titles["en"])}</title><style>{STYLE}</style>
<script>{SCRIPT % titles_json}</script>{head}</head>
<body>
{pages}
<div id="point-tooltip" class="point-tooltip" role="tooltip" hidden></div>
</body></html>
"""


def run_link(lang: str, run_id: str | None, run_url: str | None) -> str:
    if not run_id:
        return ""
    label = f"{tr(lang, 'run', '运行')} {escape(str(run_id))}"
    return f'<a href="{escape(run_url)}">{label}</a>' if run_url else label


def commit_link(sha: str | None, repo_url: str) -> str:
    if not sha or sha == "unknown":
        return "—"
    return f'<a href="{escape(repo_url)}/commit/{escape(sha)}"><code>{escape(sha[:10])}</code></a>'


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


def header(lang: str, title: str, back: str, back_label: str, generated: str) -> str:
    return f"""<header><div class="top"><h1>{escape(title)}</h1>{language_switch(lang)}</div>
<div class="meta"><a href="{back}?lang={lang}">← {escape(back_label)}</a> · {
        tr(lang, "generated", "生成于")
    } {escape(generated)}</div></header>"""


def change_cell(change: dict | None, lang: str) -> str:
    """A run's throughput gain against the last complete run: grey across segments, none if incomplete."""
    if change is None:
        return '<td class="muted">—</td>'
    if change.get("skipped"):
        return f'<td class="muted">{tr(lang, "not compared", "不比较")}</td>'
    text = pct(change["tput"])
    if change.get("cross"):
        why = tr(
            lang,
            "The image, recipe, workloads, client, weights, GPU count, server packages or server environment "
            "overrides changed since that run",
            "与那次 run 相比，镜像、recipe、负载、client、权重、GPU 数、server 依赖包版本或 server 环境变量覆盖有变化",
        )
        badge = tr(lang, "new segment", "跨段")
        return f'<td><span class="muted">{text}</span> <span class="badge new-segment" title="{why}">{badge}</span></td>'
    return f'<td class="{delta_class(change["tput"])}">{text}</td>'


def index_page(
    entries: list[dict], lang: str, repo_url: str, workloads: list[dict], generated: str, home: str
) -> str:
    rows = []
    for row in entries:
        ids = (row["model"]["id"], row["target"]["id"], row["framework"]["id"])
        label = escape(row["model"]["display_name"])
        if row.get("report"):
            label = f'<a href="{group_path(*ids).as_posix()}/index.html?lang={lang}">{label}</a>'
        parallel = f" · TP{row['gpus']}" if row.get("gpus") else ""
        detail = f'<br><span class="muted">{escape(row["target"]["id"])} · {escape(row["framework"]["id"])}{parallel}</span>'
        error = str(row.get("error") or "")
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
        rows.append(
            f"<tr><td>{label}{detail}</td>"
            f"<td>{escape(status_label(lang, row['status']))}{error_line if error else ''}</td>"
            f"<td>{row.get('matched', 0)}/{row.get('expected') or '—'}</td>"
            f'<td class="{delta_class(gain)}">{times(gain)}</td>'
            f'<td class="{delta_class(intvty)}">{times(intvty)}</td>'
            f"{change_cell(row.get('vs_last'), lang)}<td>{span}</td>"
            f"<td>{measured}{'<br>' + link if link else ''}</td>"
            f"<td>{commit_link(row.get('aklr_sha'), repo_url)}</td></tr>"
        )
    headers = (
        tr(lang, "Model", "模型"),
        tr(lang, "Status", "状态"),
        tr(lang, "Matched", "匹配点"),
        tr(lang, "Throughput geomean", "吞吐几何平均"),
        tr(lang, "P90 tok/s/user geomean", "P90 tok/s/user 几何平均"),
        tr(lang, "vs last run", "相比上次"),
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
        "P90 tok/s/user is 1 / P90 TPOT. Throughput geomean and P90 tok/s/user geomean are AKLR on / off "
        "over the matched points of every workload and concurrency; Range is that of throughput. "
        "vs last run is the change of the throughput geomean against the group's last complete run, "
        "shown when both runs completed.",
        f"随机输入，负载 {shapes}。总 tok/s/GPU 为输入+输出吞吐，P90 tok/s/user 为 1 / P90 TPOT。"
        "吞吐几何平均与 P90 tok/s/user 几何平均为所有负载与并发下匹配测量点的 AKLR 开启 / 关闭之比；"
        "范围指吞吐之比的范围。相比上次是吞吐几何平均相对该组上一次完整成功 run 的变化，两次都完整成功才比较。",
    )
    empty = f'<tr><td colspan="9" class="muted">{tr(lang, "No results yet.", "暂无结果。")}</td></tr>'
    return f"""<div class="page" data-page="{lang}" lang="{tr(lang, "en", "zh-CN")}">
{header(lang, TITLE[lang], home, HOME[lang], generated)}
<main><p>{lead}</p>
<div class="card" style="overflow-x:auto"><table><thead><tr>{"".join(f"<th>{h}</th>" for h in headers)}</tr></thead>
<tbody>{"".join(rows) or empty}</tbody></table></div></main></div>"""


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


HISTORY_PAGE = 7
HISTORY_STYLE = """<style>
.chart-legend { display:flex; gap:16px; flex-wrap:wrap; font-size:12px; color:#c4d0e3; margin:6px 0 0; }
.chart-legend i { display:inline-block; width:14px; height:3px; border-radius:2px; vertical-align:middle; margin-right:6px; }
.minis { display:grid; grid-template-columns:repeat(auto-fill,minmax(280px,1fr)); gap:12px; }
.mini { padding:8px 12px 4px; } .mini .head { display:flex; justify-content:space-between; gap:8px; font-size:13px; }
.pr { display:inline-block; max-width:360px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; vertical-align:middle; font-size:12px; padding:0 8px; margin:1px 4px 1px 0; border-radius:6px; background:#22d3ee14; border:1px solid #22d3ee40; color:#a5f3fc; }
.pager { display:flex; align-items:center; justify-content:flex-end; gap:10px; margin-top:8px; font-size:12px; color:var(--muted); }
.pager .pages { display:inline-flex; border:1px solid var(--edge); border-radius:999px; padding:2px; }
.pager button { background:none; color:var(--muted); border:0; min-width:26px; padding:2px 9px; border-radius:999px; font:inherit; cursor:pointer; }
.pager button[aria-current="true"] { background:var(--cyan); color:#04111a; font-weight:700; }
.pager button:disabled { opacity:.35; cursor:default; }
</style>"""
HISTORY_SCRIPT = """<script>
document.addEventListener("DOMContentLoaded", function () {
  document.querySelectorAll("table[data-page-size]").forEach(function (table) {
    var size = +table.dataset.pageSize, rows = Array.prototype.slice.call(table.tBodies[0].rows);
    var pages = Math.ceil(rows.length / size);
    if (pages < 2) { return; }
    var nav = document.createElement("nav");
    nav.className = "pager";
    table.parentNode.insertAdjacentElement("afterend", nav);
    function button(page, label, disabled, current) {
      return '<button type="button" data-p="' + page + '"' + (disabled ? " disabled" : "") +
        ' aria-current="' + current + '">' + label + "</button>";
    }
    function show(page) {
      rows.forEach(function (row, i) { row.hidden = Math.floor(i / size) !== page; });
      var first = page * size + 1, last = Math.min(rows.length, (page + 1) * size), html = "", gap = false;
      for (var i = 0; i < pages; i++) {
        if (i === 0 || i === pages - 1 || Math.abs(i - page) <= 2) {
          html += button(i, i + 1, false, i === page);
          gap = false;
        } else if (!gap) {
          html += '<button type="button" disabled>…</button>';
          gap = true;
        }
      }
      nav.innerHTML = "<span>" + table.dataset.summary.replace("{n}", rows.length).replace("{a}", first)
        .replace("{b}", last) + '</span><span class="pages">' + button(page - 1, "‹", page === 0, false) +
        html + button(page + 1, "›", page === pages - 1, false) + "</span>";
    }
    nav.addEventListener("click", function (event) {
      var target = event.target.closest("button[data-p]");
      if (target && !target.disabled) { show(+target.dataset.p); }
    });
    show(0);
  });
});
</script>"""
TPUT_COLOR, INTVTY_COLOR, PR_COLOR, SEGMENT_COLOR = "#60a5fa", "#c084fc", "#22d3ee", "#fbbf24"


def day(stamp: str | None) -> str:
    return parse(stamp).strftime("%m-%d") if stamp else "—"


def related_prs(run: dict) -> list[dict]:
    landed = run.get("landed") or {}
    return [pr for pr in landed.get("prs") or [] if pr["number"] in (landed.get("related") or [])]


def run_tooltip(run: dict, lang: str) -> str:
    lines = [
        f"{tr(lang, 'run', '运行')} {run['run_id']}",
        f"{day(run['at'])} · {(run['commit'] or '—')[:10]} · {status_label(lang, run['status'])} "
        f"{run['matched']}/{run['expected'] or '—'}",
        f"{tr(lang, 'Throughput', '吞吐')} {times(run['tput'])} · P90 tok/s/user {times(run['intvty'])}",
    ]
    lines += [f"#{pr['number']} {pr['title']}" for pr in related_prs(run)]
    return "\n".join(lines)


def axis_ticks(low: float, high: float) -> tuple[float, float, float]:
    """A tick step giving at most eight gridlines, and the range rounded out to it."""
    step = next(s for s in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0) if (high - low) / s <= 8 or s == 2.0)
    low, high = math.floor(low / step) * step, math.ceil(high / step) * step
    return step, low, high if high > low else low + step


def trend_chart(runs: list[dict], lang: str) -> str:
    """Throughput and P90 tok/s/user gain per run; cyan lines mark runs that landed related PRs."""
    width, height, left, right, top, bottom, pad = 960, 300, 56, 24, 48, 44, 32
    values = [run[key] for run in runs for key in ("tput", "intvty") if run[key] is not None]
    step, low, high = axis_ticks(min([1.0, *values]), max([1.0, *values]))
    span = (width - left - right - 2 * pad) / max(1, len(runs) - 1)

    def sx(i: int) -> float:
        return left + pad + i * span if len(runs) > 1 else (left + width - right) / 2

    def sy(v: float) -> float:
        return top + (high - v) / (high - low) * (height - top - bottom)

    title = tr(lang, "AKLR on / off gain per run", "每次 run 的 AKLR 开启 / 关闭提升")
    starts = segment_starts(runs)
    out = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="{title}">']
    for i in range(round((high - low) / step) + 1):
        v = low + i * step
        stroke = "#2b3d5c" if abs(v - 1) < 1e-9 else "#1e2a40"
        out.append(
            f'<line x1="{left}" x2="{width - right}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="{stroke}"/>'
        )
        out.append(f'<text x="{left - 8}" y="{sy(v) + 4:.1f}" class="tick" text-anchor="end">{v:.2f}×</text>')
    for i, run in enumerate(runs):
        out.append(
            f'<text x="{sx(i):.1f}" y="{height - bottom + 16}" class="tick" text-anchor="middle">{day(run["at"])}</text>'
        )
        out.append(
            f'<text x="{sx(i):.1f}" y="{height - bottom + 30}" class="tick" text-anchor="middle" '
            f'font-family="JetBrains Mono,ui-monospace,monospace">{escape((run["commit"] or "—")[:7])}</text>'
        )
        if i in starts:
            x = (sx(i - 1) + sx(i)) / 2
            out.append(
                f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{height - bottom}" stroke="{SEGMENT_COLOR}" '
                'stroke-opacity=".7" stroke-dasharray="4 3"/>'
            )
            out.append(
                f'<text x="{x + 5:.1f}" y="{height - bottom - 6}" font-size="11" fill="#fcd34d">'
                f"{tr(lang, 'new segment', '新段')}</text>"
            )
        if prs := related_prs(run):
            label = " ".join(f"#{pr['number']}" for pr in prs[:3]) + (
                f" +{len(prs) - 3}" if len(prs) > 3 else ""
            )
            box = len(label) * 6.6 + 12
            out.append(
                f'<line x1="{sx(i):.1f}" x2="{sx(i):.1f}" y1="{top - 4}" y2="{height - bottom}" stroke="{PR_COLOR}" '
                'stroke-opacity=".55" stroke-width="1.5"/>'
            )
            out.append(
                f'<rect x="{sx(i) - box / 2:.1f}" y="{top - 24}" width="{box:.1f}" height="18" rx="4" '
                f'fill="#22d3ee1f" stroke="#22d3ee66"/>'
            )
            out.append(
                f'<text x="{sx(i):.1f}" y="{top - 11}" font-size="11" text-anchor="middle" fill="#a5f3fc">{label}</text>'
            )
    for key, color, labels in (("intvty", INTVTY_COLOR, False), ("tput", TPUT_COLOR, True)):
        for i in range(1, len(runs)):
            a, b = runs[i - 1], runs[i]
            if a[key] is None or b[key] is None:
                continue
            broken = a["segment"] != b["segment"] or a["status"] != "ok" or b["status"] != "ok"
            dash = (
                ' stroke-dasharray="4 4" opacity=".55"'
                if broken
                else ' stroke-dasharray="6 3"'
                if not labels
                else ""
            )
            out.append(
                f'<line x1="{sx(i - 1):.1f}" y1="{sy(a[key]):.1f}" x2="{sx(i):.1f}" y2="{sy(b[key]):.1f}" '
                f'stroke="{color}" stroke-width="{2 if labels else 1.5}"{dash}/>'
            )
        for i, run in enumerate(runs):
            tip = escape(run_tooltip(run, lang))
            if run[key] is None:
                if labels:
                    out.append(
                        f'<text x="{sx(i):.1f}" y="{top + 12}" font-size="13" text-anchor="middle" fill="#f87171" '
                        f'tabindex="0" data-point-tooltip="{tip}">✕</text>'
                    )
                continue
            fill = color if run["status"] == "ok" else "#0e1525"
            out.append(
                f'<circle cx="{sx(i):.1f}" cy="{sy(run[key]):.1f}" r="{4.5 if labels else 3.2}" fill="{fill}" '
                f'stroke="{color}" stroke-width="2" tabindex="0" role="img" aria-label="{tip}" '
                f'aria-describedby="point-tooltip" data-point-tooltip="{tip}"/>'
            )
            if labels:
                out.append(
                    f'<text x="{sx(i):.1f}" y="{sy(run[key]) - 10:.1f}" font-size="11" text-anchor="middle" '
                    f'fill="#e6edf7">{run[key]:.3f}</text>'
                )
    out.append("</svg>")
    return "\n".join(out)


def point_gain(run: dict, workload: str, conc: int) -> float | None:
    return next((p["tput"] for p in run["points"] if p["workload"] == workload and p["conc"] == conc), None)


def point_chart(runs: list[dict], workload: str, conc: int, label: str, lang: str) -> str:
    """One workload point's throughput gain per run, with the change since the latest segment began."""
    width, height, pad, top, bottom = 280, 120, 18, 14, 20
    gains = [point_gain(run, workload, conc) for run in runs]
    known = [g for g in gains if g is not None]
    if not known:
        return ""
    low, high = min([1.0, *known]) - 0.01, max(known) + 0.015

    def sx(i: int) -> float:
        return pad + i * (width - 2 * pad) / max(1, len(runs) - 1)

    def sy(v: float) -> float:
        return top + (high - v) / (high - low) * (height - top - bottom)

    starts = segment_starts(runs)
    out = [
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="{escape(label)}">',
        f'<line x1="4" x2="{width - 4}" y1="{sy(1):.1f}" y2="{sy(1):.1f}" stroke="#2b3d5c" stroke-dasharray="3 3"/>',
    ]
    for i, run in enumerate(runs):
        if related_prs(run):
            out.append(
                f'<line x1="{sx(i):.1f}" x2="{sx(i):.1f}" y1="{top - 6}" y2="{height - bottom}" '
                f'stroke="{PR_COLOR}" stroke-opacity=".4"/>'
            )
        if i in starts:
            x = (sx(i - 1) + sx(i)) / 2
            out.append(
                f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top - 6}" y2="{height - bottom}" stroke="{SEGMENT_COLOR}" '
                'stroke-opacity=".6" stroke-dasharray="3 3"/>'
            )
        if i and gains[i] is not None and gains[i - 1] is not None:
            dash = ' stroke-dasharray="3 3" opacity=".55"' if run["segment"] != runs[i - 1]["segment"] else ""
            out.append(
                f'<line x1="{sx(i - 1):.1f}" y1="{sy(gains[i - 1]):.1f}" x2="{sx(i):.1f}" y2="{sy(gains[i]):.1f}" '
                f'stroke="{TPUT_COLOR}" stroke-width="1.8"{dash}/>'
            )
    for i, (run, gain) in enumerate(zip(runs, gains)):
        out.append(
            f'<text x="{sx(i):.1f}" y="{height - 6}" class="tick" text-anchor="middle">{day(run["at"])}</text>'
        )
        if gain is not None:
            tip = escape(f"{day(run['at'])} · {(run['commit'] or '—')[:7]}\n{label} {pct(gain)}")
            out.append(
                f'<circle cx="{sx(i):.1f}" cy="{sy(gain):.1f}" r="3" fill="{TPUT_COLOR}" tabindex="0" '
                f'data-point-tooltip="{tip}"/>'
            )
    out.append("</svg>")
    segment = [g for run in latest_segment(runs) if (g := point_gain(run, workload, conc)) is not None]
    change = ""
    if len(segment) > 1:
        r = segment[-1] / segment[0]
        cls = (
            "good" if delta_class(r) == "delta good" else "bad" if delta_class(r) == "delta bad" else "muted"
        )
        change = f' <span class="{cls}" style="font-size:12px">{tr(lang, "segment", "同段")} {pct(r)}</span>'
    return (
        f'<div class="card mini"><div class="head"><strong>{escape(label)}</strong>'
        f"<span>{pct(known[-1])}{change}</span></div>{''.join(out)}</div>"
    )


def prs_cell(run: dict, lang: str) -> str:
    landed = run.get("landed")
    if not landed:
        return '<td class="muted">—</td>'
    if landed.get("error"):
        return (
            f'<td class="muted" title="{escape(landed["error"])}">{tr(lang, "unavailable", "无法读取")}</td>'
        )
    chips = "".join(
        f'<a class="pr" href="{escape(pr.get("url") or "#")}" title="{escape(pr["title"])}">'
        f"#{pr['number']} {escape(pr['title'])}</a><br>"
        for pr in related_prs(run)
    )
    count = landed["count"]
    note = tr(lang, f"{count} commits in range", f"区间共 {count} 个提交")
    if not chips:
        note += tr(lang, ", none names this model", "，没有匹配到相关 PR")
    return f'<td>{chips}<span class="muted" style="font-size:12px">{note}</span></td>'


def history_section(found: dict | None, lang: str, repo_url: str) -> str:
    runs = (found or {}).get("runs") or []
    if not runs:
        return ""
    recent = window(runs)
    span = ""
    if recent:
        end = parse(recent[-1]["at"])
        start = end - timedelta(days=WINDOW_DAYS - 1)
        span = (
            tr(lang, f"last {WINDOW_DAYS} days", f"最近 {WINDOW_DAYS} 天") + f" · {start:%m-%d} – {end:%m-%d}"
        )
    lead = tr(
        lang,
        "AKLR on / off gain of every published run of this group; CI machines differ between runs, so only "
        "the gain is compared. A segment is a run's image, recipe, workloads, client, weights, GPU count, server "
        "packages and server environment overrides; "
        "vs last run is shown only between two complete runs of one segment. Related PRs landed since the "
        "previous complete run and name this model in their title.",
        "该组每次发布的 run 的 AKLR 开启 / 关闭提升；CI 机器每次不同，所以只比较提升。镜像、recipe、负载、client、"
        "权重、GPU 数、server 依赖包版本和 server 环境变量覆盖都相同的 run 属于同一段；相比上次只在同一段内、两次 run 都完整成功时计算。"
        "相关 PR 是自上一次完整成功的 run 以来合入、且标题提到该模型的 PR。",
    )
    parts = [f"<h2>{tr(lang, 'History', '历史')}</h2>", f'<p class="muted">{lead}</p>']
    if len(recent) > 1:
        legend = (
            f'<div class="chart-legend"><span><i style="background:{TPUT_COLOR}"></i>'
            f"{tr(lang, 'Throughput geomean', '吞吐几何平均')}</span>"
            f'<span><i style="background:{INTVTY_COLOR}"></i>{tr(lang, "P90 tok/s/user geomean", "P90 tok/s/user 几何平均")}</span>'
            f'<span><i style="background:{PR_COLOR}"></i>{tr(lang, "related PRs landed", "包含相关 PR")}</span>'
            f'<span><i style="background:{SEGMENT_COLOR}"></i>{tr(lang, "new segment", "新段")}</span></div>'
        )
        parts.append(
            f'<h3>{tr(lang, "Gain and related PRs", "提升趋势与相关 PR")} <span class="badge no-baseline">{span}</span></h3>'
            f'<div class="card">{trend_chart(recent, lang)}{legend}</div>'
        )
        workloads = list(dict.fromkeys(p["workload"] for run in recent for p in run["points"]))
        points = sorted(
            {(p["workload"], p["conc"]) for run in recent for p in run["points"]},
            key=lambda p: (workloads.index(p[0]), p[1]),
        )
        minis = "".join(
            point_chart(
                recent, workload, conc, f"{workload} c{conc}" if len(workloads) > 1 else f"c{conc}", lang
            )
            for workload, conc in points
        )
        parts.append(
            f'<h3>{tr(lang, "Throughput gain per point", "各并发点的吞吐提升")} <span class="badge no-baseline">{span}</span></h3>'
            f'<div class="minis">{minis}</div>'
        )
    elif recent:
        parts.append(
            f'<p class="muted">{tr(lang, f"One run in the {span}; the charts need two.", f"{span}内只有一次 run，至少两次才画图。")}</p>'
        )
    rows = []
    for run in reversed(runs):
        link = run_link(lang, run["run_id"], run.get("run_url"))
        rows.append(
            f'<tr><td style="white-space:nowrap">{day(run["at"])}<br><span style="font-size:12px">{link}</span></td>'
            f"<td>{commit_link(run['commit'], repo_url)}</td>"
            f"<td>{escape(status_label(lang, run['status']))} {run['matched']}/{run['expected'] or '—'}</td>"
            f"<td>{times(run['tput'])}</td><td>{times(run['intvty'])}</td>"
            f"{change_cell(run.get('delta'), lang)}{prs_cell(run, lang)}</tr>"
        )
    headers = (
        tr(lang, "Date", "日期"),
        "main",
        tr(lang, "Status", "状态"),
        tr(lang, "Throughput geomean", "吞吐几何平均"),
        "P90 tok/s/user",
        tr(lang, "vs last run", "相比上次"),
        tr(lang, "Related PRs", "相关 PR"),
    )
    summary = tr(lang, "{n} runs · {a}–{b}", "共 {n} 条 · 第 {a}–{b} 条")
    parts.append(
        f'<h3>{tr(lang, "Runs", "Run 历史")} <span class="badge no-baseline">'
        f"{tr(lang, f'all runs · {HISTORY_PAGE} a page', f'全部记录 · 每页 {HISTORY_PAGE} 条')}</span></h3>"
        f'<div class="card" style="overflow-x:auto"><table data-page-size="{HISTORY_PAGE}" data-summary="{summary}">'
        f"<thead><tr>{''.join(f'<th>{h}</th>' for h in headers)}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )
    return "\n".join(parts)


def group_page(
    results: dict, row: dict, lang: str, repo_url: str, generated: str, found: dict | None = None
) -> str:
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
{header(lang, title, "../" * 6 + "index.html", TITLE[lang], generated)}
<main>{warn}
<p class="card">{summary}</p>
<div class="card" style="overflow-x:auto"><table><thead><tr>{"".join(f"<th>{h}</th>" for h in headers)}</tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
{history_section(found, lang, repo_url)}
<p class="muted">{footer}</p></main></div>"""


def render_group(results: dict, row: dict, repo_url: str, found: dict | None = None) -> str:
    """A group's page; found is its history, which adds the charts and the table of past runs."""
    generated = utc_now()
    titles = {
        lang: f"{results['model']['display_name']} · {results['framework']['id']} · {TITLE[lang]}"
        for lang in LANGS
    }
    return render_document(
        titles,
        "\n".join(group_page(results, row, lang, repo_url, generated, found) for lang in LANGS),
        HISTORY_STYLE + HISTORY_SCRIPT if found and found.get("runs") else "",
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
