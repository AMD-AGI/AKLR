# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The page parts every section's report shares: the stylesheet, the language switch and common links.

.github/scripts/build_site.py keeps its own copy of STYLE for the home page; keep the two in sync.
"""

from __future__ import annotations

import json
from html import escape

LANGS = ("en", "zh")
HOME = {"en": "AKLR Dashboard", "zh": "AKLR 看板"}


def tr(lang: str, en: str, zh: str) -> str:
    return zh if lang == "zh" else en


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


def render_document(titles: dict[str, str], pages: str, style: str = "", head: str = "") -> str:
    """A page in both languages; ``style`` and ``head`` add a section's own stylesheet and head elements."""
    titles_json = json.dumps(titles, ensure_ascii=False).replace("<", r"\u003c")
    return f"""<!doctype html>
<html lang="en" data-lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(titles["en"])}</title><style>{STYLE}{style}</style>
<script>{SCRIPT % titles_json}</script>{head}</head>
<body>
{pages}
<div id="point-tooltip" class="point-tooltip" role="tooltip" hidden></div>
</body></html>
"""


def header(lang: str, title: str, back: str, back_label: str, meta: str, extra: str = "") -> str:
    """A page's title, language switch and back link; ``meta`` is trusted HTML after the link."""
    controls = language_switch(lang)
    if extra:
        controls = f'<div style="display:flex;gap:12px;align-items:center">{extra}{controls}</div>'
    return f"""<header><div class="top"><h1>{escape(title)}</h1>{controls}</div>
<div class="meta"><a href="{back}?lang={lang}">← {escape(back_label)}</a> · {meta}</div></header>"""


def run_link(lang: str, run_id: str | None, run_url: str | None) -> str:
    if not run_id:
        return ""
    label = f"{tr(lang, 'run', '运行')} {escape(str(run_id))}"
    return f'<a href="{escape(run_url)}">{label}</a>' if run_url else label


def commit_link(sha: str | None, repo_url: str) -> str:
    if not sha or sha == "unknown":
        return "—"
    return f'<a href="{escape(repo_url)}/commit/{escape(sha)}"><code>{escape(sha[:10])}</code></a>'
