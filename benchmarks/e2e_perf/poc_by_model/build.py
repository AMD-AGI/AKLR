# SPDX-License-Identifier: MIT
"""Prototype, not wired into any pipeline: an e2e "by model" view, built into a copy of the deployed site.

Writes into <site>/e2e/: models/index.html (the overview), models/<model>/index.html (a model's page), and adds
the view tabs to e2e/index.html and a model link to each group page. See README.md.
"""

import json
import math
import sys
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agentx.performance_analysis import X, Y  # noqa: E402
from agentx.report import X_LABEL, Y_LABEL, monotone_path, nice_ticks, text_width  # noqa: E402
from utils.report import language_switch, render_document, tr  # noqa: E402

E2E = Path(sys.argv[1]) / "e2e" if len(sys.argv) > 1 else Path("site/e2e")
COLORS = {"vllm": "#2563eb", "sglang": "#ea580c"}
NAMES = {"vllm": "vLLM", "sglang": "SGLang"}
STYLE = """
.tabs { display:flex; gap:4px; margin:0 0 18px; border-bottom:1px solid var(--line); }
.tabs a { padding:8px 16px; color:var(--muted); border-bottom:2px solid transparent; margin-bottom:-1px; font-weight:600; }
.tabs a.on { color:var(--fg); border-bottom-color:var(--cyan); }
.tabs a:hover { text-decoration:none; color:var(--fg); }
.fw-meta { display:flex; gap:28px; flex-wrap:wrap; margin:0 0 14px; color:var(--muted); font-size:13px; }
.fw-meta b { color:var(--fg); }
table.pts tr.gm td { border-top:1px solid var(--edge); font-weight:600; }
th.fwh { color:var(--fg); font-size:13px; text-transform:none; letter-spacing:0; } th.fwh a { font-weight:500; }
.dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; vertical-align:middle; }
.warn { color:var(--warn); border:1px solid #fbbf2455; background:#fbbf2410; border-radius:10px; padding:8px 12px; }
td.sep, th.sep { border-left:1px solid var(--edge); }
table.pts td { white-space:nowrap; }
.chart-card { }
.cards { display:grid; grid-template-columns: repeat(auto-fill, minmax(380px, 1fr)); gap:14px; }
.cards a.card { color:inherit; text-decoration:none; display:block; } .cards a.card:hover { border-color:var(--edge); }
.cards h3 { margin:2px 0 4px; }
.facts { font-size:12px; color:var(--muted); display:flex; gap:14px; flex-wrap:wrap; }
.chart .better { font-size:12px; fill:var(--muted); font-weight:600; }
.chart .pt, .chart .cv, .chart .lg { transition: opacity .12s, stroke-width .12s; }
.scope.focus .chart .pt, .scope.focus .chart .cv { opacity:.15; }
.scope.focus .chart .lg { opacity:.45; }
.scope.focus .chart .hl { opacity:1; }
.scope.focus .chart path.hl { stroke-width:3.5; }
.scope.focus .chart path.hl.half { opacity:.35; stroke-width:2; }
.scope.focus .chart circle.hl { stroke-width:3; r:7px; }
.chart .lg { cursor:pointer; }
table.pts td[data-series], table.pts tr { cursor:default; }
table.pts tr.hl td { background:#22d3ee10; }
table.pts td.hl { background:#22d3ee2a !important; outline:1px solid #22d3ee88; outline-offset:-1px; }
.badge { font-size:11px; padding:1px 8px; border-radius:999px; border:1px solid var(--edge); color:var(--cyan); margin-left:8px; vertical-align:middle; }
"""


def header(lang, title, back, back_label, meta):
    return (
        f'<header><div class="top"><h1>{escape(title)}</h1>{language_switch(lang)}</div>'
        f'<div class="meta"><a href="{back}?lang={lang}">← {escape(back_label)}</a>&emsp;{meta}</div></header>'
    )


def chart_svg(title, series, lang, width=620, height=380):
    """svg_chart with each curve, point and legend item marked by its series (and a point by its concurrency)."""
    left, right, bottom = 64, 16, 52
    rows, x0 = [[]], 0.0
    for s in series:
        w = 26 + text_width(s["label"])
        if rows[-1] and x0 + w > width - left - right:
            rows.append([])
            x0 = 0.0
        rows[-1].append((s, x0))
        x0 += w + 16
    top = (40 if title else 16) + 18 * len(rows)
    height += 18 * (len(rows) - 1)
    pts = [p for s in series for p in s["points"]]
    xt, yt = (
        nice_ticks(max([p[X] for p in pts] or [1]) * 1.08),
        nice_ticks(max([p[Y] for p in pts] or [1]) * 1.08),
    )
    pw, ph = width - left - right, height - top - bottom
    sx = lambda v: left + v / xt[-1] * pw
    sy = lambda v: top + ph - v / yt[-1] * ph
    out = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="{escape(title)}">']
    if title:
        out.append(f'<text x="{left}" y="22" class="chart-title">{escape(title)}</text>')
    for t in xt:
        out.append(f'<line x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{top}" y2="{top + ph}" class="grid"/>')
        out.append(
            f'<text x="{sx(t):.1f}" y="{top + ph + 16}" class="tick" text-anchor="middle">{t:g}</text>'
        )
    for t in yt:
        out.append(f'<line x1="{left}" x2="{left + pw}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" class="grid"/>')
        out.append(f'<text x="{left - 8}" y="{sy(t) + 4:.1f}" class="tick" text-anchor="end">{t:g}</text>')
    out.append(
        f'<text x="{left + pw / 2}" y="{height - 12}" class="axis" text-anchor="middle">{X_LABEL}</text>'
    )
    out.append(
        f'<text x="{left + pw - 8}" y="{top + 16}" class="better" text-anchor="end">{tr(lang, "Better", "更好")} ↗</text>'
    )
    out.append(
        f'<text transform="translate(16 {top + ph / 2}) rotate(-90)" class="axis" text-anchor="middle">{Y_LABEL}</text>'
    )
    for s in sorted(series, key=lambda s: bool(s.get("hollow"))):
        sid = s["id"]
        dash = ' stroke-dasharray="6 4"' if s.get("dashed") else ""
        if len(s["points"]) > 1:
            path = monotone_path([(sx(p[X]), sy(p[Y])) for p in s["points"]])
            out.append(
                f'<path class="cv" data-series="{sid}" d="{path}" fill="none" stroke="{s["color"]}" stroke-width="2"{dash}/>'
            )
        for p in s["points"]:
            fill = "none" if s.get("hollow") else s["color"]
            tip = f"{s['label']}, c{p['conc']}\n{Y_LABEL}: {p[Y]:.1f}\n{X_LABEL}: {p[X]:.1f}"
            out.append(
                f'<circle class="pt" data-series="{sid}" data-conc="{p["conc"]}" cx="{sx(p[X]):.1f}" cy="{sy(p[Y]):.1f}" r="4.5" '
                f'fill="{fill}" stroke="{s["color"]}" stroke-width="1.6" tabindex="0" data-point-tooltip="{escape(tip)}"/>'
            )
    for i, row in enumerate(rows):
        y = (44 if title else 20) + i * 18
        for s, off in row:
            x = left + off
            dash = ' stroke-dasharray="6 4"' if s.get("dashed") else ""
            out.append(
                f'<g class="lg" data-series="{s["id"]}"><rect x="{x - 4:.1f}" y="{y - 13}" width="{30 + text_width(s["label"]):.1f}" height="18" fill="transparent"/>'
                f'<line x1="{x:.1f}" x2="{x + 18:.1f}" y1="{y - 4}" y2="{y - 4}" stroke="{s["color"]}" stroke-width="2"{dash}/>'
                f'<text x="{x + 24:.1f}" y="{y}" class="legend">{escape(s["label"])}</text></g>'
            )
    out.append("</svg>")
    return "\n".join(out)


HL_SCRIPT = """<script>
(function () {
  var current = null;
  function clear() {
    document.querySelectorAll(".scope.focus").forEach(function (e) { e.classList.remove("focus"); });
    document.querySelectorAll(".hl, .half").forEach(function (e) { e.classList.remove("hl", "half"); });
    var tip = document.getElementById("point-tooltip"); if (tip && current) { tip.hidden = true; }
    current = null;
  }
  function mark(scope, sel) { scope.querySelectorAll(sel).forEach(function (e) { e.classList.add("hl"); }); }
  function tipAt(circle, text) {
    var tip = document.getElementById("point-tooltip"), box = circle.getBoundingClientRect();
    if (!tip || box.bottom < 0 || box.top > innerHeight) { return; }
    tip.textContent = text || circle.dataset.pointTooltip; tip.hidden = false;
    var t = tip.getBoundingClientRect();
    tip.style.left = Math.max(12, Math.min(box.right + 10, innerWidth - t.width - 12)) + "px";
    tip.style.top = Math.max(12, box.top - t.height - 8) + "px";
  }
  document.addEventListener("pointerover", function (event) {
    var el = event.target.closest(".lg, circle.pt, table.pts td[data-series], table.pts tr[data-conc]");
    if (el === current) { return; }
    clear();
    if (!el) { return; }
    var scope = el.closest(".scope"); if (!scope) { return; }
    current = el; scope.classList.add("focus"); el.classList.add("hl");
    var series = (el.dataset.series || "").split(" ").filter(Boolean), conc = el.dataset.conc;
    if (el.classList.contains("lg")) {
      mark(scope, '.chart [data-series="' + series[0] + '"]');
      mark(scope, 'table.pts td[data-series="' + series[0] + '"]:not([data-curve])');
    } else if (el.tagName === "TR") {
      mark(scope, '.chart circle.pt[data-conc="' + conc + '"]');
      mark(scope, ".chart .cv"); scope.querySelectorAll(".chart .cv").forEach(function (e) { e.classList.add("half"); });
    } else {
      var circles = [];
      series.forEach(function (s) {
        mark(scope, '.chart .lg[data-series="' + s + '"]');
        scope.querySelectorAll('.chart circle.pt[data-series="' + s + '"][data-conc="' + conc + '"]').forEach(function (c) { c.classList.add("hl"); circles.push(c); });
        if (el.tagName === "circle") { mark(scope, 'table.pts td[data-series="' + s + '"][data-conc="' + conc + '"]'); mark(scope, 'table.pts tr[data-conc="' + conc + '"]'); }
      });
      if (el.dataset.curve) { mark(scope, '.chart path.cv[data-series="' + el.dataset.curve + '"]'); }
      if (el.dataset.bracket) {
        el.dataset.bracket.split(" ").forEach(function (c) { mark(scope, '.chart circle.pt[data-series="' + el.dataset.curve + '"][data-conc="' + c + '"]'); });
      }
      if (el.tagName === "TD" && circles.length === 1) { tipAt(circles[0], el.dataset.tip); }
      else if (el.tagName === "TD" && el.dataset.tip) { tipAt(el, el.dataset.tip); }
    }
  });
  document.addEventListener("pointerout", function (event) {
    if (!event.relatedTarget || !event.relatedTarget.closest || !event.relatedTarget.closest(".scope")) { clear(); }
  });
})();
</script>"""


def tabs(lang, on, up):
    items = [
        ("framework", f"{up}index.html", tr(lang, "By framework", "按框架")),
        ("model", f"{up}models/index.html", tr(lang, "By model", "按模型")),
    ]
    return (
        '<nav class="tabs">'
        + "".join(
            f'<a class="{"on" if k == on else ""}" href="{href}?lang={lang}">{label}</a>'
            for k, href, label in items
        )
        + "</nav>"
    )


def load():
    latest = json.loads((E2E / "latest.json").read_text())
    models = {}
    for key, row in latest["groups"].items():
        mid, target, fw = key.split("/")
        d = json.loads(
            (E2E / "models" / mid / "targets" / target / "frameworks" / fw / "results.json").read_text()
        )
        m = models.setdefault(mid, {"name": d["model"]["display_name"], "fw": {}, "row": {}})
        m["fw"][fw], m["row"][fw] = d, row
    return models


WL = None  # the workload being rendered


def workloads(m):
    return sorted(
        {p["workload"] for d in m["fw"].values() for mo in d["modes"].values() for p in mo["points"]}
    )


def points(d, mode):
    return sorted(
        (
            p
            for p in d["modes"][mode]["points"]
            if p["status"] == "ok" and p.get("tput_per_gpu") and (WL is None or p["workload"] == WL)
        ),
        key=lambda p: p["conc"],
    )


def bracket(pts, x):
    """vLLM's two points around interactivity x and its interpolated throughput there; None outside its curve."""
    pts = sorted(pts, key=lambda p: p[X])
    for a, b in zip(pts, pts[1:]):
        if a[X] <= x <= b[X]:
            t = (x - a[X]) / (b[X] - a[X]) if b[X] != a[X] else 0
            return a, b, a[Y] + t * (b[Y] - a[Y])
    return None


def at_intvty(pts, x):
    pts = sorted(pts, key=lambda p: p[X])
    for a, b in zip(pts, pts[1:]):
        if a[X] <= x <= b[X]:
            t = (x - a[X]) / (b[X] - a[X]) if b[X] != a[X] else 0
            return a[Y] + t * (b[Y] - a[Y])
    return None


def cls(r):
    return "good" if r >= 1.03 else "bad" if r <= 0.97 else ""


def fws_of(m):
    return [f for f in ("vllm", "sglang") if f in m["fw"]]


def version(d, fw):
    pk = d["run"].get("server_packages") or {}
    return pk.get(fw) or d["run"]["image"]["run"].split(":")[1].split("@")[0]


def series(lang, m, modes=("disabled", "enabled")):
    out = []
    for fw in fws_of(m):
        for mode in modes:
            pts = points(m["fw"][fw], mode)
            off = mode == "disabled"
            out.append(
                {
                    "label": f"{NAMES[fw]} ({tr(lang, 'AKLR off', 'AKLR 关') if off else tr(lang, 'AKLR on', 'AKLR 开')})",
                    "id": f"{fw}-{mode}",
                    "color": COLORS[fw],
                    "points": pts,
                    "dashed": off,
                    "hollow": off,
                }
            )
    return out


def model_page(lang, mid, m):
    fws = fws_of(m)
    runs = {m["fw"][f]["run"]["id"] for f in fws}
    warn = ""
    if len(runs) > 1:

        def src(f):
            r = m["fw"][f]["run"]
            run = f'<a href="https://github.com/AMD-AGI/AKLR/actions/runs/{r["id"]}">{tr(lang, "run", "运行")} {r["id"]}</a>'
            commit = f'<a href="https://github.com/AMD-AGI/AKLR/commit/{r["aklr_sha"]}"><code>{r["aklr_sha"][:7]}</code></a>'
            return tr(
                lang, f"{NAMES[f]} from {run} (AKLR {commit})", f"{NAMES[f]} 来自{run}（AKLR {commit}）"
            )

        same = len({m["fw"][f]["run"]["aklr_sha"] for f in fws}) == 1
        tail = (
            tr(lang, "The two runs measured the same AKLR commit.", "两次运行测的是同一个 AKLR 提交。")
            if same
            else tr(lang, "The two runs measured different AKLR code.", "两次运行的 AKLR 代码不同。")
        )
        sep = tr(lang, ", ", "，")
        warn = f'<p class="warn">⚠ {sep.join(src(f) for f in fws)}{tr(lang, ". ", "。")}{tail}</p>'

    for f in fws:
        last = m["row"][f].get("last_attempt")
        if last and last.get("status") != "ok":
            r = m["fw"][f]["run"]
            warn += (
                '<p class="warn">⚠ '
                + tr(
                    lang,
                    f'{NAMES[f]}: the latest run <a href="{last["run_url"]}">{last["run_id"]}</a> ({last["at"][:10]}) '
                    f"failed ({escape(last['error'] or last['status'])}); its numbers are from run {r['id']} ({r['finished_at'][:10]}).",
                    f'{NAMES[f]}：最近一次运行 <a href="{last["run_url"]}">{last["run_id"]}</a>（{last["at"][:10]}）失败'
                    f"（{escape(last['error'] or last['status'])}），这里的数据来自运行 {r['id']}（{r['finished_at'][:10]}）。",
                )
                + "</p>"
            )
    global WL
    parts = []
    for wl in workloads(m):
        WL = wl
        parts.append(section(lang, m, wl))
    WL = None
    head = header(lang, m["name"], "../index.html", tr(lang, "By model", "按模型"), "MI355X")
    return f'<div class="page" data-page="{lang}">{head}<main>{warn}{"".join(parts)}</main></div>'


def section(lang, m, wl):
    fws = fws_of(m)
    chart = chart_svg(
        tr(
            lang,
            f"{wl}: throughput vs interactivity (each point a concurrency)",
            f"{wl}：吞吐与交互速度（每个点是一个并发）",
        ),
        series(lang, m),
        lang,
        width=1200,
        height=520,
    )

    both = len(fws) == 2
    head1 = f'<th rowspan="2">{tr(lang, "Concurrency", "并发")}</th>'
    head2 = ""
    for fw in fws:
        run = m["fw"][fw]["run"]
        head1 += (
            f'<th colspan="3" class="sep fwh"><span class="dot" style="background:{COLORS[fw]}"></span>{NAMES[fw]} '
            f'{escape(version(m["fw"][fw], fw).split("+")[0])}&ensp;<span class="muted">{run["gpus"]} GPU{"s" if run["gpus"] > 1 else ""}&ensp;{run["finished_at"][:10]}</span>&ensp;'
            f'<a href="targets/mi355x/frameworks/{fw}/index.html?lang={lang}">{tr(lang, "details", "详情")} →</a></th>'
        )
        head2 += (
            f'<th class="sep">{tr(lang, "AKLR off", "AKLR 关")}</th><th>{tr(lang, "AKLR on", "AKLR 开")}</th>'
            f"<th>{tr(lang, 'on ÷ off', '开 ÷ 关')}</th>"
        )
    if both:
        head1 += f'<th colspan="2" class="sep">SGLang ÷ vLLM ({tr(lang, "AKLR on", "AKLR 开")})</th>'
        head2 += (
            f'<th class="sep">{tr(lang, "same concurrency", "同并发")}<br><span class="muted">{tr(lang, "tput / intvty", "吞吐 / 交互")}</span></th>'
            f'<th>{tr(lang, "same interactivity", "同交互速度")}<br><span class="muted">{tr(lang, "tput", "吞吐")}</span></th>'
        )
    by = {
        (f, mo): {p["conc"]: p for p in points(m["fw"][f], mo)} for f in fws for mo in ("enabled", "disabled")
    }
    concs = sorted({c for v in by.values() for c in v})
    rows = []
    for c in concs:
        tds = f"<td>{c}</td>"
        for fw in fws:
            off, on = by[(fw, "disabled")].get(c), by[(fw, "enabled")].get(c)
            for i, (mo, p) in enumerate((("disabled", off), ("enabled", on))):
                mark = f' data-series="{fw}-{mo}" data-conc="{c}"'
                tds += (
                    f'<td{" class=sep" if i == 0 else ""}{mark}>{p[Y]:.0f} <span class="muted">/ {p[X]:.0f}</span></td>'
                    if p
                    else f"<td{' class=sep' if i == 0 else ''}>—</td>"
                )
            if off and on:
                r = on[Y] / off[Y]
                tds += f'<td class="{cls(r)}" data-series="{fw}-disabled {fw}-enabled" data-conc="{c}">{r:.2f}×</td>'
            else:
                tds += "<td>—</td>"
        if both:
            v, s = by[("vllm", "enabled")].get(c), by[("sglang", "enabled")].get(c)
            if v and s:
                rt, ri = s[Y] / v[Y], s[X] / v[X]
                both_mark = f' data-series="vllm-enabled sglang-enabled" data-conc="{c}"'
                tds += f'<td class="sep"{both_mark}><span class="{cls(rt)}">{rt:.2f}</span> / <span class="{cls(ri)}">{ri:.2f}</span></td>'
                br = bracket(points(m["fw"]["vllm"], "enabled"), s[X])
                if br:
                    a, b, vt = br
                    if a["conc"] == b["conc"] or abs(vt - a[Y]) < 1e-9 and a[X] == s[X]:
                        how = tr(
                            lang,
                            f"vLLM c{a['conc']} is at the same interactivity",
                            f"vLLM 并发 {a['conc']} 恰好在同一交互速度",
                        )
                    else:
                        lo, hi = sorted((a, b), key=lambda p: p["conc"])
                        how = tr(
                            lang,
                            f"interpolated between vLLM c{lo['conc']} ({lo[X]:.0f} tok/s/user, {lo[Y]:.0f}) and c{hi['conc']} ({hi[X]:.0f}, {hi[Y]:.0f})",
                            f"在 vLLM 并发 {lo['conc']}（{lo[X]:.0f} tok/s/user，{lo[Y]:.0f}）和并发 {hi['conc']}（{hi[X]:.0f}，{hi[Y]:.0f}）之间插值",
                        )
                    tip = tr(
                        lang,
                        f"SGLang c{c}: {s[Y]:.0f} tok/s/GPU at {s[X]:.0f} tok/s/user\nvLLM at {s[X]:.0f} tok/s/user: ≈{vt:.0f}, {how}\nSGLang ÷ vLLM ≈ {s[Y] / vt:.2f}",
                        f"SGLang 并发 {c}：{s[Y]:.0f} tok/s/GPU，交互速度 {s[X]:.0f} tok/s/user\nvLLM 在 {s[X]:.0f} tok/s/user 时：≈{vt:.0f}，{how}\nSGLang ÷ vLLM ≈ {s[Y] / vt:.2f}",
                    )
                    curve_mark = (
                        f' data-series="sglang-enabled" data-conc="{c}" data-curve="vllm-enabled"'
                        f' data-bracket="{a["conc"]} {b["conc"]}" data-tip="{escape(tip)}"'
                    )
                    tds += f'<td class="{cls(s[Y] / vt)}"{curve_mark}>≈{s[Y] / vt:.2f}</td>'
                else:
                    out_tip = tr(
                        lang,
                        f"SGLang c{c} ({s[X]:.0f} tok/s/user) is outside vLLM's curve; not estimated.",
                        f"SGLang 并发 {c}（{s[X]:.0f} tok/s/user）超出 vLLM 曲线的范围，不做估算。",
                    )
                    tds += f'<td class="muted" data-series="sglang-enabled" data-conc="{c}" data-tip="{escape(out_tip)}">—</td>'
            else:
                tds += '<td class="sep">—</td><td>—</td>'
        rows.append(f'<tr data-conc="{c}">{tds}</tr>')

    def gm(xs):
        xs = [x for x in xs if x]
        return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None

    def gm_td(r, extra=""):
        return f'<td class="{cls(r)}{extra}">{r:.2f}×</td>' if r else f'<td class="{extra.strip()}">—</td>'

    foot = f"<td>{tr(lang, 'Geomean', '几何平均')}</td>"
    for fw in fws:
        r = gm(
            [
                by[(fw, "enabled")][c][Y] / by[(fw, "disabled")][c][Y]
                for c in concs
                if c in by[(fw, "enabled")] and c in by[(fw, "disabled")]
            ]
        )
        foot += '<td class="sep"></td><td></td>' + gm_td(r)
    if both:
        common = [c for c in concs if c in by[("vllm", "enabled")] and c in by[("sglang", "enabled")]]
        rt = gm([by[("sglang", "enabled")][c][Y] / by[("vllm", "enabled")][c][Y] for c in common])
        ri = gm([by[("sglang", "enabled")][c][X] / by[("vllm", "enabled")][c][X] for c in common])
        vcurve = points(m["fw"]["vllm"], "enabled")
        rs = gm(
            [
                (by[("sglang", "enabled")][c][Y] / v)
                if (v := at_intvty(vcurve, by[("sglang", "enabled")][c][X]))
                else None
                for c in common
            ]
        )
        foot += (
            f'<td class="sep"><span class="{cls(rt)}">{rt:.2f}</span> / <span class="{cls(ri)}">{ri:.2f}</span></td>'
            + (f'<td class="{cls(rs)}">≈{rs:.2f}</td>' if rs else "<td>—</td>")
        )
    rows.append(f'<tr class="gm">{foot}</tr>')
    lines = [
        tr(
            lang,
            "Cells: throughput (tok/s/GPU) / P90 interactivity (tok/s/user).",
            "每格：吞吐（tok/s/GPU）/ P90 交互速度（tok/s/user）。",
        ),
        tr(
            lang,
            "Geomean: the geometric mean of a column's ratios over the concurrencies.",
            "几何平均：该列各并发点比值的几何平均。",
        ),
    ]
    if both:
        lines.append(
            tr(
                lang,
                "Same interactivity: SGLang's throughput ÷ vLLM's at the same interactivity; ≈ marks a value interpolated between "
                "two vLLM points (hover for which), — a point outside vLLM's curve.",
                "同交互速度：SGLang 的吞吐 ÷ vLLM 在相同交互速度下的吞吐；≈ 表示在 vLLM 的两个点之间插值得到（悬停可看是哪两个点），— 表示超出 vLLM 曲线的范围。",
            )
        )
    note = "<br>".join(lines)
    table = (
        f'<div class="card" style="overflow-x:auto"><table class="pts"><thead><tr>{head1}</tr><tr>{head2}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div><p class="muted" style="font-size:12px">{note}</p>'
    )
    overlap = [
        f
        for f in fws
        if abs(m["row"][f]["tput_geomean_ratio"] - 1) < 0.01
        and abs(m["row"][f]["intvty_geomean_ratio"] - 1) < 0.01
    ]
    olap = "".join(
        '<p class="muted" style="font-size:12px">'
        + tr(
            lang,
            f"{NAMES[f]}: the AKLR on and off curves overlap (on ÷ off {m['row'][f]['tput_geomean_ratio']:.3f}×).",
            f"{NAMES[f]}：AKLR 开和关的曲线基本重合（开 ÷ 关 {m['row'][f]['tput_geomean_ratio']:.3f}×）。",
        )
        + "</p>"
        for f in overlap
    )
    return (
        f'<div class="scope"><div class="card chart-card">{chart}</div>{olap}'
        f"<h2>{tr(lang, 'Points', '各点数据')} ({wl})</h2>{table}</div>"
    )


def overview(lang, models):
    order = sorted(models, key=lambda k: (-len(fws_of(models[k])), models[k]["name"]))
    cards = []
    for mid in order:
        m = models[mid]
        fws = fws_of(m)
        mini = chart_svg("", series(lang, m, modes=("enabled",)), lang, width=460, height=280)
        facts = " ".join(
            f'<span><span class="dot" style="background:{COLORS[f]}"></span>{NAMES[f]} {escape(version(m["fw"][f], f))}, '
            f"AKLR {m['row'][f]['tput_geomean_ratio']:.2f}×</span>"
            for f in fws
        )
        badge = '<span class="badge">vLLM vs SGLang</span>' if len(fws) == 2 else ""
        cards.append(
            f'<a class="card scope" href="{mid}/index.html?lang={lang}"><h3>{escape(m["name"])}{badge}</h3>'
            f'<div class="facts">{facts}</div>{mini}</a>'
        )
    head = header(
        lang,
        tr(lang, "Daily end-to-end performance", "每日端到端性能"),
        "../../index.html",
        tr(lang, "AKLR Dashboard", "AKLR 看板"),
        "MI355X, 8k1k",
    )
    intro = tr(
        lang,
        "One card per model: each framework's throughput vs interactivity with AKLR on. "
        "Models served by both vLLM and SGLang come first.",
        "每个模型一张卡片：各框架在 AKLR 开启时的吞吐 × 交互速度曲线。同时有 vLLM 和 SGLang 的模型排在前面。",
    )
    body = f'{head}<main>{tabs(lang, "model", "../")}<p>{intro}</p><div class="cards">{"".join(cards)}</div></main>'
    return f'<div class="page" data-page="{lang}">{body}</div>'


def main():
    models = load()
    titles = {"en": "Daily end-to-end performance by model", "zh": "每日端到端性能（按模型）"}
    (E2E / "models" / "index.html").write_text(
        render_document(titles, "".join(overview(l, models) for l in ("en", "zh")), STYLE, HL_SCRIPT)
    )
    for mid, m in models.items():
        (E2E / "models" / mid / "index.html").write_text(
            render_document(
                {"en": m["name"], "zh": m["name"]},
                "".join(model_page(l, mid, m) for l in ("en", "zh")),
                STYLE,
                HL_SCRIPT,
            )
        )
    # the tabs on the existing index
    idx = E2E / "index.html"
    s = idx.read_text()
    if 'class="tabs"' not in s:
        s = s.replace("</style>", STYLE + "</style>", 1)
        for lang in ("en", "zh"):
            i = s.index(f'<div class="page" data-page="{lang}"')
            j = s.index("<main>", i) + len("<main>")
            s = s[:j] + tabs(lang, "framework", "") + s[j:]
        idx.write_text(s)
    # a link from each group page to its model page
    for mid in models:
        for page in (E2E / "models" / mid / "targets").glob("*/frameworks/*/index.html"):
            g = page.read_text()
            if "model-link" in g:
                continue
            for lang in ("en", "zh"):
                anchor = f'<a href="../../../../../../index.html?lang={lang}">'
                k = g.index(anchor)
                k = g.index("</a>", k) + 4
                g = (
                    g[:k]
                    + (
                        f' <a class="model-link" href="../../../../index.html?lang={lang}">'
                        f"{tr(lang, 'All frameworks of this model', '该模型的所有框架')} →</a>"
                    )
                    + g[k:]
                )
            page.write_text(g)
    print("models:", ", ".join(models))


main()
