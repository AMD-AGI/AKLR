# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Render the accuracy index and one page per evaluated group: today's scores against their thresholds, the
score history of the last 5–30 days (?days=, default 20) and the run's provenance."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from html import escape
from pathlib import Path

from utils.files import read_json, utc_now, write_json
from utils.gh import repo_url
from utils.report import HOME, LANGS, commit_link, header, render_document, run_link, tr

from accuracy import judge
from accuracy.model_config import DEFAULT_CONFIG, group_key, group_path, load_config
from accuracy.utils import SCHEMA

TITLE = {"en": "AKLR accuracy", "zh": "AKLR 精度"}
HISTORY_DAYS = 30
STATUS = {
    "pass": ("pass", "达标"),
    "fail": ("fail", "未达标"),
    "error": ("run failed", "运行失败"),
    "pending": ("reference pending", "待建参考运行"),
    "n/a": ("n/a", "不适用"),
}


def status_label(lang: str, status: str) -> str:
    return tr(lang, *STATUS[status]) if status in STATUS else status


def points(value) -> str:
    return "—" if value is None else f"{value:.1f}"


def length_label(length: int | str) -> str:
    return f"{int(length) // 1024}K"


ACCURACY_STYLE = """
.dot { width:8px; height:8px; border-radius:50%; display:inline-block; flex:none; }
.s-pass { background:var(--ok); } .s-fail { background:var(--warn); } .s-error { background:var(--bad); }
.s-pending { background:#818cf8; } .s-na { background:#64748b; }
.t-pass { color:var(--ok); } .t-fail { color:var(--warn); } .t-error { color:var(--bad); }
.t-pending { color:#a5b4fc; } .t-na { color:var(--muted); }
.chips { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:12px; }
.chip { display:flex; align-items:center; gap:6px; border:1px solid var(--line); border-radius:999px; padding:3px 11px; font-size:12px; background:var(--panel); }
.chip b { font-size:14px; }
.m { display:flex; flex-direction:column; line-height:1.3; white-space:nowrap; } .m b { font-size:14px; }
.fl { font-size:11px; color:var(--muted); }
.verdict { white-space:nowrap; display:inline-flex; align-items:center; gap:6px; font-size:12px; font-weight:600; }
.legend-text { color:var(--muted); font-size:12px; display:flex; flex-direction:column; gap:3px; margin-top:10px; }
.legend-text .r, .lg { display:flex; gap:14px; flex-wrap:wrap; align-items:center; }
.legend-text .r span, .lg span { display:flex; align-items:center; gap:5px; }
.lg { font-size:11px; color:var(--muted); margin:6px 0 8px; } .lg i { display:inline-block; }
.tasks { display:grid; grid-auto-rows:268px; gap:12px; }
.task { display:grid; grid-template-columns:160px minmax(0,1fr); gap:16px; align-items:stretch; padding:14px 16px; }
.task .l { display:flex; flex-direction:column; gap:4px; min-width:0; }
.task .l .name { font-weight:650; font-size:14px; }
.task .l .big { font-size:28px; font-weight:700; line-height:1.1; margin-top:4px; }
.task .c { display:flex; flex-direction:column; gap:2px; min-width:0; }
.pill { align-self:flex-start; white-space:nowrap; font-size:11px; border:1px solid var(--line); border-radius:999px; padding:0 7px; color:var(--muted); }
.kv { display:grid; grid-template-columns:auto 1fr; gap:2px 12px; font-size:11.5px; margin-top:6px; }
.kv dt { color:var(--muted); } .kv dd { margin:0; text-align:right; white-space:nowrap; font-variant-numeric:tabular-nums; }
.hd { display:flex; justify-content:space-between; align-items:baseline; gap:8px; font-size:12px; }
.ngrid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px; }
.nc { min-width:0; } .skipc { border:1px dashed var(--line); border-radius:8px; padding:6px 8px; }
.trend svg text { fill:var(--muted); font-size:10px; font-family:inherit; }
.range { display:inline-flex; align-items:center; gap:6px; font-size:12px; color:var(--muted); white-space:nowrap; }
.range input { width:110px; accent-color:var(--cyan); } .range b { color:var(--fg); min-width:18px; text-align:right; }
tr.row td:first-child a { font-weight:600; }
@media (max-width:760px) { .tasks { grid-auto-rows:auto; } .task { grid-template-columns:1fr; } .ngrid { grid-template-columns:1fr; } }
"""

# Draws every [data-trend] chart from the page's history; ?days= (5–30, default 20) and the range input set the
# window, which ends at the latest run. A day without a run is a hollow circle, a failed run a red ×; the line
# goes dashed across them. Each reference's threshold runs under its days; a dashed vertical line marks a new one.
TREND_SCRIPT = r"""
(function () {
  var data = JSON.parse(document.getElementById("accuracy-history").textContent);
  var MIN = 5, MAX = 30, DEFAULT = 20;
  function clamp(v) { v = Math.round(+v); return isNaN(v) ? DEFAULT : Math.max(MIN, Math.min(MAX, v)); }
  var days = clamp(new URLSearchParams(location.search).get("days") || DEFAULT);
  var byDate = {};
  data.history.forEach(function (e) { byDate[e.date] = e; });
  function dates(n) {
    var end = Date.parse(data.end + "T00:00:00Z"), out = [];
    for (var i = n - 1; i >= 0; i--) { out.push(new Date(end - i * 864e5).toISOString().slice(0, 10)); }
    return out;
  }
  var first = data.history.length ? data.history[0].date : data.end;
  function metric(e, key, date) {
    if (!e) { return { st: date < first ? "none" : "miss" }; }
    var m = key === "gsm8k" ? e.gsm8k : (e.niah || {})[key], ref = e.reference_run || e.reference_key;
    if (!m || m.status === "error" || m.score == null && m.status !== "n/a") { return { st: "error", ref: ref }; }
    if (m.status === "n/a") { return { st: "na", ref: ref }; }
    return { st: m.status, v: m.score, thr: m.threshold, ref: ref };
  }
  var ORDER = ["miss", "none", "error", "fail", "pending", "pass", "na"];
  function status(e, key, d) {
    if (key !== "niah") { return metric(e, key, d).st; }
    var all = data.lengths.map(function (n) { return metric(e, String(n), d).st; });
    return ORDER.find(function (s) { return all.indexOf(s) >= 0; }) || "na";
  }
  function fmt(s, o) { return s.replace(/\{(\w+)\}/g, function (_, k) { return o[k]; }); }
  function svg(key, lang, small, width) {
    var ds = dates(days), pts = ds.map(function (d) { return metric(byDate[d], key, d); });
    var w = Math.max(small ? 160 : 320, width || 0), h = small ? 150 : 196, n = ds.length;
    var pad = { l: small ? 30 : 36, r: 6, t: small ? 6 : 16, b: small ? 12 : 14 };
    var vals = [];
    pts.forEach(function (p) { if (p.v != null) { vals.push(p.v); } if (p.thr != null) { vals.push(p.thr); } });
    if (!vals.length) { vals = [0, 100]; }
    var lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
    var span = Math.max(hi - lo, 1);
    lo -= span * 0.25; hi = Math.min(100.3, hi + span * 0.2);
    function X(i) { return pad.l + (n > 1 ? i * (w - pad.l - pad.r) / (n - 1) : 0); }
    function Y(v) { return pad.t + (hi - v) / (hi - lo) * (h - pad.t - pad.b); }
    var yb = h - pad.b + (small ? 7 : 6), o = '<svg viewBox="0 0 ' + w + " " + h + '" width="' + w + '" height="' + h + '" style="display:block;overflow:visible">';
    [lo + (hi - lo) * 0.12, hi - (hi - lo) * 0.12].forEach(function (v) {
      o += '<text x="' + (pad.l - 4) + '" y="' + (Y(v) + 3) + '" text-anchor="end">' + v.toFixed(1) + "</text>";
    });
    var current = null;
    for (var i = n - 1; i >= 0; i--) { if (pts[i].ref) { current = pts[i].ref; break; } }
    var start = 0;
    while (start < n) {
      var ref = pts[start].ref, end = start;
      if (!ref || pts[start].thr == null) { start++; continue; }
      while (end + 1 < n && (pts[end + 1].ref === ref || !pts[end + 1].ref)) { end++; }
      var thr = null;
      for (var j = start; j <= end; j++) { if (pts[j].ref === ref && pts[j].thr != null) { thr = pts[j].thr; } }
      var x1 = X(start) - (start ? 0 : 0), x2 = end === n - 1 ? w - pad.r : X(end + 1);
      if (thr != null) {
        o += ref === current
          ? '<line x1="' + x1 + '" x2="' + x2 + '" y1="' + Y(thr) + '" y2="' + Y(thr) + '" stroke="var(--bad)" stroke-width="1.5"/>'
          : '<line x1="' + x1 + '" x2="' + x2 + '" y1="' + Y(thr) + '" y2="' + Y(thr) + '" stroke="var(--bad)" stroke-width="1.2" stroke-dasharray="4 3" opacity=".5"/>';
      }
      start = end + 1;
    }
    var last = null;
    pts.forEach(function (p, i) {
      if (!p.ref) { return; }
      if (last !== null && p.ref !== last) {
        o += '<line x1="' + X(i) + '" x2="' + X(i) + '" y1="' + (small ? pad.t : pad.t - 12) + '" y2="' + (h - pad.b) + '" stroke="var(--muted)" stroke-dasharray="3 3"/>';
        if (!small) {
          var label = data.text[lang].newRef + " " + ds[i].slice(5);
          o += X(i) > w * 0.55
            ? '<text x="' + (X(i) - 4) + '" y="' + (pad.t - 5) + '" text-anchor="end">' + label + "</text>"
            : '<text x="' + (X(i) + 4) + '" y="' + (pad.t - 5) + '">' + label + "</text>";
        }
      }
      last = p.ref;
    });
    var idx = [], solid = "", dash = "";
    pts.forEach(function (p, i) { if (p.v != null) { idx.push(i); } });
    idx.forEach(function (i, k) {
      if (!k) { return; }
      var j = idx[k - 1], seg = "M" + X(j).toFixed(1) + "," + Y(pts[j].v).toFixed(1) + "L" + X(i).toFixed(1) + "," + Y(pts[i].v).toFixed(1);
      if (i - j === 1) { solid += seg; } else { dash += seg; }
    });
    o += '<path d="' + solid + '" fill="none" stroke="var(--muted)" stroke-width="1.2" opacity=".8"/>';
    o += '<path d="' + dash + '" fill="none" stroke="var(--muted)" stroke-width="1.2" stroke-dasharray="3 3" opacity=".6"/>';
    var T = data.text[lang], colors = { pass: "var(--ok)", fail: "var(--warn)", pending: "#818cf8" };
    pts.forEach(function (p, i) {
      if (p.st === "na" || p.st === "none") { return; }
      var cx = X(i), lastPoint = i === n - 1;
      var tip = ds[i] + " · " + (p.st === "miss" ? T.miss : p.st === "error" ? T.error : p.st === "na" ? T.na : p.v.toFixed(1) + (p.thr != null ? " (" + T.thr + " " + p.thr.toFixed(1) + ")" : ""));
      var attr = ' tabindex="0" data-point-tooltip="' + tip.replace(/"/g, "&quot;") + '"';
      if (p.st === "miss") { o += '<circle cx="' + cx + '" cy="' + yb + '" r="' + (small ? 2.4 : 3) + '" fill="none" stroke="var(--muted)" stroke-width="1.3"' + attr + "/>"; return; }
      if (p.st === "error") {
        var k = small ? 3 : 4;
        o += '<g stroke="var(--bad)" stroke-width="2"' + attr + '><rect x="' + (cx - k) + '" y="' + (yb - k) + '" width="' + 2 * k + '" height="' + 2 * k + '" fill="transparent" stroke="none"/><line x1="' + (cx - k) + '" y1="' + (yb - k) + '" x2="' + (cx + k) + '" y2="' + (yb + k) + '"/><line x1="' + (cx - k) + '" y1="' + (yb + k) + '" x2="' + (cx + k) + '" y2="' + (yb - k) + '"/></g>';
        return;
      }
      o += '<circle cx="' + cx + '" cy="' + Y(p.v) + '" r="' + (lastPoint ? (small ? 3.6 : 4.8) : (small ? 1.8 : 2.5)) + '" fill="' + (colors[p.st] || "var(--muted)") + '"' + (lastPoint ? ' stroke="var(--fg)" stroke-width="1.5"' : "") + attr + "/>";
    });
    if (!small) {
      o += '<text x="' + pad.l + '" y="' + (h + 10) + '">' + ds[0] + '</text><text x="' + (w - pad.r) + '" y="' + (h + 10) + '" text-anchor="end">' + ds[n - 1] + "</text>";
    }
    return o + "</svg>";
  }
  function note(key, lang) {
    var T = data.text[lang], ds = dates(days), st = ds.map(function (d) { return status(byDate[d], key, d); });
    var runs = [], missing = 0;
    st.forEach(function (s, i) { if (s === "miss") { missing++; } else if (s !== "none") { runs.push([s, i]); } });
    var tail = missing ? " · " + fmt(T.missN, { k: missing }) : "";
    if (st[st.length - 1] === "error") { return T.todayErr + tail; }
    var k = 0;
    for (var q = runs.length - 1; q >= 0 && runs[q][0] === "fail"; q--) { k++; }
    if (k) { return fmt(T.streak, { k: k, d: ds[runs[runs.length - k][1]] }) + tail; }
    var j = st.lastIndexOf("fail");
    return (j < 0 ? fmt(T.allPass, { n: days }) : fmt(T.lastFail, { d: ds[j] })) + tail;
  }
  function draw() {
    document.querySelectorAll("[data-trend]").forEach(function (el) {
      if (!el.offsetParent) { return; }
      el.innerHTML = svg(el.dataset.trend, el.dataset.lang, el.dataset.small === "1", el.clientWidth);
    });
    document.querySelectorAll("[data-trend-note]").forEach(function (el) {
      el.textContent = note(el.dataset.trendNote, el.dataset.lang);
    });
    document.querySelectorAll("[data-days]").forEach(function (el) { el.textContent = days; });
    document.querySelectorAll("[data-days-input]").forEach(function (el) { el.value = days; });
    var ds = dates(days);
    document.querySelectorAll("[data-window]").forEach(function (el) { el.textContent = ds[0] + " → " + ds[ds.length - 1]; });
  }
  document.addEventListener("input", function (event) {
    if (!event.target.matches("[data-days-input]")) { return; }
    days = clamp(event.target.value);
    try { var url = new URL(location.href); url.searchParams.set("days", days); history.replaceState(null, "", url); } catch (e) {}
    draw();
  });
  var resized = null;
  window.addEventListener("resize", function () { clearTimeout(resized); resized = setTimeout(draw, 100); });
  document.addEventListener("click", function (event) { if (event.target.closest("[data-set-lang]")) { setTimeout(draw, 0); } });
  if (document.readyState === "loading") { document.addEventListener("DOMContentLoaded", draw); } else { draw(); }
})();
"""

TREND_TEXT = {
    "en": {
        "newRef": "new reference",
        "thr": "threshold",
        "miss": "not run",
        "error": "run failed",
        "na": "n/a",
        "missN": "{k} days not run",
        "todayErr": "latest run failed",
        "streak": "failing {k} runs in a row (since {d})",
        "allPass": "no failure in the last {n} days",
        "lastFail": "last failure: {d}",
    },
    "zh": {
        "newRef": "新参考运行",
        "thr": "阈值",
        "miss": "未运行",
        "error": "运行失败",
        "na": "不适用",
        "missN": "{k} 天未运行",
        "todayErr": "最近一次运行失败",
        "streak": "连续 {k} 次未达标（自 {d} 起）",
        "allPass": "最近 {n} 天没有未达标",
        "lastFail": "上次未达标：{d}",
    },
}


def source_link(source: dict | None) -> str:
    if not source or not source.get("repo") or not source.get("sha"):
        return "—"
    repo, sha = escape(source["repo"]), escape(source["sha"])
    return f'{repo} <a href="https://github.com/{repo}/commit/{sha}"><code>{sha[:10]}</code></a>'


def verdict_html(lang: str, status: str) -> str:
    css = "na" if status == "n/a" else status
    return f'<span class="verdict t-{css}"><i class="dot s-{css}"></i>{escape(status_label(lang, status))}</span>'


def threshold_text(metric: dict) -> str:
    return points(metric.get("threshold")) if metric.get("status") in ("pass", "fail") else "—"


def entry(item: dict, results: dict | None, run_url: str | None, reference: dict | None) -> dict:
    """One group's row for the site manifest and latest.json: today's verdict and the reference it used."""
    ids = (item["model"]["id"], item["target"]["id"], item["framework"]["id"])
    row = {
        "key": group_key(*ids),
        "model": item["model"],
        "target": item["target"],
        "framework": item["framework"],
        "run_key": item.get("run_key"),
        "reference_key": item.get("reference_key"),
        "complete": False,
        "status": "error",
        "gsm8k": {"status": "error"},
        "niah": {},
        "niah_status": "error",
        "reference": None,
        "new_reference": None,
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
    built = judge.build_reference(results, run_url)
    # A reference judges only the run whose reference key it was built for, on the weights' revision it
    # served: a failed rebuild leaves the previous key's reference published, and a re-render passes it here.
    revision = (run.get("weights") or {}).get("revision")
    used = next(
        (
            candidate
            for candidate in (built, reference)
            if candidate
            and candidate.get("complete")
            and candidate.get("key") == run.get("reference_key")
            and (candidate.get("weights") or {}).get("revision") == revision
        ),
        None,
    )
    decided = judge.verdict(results, used)
    devices = (run.get("hardware") or {}).get("devices") or []
    row.update(
        decided,
        complete=run.get("completed") is True and decided["status"] != "error",
        reference=used,
        new_reference=built,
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


def history_point(row: dict) -> dict:
    """The row as one day of the group's score history."""
    keep = ("score", "threshold", "status")
    return {
        "date": (row.get("measured_at") or utc_now())[:10],
        "at": row.get("measured_at"),
        "run_id": row.get("run_id"),
        "run_url": row.get("run_url"),
        "status": row["status"],
        "aklr_sha": row.get("aklr_sha"),
        "image": row.get("image"),
        "reference_key": (row.get("reference") or {}).get("key") or row.get("reference_key"),
        "reference_run": (row.get("reference") or {}).get("run_id"),
        "gsm8k": {key: row["gsm8k"][key] for key in keep if key in row["gsm8k"]},
        "niah": {
            length: {key: m[key] for key in keep if key in m} for length, m in row.get("niah", {}).items()
        },
    }


def merge_history(history: list[dict], point: dict, days: int = HISTORY_DAYS) -> list[dict]:
    """The history with this run as its date's point (the later run of a date wins), the last `days` dates."""
    by_date = {item["date"]: item for item in history}
    current = by_date.get(point["date"])
    if current is None or (current.get("at") or "") <= (point.get("at") or ""):
        by_date[point["date"]] = point
    return [by_date[date] for date in sorted(by_date)[-days:]]


def gsm8k_cell(lang: str, metric: dict) -> str:
    status = metric.get("status", "error")
    css = "na" if status == "n/a" else status
    if status in ("error", "n/a"):
        return f'<span class="m t-{css}"><b>—</b><span class="fl t-{css}">{escape(status_label(lang, status))}</span></span>'
    mark = {"pass": " ✓", "fail": " ✗"}.get(status, "")
    sub = (
        f"{tr(lang, 'threshold', '阈值')} {threshold_text(metric)}"
        if status != "pending"
        else status_label(lang, status)
    )
    return f'<span class="m"><b class="t-{css}">{points(metric.get("score"))}{mark}</b><span class="fl">{escape(sub)}</span></span>'


def niah_cell(lang: str, row: dict) -> str:
    niah = row.get("niah") or {}
    if (
        not niah
        or row.get("niah_status") == "error"
        and all(m.get("status") == "error" for m in niah.values())
    ):
        return gsm8k_cell(lang, {"status": "error"})
    scores, thresholds = [], []
    for metric in niah.values():
        status = metric.get("status")
        css = "na" if status == "n/a" else status
        shown = "skip" if status == "n/a" else "—" if status == "error" else points(metric.get("score"))
        scores.append(f'<span class="t-{css}">{shown}</span>')
        thresholds.append(threshold_text(metric))
    return (
        f'<span class="m"><b>{" / ".join(scores)}</b>'
        f'<span class="fl">{tr(lang, "threshold", "阈值")} {" / ".join(thresholds)}</span></span>'
    )


def rule_text(lang: str, config: dict) -> str:
    suites, reference = config["suites"], config["reference"]
    sigmas, repeats = reference["sigmas"], reference["repeats"]
    gsm8k_tol, niah_tol = suites["gsm8k"]["min_tolerance"], suites["niah"]["min_tolerance"]
    return tr(
        lang,
        f"Threshold = baseline − max({sigmas} × σ, minimum tolerance). The baseline is the mean of {repeats} "
        f"reference runs and σ their standard deviation; the minimum tolerance is {gsm8k_tol:g} pt for GSM8K and "
        f"{niah_tol:g} pt per NIAH length.",
        f"阈值 = 基准 − max({sigmas} × σ, 最小容差)。基准是 {repeats} 次参考运行的均值，σ 是这 {repeats} 次的标准差；"
        f"最小容差 GSM8K {gsm8k_tol:g} 分、NIAH 每档 {niah_tol:g} 分。",
    )


def reference_text(lang: str, config: dict) -> str:
    repeats = config["reference"]["repeats"]
    return tr(
        lang,
        f"Reference run: same image and recipe, AKLR off, GSM8K and NIAH each repeated {repeats} times. It runs "
        "again only when the image, recipe, weights or suites change. Daily runs serve AKLR on, once.",
        f"参考运行：同一镜像、同一 recipe、关闭 AKLR，GSM8K 和 NIAH 各重复 {repeats} 次。只在镜像、recipe、"
        "权重或套件变化时重跑；daily 只跑开启 AKLR，跑 1 次。",
    )


def index_page(entries: list[dict], lang: str, config: dict, generated: str, home: str, repo: str) -> str:
    counts: dict[str, int] = {}
    rows = []
    for row in entries:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
        ids = (row["model"]["id"], row["target"]["id"], row["framework"]["id"])
        label = escape(row["model"]["display_name"])
        if row.get("report"):
            label = f'<a href="{group_path(*ids).as_posix()}/index.html?lang={lang}">{label}</a>'
        error = str(row.get("error") or "")
        error_line = (
            f'<br><span class="fl">{escape(error[:300])}{"…" if len(error) > 300 else ""}</span>'
            if error
            else ""
        )
        measured = escape((row.get("measured_at") or "—")[:10])
        link = run_link(lang, row.get("run_id"), row.get("run_url"))
        rows.append(
            f'<tr class="row"><td>{label}<br><span class="fl">{escape(row["target"]["id"])} · '
            f"{escape(row['framework']['id'])}</span></td>"
            f"<td>{gsm8k_cell(lang, row.get('gsm8k') or {})}</td><td>{niah_cell(lang, row)}</td>"
            f"<td>{verdict_html(lang, row['status'])}{error_line}</td>"
            f"<td>{measured}{'<br>' + link if link else ''}<br>{commit_link(row.get('aklr_sha'), repo)}</td></tr>"
        )
    chips = "".join(
        f'<span class="chip"><i class="dot s-{"na" if status == "n/a" else status}"></i><b>{counts[status]}</b>'
        f"{escape(status_label(lang, status))}</span>"
        for status in judge.STATUSES
        if counts.get(status)
    )
    lengths = " / ".join(length_label(length) for length in config["suites"]["niah"]["lengths"])
    headers = (
        tr(lang, "Model / target / framework", "模型 / target / 框架"),
        f"GSM8K<br><span class='fl'>{tr(lang, 'score · threshold', '分数 · 阈值')}</span>",
        f"NIAH<br><span class='fl'>{lengths}</span>",
        tr(lang, "Status", "状态"),
        tr(lang, "Run", "运行"),
    )
    legend = "".join(
        f'<span><i class="dot s-{"na" if status == "n/a" else status}"></i>{escape(status_label(lang, status))}</span>'
        for status in judge.STATUSES
    )
    empty = f'<tr><td colspan="5" class="muted">{tr(lang, "No results yet.", "暂无结果。")}</td></tr>'
    meta = f"{tr(lang, 'generated', '生成于')} {escape(generated)} · {len(entries)} {tr(lang, 'groups', '个组合')}"
    return f"""<div class="page" data-page="{lang}" lang="{tr(lang, "en", "zh-CN")}">
{header(lang, tr(lang, "AKLR accuracy · does each model meet its bar with AKLR on", "AKLR 精度 · 开启 AKLR 后是否达标"), home, HOME[lang], meta)}
<main><div class="chips">{chips}</div>
<div class="card" style="overflow-x:auto"><table><thead><tr>{"".join(f"<th>{h}</th>" for h in headers)}</tr></thead>
<tbody>{"".join(rows) or empty}</tbody></table></div>
<div class="legend-text"><div>{rule_text(lang, config)}</div><div>{reference_text(lang, config)}</div><div class="r">{legend}</div></div>
</main></div>"""


def render_index(entries: list[dict], config: dict, repo: str, home: str = "../index.html") -> str:
    generated = utc_now()
    pages = "\n".join(index_page(entries, lang, config, generated, home, repo) for lang in LANGS)
    return render_document(dict(TITLE), pages, ACCURACY_STYLE)


def kv(lang: str, metric: dict) -> str:
    sd = "—" if metric.get("sd") is None else f"{metric['sd']:.2f}"
    return (
        f'<dl class="kv"><dt>{tr(lang, "threshold", "阈值")}</dt><dd>{points(metric.get("threshold"))}</dd>'
        f"<dt>{tr(lang, 'baseline mean', '基准均值')}</dt><dd>{points(metric.get('mean'))}</dd>"
        f"<dt>{tr(lang, 'noise σ', '实测波动 σ')}</dt><dd>{sd}</dd></dl>"
    )


def reference_metric(row: dict, suite: str, length: str | None = None) -> dict:
    reference = row.get("reference") or {}
    metric = reference.get("gsm8k") if suite == "gsm8k" else (reference.get("niah") or {}).get(length)
    return metric if isinstance(metric, dict) and metric.get("status") == "ok" else {}


def trend_header(lang: str, key: str) -> str:
    return (
        f'<div class="hd"><b>{tr(lang, "score · last", "分数 · 最近")} <span data-days>20</span> {tr(lang, "days", "天")}</b>'
        f'<span class="fl" data-trend-note="{key}" data-lang="{lang}"></span></div>'
    )


def gsm8k_card(lang: str, row: dict, results: dict) -> str:
    metric, suite = row.get("gsm8k") or {"status": "error"}, results["run"]["suites"]["gsm8k"]
    status = metric["status"]
    css = "na" if status == "n/a" else status
    shown = {**reference_metric(row, "gsm8k"), **metric}
    reason = ""
    if status == "fail":
        reason = f'<span class="fl t-fail">{tr(lang, "below threshold", "低于阈值")}</span>'
    elif status == "error":
        reason = f'<span class="fl t-error">{escape(str(metric.get("error") or "")[:160])}</span>'
    left = (
        f'<div class="l"><span class="name">GSM8K</span>'
        f'<span class="pill">{suite["num_fewshot"]}-shot · {suite["samples"]} · conc {results["run"]["concurrency"]}</span>'
        f'<span class="big t-{css}">{"—" if status in ("error", "n/a") else points(metric.get("score"))}</span>'
        f"{verdict_html(lang, status)}{reason}{kv(lang, shown)}</div>"
    )
    right = f'<div class="c trend">{trend_header(lang, "gsm8k")}<div data-trend="gsm8k" data-lang="{lang}"></div></div>'
    return f'<div class="card task">{left}{right}</div>'


def niah_card(lang: str, row: dict, results: dict) -> str:
    suite = results["run"]["suites"]["niah"]
    niah, status = row.get("niah") or {}, row.get("niah_status", "error")
    css = "na" if status == "n/a" else status
    judged = [m for m in niah.values() if m.get("status") in ("pass", "fail")]
    passed = sum(m["status"] == "pass" for m in judged)
    conc = [str(m["conc"]) for m in niah.values() if m.get("conc")]
    bad = [length_label(length) for length, m in niah.items() if m.get("status") == "fail"]
    reason = (
        f'<span class="fl t-fail">{", ".join(bad)} {tr(lang, "below threshold", "低于阈值")}</span>'
        if bad
        else ""
    )
    big = f"{passed} / {len(judged)}" if judged else "—"
    left = (
        f'<div class="l"><span class="name">NIAH</span>'
        f'<span class="pill">{len(suite["tasks"])} × {suite["samples"]} / {tr(lang, "length", "档")}'
        f"{' · conc ' + '/'.join(conc) if conc else ''}</span>"
        f'<span class="big t-{css}" style="font-size:24px">{big}</span>{verdict_html(lang, status)}{reason}</div>'
    )
    cols = []
    for length, metric in niah.items():
        name = length_label(length)
        if metric.get("status") == "n/a":
            cols.append(
                f'<div class="nc skipc"><div class="hd"><b>{name}</b><span class="fl">skip</span></div>'
                f'<div class="fl" style="margin-top:28px">{tr(lang, "exceeds the context", "超过上下文长度")} '
                f"({results['run']['max_model_len']})</div></div>"
            )
            continue
        shown = {**reference_metric(row, "niah", length), **metric}
        mcss = metric.get("status", "error")
        cols.append(
            f'<div class="nc"><div class="hd"><b>{name}</b><b class="t-{mcss}">{points(metric.get("score"))}</b></div>'
            f'<div class="fl" style="margin-bottom:4px">{tr(lang, "threshold", "阈值")} {points(shown.get("threshold"))} · '
            f"{tr(lang, 'baseline', '基准')} {points(shown.get('mean'))}</div>"
            f'<div data-trend="{length}" data-lang="{lang}" data-small="1"></div></div>'
        )
    note = f'<span class="fl" data-trend-note="niah" data-lang="{lang}"></span>' if cols else ""
    right = (
        f'<div class="c trend"><div class="ngrid">{"".join(cols)}</div>'
        f'<div class="hd" style="margin-top:6px"><span class="fl">{tr(lang, "score · last", "分数 · 最近")} '
        f'<span data-days>20</span> {tr(lang, "days", "天")} · {note}</span><span class="fl" data-window></span></div></div>'
    )
    return f'<div class="card task">{left}{right}</div>'


def provenance(lang: str, row: dict, results: dict, repo: str, generated: str) -> str:
    run = results["run"]
    reference = row.get("reference") or {}
    weights = run.get("weights") or {}
    suites, config = run["suites"], run["reference_config"]
    niah_conc = "/".join(str(m["conc"]) for m in (row.get("niah") or {}).values() if m.get("conc")) or "—"
    if reference:
        image = str(reference.get("image") or "")
        baseline = (
            f"{tr(lang, 'reference run', '参考运行')} "
            f"{run_link(lang, reference.get('run_id'), reference.get('run_url')) or '—'} · AKLR off · "
            f"{reference.get('repeats')} {tr(lang, 'repeats', '次重复')} · {escape(str(reference.get('date') or '—'))}"
            + (f" · <code>{escape(image.rsplit('@', 1)[-1][:19])}</code>" if "@" in image else "")
        )
    else:
        baseline = tr(lang, "none yet; the next run builds it", "尚无；下一次运行会建立")
    rule = (
        f"<code>threshold = mean − max({config['sigmas']}σ, GSM8K {suites['gsm8k']['min_tolerance']:g} / "
        f"NIAH {suites['niah']['min_tolerance']:g})</code> · GSM8K {escape(suites['gsm8k']['metric'])}"
    )
    versions = " · ".join(
        f"{escape(k)} {escape(str(v))}" for k, v in (run.get("client_versions") or {}).items()
    )
    packages = " · ".join(
        f"{escape(k)} {escape(str(v))}" for k, v in (run.get("server_packages") or {}).items()
    )
    rows = [
        (tr(lang, "model id", "模型标识"), escape(results["model"]["id"])),
        (tr(lang, "target id", "测试目标标识"), escape(results["target"]["id"])),
        (tr(lang, "framework", "框架"), escape(results["framework"]["id"])),
        (
            tr(lang, "weights", "权重"),
            f"{escape(weights.get('repo', 'unknown'))} @ {escape(weights.get('revision', 'unknown'))}",
        ),
        (
            tr(lang, "planned image", "计划镜像"),
            f"<code>{escape((run.get('image') or {}).get('run', '—'))}</code>",
        ),
        (
            tr(lang, "verified image ID", "已验证镜像 ID"),
            f"<code>{escape((run.get('execution') or {}).get('image_id', tr(lang, 'unverified', '未经验证')))}</code>",
        ),
        (
            tr(lang, "recipe source", "recipe 来源"),
            f"<code>{escape(run.get('recipe_path') or '—')}</code> · sha256 <code>{escape((run.get('recipe_sha256') or '')[:12])}</code>",
        ),
        (tr(lang, "client", "客户端"), source_link(run["client"].get("inferencex"))),
        ("lm-eval", source_link(run["client"].get("lm_eval")) + (f" · {versions}" if versions else "")),
        (tr(lang, "baseline", "基准"), baseline),
        (tr(lang, "rule", "判定规则"), rule),
        (tr(lang, "concurrency", "并发"), f"gsm8k {run.get('concurrency')} · niah {niah_conc}"),
        (tr(lang, "server packages", "服务端版本"), packages or "—"),
        ("AKLR", commit_link(run.get("aklr_sha"), repo) + (" · dirty" if run.get("source_dirty") else "")),
        (
            tr(lang, "host", "主机"),
            " · ".join(escape(str(v)) for v in (run.get("host"), row.get("gpu")) if v) or "—",
        ),
        (tr(lang, "generated", "生成时间"), escape(generated)),
    ]
    return '<div class="card"><dl>' + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows) + "</dl></div>"


def group_page(results: dict, row: dict, lang: str, repo: str, generated: str) -> str:
    run = results["run"]
    title = f"{TITLE[lang]} · {results['model']['display_name']} · {results['target']['id']} · {results['framework']['id']}"
    meta = " · ".join(
        part
        for part in (
            run_link(lang, run.get("id"), row.get("run_url")),
            escape(run.get("finished_at") or "—"),
            escape(str(run.get("host") or "")),
            f"AKLR {commit_link(run.get('aklr_sha'), repo)}",
            f"{tr(lang, 'client', '客户端')} {source_link(run['client'].get('inferencex'))}",
        )
        if part
    )
    days = (
        f'<label class="range">{tr(lang, "range", "时间范围")} <input type="range" min="5" max="30" step="1" value="20" '
        f"data-days-input><b data-days>20</b> {tr(lang, 'days', '天')}</label>"
    )
    error = run.get("error")
    warn = f'<div class="warn" style="margin-bottom:12px">{escape(str(error))}</div>' if error else ""
    legend = (
        f'<div class="lg"><span><i style="width:12px;height:2px;background:var(--bad)"></i>{tr(lang, "threshold", "阈值")}</span>'
        f'<span><i style="width:12px;border-top:2px dashed var(--bad);opacity:.6"></i>{tr(lang, "earlier reference threshold", "旧参考阈值")}</span>'
        f'<span><i style="height:11px;border-left:1px dashed var(--muted)"></i>{tr(lang, "new reference run", "新参考运行")}</span>'
        f'<span><i class="dot s-pass"></i>{status_label(lang, "pass")}</span><span><i class="dot s-fail"></i>{status_label(lang, "fail")}</span>'
        f'<span><i class="dot s-pending"></i>{status_label(lang, "pending")}</span>'
        f'<span><i class="dot" style="border:1.3px solid var(--muted)"></i>{tr(lang, "not run", "未运行")}</span>'
        f'<span class="t-error">×</span><span>{status_label(lang, "error")}</span></div>'
    )
    return f"""<div class="page" data-page="{lang}" lang="{tr(lang, "en", "zh-CN")}">
{header(lang, title, "../" * 6 + "index.html", TITLE[lang], meta, days)}
<main>{warn}
<div style="display:flex;align-items:center;gap:10px;margin-bottom:4px"><h2 style="margin:0">{escape(row["key"])}</h2>{verdict_html(lang, row["status"])}</div>
{legend}
<div class="tasks">{gsm8k_card(lang, row, results)}{niah_card(lang, row, results)}</div>
<h2>{tr(lang, "Provenance", "来源信息")}</h2>
{provenance(lang, row, results, repo, generated)}
</main></div>"""


def render_group(results: dict, row: dict, history: list[dict], repo: str) -> str:
    generated = utc_now()
    titles = {
        lang: f"{results['model']['display_name']} · {results['framework']['id']} · {TITLE[lang]}"
        for lang in LANGS
    }
    end = max((point["date"] for point in history), default=generated[:10])
    lengths = [length for length, metric in row.get("niah", {}).items() if metric.get("status") != "n/a"]
    data = json.dumps(
        {"end": end, "history": history, "lengths": lengths, "text": TREND_TEXT}, ensure_ascii=False
    )
    head = (
        f'<script type="application/json" id="accuracy-history">{data.replace("<", chr(92) + "u003c")}</script>'
        f"<script>{TREND_SCRIPT}</script>"
    )
    pages = "\n".join(group_page(results, row, lang, repo, generated) for lang in LANGS)
    return render_document(titles, pages, ACCURACY_STYLE, head)


def mismatch(results: dict, item: dict, run_id: str) -> str | None:
    """Why results do not belong to this run's plan of this group, or None if they do."""
    run = results["run"]
    for part in ("model", "target", "framework"):
        if results[part]["id"] != item[part]["id"]:
            return f"results are for {part} {results[part]['id']!r}, not {item[part]['id']!r}"
    if str(run.get("id")) != str(run_id):
        return f"results are from run {run.get('id')!r}, not {run_id!r}"
    if run.get("run_key") != item.get("run_key"):
        return "results were evaluated for another run key"
    return None


def build(
    plan: Path, results_dir: Path, out: Path, run_url: str | None, config: Path, trigger: dict | None = None
) -> dict:
    """Write site/<group>/index.html, results.json and history.json for each evaluated group, the index and
    manifest.json. The history holds only this run; publish merges it into the published one.

    The manifest records the run's trigger (event and ref): publish takes only main's non-PR runs."""
    loaded = load_config(config)
    repo = repo_url()
    manifest = read_json(plan)
    entries = []
    for item in manifest["groups"]:
        if item["status"] == "skipped":
            continue
        relative = group_path(item["model"]["id"], item["target"]["id"], item["framework"]["id"])
        source = results_dir / relative / "results.json"
        planned = plan.parent / relative / "plan.json"
        reference = read_json(planned).get("reference") if planned.is_file() else None
        results = None
        if item["status"] == "planned" and source.is_file():
            try:
                results = read_json(source)
                judge.verdict(results, None)
                if reason := mismatch(results, item, manifest["run_id"]):
                    raise ValueError(reason)
            except (OSError, ValueError, KeyError, TypeError) as error:
                item = {**item, "error": f"unreadable results: {type(error).__name__}: {error}"}
                results = None
        row = entry(item, results, run_url, reference)
        if results is not None:
            history = [history_point(row)]
            (out / relative).mkdir(parents=True, exist_ok=True)
            (out / relative / "index.html").write_text(render_group(results, row, history, repo))
            shutil.copyfile(source, out / relative / "results.json")
            write_json(out / relative / "history.json", history)
        entries.append(row)
    site = {
        "schema": SCHEMA,
        "run_id": manifest["run_id"],
        "generated_at": utc_now(),
        "trigger": {"event": (trigger or {}).get("event"), "ref": (trigger or {}).get("ref")},
        "groups": entries,
    }
    write_json(out / "manifest.json", site)
    (out / "index.html").write_text(render_index(entries, loaded, repo))
    return site


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m accuracy report", description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="the plan's manifest.json")
    parser.add_argument("--results", type=Path, required=True, help="the sweeps' results, by group path")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run-url")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--event",
        default=os.environ.get("GITHUB_EVENT_NAME"),
        help="the run's trigger; publish refuses PR runs",
    )
    parser.add_argument(
        "--ref", default=os.environ.get("GITHUB_REF"), help="the run's ref; publish takes only main's"
    )
    args = parser.parse_args(argv)
    try:
        trigger = {"event": args.event, "ref": args.ref}
        site = build(args.plan, args.results, args.out, args.run_url, args.config, trigger)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    for row in site["groups"]:
        print(f"{row['key']}: {row['status']}")
    return 0
