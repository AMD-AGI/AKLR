#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Build the Pages site from a site-data checkout: each section as is, plus a home page.

A section may keep past states of itself under history/<key>/, each a section.json and the pages it
names, which the section's publisher re-renders with main's code. Each section gets a history.json that
lists its latest and past states, and every page of the site a history menu (history.js) to switch
between them.

The machines are benchmarks/targets.yaml's. machines.json names them and each section's results on them, from
the machines part of its section.json; the home page has a table of the sections for each machine, and every page
but the kernels' a machine switch (machine.js) to show another machine's.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from html import escape
from pathlib import Path

import yaml

SECTION_SCHEMA = 1
TARGETS = Path(__file__).resolve().parents[2] / "benchmarks" / "targets.yaml"
MACHINE_SCRIPT = Path(__file__).with_name("machine.js")
# Sections whose results are not of one machine: their pages get no machine switch, and every machine their row.
MACHINE_FREE = {"kernels", "crystal"}
SECTION_ID = re.compile(r"[a-z][a-z0-9-]*")
HISTORY = "history"
HISTORY_KEY = re.compile(r"[A-Za-z0-9_-]+")
TITLE = {"en": "AKLR Dashboard", "zh": "AKLR 看板"}
# Status keys a section's status_counts may hold, in display order; any other key is shown as is.
STATUS_LABELS = {
    "ok": ("OK", "成功"),
    "informational": ("Informational", "仅供参考"),
    "partial": ("Partial", "部分成功"),
    "failed": ("Failed", "失败"),
    "resolve-failed": ("Resolve failed", "解析失败"),
    "not-run": ("Not selected", "本轮未选择"),
    "not-served": ("Not served", "未生效"),
    "not-measured": ("Not measured", "未测量"),
    "pass": ("Pass", "达标"),
    "fail": ("Fail", "未达标"),
    "error": ("Run failed", "运行失败"),
    "pending": ("Reference pending", "待建参考运行"),
    "n/a": ("N/A", "不适用"),
}

# Dark console theme. The palette, header and language switch are copied in
# benchmarks/utils/report.py (STYLE); keep the two in sync.
STYLE = """
:root{color-scheme:dark;--bg:#070b14;--panel:#0e1525;--panel2:#121b2e;--fg:#e6edf7;--muted:#8a97ad;--line:#1e2a40;--edge:#2b3d5c;--cyan:#22d3ee;--ok:#34d399;--warn:#fbbf24;--bad:#f87171}
*{box-sizing:border-box}
body{margin:0;min-height:100vh;color:var(--fg);font:14px/1.55 "Inter",ui-sans-serif,system-ui,-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif;background:radial-gradient(1200px 500px at 15% -10%,#123a5a55,transparent 60%) no-repeat,radial-gradient(900px 400px at 100% 0,#3b1d6a44,transparent 60%) no-repeat,var(--bg)}
html[data-lang="en"] [lang="zh"],html[data-lang="zh"] [lang="en"]{display:none}
a{color:var(--cyan);text-decoration:none}a:hover{text-decoration:underline}
.mono,code{font-family:"JetBrains Mono",ui-monospace,SFMono-Regular,Menlo,monospace}
code{font-size:12px;color:#c4d0e3}
.wrap{max-width:1120px;margin:0 auto;padding:0 28px}
header{padding:22px 0;display:flex;justify-content:space-between;align-items:center;gap:16px}
.brand{display:flex;align-items:center;gap:12px}
.brand .mark{width:32px;height:32px;border:1px solid var(--edge);border-radius:8px;display:grid;place-items:center;color:var(--cyan);font-weight:700;box-shadow:0 0 18px #22d3ee33 inset}
.brand b{font-size:16px;letter-spacing:.06em}.brand small{display:block;color:var(--muted);font-size:12px}
.right{display:flex;align-items:center}
.live{display:inline-flex;align-items:center;gap:6px;font-size:12px;color:var(--muted);margin-right:14px}
.live i{width:7px;height:7px;border-radius:50%;background:var(--ok);box-shadow:0 0 8px var(--ok)}
.lang{display:flex;flex:none;border:1px solid var(--edge);border-radius:999px;padding:3px}
.lang button{border:0;background:none;color:var(--muted);font:inherit;font-size:12px;padding:3px 12px;border-radius:999px;cursor:pointer}
.lang button[aria-pressed="true"]{background:var(--cyan);color:#04111a;font-weight:700}
h1{font-size:40px;letter-spacing:-.03em;margin:28px 0 6px;background:linear-gradient(90deg,#fff,#9fb4d6);-webkit-background-clip:text;background-clip:text;color:transparent}
.lead{color:var(--muted);margin:0 0 28px}
.panel{margin:0 0 28px;background:linear-gradient(180deg,var(--panel2),var(--panel));border:1px solid var(--line);border-radius:16px;overflow:hidden}
table{width:100%;border-collapse:collapse}
th{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);font-weight:600;text-align:left;padding:10px 22px;border-bottom:1px solid var(--line)}
td{padding:14px 22px;border-bottom:1px solid var(--line);vertical-align:middle}tr:last-child td{border-bottom:0}
tbody tr:hover td{background:#ffffff05}
.st{display:inline-flex;align-items:center;gap:7px;font-size:12px;font-weight:600;color:var(--muted)}
.st i{width:8px;height:8px;border-radius:50%;background:var(--muted)}
.st.ok{color:var(--ok)}.st.ok i{background:var(--ok);box-shadow:0 0 8px var(--ok)}
.st.partial{color:var(--warn)}.st.partial i{background:var(--warn);box-shadow:0 0 8px var(--warn)}
.st.failed,.st.resolve-failed{color:var(--bad)}.st.failed i,.st.resolve-failed i{background:var(--bad);box-shadow:0 0 8px var(--bad)}
.st.pass{color:var(--ok)}.st.pass i{background:var(--ok);box-shadow:0 0 8px var(--ok)}
.st.fail{color:var(--warn)}.st.fail i{background:var(--warn);box-shadow:0 0 8px var(--warn)}
.st.error{color:var(--bad)}.st.error i{background:var(--bad);box-shadow:0 0 8px var(--bad)}
.empty{padding:18px 22px;color:var(--muted)}
.section{font-weight:600}.counts{display:flex;flex-wrap:wrap;align-items:center;gap:4px 10px}.counts .sep{color:var(--edge)}
.st b{font-family:"JetBrains Mono",ui-monospace,monospace;color:var(--fg);font-weight:600}
footer{color:var(--muted);font-size:12px;padding:0 0 40px}
@media (max-width:760px){h1{font-size:30px}.live{display:none}th,td{padding-left:14px;padding-right:14px}}
"""

# The history menu, history.js at the site root. Each section page loads it with data-history-section
# (its section's root), data-history-key (the past state it belongs to; empty for the latest) and
# data-history-page (its path within that state): the menu goes beside the page's language switch and
# opens the same page in another state, or that state's index when it lacks the page; a past state's
# pages also get a banner back to the latest. On the home page it fills each [data-history-section].
HISTORY_SCRIPT = r"""
(function () {
  var config = (document.currentScript || {}).dataset || {};
  var root = document.documentElement, loaded = {}, open = null;
  var STYLE = [
    ".hx-bar{display:flex;flex:none;align-items:center;gap:8px}",
    ".hx{display:inline-flex;flex:none}",
    ".hx-btn{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--edge,#2b3d5c);border-radius:999px;background:none;color:var(--muted,#8a97ad);font:inherit;font-size:12px;line-height:1.4;padding:4px 12px;cursor:pointer;white-space:nowrap}",
    ".hx-btn:hover,.hx-btn[aria-expanded=true]{color:var(--fg,#e6edf7);border-color:var(--cyan,#22d3ee)}",
    ".hx-btn.past{color:var(--warn,#fbbf24);border-color:var(--warn,#fbbf24)}",
    ".hx-btn svg{width:13px;height:13px;flex:none}",
    ".hx-menu{position:fixed;z-index:1000;min-width:290px;max-width:calc(100vw - 16px);max-height:min(420px,70vh);overflow:auto;margin:0;padding:6px;list-style:none;background:var(--panel,#0e1525);border:1px solid var(--edge,#2b3d5c);border-radius:12px;box-shadow:0 14px 36px #000a;text-align:left}",
    ".hx-item{display:flex;align-items:baseline;justify-content:space-between;gap:14px;padding:7px 10px;border-radius:8px;color:var(--fg,#e6edf7);font-size:12px;white-space:nowrap}",
    ".hx-item:hover,.hx-item:focus{background:#ffffff0f;text-decoration:none;outline:none}",
    ".hx-item[aria-current=page]{background:#22d3ee1a;color:var(--cyan,#22d3ee)}",
    ".hx-item small{color:var(--muted,#8a97ad);font:11px \"JetBrains Mono\",ui-monospace,SFMono-Regular,Menlo,monospace}",
    ".hx-tag{margin-left:6px;padding:0 6px;border-radius:999px;background:#34d39922;color:var(--ok,#34d399);font-size:10px;font-weight:700}",
    ".hx-banner{position:sticky;top:0;z-index:900;display:flex;flex-wrap:wrap;justify-content:center;gap:4px 14px;padding:8px 16px;background:#3b2b06;border-bottom:1px solid #fbbf2455;color:#fde68a;font-size:13px}",
    ".hx-banner a{color:#fff;font-weight:600}",
    "html[data-lang=zh] [data-hx-lang=en],html:not([data-lang=zh]) [data-hx-lang=zh]{display:none}"
  ].join("");

  function lang() { return root.dataset.lang === "zh" ? "zh" : "en"; }
  function text(value) {
    return String(value == null ? "" : value).replace(/[&<>"]/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c];
    });
  }
  function both(en, zh) {
    return '<span data-hx-lang="en">' + en + '</span><span data-hx-lang="zh">' + zh + "</span>";
  }
  function when(value) {
    var match = /^(\d{4}-\d\d-\d\d)T(\d\d:\d\d)/.exec(value || "");
    return match ? match[1] + " " + match[2] + " UTC" : String(value || "");
  }
  function withLang(url) { return url + (url.indexOf("?") < 0 ? "?" : "&") + "lang=" + lang(); }
  function history(base) {
    if (!loaded[base]) {
      loaded[base] = fetch(base + "history.json")
        .then(function (response) { return response.ok ? response.json() : null; })
        .catch(function () { return null; });
    }
    return loaded[base];
  }
  function label(entry) {
    return entry.key ? text(when(entry.updated_at)) : both("Latest", "最新");
  }
  // Opens page in entry's state, or that state's index when it has no such page.
  function go(base, entry, page) {
    var index = base + entry.root + entry.page, target = page ? base + entry.root + page : index;
    if (target === index) { location.href = withLang(index); return; }
    fetch(target, { method: "HEAD" })
      .then(function (response) { location.href = withLang(response.ok ? target : index); })
      .catch(function () { location.href = withLang(index); });
  }
  function close() {
    if (!open) return;
    open.menu.remove();
    open.button.setAttribute("aria-expanded", "false");
    open = null;
  }
  function show(button, menu) {
    document.body.appendChild(menu);
    var box = button.getBoundingClientRect(), width = menu.offsetWidth, height = menu.offsetHeight;
    var left = Math.min(Math.max(8, box.right - width), innerWidth - width - 8);
    var top = box.bottom + 6 + height > innerHeight && box.top - 6 - height > 0 ? box.top - 6 - height : box.bottom + 6;
    menu.style.left = Math.max(8, left) + "px";
    menu.style.top = top + "px";
    button.setAttribute("aria-expanded", "true");
    open = { button: button, menu: menu };
    var current = menu.querySelector("[aria-current]") || menu.querySelector("a");
    if (current) current.focus();
  }
  function menuOf(base, data, key, page) {
    var menu = document.createElement("div");
    menu.className = "hx-menu";
    menu.setAttribute("role", "menu");
    data.entries.forEach(function (entry) {
      var item = document.createElement("a");
      var run = entry.run_id ? "run " + text(entry.run_id) : "";
      var commit = entry.commit ? text(String(entry.commit).slice(0, 8)) : "";
      item.className = "hx-item";
      item.setAttribute("role", "menuitem");
      item.href = base + entry.root + (page || entry.page);
      if (entry.key === key) item.setAttribute("aria-current", "page");
      item.innerHTML = "<span>" + label(entry) + (entry.key ? "" : '<span class="hx-tag">' + text(when(entry.updated_at)) + "</span>") +
        "</span><small>" + [run, commit].filter(Boolean).join(" · ") + "</small>";
      item.addEventListener("click", function (event) {
        event.preventDefault();
        close();
        if (entry.key !== key || !page) go(base, entry, page);
      });
      menu.appendChild(item);
    });
    menu.addEventListener("keydown", function (event) {
      var items = Array.prototype.slice.call(menu.querySelectorAll("a"));
      var at = items.indexOf(document.activeElement);
      if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault();
        items[(at + (event.key === "ArrowDown" ? 1 : items.length - 1)) % items.length].focus();
      }
    });
    return menu;
  }
  // A menu button for the section at base, shown on a page of state key (empty: latest) at page.
  function widget(base, key, page) {
    var wrap = document.createElement("span"), button = document.createElement("button");
    wrap.className = "hx";
    button.type = "button";
    button.className = "hx-btn" + (key ? " past" : "");
    button.setAttribute("aria-haspopup", "menu");
    button.setAttribute("aria-expanded", "false");
    button.title = "History / 历史";
    button.innerHTML = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><path d="M2.5 8a5.5 5.5 0 1 0 1.6-3.9"/><path d="M2.5 2.5v2.6h2.6M8 5v3.2l2.1 1.3"/></svg>' +
      both("History", "历史") + '<span class="hx-now"></span><span aria-hidden="true">▾</span>';
    wrap.appendChild(button);
    history(base).then(function (data) {
      if (!data || !data.entries || !data.entries.length) { wrap.remove(); return; }
      var current = data.entries.filter(function (entry) { return entry.key === key; })[0];
      if (key) button.querySelector(".hx-now").innerHTML = "· " + (current ? label(current) : text(key));
      button.addEventListener("click", function (event) {
        event.stopPropagation();
        var mine = open && open.button === button;
        close();
        if (!mine) show(button, menuOf(base, data, key, page));
      });
    });
    return wrap;
  }
  function banner(base, key, page) {
    history(base).then(function (data) {
      var entries = (data && data.entries) || [];
      var latest = entries.filter(function (entry) { return !entry.key; })[0];
      var current = entries.filter(function (entry) { return entry.key === key; })[0];
      if (!latest) return;
      var bar = document.createElement("div"), link = document.createElement("a");
      var at = current ? text(when(current.updated_at)) : text(key);
      var run = current && current.run_id ? " · run " + text(current.run_id) : "";
      bar.className = "hx-banner";
      bar.setAttribute("role", "status");
      bar.innerHTML = "<span>" + both("You are viewing a past state, " + at + run + ", not the latest results.",
        "你正在查看 " + at + run + " 的历史状态，不是最新结果。") + "</span>";
      link.href = base + latest.root + (page || latest.page);
      link.innerHTML = both("Back to latest →", "回到最新 →");
      link.addEventListener("click", function (event) { event.preventDefault(); go(base, latest, page); });
      bar.appendChild(link);
      document.body.insertBefore(bar, document.body.firstChild);
    });
  }
  function start() {
    var style = document.createElement("style");
    style.textContent = STYLE;
    document.head.appendChild(style);
    if (config.historySection != null) {
      var base = config.historySection, key = config.historyKey || "", page = config.historyPage || "";
      var switches = document.querySelectorAll(".lang-switch, .lang");
      if (!switches.length) {
        var corner = widget(base, key, page);
        corner.style.cssText = "position:fixed;top:12px;right:12px;z-index:950";
        document.body.appendChild(corner);
      }
      Array.prototype.forEach.call(switches, function (languages) {
        var bar = document.createElement("div");
        bar.className = "hx-bar";
        languages.parentNode.insertBefore(bar, languages);
        bar.appendChild(widget(base, key, page));
        bar.appendChild(languages);
      });
      if (key) banner(base, key, page);
    }
    Array.prototype.forEach.call(document.querySelectorAll("[data-history-section]"), function (slot) {
      if (slot.tagName !== "SCRIPT") slot.appendChild(widget(slot.dataset.historySection, null, ""));
    });
  }
  document.addEventListener("click", function (event) {
    if (open && !open.menu.contains(event.target)) close();
  });
  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape" && open) { var button = open.button; close(); button.focus(); }
  });
  addEventListener("resize", close);
  addEventListener("scroll", function (event) { if (open && !open.menu.contains(event.target)) close(); }, true);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
"""


# Language choice shared with the section pages (benchmarks/utils/report.py SCRIPT): ?lang=
# first, then localStorage "agentx-lang"; on a first visit the browser language, where the section pages
# take English. Links marked data-href carry the choice on as ?lang=.
SCRIPT = """
(function () {
  var root = document.documentElement, titles = %s;
  function valid(lang) { return lang === "en" || lang === "zh"; }
  function set(lang, save) {
    root.dataset.lang = lang;
    root.lang = lang === "zh" ? "zh-CN" : "en";
    document.title = titles[lang];
    document.querySelectorAll("[data-set-lang]").forEach(function (button) {
      button.setAttribute("aria-pressed", String(button.dataset.setLang === lang));
    });
    document.querySelectorAll("a[data-href]").forEach(function (link) {
      link.href = link.dataset.href + "?lang=" + lang;
    });
    if (save) {
      try { localStorage.setItem("agentx-lang", lang); } catch (e) {}
      try {
        var url = new URL(location.href);
        url.searchParams.set("lang", lang);
        history.replaceState(null, "", url);
      } catch (e) {}
    }
  }
  var asked = null, saved = null;
  try { asked = new URLSearchParams(location.search).get("lang"); } catch (e) {}
  try { saved = localStorage.getItem("agentx-lang"); } catch (e) {}
  var browser = (navigator.language || "").toLowerCase().indexOf("zh") === 0 ? "zh" : "en";
  set(valid(asked) ? asked : valid(saved) ? saved : browser, false);
  document.addEventListener("DOMContentLoaded", function () { set(root.dataset.lang, false); });
  document.addEventListener("click", function (event) {
    var button = event.target.closest("[data-set-lang]");
    if (button && valid(button.dataset.setLang)) { set(button.dataset.setLang, true); }
  });
})();
"""


def both(en: str, zh: str) -> str:
    """Both translations of an already escaped text; CSS shows the selected one."""
    return f'<span lang="en">{en}</span><span lang="zh">{zh}</span>'


def when(value: object) -> str:
    match = re.match(r"(\d{4}-\d\d-\d\d)T(\d\d:\d\d)", str(value))
    return f"{match[1]} {match[2]} UTC" if match else str(value)


def count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def read_sections(data: Path) -> list[dict]:
    sections = []
    for path in sorted(data.glob("*/section.json")):
        section = json.loads(path.read_text())
        directory = path.parent.name
        if section.get("schema") != SECTION_SCHEMA or section.get("id") != directory:
            raise ValueError(f"{path}: needs schema {SECTION_SCHEMA} and id {directory!r}")
        entry = Path(section.get("path", ""))
        if not SECTION_ID.fullmatch(directory) or entry.is_absolute() or ".." in entry.parts:
            raise ValueError(f"{path}: invalid section id or path")
        if not (path.parent / entry).is_file():
            raise ValueError(f"{path}: {entry} does not exist")
        sections.append(section)
    return sections


def read_machines(path: Path) -> list[dict]:
    """targets.yaml's machines in order, the first the one the site shows first."""
    targets = (yaml.safe_load(path.read_text()) or {}).get("targets")
    if not isinstance(targets, dict) or not targets:
        raise ValueError(f"{path}: needs a targets mapping")
    return [
        {
            "target": target,
            "name": str(entry["machine"]),
            "arch": str(entry["arch"]),
            "runner": str(entry["runner"]),
        }
        for target, entry in targets.items()
    ]


def machine_parts(section: dict, default: str) -> dict[str, dict] | None:
    """The section's results on each machine, None for a section whose results are of no one machine. A section
    published before it recorded its machines is all of the default one."""
    if section["id"] in MACHINE_FREE:
        return None
    machines = section.get("machines")
    if isinstance(machines, dict):
        return {target: part for target, part in machines.items() if isinstance(part, dict)}
    return {default: {key: section.get(key) for key in ("updated_at", "last_run", "status_counts")}}


def machines_of(machines: list[dict], sections: list[dict]) -> dict:
    """machines.json: the machines, and when each section's results on each were last updated, by which run."""
    default = machines[0]["target"]
    parts = {}
    for section in sections:
        mine = machine_parts(section, default)
        if mine is not None:
            parts[section["id"]] = {
                target: {
                    "updated_at": part.get("updated_at"),
                    "run_id": (part.get("last_run") or {}).get("run_id"),
                }
                for target, part in mine.items()
            }
    return {"schema": 1, "default": default, "machines": machines, "sections": parts}


def state_entry(key: str, section: dict) -> dict:
    run = section.get("last_run") or {}
    url = str(run.get("run_url") or "")
    return {
        "key": key,
        "root": f"{HISTORY}/{key}/" if key else "",
        "page": str(section.get("path") or "index.html"),
        "updated_at": section.get("updated_at"),
        "run_id": run.get("run_id"),
        "run_url": url if url.startswith("https://") else None,
        "commit": run.get("commit"),
        "status_counts": section.get("status_counts")
        if isinstance(section.get("status_counts"), dict)
        else {},
    }


def history_of(directory: Path, section: dict) -> dict:
    """The section's latest state and its past states under history/, newest first, for history.json.

    A past state that is not a section.json of this section naming one of its pages is left out.
    """
    past = []
    root = directory / HISTORY
    for path in sorted(root.iterdir()) if root.is_dir() else ():
        summary = path / "section.json"
        if not HISTORY_KEY.fullmatch(path.name) or not summary.is_file():
            continue
        try:
            state = json.loads(summary.read_text())
        except ValueError:
            continue
        if not isinstance(state, dict):
            continue
        page = Path(str(state.get("path") or "index.html"))
        if (
            state.get("id") != section["id"]
            or page.is_absolute()
            or ".." in page.parts
            or not (path / page).is_file()
        ):
            continue
        past.append(state_entry(path.name, state))
    past.sort(key=lambda entry: str(entry["updated_at"] or ""), reverse=True)
    return {"schema": 1, "section": section["id"], "entries": [state_entry("", section), *past]}


def relative(target: Path, start: Path) -> str:
    """target as a URL prefix relative to start: "", or a path ending in "/"."""
    path = Path(os.path.relpath(target, start)).as_posix()
    return "" if path == "." else path + "/"


def add_history_menu(site: Path, directory: Path, machine_switch: bool = False) -> int:
    """Load history.js on every page of a section, naming the state and path the page belongs to, and
    machine.js after it on a section of machines."""
    pages = 0
    for page in sorted(directory.rglob("*.html")):
        parts = page.relative_to(directory).parts
        if parts[0] == HISTORY and len(parts) > 2:
            key, state = parts[1], directory / HISTORY / parts[1]
        else:
            key, state = "", directory
        tag = (
            f'<script src="{escape(relative(site, page.parent))}history.js" defer'
            f' data-history-section="{escape(relative(directory, page.parent))}"'
            f' data-history-key="{escape(key)}"'
            f' data-history-page="{escape(page.relative_to(state).as_posix())}"></script>'
        )
        if machine_switch:
            tag += f'<script src="{escape(relative(site, page.parent))}machine.js" defer></script>'
        html = page.read_text()
        at = html.rfind("</body>")
        page.write_text(html[:at] + tag + html[at:] if at >= 0 else html + tag)
        pages += 1
    return pages


def status_counts(counts: object) -> str:
    if not isinstance(counts, dict) or not counts:
        return "—"
    order = [*(key for key in STATUS_LABELS if key in counts), *sorted(set(counts) - set(STATUS_LABELS))]
    items = []
    for key in order:
        en, zh = STATUS_LABELS.get(key, (str(key), str(key)))
        css = f"st {key}" if key in STATUS_LABELS else "st"
        items.append(
            f'<span class="{css}"><i></i>{both(escape(en), escape(zh))} <b>{count(counts[key])}</b></span>'
        )
    return '<span class="counts">' + '<span class="sep">·</span>'.join(items) + "</span>"


def section_row(section: dict, part: dict | None) -> str:
    """The section's row of one machine's table: part is its results on the machine, None for none."""
    title = section.get("title") or {}
    en = escape(str(title.get("en") or section["id"]))
    zh = escape(str(title.get("zh") or title.get("en") or section["id"]))
    href = escape(f"{section['id']}/{section['path']}")
    link = f'<td class="section"><a data-href="{href}" href="{href}">{both(en, zh)}</a></td>'
    history = f'<td class="history" data-history-section="{escape(section["id"])}/"></td>'
    if part is None:
        none = both("No results", "暂无结果")
        return (
            f'<tr>{link}<td class="mono">—</td><td>—</td>'
            f'<td><span class="counts"><span class="st"><i></i>{none}</span></span></td>{history}</tr>'
        )
    run = part.get("last_run") or {}
    url = str(run.get("run_url") or "")
    latest = (
        f'<a href="{escape(url)}">{both("run", "运行")} {escape(str(run.get("run_id", "")))}</a> · '
        f"<code>{escape(str(run.get('commit', ''))[:12])}</code>"
        if url.startswith("https://")
        else "—"
    )
    updated = escape(when(part["updated_at"])) if part.get("updated_at") else "—"
    return (
        f'<tr>{link}<td class="mono">{updated}</td><td>{latest}</td>'
        f"<td>{status_counts(part.get('status_counts'))}</td>{history}</tr>"
    )


def machine_table(sections: list[dict], machine: str, default: str, first: bool) -> str:
    """One machine's rows, shown for the first machine until machine.js shows the chosen one's."""
    rows = []
    for section in sections:
        parts = machine_parts(section, default)
        rows.append(section_row(section, section if parts is None else parts.get(machine)))
    return f'<tbody data-machine="{escape(machine)}"{"" if first else " hidden"}>{"".join(rows)}</tbody>'


def render_home(sections: list[dict], commit: str, machines: list[dict]) -> str:
    head = "".join(
        f"<th>{both(en, zh)}</th>"
        for en, zh in (
            ("Section", "栏目"),
            ("Updated", "更新时间"),
            ("Latest run", "最近运行"),
            ("Status", "状态"),
            ("History", "历史"),
        )
    )
    default = machines[0]["target"]
    bodies = "".join(
        machine_table(sections, machine["target"], default, index == 0)
        for index, machine in enumerate(machines)
    )
    table = (
        f"<table><thead><tr>{head}</tr></thead>{bodies}</table>"
        if sections
        else f'<div class="empty">{both("No results published yet.", "暂无已发布的结果。")}</div>'
    )
    latest = max((str(section.get("updated_at") or "") for section in sections), default="")
    live = (
        f'<span class="live"><i></i>{both(f"Updated {escape(when(latest))}", f"更新于 {escape(when(latest))}")}</span>'
        if latest
        else ""
    )
    titles = json.dumps(TITLE, ensure_ascii=False).replace("<", r"\u003c")
    return f"""<!doctype html>
<html lang="en" data-lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{TITLE["en"]}</title>
<style>{STYLE}</style>
<script>{SCRIPT % titles}</script>
<script src="history.js" defer></script><script src="machine.js" defer></script>
</head><body><div class="wrap">
<header><div class="brand"><div class="mark mono">A</div><div><b>AKLR</b><small>{both("CI results on main", "main 分支 CI 结果")}</small></div></div>
<div class="right">{live}<div class="lang" role="group" aria-label="Language / 语言"><button type="button" data-set-lang="en" aria-pressed="true">EN</button><button type="button" data-set-lang="zh" aria-pressed="false">中文</button></div></div></header>
<h1>{both(TITLE["en"], TITLE["zh"])}</h1>
<p class="lead">{both("Every result is measured on <code>main</code> by a scheduled or manual CI run.", "所有结果均来自 <code>main</code> 分支上的定时或手动 CI 运行。")}</p>
<section class="panel">{table}</section>
<footer>site-data <code>{escape(commit[:12])}</code> · <a href="https://github.com/AMD-AGI/AKLR">github.com/AMD-AGI/AKLR</a></footer>
</div></body></html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="site-data checkout")
    parser.add_argument("--out", type=Path, required=True, help="new site directory")
    parser.add_argument("--commit", required=True, help="the site-data commit being deployed")
    parser.add_argument(
        "--hide",
        action="append",
        default=[],
        metavar="SECTION",
        help="section id to leave out of the site; repeatable",
    )
    parser.add_argument("--targets", type=Path, default=TARGETS, help="the machines' benchmarks/targets.yaml")
    args = parser.parse_args(argv)
    try:
        sections = [section for section in read_sections(args.data) if section["id"] not in args.hide]
        machines = read_machines(args.targets)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True)
    (args.out / "history.js").write_text(HISTORY_SCRIPT)
    (args.out / "machine.js").write_text(MACHINE_SCRIPT.read_text())
    (args.out / "machines.json").write_text(
        json.dumps(machines_of(machines, sections), ensure_ascii=False, indent=1) + "\n"
    )
    for section in sections:
        shutil.copytree(args.data / section["id"], args.out / section["id"])
        directory = args.out / section["id"]
        states = history_of(directory, section)
        (directory / "history.json").write_text(json.dumps(states, ensure_ascii=False, indent=1) + "\n")
        pages = add_history_menu(args.out, directory, section["id"] not in MACHINE_FREE)
        print(f"{section['id']}: {len(states['entries']) - 1} past state(s), history menu on {pages} page(s)")
    (args.out / "index.html").write_text(render_home(sections, args.commit, machines))
    print(f"Built {len(sections)} section(s) from site-data {args.commit[:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
