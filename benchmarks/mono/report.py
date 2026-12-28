# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Render the index of groups and one page per measured group: AKLR's mono kernel against the framework's own."""

from __future__ import annotations

import argparse
import shlex
import shutil
import sys
from difflib import SequenceMatcher
from html import escape
from pathlib import Path

from agentx.utils import INTERACTIVITY_METRIC, valid_metrics
from e2e_perf.report import attempt_note, delta_class, num, pct, status_label, td, times
from utils.files import read_json, utc_now, write_json
from utils.frameworks import framework_name, framework_order
from utils.gh import repo_url
from utils.report import HOME, LANGS, commit_link, header, render_document, run_link, tr
from utils.site import group_key

from mono.config import MODES, SCHEMA, SIDES, SWEEP_ERROR, group_path

THROUGHPUT = "tput_per_gpu"
INTERACTIVITY = INTERACTIVITY_METRIC
TITLE = {"en": "Mono kernel", "zh": "Mono kernel"}
LEAD = {
    "en": (
        "Framework: the framework's own mono kernel, AKLR off. AKLR: AKLR's mono kernel, AKLR on.",
        "One AgentX point at concurrency 1 per side, each side on its own server.",
        "Total tok/s/GPU: input + output tokens. P90 tok/s/user: 1 / P90 inter-token latency.",
        "Throughput, Interactivity: AKLR ÷ framework.",
    ),
    "zh": (
        "框架：框架自己的 mono kernel，AKLR 关闭。AKLR：AKLR 的 mono kernel，AKLR 开启。",
        "每侧测一个并发 1 的 AgentX 点，各起一个服务器。",
        "总 tok/s/GPU：输入 + 输出 token。P90 tok/s/user：1 / P90 token 间延迟。",
        "吞吐、交互速度：AKLR ÷ 框架。",
    ),
}
SIDE_NAMES = {
    "baseline": {"en": "Framework's mono kernel", "zh": "框架的 mono kernel"},
    "aklr": {"en": "AKLR's mono kernel", "zh": "AKLR 的 mono kernel"},
}
# A side in a row's error, which the data keeps in English as the errors it quotes.
SIDE_ERROR_NAMES = {"baseline": "framework side", "aklr": "AKLR side"}
# A failed side's server log on its page: its last lines, which hold the cause (a traceback's end), each cut short.
LOG_LINES_SHOWN = 40
LOG_LINE_CHARS = 1000
COPY_LABELS = {
    "baseline": {"en": "Copy the framework's command", "zh": "复制框架命令"},
    "aklr": {"en": "Copy AKLR's command", "zh": "复制 AKLR 命令"},
}
# The port a copied launch serves on, in place of the recipe's placeholder.
PORT = "8000"
COPY_STYLE = """
.copy { background:none; color:var(--cyan); border:1px solid var(--edge); border-radius:999px; padding:3px 12px; font:inherit; font-size:12px; cursor:pointer; }
.copy:hover { border-color:var(--cyan); }
"""
COPY_SCRIPT = """<script>
document.addEventListener("click", function (event) {
  var button = event.target.closest("[data-copy]");
  if (!button) { return; }
  button.dataset.label = button.dataset.label || button.textContent;
  navigator.clipboard.writeText(button.dataset.copy).then(function () {
    button.textContent = button.dataset.done;
    setTimeout(function () { button.textContent = button.dataset.label; }, 1500);
  });
});
</script>"""


def ratio(aklr, baseline) -> float | None:
    return aklr / baseline if aklr is not None and baseline is not None else None


def usable(point: dict | None) -> bool:
    return bool(point and point.get("status") == "ok" and valid_metrics(point))


def pair(results: dict) -> dict:
    """Each side's measurement and AKLR's against the baseline. The run is complete when it measured every side it
    planned but a known-failing one; the status is ok when it gives AKLR's against the framework's, partial when it
    gives some side but no comparison (an AKLR-only group's included), else failed."""
    sides = {side: (results["sides"][side].get("point") or None) for side in results["sides"]}
    measured = {side: point for side, point in sides.items() if usable(point)}
    known = (results.get("known_failing") or {}).get("side")
    complete = results["run"].get("completed") is True and all(
        side in measured for side in sides if side != known
    )
    compared = complete and set(measured) == set(SIDES)
    value = {
        side: {metric: point[metric] for metric in (THROUGHPUT, INTERACTIVITY)}
        for side, point in measured.items()
    }
    off, on = value.get("baseline", {}), value.get("aklr", {})
    return {
        "sides": sides,
        "complete": complete,
        "status": "ok" if compared else "partial" if measured else "failed",
        **{
            f"{side}_{metric}": value.get(side, {}).get(metric)
            for side in SIDES
            for metric in (THROUGHPUT, INTERACTIVITY)
        },
        "tput_ratio": ratio(on.get(THROUGHPUT), off.get(THROUGHPUT)),
        "intvty_ratio": ratio(on.get(INTERACTIVITY), off.get(INTERACTIVITY)),
    }


def side_errors(sides: dict[str, dict | None], known: dict | None = None) -> str | None:
    """Why the sides a run planned but did not measure are missing, e.g. "framework side: server not ready"; a
    known-failing side as "framework side, known: <reason>: <error>"."""
    missing = [
        SIDE_ERROR_NAMES[side]
        + (f", known: {known['reason']}" if known and known["side"] == side else "")
        + f": {(point or {}).get('error') or (point or {}).get('status') or 'not measured'}"
        for side, point in sides.items()
        if not usable(point)
    ]
    return "; ".join(missing) or None


def entry(item: dict, results: dict | None, run_url: str | None) -> dict:
    """One group's row for the site manifest and latest.json."""
    ids = (item["model"]["id"], item["target"]["id"], item["framework"]["id"])
    row = {
        "key": group_key(*ids),
        "model": item["model"],
        "target": item["target"],
        "framework": item["framework"],
        "sides": item.get("sides"),
        "run_key": item.get("run_key"),
        "complete": False,
        "status": "failed",
        **{f"{side}_{metric}": None for side in SIDES for metric in (THROUGHPUT, INTERACTIVITY)},
        "tput_ratio": None,
        "intvty_ratio": None,
        "measured_at": None,
        "aklr_sha": None,
        "run_id": None,
        "run_url": run_url,
        "error": item.get("error"),
        "gpus": item.get("gpus"),
        "image": None,
        "report": False,
    }
    if results is None:
        row["error"] = row["error"] or "the sweep saved no results"
        return row
    run = results["run"]
    comparison = pair(results)
    row.update(
        {key: value for key, value in comparison.items() if key != "sides"},
        sides=list(results["sides"]),
        measured_at=run.get("finished_at"),
        aklr_sha=run.get("aklr_sha"),
        run_id=run.get("id"),
        error=run.get("error") or side_errors(comparison["sides"], results.get("known_failing")),
        image=(run.get("image") or {}).get("run"),
        report=True,
    )
    return row


def index_page(entries: list[dict], lang: str, repo_url: str, generated: str, home: str) -> str:
    rows: dict[str, list[str]] = {}
    for row in entries:
        ids = (row["model"]["id"], row["target"]["id"], row["framework"]["id"])
        label = escape(row["model"]["display_name"])
        if row.get("report"):
            label = f'<a href="{group_path(*ids).as_posix()}/index.html?lang={lang}">{label}</a>'
        parallel = f" · TP{row['gpus']}" if row.get("gpus") else ""
        detail = f'<br><span class="muted">{escape(row["target"]["id"])} · {escape(row["framework"]["id"])}{parallel}</span>'
        # A row kept over an incomplete attempt shows that attempt's status and its own numbers greyed, as e2e's.
        attempt = row.get("last_attempt")
        status = (attempt or row)["status"]
        error = str((attempt or row).get("error") or "")
        if not error and row.get("sides") == ["aklr"]:
            error = tr(lang, "AKLR side only", "仅测 AKLR 一侧")
        error_line = f'<br><span class="muted">{escape(error[:300])}{"…" if len(error) > 300 else ""}</span>'
        grey = "muted" if attempt else ""
        measured = escape((row.get("measured_at") or "—")[:10])
        link = run_link(lang, row.get("run_id"), row.get("run_url"))
        rows.setdefault(row["framework"]["id"], []).append(
            f"<tr><td>{label}{detail}</td>"
            f"<td>{escape(status_label(lang, status))}{error_line if error else ''}{attempt_note(lang, row)}</td>"
            f"{td(num(row.get('baseline_' + THROUGHPUT)), grey)}{td(num(row.get('aklr_' + THROUGHPUT)), grey)}"
            f"{td(times(row.get('tput_ratio')), grey or delta_class(row.get('tput_ratio')))}"
            f"{td(num(row.get('baseline_' + INTERACTIVITY)), grey)}{td(num(row.get('aklr_' + INTERACTIVITY)), grey)}"
            f"{td(times(row.get('intvty_ratio')), grey or delta_class(row.get('intvty_ratio')))}"
            f"<td>{measured}{'<br>' + link if link else ''}</td>"
            f"<td>{commit_link(row.get('aklr_sha'), repo_url)}</td></tr>"
        )
    headers = (
        tr(lang, "Model", "模型"),
        tr(lang, "Status", "状态"),
        tr(lang, "Framework tok/s/GPU", "框架 tok/s/GPU"),
        tr(lang, "AKLR tok/s/GPU", "AKLR tok/s/GPU"),
        tr(lang, "Throughput", "吞吐"),
        tr(lang, "Framework P90 tok/s/user", "框架 P90 tok/s/user"),
        tr(lang, "AKLR P90 tok/s/user", "AKLR P90 tok/s/user"),
        tr(lang, "Interactivity", "交互速度"),
        tr(lang, "Measured", "测量时间"),
        "main",
    )
    lead = "".join(f"<li>{item}</li>" for item in LEAD[lang])
    empty = f'<tr><td colspan="{len(headers)}" class="muted">{tr(lang, "No results yet.", "暂无结果。")}</td></tr>'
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
{header(lang, TITLE[lang], home, HOME[lang], generated)}
<main><ul>{lead}</ul>
{tables}</main></div>"""


def render_index(entries: list[dict], repo_url: str, home: str = "../index.html") -> str:
    generated = utc_now()
    pages = "\n".join(index_page(entries, lang, repo_url, generated, home) for lang in LANGS)
    return render_document(dict(TITLE), pages)


def launch_lines(launch: dict) -> list[str]:
    """A server launch as run: its environment, a variable a line, then its command, an option and its values a
    line."""
    command: list[list[str]] = []
    for arg in launch["command"]:
        if arg.startswith("-") or not command:
            command.append([arg])
        else:
            command[-1].append(arg)
    env = [f"{name}={shlex.quote(value)}" for name, value in sorted(launch["env"].items())]
    return env + [shlex.join(part) for part in command]


def launch_shell(launch: dict, repo: str | None) -> str:
    """A server launch as a command to paste into a shell: the recipe's placeholders filled with the weights'
    repository and a port, a variable or an option a line."""
    filled = {"${AGENTX_PORT}": PORT} | ({"${AGENTX_MODEL_PATH}": repo} if repo else {})
    command = [filled.get(arg, arg) for arg in launch["command"]]
    return " \\\n".join(launch_lines({**launch, "command": command}))


def copy_buttons(lang: str, sides: dict[str, dict | None], repo: str | None) -> str:
    """A button per side that ran a server, copying its launch."""
    return "".join(
        f'<button type="button" class="copy" data-copy="{escape(launch_shell(launch, repo))}" '
        f'data-done="{tr(lang, "Copied", "已复制")}">{COPY_LABELS[side][lang]}</button>'
        for side, point in sides.items()
        if (launch := ((point or {}).get("measurement") or {}).get("launch"))
    )


def launch_diff(sides: dict[str, dict | None]) -> str:
    """The sides' server launches: the baseline's turned into AKLR's, or the one side's that ran."""
    launches = {
        side: launch_lines(launch)
        for side, point in sides.items()
        if (launch := ((point or {}).get("measurement") or {}).get("launch"))
    }
    if not launches:
        return '<span class="muted">—</span>'
    if len(launches) == 1:
        lines = [("", line) for line in next(iter(launches.values()))]
    else:
        old, new = launches["baseline"], launches["aklr"]
        lines = []
        for tag, i1, i2, j1, j2 in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
            if tag == "equal":
                lines += [(" ", line) for line in old[i1:i2]]
            else:
                lines += [("-", line) for line in old[i1:i2]] + [("+", line) for line in new[j1:j2]]
    style = {"": "", " ": "muted", "-": "bad", "+": "good"}
    body = "\n".join(
        f'<span class="{style[mark]}">{escape(f"{mark} {line}" if mark else line)}</span>'
        for mark, line in lines
    )
    return f'<pre style="margin:0;overflow-x:auto"><code>{body}</code></pre>'


def log_tails(lang: str, sides: dict[str, dict | None]) -> str:
    """The last lines of each failed side's server log, as the sweep saved them."""
    blocks = []
    for side, point in sides.items():
        tail = ((point or {}).get("server_log_tail") or [])[-LOG_LINES_SHOWN:]
        if not tail:
            continue
        text = "\n".join(
            line if len(line) <= LOG_LINE_CHARS else line[:LOG_LINE_CHARS] + " …" for line in tail
        )
        title = tr(lang, f"server.log, its last {len(tail)} lines", f"server.log 最后 {len(tail)} 行")
        blocks.append(
            f'<details class="card" open style="margin-top:16px"><summary>{SIDE_NAMES[side][lang]}: {title}</summary>'
            f'<pre style="margin:8px 0 0;overflow-x:auto"><code>{escape(text)}</code></pre></details>'
        )
    return "\n".join(blocks)


def group_page(results: dict, row: dict, lang: str, repo_url: str, generated: str) -> str:
    run = results["run"]
    comparison = pair(results)
    summary = " · ".join(
        label
        + (
            f'<strong class="{delta_class(gain)}" style="font-size:24px">{gain:.3f}× ({pct(gain)})</strong>'
            if gain is not None
            else "<strong>—</strong>"
        )
        for label, gain in (
            (tr(lang, "Throughput, AKLR / framework: ", "吞吐，AKLR / 框架："), comparison["tput_ratio"]),
            (
                tr(lang, "Interactivity, AKLR / framework: ", "交互速度，AKLR / 框架："),
                comparison["intvty_ratio"],
            ),
        )
    )
    rows = []
    for side, point in comparison["sides"].items():
        status = (point or {}).get("status", "not-completed")
        error = (point or {}).get("error") or ""
        off_on = tr(lang, "off", "关闭") if MODES[side] == "disabled" else tr(lang, "on", "开启")
        rows.append(
            f"<tr><td>{SIDE_NAMES[side][lang]}</td><td>{off_on}</td>"
            f'<td>{escape(status_label(lang, status))}<br><span class="muted">{escape(error[:300])}</span></td>'
            f"<td>{num((point or {}).get(THROUGHPUT))}</td><td>{num((point or {}).get(INTERACTIVITY))}</td>"
            f"<td>{(point or {}).get('num_requests_successful') or '—'}</td></tr>"
        )
    headers = (
        tr(lang, "Side", "侧"),
        "AKLR",
        tr(lang, "Status", "状态"),
        tr(lang, "Total tok/s/GPU", "总 tok/s/GPU"),
        tr(lang, "P90 tok/s/user", "P90 tok/s/user"),
        tr(lang, "Requests", "请求数"),
    )
    error = run.get("error")
    warn = f'<div class="warn">{escape(str(error))}</div>' if error else ""
    footer = " · ".join(
        part
        for part in (
            escape((row.get("measured_at") or "—")[:10]),
            f"AKLR {commit_link(run.get('aklr_sha'), repo_url)}",
            f"<code>{escape(row.get('image') or '—')}</code>",
            escape(str(run.get("host") or "")),
            run_link(lang, run.get("id"), row.get("run_url")),
        )
        if part
    )
    title = f"{results['model']['display_name']} · {results['framework']['id']} · {TITLE[lang]}"
    depth = len(group_path(results["model"]["id"], results["target"]["id"], results["framework"]["id"]).parts)
    return f"""<div class="page" data-page="{lang}" lang="{tr(lang, "en", "zh-CN")}">
{header(lang, title, "../" * depth + "index.html", TITLE[lang], generated)}
<main>{warn}
<p class="card">{summary}</p>
<div class="card" style="overflow-x:auto"><table><thead><tr>{"".join(f"<th>{h}</th>" for h in headers)}</tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
{log_tails(lang, comparison["sides"])}
<h2>{tr(lang, "Server launch", "服务器启动")}</h2>
<div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:12px">
<span class="muted" style="margin-right:8px">{tr(lang, "− framework only · + AKLR only", "− 仅框架 · + 仅 AKLR")}</span>
{copy_buttons(lang, comparison["sides"], (run.get("weights") or {}).get("repo"))}</div>
<div class="card">{launch_diff(comparison["sides"])}</div>
<p class="muted">{footer}</p></main></div>"""


def render_group(results: dict, row: dict, repo_url: str) -> str:
    generated = utc_now()
    titles = {
        lang: f"{results['model']['display_name']} · {results['framework']['id']} · {TITLE[lang]}"
        for lang in LANGS
    }
    return render_document(
        titles,
        "\n".join(group_page(results, row, lang, repo_url, generated) for lang in LANGS),
        style=COPY_STYLE,
        head=COPY_SCRIPT,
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


def build(plan: Path, results_dir: Path, out: Path, run_url: str | None) -> dict:
    """Write site/<group>/index.html and results.json for each measured group, the index and manifest.json."""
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
        if results is None and (note := results_dir / relative / SWEEP_ERROR).is_file():
            item = {**item, "error": item.get("error") or note.read_text().strip()}
        row = entry(item, results, run_url)
        if results is not None:
            (out / relative).mkdir(parents=True, exist_ok=True)
            (out / relative / "index.html").write_text(render_group(results, row, repo))
            shutil.copyfile(source, out / relative / "results.json")
        entries.append(row)
    site = {"schema": SCHEMA, "run_id": manifest["run_id"], "generated_at": utc_now(), "groups": entries}
    write_json(out / "manifest.json", site)
    (out / "index.html").write_text(render_index(entries, repo))
    return site


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m mono report", description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="the plan's manifest.json")
    parser.add_argument("--results", type=Path, required=True, help="the sweeps' results, by group path")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run-url")
    args = parser.parse_args(argv)
    try:
        site = build(args.plan, args.results, args.out, args.run_url)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    for row in site["groups"]:
        print(f"{row['key']}: {row['status']}")
    return 0
