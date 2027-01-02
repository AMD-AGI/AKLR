# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Builds the dashboard, a static website, from every result.json under a directory.

    python3 benchmarks/dashboard/build.py --results <directory> --out <directory>

Open index.html of the output. Each section has a page, and each model or operator in it has one with its
latest numbers and its history.
"""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import datetime
from html import escape
from itertools import groupby
from pathlib import Path
from statistics import geometric_mean
from string import Template
from typing import Any

_Result = dict[str, Any]

# the page around what is rendered here, with its style
_PAGE = Template(Path(__file__).with_name("page.html").read_text())
_SCRIPT = Path(__file__).with_name("page.js").read_text()
# In the order of the pages: how much faster, still right, and why. Another section follows them.
_SECTIONS = {
    "Perf-E2E-8K1K": "Speedup in throughput and P90 interactivity, with 8K input and 1K output tokens",
    "Perf-E2E-AgentX": "Speedup in throughput and P90 interactivity, on a coding agent's conversations",
    "Accuracy": "Scores with AKLR, in percent, red if clearly lower than without it",
    "Perf-Kernel": "How much faster each kernel is than the framework's own",
}
_FRAMEWORKS = {"sglang": "SGLang", "vllm": "vLLM", "aiter": "aiter"}
# in the order of their colors in page.html
_SERIES = [(machine, name) for machine in ("mi355x", "mi300x", "mi455x") for name in ("sglang", "vllm")]
_LANGUAGES = {"flydsl": "FlyDSL", "triton": "Triton", "hip": "HIP", "asm": "ASM"}
# the directories of the models in aklr/plugins
_MODELS = {
    "deepseek_v41_flash": "DeepSeek-V4.1-Flash",
    "glm53": "GLM-5.3",
    "kimi_k3": "Kimi-K3",
    "minimax_m2": "MiniMax-M2",
    "minimax_m3": "MiniMax-M3",
    "muse_spark": "Muse-Spark-Open",
    "qwen38_flash_next": "Qwen3.8-Flash-Next",
    "qwen3_coder": "Qwen3-Coder",
}
_ANY_MODEL = "Any model"
_CONCURRENCY = '<span class="note">The number after c is how many requests run at a time</span>'
_SPEEDUP = re.compile(r"[0-9.]+x")
# the upper end of each range
_SPEEDUP_RANGES = {"< 1.25x": 1.25, "1.25 - 1.5x": 1.5, "1.5 - 2x": 2, "2 - 3x": 3, "≥ 3x": math.inf}


def _write_site(results: list[_Result], out: Path) -> None:
    by_section = defaultdict(list)
    for result in sorted(results, key=lambda result: result["time"], reverse=True):
        by_section[result["section"]].append(result)
    sections = sorted(by_section, key=lambda section: [*_SECTIONS, section].index(section))
    machines, rows = _machines(results), []
    for section in sections:
        by_model = defaultdict(list)
        for result in by_section[section]:
            by_model[result["model"]].append(result)
        latest = [result for history in by_model.values() for result in _latest(history)]
        link, about = f'<a href="{_file_name(section)}">{escape(section)}</a>', _SECTIONS.get(section, "")
        newest = by_section[section][0]
        rows.append(
            [
                f'{link}<span class="note">{about}</span>',
                *(_summarize([result for result in latest if result["machine"] == m]) for m in machines),
                _format_time(newest),
                _version(newest),
            ]
        )
        render = _render_operators if "module" in latest[0] else _render_models
        _write_page(out / _file_name(section), escape(section), about, render(latest), sections, section)
        for history in by_model.values():
            title = escape(history[0]["model"])
            _write_page(
                out / _file_name_of_model(history[0]),
                title,
                link,
                _render_history(history),
                sections,
                section,
            )
    columns = ["", *(machine.upper() for machine in machines), "Time (UTC)", "AKLR"]
    under = "AMD GPU kernels for SGLang, vLLM and aiter, measured with AKLR off and on"
    _write_page(out / "index.html", "AKLR Dashboard", under, _table(columns, rows, "index"), sections)


def _summarize(latest: list[_Result]) -> str:
    """A section on one machine, in a few words: what failed, or the average speedup if it measures one."""
    if not latest:
        return "—"
    of_kernels = "module" in latest[0]
    count = len({result["model"] for result in latest})
    name = ("operator" if of_kernels else "model") + "s" * (count > 1)
    if failed := len({result["model"] for result in latest if result["error"]}):
        return f'<span class="failed">{failed} of {count} {name} failed</span>'
    averages = [_average_speedup(latest)] if of_kernels else _averages_of_tables(latest)
    summary = "".join(_color(_format_speedup(average)) for average in averages) or _color("✓")
    return f"{summary} {count} {name}"


def _averages_of_tables(results: list[_Result]) -> list[float]:
    """Of the speedups on each axis of the curve, none for a section without one."""
    cells = [cell for result in results for cell in result["table"].values() if isinstance(cell, list)]
    return [geometric_mean(float(speedup[:-1]) for speedup in axis) for axis in zip(*cells, strict=True)]


def _latest(history: list[_Result]) -> list[_Result]:
    """A model's newest result of each framework and precision on each machine. history is newest first."""
    return list({_variant(result): result for result in reversed(history)}.values())


def _variant(result: _Result) -> tuple[str, ...]:
    """What the results of a model differ in. Those of kernels have no precision."""
    precision = [result["precision"]] if "precision" in result else []
    return result["machine"].upper(), _FRAMEWORKS[result["framework"]], *precision


def _render_models(latest: list[_Result]) -> str:
    """A table for each machine, its models sorted by their P90 interactivity's average speedup, or else by
    name, and a model's frameworks and precisions under each other.
    """
    html = ""
    for machine in _machines(latest):
        on_machine = [result for result in latest if result["machine"] == machine]
        by_model = defaultdict(list)
        for result in on_machine:
            by_model[result["model"]].append(result)
        averages = {model: _averages_of_tables(results) for model, results in by_model.items()}
        on_machine.sort(key=lambda r: (-sum(averages[r["model"]][-1:]), r["model"], _variant(r)))
        models = _merge_equal([_link(result, result["model"]) for result in on_machine])
        rows = [[*model, *_variant(result)[1:]] for model, result in zip(models, on_machine, strict=True)]
        html += f"<h2>{machine.upper()}</h2>"
        html += _render_results(["Model", "Framework", "Precision"], rows, on_machine)
    return html + (_CONCURRENCY if any("curve" in result for result in latest) else "")


def _render_operators(latest: list[_Result]) -> str:
    """For each machine, the average speedup and what it covers. The operators are in tables to unfold."""
    overall, tables = "", ""
    for machine in _machines(latest):
        on_machine = [result for result in latest if result["machine"] == machine]
        on_machine.sort(key=lambda result: (result["framework"], result["module"], result["model"]))
        overall += _render_overall(machine, on_machine)
        for framework, group in groupby(on_machine, key=lambda result: result["framework"]):
            operators = list(group)
            cells = [
                [*module, _link(result, result["model"].removeprefix(f"{framework}."))]
                for module, result in zip(
                    _merge_equal([r["module"] for r in operators]), operators, strict=True
                )
            ]
            tables += f"<details><summary>{machine.upper()} · {_FRAMEWORKS[framework]}</summary>"
            tables += _render_results(["Module", "Operator"], cells, operators) + "</details>"
    return f"{overall}<h2>Operators</h2>{tables}"


def _render_overall(machine: str, operators: list[_Result]) -> str:
    frameworks, models = defaultdict(list), defaultdict(list)
    for result in operators:
        frameworks[_FRAMEWORKS[result["framework"]]].append(result)
        directory = re.fullmatch(r"(?:models|monokernels)/(.+)", result["module"])
        model = _MODELS.get(directory[1], directory[1]) if directory else _ANY_MODEL
        models[model].append(result)
    speedups = _speedups(operators)
    covered = " · ".join(f"<b>{count:,}</b> {name.lower()}" for name, count in _counts(operators).items())
    languages = sum((Counter(result["languages"]) for result in operators), Counter[str]())
    written_in = " · ".join(
        f"{name} {languages[key] / languages.total():.1%}"
        for key, name in _LANGUAGES.items()
        if languages[key]
    )
    return (
        f'<section class="overall"><h2>{machine.upper()}</h2><div class="columns"><div>'
        f'<p class="hero"><b>{_format_speedup(_average_speedup(operators))}</b> average speedup'
        f" over {len(speedups):,} comparable workloads</p>"
        f"<p>{covered}</p><p>{written_in}</p>"
        f"{_render_groups('Framework', frameworks)}{_render_distribution(speedups)}</div>"
        f"{_render_groups('Kernels written for', models)}</div></section>"
    )


def _render_groups(name: str, groups: dict[str, list[_Result]]) -> str:
    """A row for each group of operators, the fastest first."""
    order = sorted(groups, key=lambda group: (group == _ANY_MODEL, -_average_speedup(groups[group])))
    counts = {group: _counts(groups[group]) for group in order}
    rows = [
        [
            escape(group),
            _color(_format_speedup(_average_speedup(groups[group]))),
            *(f"{count:,}" for count in counts[group].values()),
        ]
        for group in order
    ]
    return _table([name, "Average speedup", *counts[order[0]]], rows, "numbers")


def _render_distribution(speedups: list[float]) -> str:
    """How many workloads are in each range of speedups, as bars."""
    if not speedups:
        return ""
    counts = dict.fromkeys(_SPEEDUP_RANGES, 0)
    for speedup in speedups:
        counts[next(name for name, end in _SPEEDUP_RANGES.items() if speedup < end)] += 1
    rows = "".join(
        f'<span>{escape(name)}</span><i style="--share:{count / max(counts.values()):.3f}"></i>'
        f"<b>{count / len(speedups):.0%}</b>"
        for name, count in counts.items()
    )
    return f'<div class="panel bars"><h3>Workloads by speedup</h3><div>{rows}</div></div>'


def _counts(operators: list[_Result]) -> Counter[str]:
    counts = Counter({"Operators": len(operators)})
    for result in operators:
        counts.update(result["counts"])
    return counts


def _speedups(operators: list[_Result]) -> list[float]:
    """Of every workload that has times."""
    return [
        off["Time (us)"] / result["details"]["on"][workload]["Time (us)"]
        for result in operators
        for workload, off in result["details"].get("off", {}).items()
    ]


def _average_speedup(operators: list[_Result]) -> float:
    """The geometric mean, 0 if nothing can be compared. An arithmetic mean of ratios leans to the largest."""
    speedups = _speedups(operators)
    return geometric_mean(speedups) if speedups else 0


def _format_speedup(speedup: float) -> str:
    return f"{speedup:.2f}x" if speedup else "—"


def _machines(results: list[_Result]) -> list[str]:
    """Newest first."""
    return sorted({result["machine"] for result in results}, reverse=True)


def _merge_equal(cells: list[str]) -> list[list[str]]:
    """The first column of a table, in which equal cells that follow each other become one."""
    merged = []
    for cell, equal in groupby(cells):
        count = len(list(equal))
        merged += [[f'<td rowspan="{count}">{cell}</td>'], *([] for _ in range(count - 1))]
    return merged


def _render_history(history: list[_Result]) -> str:
    """A model's chart, the latest numbers of each of its variants, then every result."""
    latest = sorted(_latest(history), key=_variant)
    latest.sort(key=lambda result: result["machine"], reverse=True)
    with_curve = [result for result in history if "curve" in result]
    details = "".join(map(_render_details, latest))
    html = f"{_render_chart(with_curve)}{details}{_CONCURRENCY}" if with_curve else details
    variants = [list(map(escape, _variant(result))) for result in history]
    columns = ["Machine", "Framework", "Precision"][: len(variants[0])]
    return f"{html}<h2>History</h2>{_render_results(columns, variants, history)}"


def _render_details(result: _Result) -> str:
    """What failed, and for each metric a column with AKLR off and one with it on."""
    details = result["details"]
    if not details:
        return ""
    framework, metrics = _FRAMEWORKS[result["framework"]], list(next(iter(details["off"].values())))
    versions = " · ".join(f"{escape(name)} {escape(v)}" for name, v in result["versions"].items())
    rows = [
        [
            escape(row),
            *(_format_number(details[mode][row][metric]) for metric in metrics for mode in ("off", "on")),
        ]
        for row in details["off"]
    ]
    over = "".join(f'<th colspan="2">{escape(metric)}</th>' for metric in metrics)
    under = f"<th>{framework}</th><th>+ AKLR</th>" * len(metrics)
    head = f"<thead><tr><th></th>{over}</tr><tr><th></th>{under}</tr></thead>"
    width = "" if len(metrics) > 1 else " narrow"
    failed = f'<p class="failed">{escape(result["error"])}</p>' if result["error"] else ""
    return (
        f'<section><h2>{escape(" ".join(_variant(result)))}</h2><p class="versions">{versions}</p>{failed}'
        f'<div class="panel numbers off-on{width}"><table>{head}{_table_body(rows)}</table></div></section>'
    )


def _render_chart(history: list[_Result]) -> str:
    """page.js draws it: the "curve" of the newest result of each series, up to the day chosen."""
    curve = history[0]["curve"]
    data = {
        "y": curve["y"],
        "results": [
            {
                "series": f"{result['machine'].upper()} {_FRAMEWORKS[result['framework']]}",
                "precision": result["precision"],
                "color": _SERIES.index((result["machine"], result["framework"])),
                "time": _format_time(result),
                "aklr": _commit(result),
                "details": result["details"],
            }
            for result in history
        ],
    }
    embedded = json.dumps(data).replace("<", "\\u003c")  # no </script> can be in it
    metrics = "".join(f"<option>{escape(metric)}</option>" for metric in curve["x"])
    precisions = sorted({result["precision"] for result in history}, reverse=True)
    options = "".join(f"<option>{escape(precision)}</option>" for precision in precisions)
    days = "".join(f"<option>{day}</option>" for day in dict.fromkeys(_format_time(r)[:10] for r in history))
    return (
        '<figure class="panel" id="chart"><div class="controls">'
        f'<label>Precision<select id="precision">{options}</select></label>'
        f'<label>X axis<select id="x-metric">{metrics}</select></label>'
        f'<label>Run date<select id="run-date"><option value="">Latest</option>{days}</select></label></div>'
        f'<div class="plot"><div><div class="axis">{escape(curve["y"])}</div>'
        '<svg></svg><div class="axis x-title"></div></div><div class="legend"></div></div></figure>'
        f'<script type="application/json" id="chart-data">{embedded}</script>'
    )


def _render_results(columns: list[str], first_cells: list[list[str]], results: list[_Result]) -> str:
    """A row for each result: its first cells, its table or the reason why it failed, its time and version.
    Where there is a curve, the cells of the table have a line for each of its axes.
    """
    fields = list(dict.fromkeys(field for result in results for field in result["table"])) or [""]
    # models are measured at different concurrencies: c1, c4 of one and c2 of another
    fields.sort(key=lambda field: int(field[1:]) if re.fullmatch(r"c\d+", field) else 0)
    curve, rows = next((result["curve"] for result in results if "curve" in result), None), []
    if curve:
        axes = [escape(axis.partition(" (")[0]) for axis in (curve["y"], curve["x"][0])]
        columns = [*columns, "Speedup"]
        first_cells = [[*cells, _render_lines(axes)] for cells in first_cells]
    for cells, result in zip(first_cells, results, strict=True):
        values = [result["table"].get(field, "—") for field in fields]
        failed = result["error"] and not any("✗" in value for value in values)  # that is red, and says enough
        values = [_render_lines(map(_color, v)) if isinstance(v, list) else _color(v) for v in values]
        if failed:
            reason = f'<span class="failed">Failed</span><span class="error">{escape(result["error"])}</span>'
            values = [f'<td colspan="{len(fields)}">{reason}</td>']
        rows.append([*cells, *values, _format_time(result), _version(result)])
    return _table([*columns, *map(escape, fields), "Time (UTC)", "AKLR"], rows)


def _render_lines(lines: Iterable[str]) -> str:
    return "".join(f'<div class="line">{line}</div>' for line in lines)


def _color(value: str) -> str:
    """Colors a speedup blue, or orange below 1x, and the deeper the further from 1x. An incomplete count such
    as 2/3 is orange too. What ends in ✓ is green, and in ✗ red.
    """
    if value.endswith(("✓", "✗")):
        return f'<span class="{"ok" if value.endswith("✓") else "failed"}">{escape(value)}</span>'
    if (count := re.fullmatch(r"(\d+)/(\d+)", value)) and count[1] != count[2]:
        return f'<span class="speedup slower" style="--share:0">{value}</span>'
    if not _SPEEDUP.fullmatch(value):
        return escape(value)
    speedup = float(value[:-1])
    color, share = ("faster", speedup - 1) if speedup >= 1 else ("slower", 4 * (1 - speedup))
    return f'<span class="speedup {color}" style="--share:{min(1, share):.2f}">{value}</span>'


def _format_time(result: _Result) -> str:
    return f"{datetime.fromisoformat(result['time']):%Y-%m-%d %H:%M}"


def _commit(result: _Result) -> str:
    """AKLR's: a version is 0.1.dev1+g<commit>."""
    return result["versions"]["aklr"].rpartition("+g")[2]


def _version(result: _Result) -> str:
    return f"<code>{escape(_commit(result))}</code>"


def _format_number(value: float) -> str:
    """With at least three digits: 1,870, 215, 79.2, 4.41."""
    return f"{value:,.{max(0, 2 - math.floor(math.log10(value)))}f}" if value > 0 else "0"


def _table(columns: list[str], rows: list[list[str]], css_class: str = "") -> str:
    head = "".join(f"<th>{column}</th>" for column in columns)
    table = f"<table><thead><tr>{head}</tr></thead>{_table_body(rows)}</table>"
    return f'<div class="panel {css_class}">{table}</div>'


def _table_body(rows: list[list[str]]) -> str:
    """A cell is its html, or a whole <td>."""
    cells = [[cell if cell.startswith("<td") else f"<td>{cell}</td>" for cell in row] for row in rows]
    return "<tbody>" + "".join(f"<tr>{''.join(row)}</tr>" for row in cells) + "</tbody>"


def _link(result: _Result, text: str) -> str:
    return f'<a href="{_file_name_of_model(result)}">{escape(text)}</a>'


def _file_name(*names: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", " ".join(names).lower()) + ".html"


def _file_name_of_model(result: _Result) -> str:
    return _file_name(*(result[key] for key in ("section", "model")))


def _write_page(
    file: Path, title: str, under: str, body: str, sections: list[str], section: str | None = None
) -> None:
    """title, under (the line below it) and body are html. section is the one that the page is of."""
    links = "".join(
        f'<a href="{_file_name(name)}"{" aria-current" if name == section else ""}>{escape(name)}</a>'
        for name in sections
    )
    tab = f"{title} · AKLR" if section else title
    file.write_text(
        _PAGE.substitute(tab=tab, sections=links, title=title, under=under, body=body, script=_SCRIPT)
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    args = parser.parse_args()
    results = [json.loads(file.read_text()) for file in args.results.rglob("result.json")]
    args.out.mkdir(parents=True)
    _write_site(results, args.out)


if __name__ == "__main__":
    main()
