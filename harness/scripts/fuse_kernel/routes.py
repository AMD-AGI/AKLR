"""Served routing, from what `serve_trace.sh --routes DIR` recorded (capture/fk_routes.py): per layer and rows, how
many distinct experts a call reads and how many rows its most loaded expert takes.

A MoE kernel's time at decode is the experts it reads: their count sets the bytes, and a contract's uniform
routing (validate's) reads far more of them than serving does (DeepSeek-V4.1 at 288 rows: 125 of 384 served, about
380 uniform). Price the experts on these counts, and drive a kernel search with these ids.

A run's first steps are not serving's: a wave of requests that started together decodes in step, its rows' tokens
alike, and reads fewer experts than the steady state the daily client reaches (DeepSeek-V4.1 at 288 rows: 87-119 a
layer while the first waves ran together, about 150 after; 96 requests mostly in the first, 121 on the mean, 480 the
daily count, 145). `steady` leaves out each process's calls before the steady state: a layer's k-th call at a row
count is that row count's k-th step, and the steps before the running median of the step's mean over the layers
first reaches STEADY of the later half's median are dropped. A run with too few steps after them says so: capture
again with the daily count of requests.

A hits file (`hits`) names where each count comes from: a width measured here, or one the run had to measure and did
not (`missing`): every daily concurrency's rows a step (`expected_widths`: the concurrency times a request's verify
rows) and every row an op's schema lists (MiniMax-M3.1's MoE half: 24-192, the widths vLLM's decode glue takes). A
missing width is captured, never filled in from its neighbours: the 12-12 run had none of c8's 64 rows and c16's 128
(the glue routed them inside itself), the chord from 16 rows to 336 read 40 and 54 experts there, and serving read
70-86 and 92-97.
"""

from __future__ import annotations

import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

STEADY = 0.95  # the running median's share of the later half's median from which the state is steady
WINDOW = 5  # steps a running median spans
FEW = 20  # steady steps fewer than this, or under a third of the run: the count is low, capture again


def load(directory: Path) -> dict[tuple[int, int], dict[int, list[tuple[int, int]]]]:
    """{(experts, rows): {layer: [(distinct, most loaded), ...]}} over every process's .routes file. A process
    numbers its layers by its first calls; tensor-parallel ranks route alike, so their calls add up."""
    out: dict[tuple[int, int], dict[int, list[tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))
    for path in sorted(Path(directory).glob("*.routes")):
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) != 6:
                continue
            layer, rows, _topk, experts, distinct, most = map(int, parts)
            out[experts, rows][layer].append((distinct, most))
    return out


def _per_process(directory: Path) -> dict[str, dict[tuple[int, int], dict[int, list[tuple[int, int]]]]]:
    """load()'s, kept apart by process: a process's calls at a layer and row count are in the order it ran them."""
    out: dict = {}
    for path in sorted(Path(directory).glob("*.routes")):
        mine: dict = defaultdict(lambda: defaultdict(list))
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) != 6:
                continue
            layer, rows, _topk, experts, distinct, most = map(int, parts)
            mine[experts, rows][layer].append((distinct, most))
        out[path.stem] = mine
    return out


def _start(series: list[float], share: float = STEADY, window: int = WINDOW) -> int:
    """The first step at `share` of the later half's median whose running median, from it on, is too."""
    if len(series) < 2 * window:
        return 0
    late = st.median(series[len(series) // 2 :])
    for k in range(len(series) - window + 1):
        if series[k] >= share * late and st.median(series[k : k + window]) >= share * late:
            return k
    return 0


def steady(directory: Path) -> tuple[dict, dict[tuple[int, int], dict]]:
    """load()'s with each process's calls before its steady state left out, and per (experts, rows) what was left
    out: {"ramp": steps dropped, "steps": steps kept, "ramp_mean": the dropped steps' distinct experts (mean over the
    layers), "steady_mean": the kept ones', "short": too few kept to trust}."""
    out: dict = defaultdict(lambda: defaultdict(list))
    notes: dict = {}
    for data in _per_process(directory).values():
        for key, layers in data.items():
            steps = max(len(v) for v in layers.values())
            series = []
            for k in range(steps):
                at = [v[k][0] for v in layers.values() if len(v) > k]
                series.append(st.mean(at))
            k0 = _start(series)
            for layer, v in layers.items():
                out[key][layer].extend(v[k0:])
            note = notes.setdefault(key, {"ramp": 0, "steps": 0, "ramp_sum": 0.0, "steady_sum": 0.0})
            note["ramp"] += k0
            note["steps"] += steps - k0
            note["ramp_sum"] += sum(series[:k0])
            note["steady_sum"] += sum(series[k0:])
    for note in notes.values():
        note["ramp_mean"] = note.pop("ramp_sum") / note["ramp"] if note["ramp"] else None
        note["steady_mean"] = note.pop("steady_sum") / note["steps"] if note["steps"] else None
        note["short"] = note["steps"] < FEW or note["steps"] < (note["steps"] + note["ramp"]) / 3
    return out, notes


def render_steady(notes: dict[tuple[int, int], dict], shown: set | None = None) -> str:
    lines = []
    for (experts, rows), n in sorted(notes.items()):
        if shown is not None and (experts, rows) not in shown:
            continue
        if n["ramp"]:
            lines.append(
                f"{experts} experts, {rows} rows: the first {n['ramp']} steps left out (the run's start, "
                f"{n['ramp_mean']:.1f} experts a layer), {n['steps']} steady ({n['steady_mean']:.1f})"
            )
        if n["short"]:
            lines.append(
                f"(!) {experts} experts, {rows} rows: {n['steps']} steady steps only: the count is low, capture again "
                "with the daily count of requests"
            )
    return "\n".join(lines)


def _p90(values: list[int]) -> float:
    values = sorted(values)
    return float(values[min(len(values) - 1, int(0.9 * len(values)))])


def summary(data, rows: set[int] | None = None, calls: int = 20) -> list[dict]:
    """One row per (experts, rows) with at least `calls` calls a layer (a padded graph size serves many steps; a
    prefill's odd row counts a few): the layers' median and 90th percentile of distinct experts, their mean over
    the layers, and the median rows of the most loaded expert."""
    out = []
    for (experts, n), layers in sorted(data.items()):
        if rows and n not in rows:
            continue
        kept = {layer: v for layer, v in layers.items() if len(v) >= calls}
        if not kept:
            continue
        medians = {layer: st.median(d for d, _ in v) for layer, v in kept.items()}
        out.append(
            {
                "experts": experts,
                "rows": n,
                "layers": len(kept),
                "calls": sum(len(v) for v in kept.values()),
                "distinct_mean": st.mean(medians.values()),
                "distinct_median": st.median(medians.values()),
                "distinct_range": (min(medians.values()), max(medians.values())),
                "distinct_p90_mean": st.mean(_p90([d for d, _ in v]) for v in kept.values()),
                "most_loaded_median": st.median(m for v in kept.values() for _, m in v),
                "per_layer": {
                    layer: {"median": medians[layer], "p90": _p90([d for d, _ in v]), "calls": len(v)}
                    for layer, v in sorted(kept.items())
                },
            }
        )
    return out


def render(rows: list[dict], per_layer: bool = False) -> str:
    if not rows:
        return (
            "no routing call recorded at these rows: a whole-layer kernel that routes inside itself calls no router "
            "(serve those rows without it), or the server ran no fk_routes (serve_trace.sh --routes DIR)"
        )
    lines = [
        "distinct experts a call, a layer's median, then the mean over the layers (their range), the layers' 90th "
        "percentile (mean), and the most loaded expert's rows (median):",
        "experts  rows  layers   calls  distinct     range     p90  most loaded",
    ]
    for r in rows:
        lo, hi = r["distinct_range"]
        lines.append(
            f"{r['experts']:7d} {r['rows']:5d} {r['layers']:7d} {r['calls']:7d} {r['distinct_mean']:9.1f} "
            f"{f'{lo:.0f}-{hi:.0f}':>9s} {r['distinct_p90_mean']:7.1f} {r['most_loaded_median']:12.0f}"
        )
        if per_layer:
            lines.append(
                "    "
                + " ".join(f"{layer}:{v['median']:.0f}/{v['p90']:.0f}" for layer, v in r["per_layer"].items())
            )
    return "\n".join(lines)


def rows_a_request(recipe: dict) -> int:
    """The rows a decoding request takes a step under a recipe: 1, or 1 + vLLM's num_speculative_tokens (the verify
    rows), or SGLang's --speculative-num-draft-tokens (the tokens a request verifies a step)."""
    command = [str(a) for a in recipe.get("launch", {}).get("command", [])]
    for i, a in enumerate(command):
        if a == "--speculative-config" and i + 1 < len(command):
            return 1 + int(json.loads(command[i + 1]).get("num_speculative_tokens", 0))
        if a.startswith("--speculative-config="):
            return 1 + int(json.loads(a.split("=", 1)[1]).get("num_speculative_tokens", 0))
        if a == "--speculative-num-draft-tokens" and i + 1 < len(command):
            return int(command[i + 1])
    return 1


def schema_rows(path: Path) -> tuple[int | None, set[int]]:
    """(the experts, the rows) a MoE schema's workloads list: its row axis is the one they vary that names tokens,
    rows, m or a batch (of a single workload, the axis that names them), its experts the axis that names experts (a constant of the schema's axes, or a workload's)."""
    data = json.loads(Path(path).read_text())
    workloads = [w.get("axes", {}) for w in data.get("workloads", [])]
    first = workloads[0] if workloads else {}
    varying = [a for a in first if len({str(w.get(a)) for w in workloads}) > 1] or list(first)
    axis = next((a for a in varying if re.search(r"token|rows|^m$|batch", a, re.I)), None)
    consts = {a: v.get("value") for a, v in (data.get("axes") or {}).items() if isinstance(v, dict)}
    named = {**consts, **{a: v for a, v in first.items() if a != axis}}
    experts = next(
        (int(v) for a, v in named.items() if v is not None and re.search(r"expert", a, re.I)), None
    )
    return experts, {int(w[axis]) for w in workloads if axis and axis in w}


def expected_widths(
    per_request: int, concurrencies: list[int], listed: set[int] = frozenset()
) -> dict[int, str]:
    """{rows: why a hits file must measure them}: each daily concurrency's decode rows, and every row listed."""
    out = {c * per_request: f"c{c} at {per_request} rows a request" for c in concurrencies}
    for rows in sorted(listed):
        out.setdefault(rows, "an op's listed width")
    return out


def hits(
    rows: list[dict],
    data,
    expected: dict[int, dict[int, str]],
    notes: dict | None = None,
    calls: int = 20,
    per_request: int = 1,
) -> dict:
    """{experts: {rows: entry}}: a width measured ({"experts": the layers' mean of a layer's median, "source":
    "measured", "calls", "layers"}) or one `expected` names that the run did not measure ({"source": "missing",
    "calls": a layer's most calls there, "why"}). A width whose steady steps are too few is missing too."""
    out: dict = {}
    short = {key for key, n in (notes or {}).items() if n.get("short")}
    for r in rows:
        if (r["experts"], r["rows"]) in short:
            continue
        out.setdefault(str(r["experts"]), {})[str(r["rows"])] = {
            "experts": round(r["distinct_mean"], 1),
            "source": "measured",
            "calls": r["calls"],
            "layers": r["layers"],
        }
    for experts, widths in expected.items():
        mine = out.setdefault(str(experts), {})
        for width, why in sorted(widths.items()):
            if str(width) in mine:
                continue
            seen = max((len(v) for v in data.get((experts, width), {}).values()), default=0)
            conc = (
                f"concurrency {width // per_request}"
                if width % per_request == 0
                else f"steps of {width} rows"
            )
            mine[str(width)] = {
                "source": "missing",
                "calls": seen,
                "why": (
                    f"{why}: {seen} calls a layer"
                    + (" (too few steady steps)" if (experts, width) in short else f", under {calls}")
                    + f"; capture it: serve_trace.sh --routes at {conc}"
                    + (", --glue-off 1 where a decode glue routes inside itself" if seen <= 1 else "")
                ),
            }
    return out


def missing(found: dict) -> list[str]:
    """The missing widths of a hits file, a line each."""
    return [
        f"(!) {rows} rows, {experts} experts: missing: {entry['why']}"
        for experts, widths in sorted(found.items(), key=lambda kv: int(kv[0]))
        for rows, entry in sorted(widths.items(), key=lambda kv: int(kv[0]))
        if isinstance(entry, dict) and entry.get("source") == "missing"
    ]


def measured(widths: dict) -> dict[int, float]:
    """{rows: experts} of one expert count's hits entries that were measured: a bare number (a file from before the
    entries named their source, which held measured widths alone) or a "measured" entry; a missing width is none."""
    out = {}
    for rows, entry in (widths or {}).items():
        if isinstance(entry, (int, float)):
            out[int(rows)] = float(entry)
        elif (
            isinstance(entry, dict) and entry.get("source") == "measured" and entry.get("experts") is not None
        ):
            out[int(rows)] = float(entry["experts"])
    return out


def table(found: dict, experts: int, rows: set[int]) -> tuple[dict[int, int], list[int]]:
    """A contract's served-experts table for `rows` (a schema's listed widths): {rows: the measured count, rounded},
    and the rows with no measured count (missing, or never seen), which a table may not fill in."""
    counts = measured(found.get(str(experts), {}))
    return {r: round(counts[r]) for r in sorted(rows) if r in counts}, sorted(
        r for r in rows if r not in counts
    )
