#!/usr/bin/env python3
"""pair_report.py OUT [--control LEVELS] [--prefill-side]: pair.sh's report of a change's on/off pair.

Per level, off and on: the daily e2e's output throughput, the median ITL (a decode step), the median TPOT and the
TTFT, and the change in each. The decode rate (1/ITL) is what the kernels of a decode step move; throughput adds the
prefills and the client's waits, which move it several points between two servers with nothing changed (100 requests
at 8). What does not count is said beside each number:

- a gain within the pair's drift: the control levels' move (--control: levels the change should not touch) or, with
  --repeat 2, the move between the two off arms; a control level whose throughput one arm's slow prefill moved, its
  decode rate still, gives its decode rate's move (DeepSeek-V4.1-Flash's INT8 pair: c8 13.7% apart in throughput,
  0.1% in decode rate, one off pass's p99 TTFT 6.2 s against 1.2);
- a throughput gain over 2 points above the decode rate's, or a TTFT down 5 points more than the decode rate is up:
  in the prefills, and under a synthetic acceptance (drafts accepted unverified land a wave's prefills together) it
  grows: it counts only as the real acceptance arms show it;
- an accuracy change beyond the two scores' 95% interval;
- an acceptance-length difference within the arms' own spread: accuracy.sh's al runs (real prompts, a fixed seed a
  request, two an arm) count as a difference only where the arms' means are further apart than the larger arm's
  spread between its runs, and than --al-min-spread (1.5%: two phases of one server read almost alike, and an
  acceptance length moves 1-2% between restarts of a server, MiniMax-M3.1), and every on run sits on one side of
  every off run (said with its direction and size); the gate is one-sided: it fails only an on arm lower so, and
  passes one higher or within the spread, its difference said as it is (an on arm at 3.272 and 3.266 against 3.233
  and 3.248 off: +0.9%, beyond spreads of 0.2% and 0.5% but within 1.5%, no distinguishable difference);
- throughput that the medians (ITL, TPOT, TTFT) do not follow: the tails moved it (a pass's p99 TTFT shown), and a
  pass whose p99 TTFT is SLOW_PREFILL times the other arm's, the medians alike, held a slow prefill, a first JIT build the warm-up missed
  (image AITER at 8 requests: p99 13.8 s against 6.3, 10% of throughput with every median within 1%);
- an arm whose server stalled while it was timed (`stalls`: after it was ready, a stats interval with requests running
  and nothing prefilled or generated, or vLLM's "no shared memory broadcast block in 60 seconds", a worker hung or
  building): no number of it counts. DeepSeek-V4.1-Flash at 48 requests, a prefill batch of a size none before held:
  100 s with 48 requests running and nothing generated, throughput 1841 against 3074 with every median within 1%.
  Rerun the pair, both arms in their order (pair.sh does once by itself: `--stalled` names the arms).

The medians come first: they are the steps; throughput adds the prefills and the client's tails.

--prefill-side prints yes or no (pair.sh decides on the real-acceptance arms with it).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "accuracy"))

import summary  # noqa: E402

PREFILL_POINTS = 0.02  # throughput over the decode rate by this much: the gain is in the prefills
TTFT_POINTS = 0.05  # ... or the time to the first token down this much more than the decode rate is up
METRICS = (
    "output_throughput",
    "median_itl_ms",
    "median_tpot_ms",
    "mean_ttft_ms",
    "median_ttft_ms",
    "p99_ttft_ms",
)
# a pass's p99 TTFT this many times the other arm's, the median TTFTs alike: a slow prefill, a JIT build the warm-up
# missed
SLOW_PREFILL = 2.0
STILL = 0.015  # a median that moved no more than this did not move (two arms of one recipe: 0.7-1.0% apart)
# The least spread an acceptance length's difference has to pass (--al-min-spread). accuracy.sh's al runs are two
# phases of one server, greedy with a fixed seed a request: they read almost alike, and their spread near 0 is not
# the arm's. A server started again moves it 1-2% (MiniMax-M3.1: the MoE's arms, each served twice, 0.2-0.5% apart
# within an arm; the draft attention's two pairs of served arms 1.5-3.4%).
AL_MIN_SPREAD = 0.015
AL_MIN_SPREAD_WHY = "an acceptance length moves 1-2% between restarts of a server (MiniMax-M3.1)"


def level_numbers(arm: Path) -> dict[int, dict]:
    """{concurrency: the client's numbers} of one arm (serve_trace's c<C>_plain.json)."""
    out = {}
    for f in sorted(arm.glob("c*_plain.json")):
        try:
            c = int(f.name[1:].split("_")[0])
            data = json.loads(f.read_text())
        except (ValueError, OSError):
            continue
        out[c] = {m: float(data[m]) for m in METRICS if isinstance(data.get(m), (int, float))}
    return out


_ANSI = re.compile(r"\x1b\[[0-9;]*m")
# a kernel compiled while a pass is timed: vLLM's jit_monitor ("JIT compilation during inference"), aiter's AOT build
_JIT = re.compile(r"jit_monitor|JIT compilation during inference|AOT built")
_JIT_STAMP = re.compile(r"\b(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)\b")
_STAMP = re.compile(r"(\d\d-\d\d \d\d:\d\d:\d\d)")
# vLLM's stats line in either frontend: the Rust one's "Avg prompt tput: 0.0 toks/s, ... Reqs Running: 48" and the
# Python one's "Avg prompt throughput: 0.0 tokens/s, ... Running: 48 reqs" (vLLM 0.35, MiniMax-M3.1's recipe)
_IDLE = re.compile(
    r"Avg prompt (?:tput|throughput): 0\.0 (?:toks|tokens)/s, "
    r"Avg generation (?:tput|throughput): 0\.0 (?:toks|tokens)/s, (?:Reqs )?Running: (\d+)"
)


def stalls(arm: Path) -> list[str]:
    """When an arm's server stalled after it was ready, its timed passes among them: a stats interval with requests
    running and nothing prefilled or generated, or vLLM's notice that the workers took no broadcast for a minute."""
    log = arm / "server.log"
    if not log.is_file():
        return []
    out, ready = [], False
    for line in log.read_text(errors="replace").splitlines():
        line = _ANSI.sub("", line)
        if not ready:
            ready = "ready to accept requests" in line or "Application startup complete" in line
            continue
        stamp = _STAMP.search(line)
        when = stamp.group(1) if stamp else "?"
        idle = _IDLE.search(line)
        if idle and int(idle.group(1)) > 0:
            out.append(
                f"{when}: {idle.group(1)} requests running, nothing prefilled or generated in the interval"
            )
        elif "No available shared memory broadcast block" in line:
            out.append(f"{when}: no broadcast block taken in 60 s (a worker hung or building)")
    return out


def _pass_windows(arm: Path) -> tuple[dict[int, tuple[float, float]], set[int]]:
    """({C: (start, end) of the arm's level-C timed pass}, the levels whose pass json does not give them)."""
    windows, unread = {}, set()
    for f in arm.glob("c*_plain.json"):
        try:
            c = int(f.name[1:].split("_")[0])
        except ValueError:
            continue
        try:
            d = json.loads(f.read_text())
            windows[c] = (float(d["benchmark_start_time_unix"]), float(d["benchmark_end_time_unix"]))
        except (ValueError, KeyError, TypeError, OSError):
            unread.add(c)
    return windows, unread


def jit_unread(arm: Path) -> set[int]:
    """The levels of an arm whose compile check cannot be made: its pass json lacks benchmark_start/end_time_unix
    (a client that does not write them), or the arm has no server.log. Such a level is not "no compile in its window";
    the reports say it was not checked."""
    windows, unread = _pass_windows(arm)
    return unread | (set(windows) if not (arm / "server.log").is_file() else set())


def jit_in_windows(arm: Path) -> dict[int, list[str]]:
    """{C: the arm's server-log lines of a kernel compiled inside level C's timed pass}. A compile there holds that
    arm's pass (a milestone's c8, run alone three times, each with one compile in an arm's window: its gain +24.9%,
    +17.8%, +17.0% against a clean +20.1%): the level's pair is not read. The log's stamps are the
    server's clock (UTC on a pod and a node), read against the pass's benchmark_start/end_time_unix; a level whose
    window the json does not give is absent here (``jit_unread`` names it)."""
    log = arm / "server.log"
    windows, _ = _pass_windows(arm)
    out = {c: [] for c in windows}
    if not log.is_file() or not windows:
        return out
    year = datetime.datetime.fromtimestamp(min(a for a, _ in windows.values()), datetime.timezone.utc).year
    for line in log.read_text(errors="replace").splitlines():
        if not _JIT.search(line) or not (m := _JIT_STAMP.search(line)):
            continue
        t = datetime.datetime(year, *map(int, m.groups()), tzinfo=datetime.timezone.utc).timestamp()
        for c, (a, b) in windows.items():
            if a <= t <= b:
                out[c].append(line.strip())
    return out


def stalled_arms(out: Path) -> list[str]:
    """The timed arms (off, on and their repeats, real_off, real_on) whose server stalled while timed."""
    names = [
        p.name for p in sorted(out.iterdir()) if p.is_dir() and re.fullmatch(r"(real_)?(off|on)\d*", p.name)
    ]
    return [name for name in names if stalls(out / name)]


def deltas(off: dict, on: dict) -> dict:
    """The on arm against the off: throughput and decode rate as gains, the latencies as changes."""
    d = {}
    if off.get("output_throughput") and on.get("output_throughput"):
        d["throughput"] = on["output_throughput"] / off["output_throughput"] - 1
    if off.get("median_itl_ms") and on.get("median_itl_ms"):
        d["decode"] = off["median_itl_ms"] / on["median_itl_ms"] - 1
    for m in ("median_tpot_ms", "mean_ttft_ms", "median_ttft_ms"):
        if off.get(m) and on.get(m):
            d[m] = on[m] / off[m] - 1
    return d


# A PR's e2e gain (the user's rule, 12-13): one level past this against the off arm, in throughput, a step's time
# or the TTFT, in every pass of the pair (--repeat 2: the repeat holds it); no average over the levels asked
PR_GAIN = 0.02
_GATE = (
    ("throughput", "throughput", 1),
    ("a step (median ITL)", "decode", 1),
    ("TTFT (median)", "median_ttft_ms", -1),
)


def pr_gate(out: Path, stalled: list[str]) -> list[str]:
    """The levels and measures past PR_GAIN in every clean pass, each with its passes' changes; [] when none is, or
    when fewer than two passes ran clean (`gate_lines` says which)."""
    timed = [x for x in passes(out) if f"off{x}" not in stalled and f"on{x}" not in stalled]
    if len(timed) < 2:
        return []
    arms = [(level_numbers(out / f"off{x}"), level_numbers(out / f"on{x}")) for x in timed]
    found = []
    for c in sorted(set.intersection(*(set(a) & set(b) for a, b in arms))):
        for label, key, sign in _GATE:
            moves = [sign * deltas(a[c], b[c]).get(key, 0.0) for a, b in arms]
            if all(m > PR_GAIN for m in moves):
                found.append(f"c{c} {label} " + " / ".join(f"{100 * m:+.1f}%" for m in moves))
    return found


def gate_lines(out: Path, stalled: list[str]) -> list[str]:
    clean = [x for x in passes(out) if f"off{x}" not in stalled and f"on{x}" not in stalled]
    head = f"## PR gate: a level past {100 * PR_GAIN:.0f}% against off in every pass (throughput, a step or TTFT)"
    if len(clean) < 2:
        return [
            "",
            head,
            "",
            f"not judged: {len(clean)} clean pass(es); the repeat (--repeat 2) holds a gain",
        ]
    found = pr_gate(out, stalled)
    return ["", head, "", ("pass: " + "; ".join(found)) if found else "fail: no level past it in every pass"]


def drift(out: Path, pairs: dict, control: list[int]) -> tuple[float, str]:
    """The pair's noise in throughput: the off arms' move (--repeat 2), else the control levels' largest."""
    first, second = level_numbers(out / "off"), level_numbers(out / "off2")
    moves = [abs(deltas(first[c], second[c]).get("throughput", 0.0)) for c in first if c in second]
    if moves:
        return max(moves), "the two off arms apart"
    off, on = level_numbers(out / "off"), level_numbers(out / "on")
    moves, slow = [], []
    for c in control:
        if c not in pairs:
            continue
        if slow_prefill_arm(off[c], on[c]) and abs(pairs[c].get("decode", 0.0)) <= STILL:
            # one arm's slow prefill moved the control's throughput, not the pair's drift: its decode rate's move
            moves.append(abs(pairs[c].get("decode", 0.0)))
            low, high = sorted((off[c]["p99_ttft_ms"], on[c]["p99_ttft_ms"]))
            slow.append(
                f"c{c}'s throughput held a slow prefill in {slow_prefill_arm(off[c], on[c])} (p99 TTFT off / on "
                f"{off[c]['p99_ttft_ms'] / 1e3:.1f} / {on[c]['p99_ttft_ms'] / 1e3:.1f} s, {high / low:.1f}x): "
                "its decode rate's move"
            )
        else:
            moves.append(abs(pairs[c].get("throughput", 0.0)))
    if moves:
        how = f"the control levels' move ({', '.join(f'c{c}' for c in control)})"
        return max(moves), how + (f"; {'; '.join(slow)}" if slow else "")
    return 0.0, "no control level and one pair: a single pair's difference is not a finding by itself"


def slow_prefill_arm(off: dict, on: dict) -> str:
    """The arm whose pass held a slow prefill (its p99 TTFT SLOW_PREFILL times the other arm's), if one did."""
    for arm, mine, other in (("off", off, on), ("on", on, off)):
        if mine.get("p99_ttft_ms", 0.0) >= SLOW_PREFILL * max(other.get("p99_ttft_ms", 0.0), 1e-9):
            return arm
    return ""


def _in_prefills(d: dict) -> bool:
    if (
        d.get("throughput", 0.0) < 0
    ):  # a loss: in the prefills where throughput fell more than the decode rate did
        return _in_prefills({k: -v for k, v in d.items()})
    decode = d.get("decode", 0.0)
    return (
        d.get("throughput", 0.0) - decode > PREFILL_POINTS
        or -d.get("mean_ttft_ms", 0.0) - decode > TTFT_POINTS
    )


def prefill_side(pairs: dict, control: list[int]) -> bool:
    return any(_in_prefills(d) for c, d in pairs.items() if c not in control)


def accuracy_lines(out: Path) -> list[str]:
    runs = {
        arm: summary.summarize(str(out / arm))
        for arm in ("acc_off", "acc_on")
        if (out / arm / "acc").is_dir()
    }
    if not runs:
        return []
    lines = [
        "",
        "## Accuracy (synthetic acceptance removed)",
        "",
        "| eval | off | on | change | 95% interval of the change | acceptance length off / on |",
        "|---|---|---|---|---|---|",
    ]
    off, on = runs.get("acc_off", {}).get("phases", {}), runs.get("acc_on", {}).get("phases", {})
    for name, (v_off, n_off, *_) in ((off.get("gsm") or {}).get("scores") or {}).items():
        v_on, n_on, *_ = ((on.get("gsm") or {}).get("scores") or {}).get(name, (None, 0))
        if v_on is None:
            continue
        half = 1.96 * math.sqrt(v_off * (1 - v_off) / max(n_off, 1) + v_on * (1 - v_on) / max(n_on, 1))
        mark = "" if abs(v_on - v_off) <= half else " (!) beyond the interval"
        al = f"{(off['gsm'].get('al') or 0):.2f} / {(on['gsm'].get('al') or 0):.2f}"
        lines.append(
            f"| {name} | {v_off:.4f} | {v_on:.4f} | {v_on - v_off:+.4f}{mark} | +-{half:.4f} | {al} |"
        )
    if off.get("niah") or on.get("niah"):

        def mean(
            phase,
        ):  # niah_eval's first line: "Score: <task> <score> ... mean <score> | prompts <n>, ..."
            text = (phase or {}).get("niah") or ""
            found, prompts = re.search(r"mean ([0-9.]+)", text), re.search(r"prompts (\d+)", text)
            return (float(found[1]), int(prompts[1]) if prompts else 0) if found else (None, 0)

        (m_off, n_off), (m_on, n_on) = mean(off.get("niah")), mean(on.get("niah"))
        change = interval = ""
        if m_off is not None and m_on is not None and n_off and n_on:
            # the tasks are alike in size: their mean is the share of the prompts found, a proportion over them all
            # (MiniMax-M3.1-Flash's draft attention: 84.0 -> 81.3 over 450 prompts an arm, within +-4.9)
            p_off, p_on = m_off / 100, m_on / 100
            half = 100 * 1.96 * math.sqrt(p_off * (1 - p_off) / n_off + p_on * (1 - p_on) / n_on)
            mark = "" if abs(m_on - m_off) <= half else " (!) beyond the interval"
            change, interval = f"{m_on - m_off:+.1f}{mark}", f"+-{half:.1f}"
        shown = [f"{m:.1f}" if m is not None else "-" for m in (m_off, m_on)]
        lines.append(f"| NIAH 8K (mean of its tasks) | {shown[0]} | {shown[1]} | {change} | {interval} | |")
    for arm in (
        runs
    ):  # the served model answers rightly too: a wrong answer in accuracy.sh's sanity phase fails the arm
        said = summary.sanity(str(out / arm / "acc"))
        if said and said[0] != "PASS":
            lines += [
                "",
                f"(!) {arm}: sanity {said[0]} {said[1]}/{said[2]}: its accuracy numbers are not read",
            ]
            lines += [f"- {wrong}" for wrong in said[3][:6]]
    return lines


def al_verdict(off: list[float], on: list[float], min_spread: float = AL_MIN_SPREAD) -> dict:
    """Two layers over each arm's al runs. The difference: the means apart (on over off) by more than
    max(the larger arm's own spread, its runs' max - min over their mean; min_spread), and every on run on one side
    of every off run. The gate, one-sided: "fail" only where there is a difference and on is lower; "pass"
    otherwise; None with fewer than two runs an arm (no spread to read a difference against)."""
    v: dict = {"off": off, "on": on, "min_spread": min_spread}
    if len(off) < 2 or len(on) < 2:
        return v | {"difference": None, "gate": None}
    m_off, m_on = sum(off) / len(off), sum(on) / len(on)
    spread = {arm: (max(r) - min(r)) / (sum(r) / len(r)) for arm, r in (("off", off), ("on", on))}
    change = m_on / m_off - 1
    one_side = min(on) > max(off) or max(on) < min(off)
    threshold = max(*spread.values(), min_spread)
    difference = abs(change) > threshold and one_side
    v |= {"mean_off": m_off, "mean_on": m_on, "spread": spread, "change": change, "one_side": one_side}
    v |= {"threshold": threshold}
    return v | {"difference": difference, "gate": "fail" if difference and change < 0 else "pass"}


def acceptance_lines(out: Path, min_spread: float = AL_MIN_SPREAD) -> list[str]:
    """The acceptance length of the accuracy arms' al runs: each arm's runs, mean and spread, the difference and the
    gate (al_verdict, with its floor min_spread)."""
    runs = {}
    for arm in ("acc_off", "acc_on"):
        phases = summary.summarize(str(out / arm)).get("phases", {}) if (out / arm / "acc").is_dir() else {}
        runs[arm] = [p["al"] for name, p in phases.items() if re.fullmatch(r"al\d+", name) and p.get("al")]
    if not any(runs.values()):
        return []
    v = al_verdict(runs["acc_off"], runs["acc_on"], min_spread)
    lines = [
        "",
        "## Acceptance length (accuracy.sh's al runs: real prompts, a fixed seed a request, drafts verified)",
        "",
        "| arm | runs | mean | spread between its runs |",
        "|---|---|---|---|",
    ]
    for arm, values in (("off", v["off"]), ("on", v["on"])):
        mean = sum(values) / len(values) if values else None
        spread = f"{100 * (max(values) - min(values)) / mean:.1f}%" if len(values) > 1 else "-"
        lines.append(
            f"| {arm} | {', '.join(f'{x:.3f}' for x in values) or '-'} | "
            f"{f'{mean:.3f}' if mean else '-'} | {spread} |"
        )
    lines.append("")
    if v["difference"] is None:
        lines += [
            f"difference: not judged: {len(v['off'])} run(s) off, {len(v['on'])} on; an arm's spread needs two "
            "(pair.sh --al-runs 2)",
            "",
            "acceptance-length gate: not judged",
        ]
        return lines
    change, wide = v["change"], max(v["spread"].values())
    way = "higher" if change > 0 else "lower"
    spreads = f"off {100 * v['spread']['off']:.1f}%, on {100 * v['spread']['on']:.1f}%"
    floor = f"the floor of {100 * min_spread:.1f}% (--al-min-spread: {AL_MIN_SPREAD_WHY})"
    if v["difference"]:
        side = "above" if change > 0 else "below"
        lines.append(
            f"difference: on {way} by {100 * abs(change):.1f}%, every on run {side} every off run, beyond the arms' "
            f"spread between their runs ({spreads}) and {floor}"
        )
    else:
        if abs(change) <= wide:
            why = f"within the larger arm's spread between its runs ({spreads})"
        elif abs(change) <= min_spread:
            why = f"beyond the arms' spread between their runs ({spreads}) but within {floor}"
        else:
            why = f"the runs interleave ({spreads})"
        lines.append(f"difference: none distinguishable: on {100 * change:+.1f}%, {why}")
    lines.append("")
    if v["gate"] == "fail":
        lines.append(
            f"acceptance-length gate: FAIL: on is worse, {100 * abs(change):.1f}% lower in every run"
        )
    elif v["difference"]:
        lines.append(f"acceptance-length gate: pass (on {way}: the difference said above, not a failure)")
    else:
        lines.append("acceptance-length gate: pass (no distinguishable difference)")
    return lines


def passes(out: Path) -> list[str]:
    """The suffixes of the timed passes with both arms (--repeat N: "", "2", ...)."""
    found = {m.group(1) for p in out.iterdir() if p.is_dir() and (m := re.fullmatch(r"off(\d+)", p.name))}
    return (
        [""] + sorted((n for n in found if (out / f"on{n}").is_dir()), key=int)
        if (out / "on").is_dir()
        else []
    )


def pass_lines(out: Path, sfx: str, control: list[int], noise: float, stalled: list[str]) -> list[str]:
    """One timed pass's table: each level off against on, and what does not count beside each."""
    off_name, on_name = f"off{sfx}", f"on{sfx}"
    off, on = level_numbers(out / off_name), level_numbers(out / on_name)
    lines = [
        "| level | decode rate (1/ITL, median) | TPOT (median) | TTFT (median) | throughput off -> on | p99 TTFT off / on s | counts? |",
        "|---|---|---|---|---|---|---|",
    ]
    jit = {name: jit_in_windows(out / name) for name in (off_name, on_name)}
    unread = {name: jit_unread(out / name) for name in (off_name, on_name)}
    for c in sorted(off):
        if c not in on:
            continue
        d = deltas(off[c], on[c])
        why = [
            f"{name} stalled while timed: does not count" for name in (off_name, on_name) if name in stalled
        ]
        why += [
            f"a kernel compiled in {name}'s timed window ({len(jit[name][c])}x): does not count, rerun that level "
            "alone (a single level is primed)"
            for name in (off_name, on_name)
            if jit[name].get(c)
        ]
        why += [
            f"{name}'s timed window is not known (no benchmark_start/end_time_unix in its pass json, or no "
            "server.log): compiles in it were not checked"
            for name in (off_name, on_name)
            if c in unread[name]
        ]
        if c in control:
            why.append("a control level")
        elif abs(d.get("throughput", 0.0)) <= noise:
            why.append("within the drift")
        if c not in control and _in_prefills(d):
            why.append("in the prefills: the real acceptance arms decide")
        medians = (d.get("decode", 0.0), -d.get("median_tpot_ms", 0.0), -d.get("median_ttft_ms", 0.0))
        if abs(d.get("throughput", 0.0)) > 0.02 and all(abs(m) <= STILL for m in medians):
            why.append("throughput moved by the tails: the medians did not move")
        if abs(d.get("median_ttft_ms", 0.0)) <= 0.1:
            for arm, mine, other in ((off_name, off[c], on[c]), (on_name, on[c], off[c])):
                if mine.get("p99_ttft_ms", 0.0) >= SLOW_PREFILL * max(other.get("p99_ttft_ms", 0.0), 1e-9):
                    ratio = mine["p99_ttft_ms"] / other["p99_ttft_ms"]
                    why.append(
                        f"a slow prefill in {arm}'s pass (p99 TTFT {ratio:.1f}x the other arm's, the medians alike): "
                        "a JIT build the warm-up missed? warm it up and rerun"
                    )
        p99 = f"{off[c].get('p99_ttft_ms', 0) / 1e3:.1f} / {on[c].get('p99_ttft_ms', 0) / 1e3:.1f}"
        lines.append(
            f"| c{c} | {100 * d.get('decode', 0):+.1f}% | {100 * d.get('median_tpot_ms', 0):+.1f}% | "
            f"{100 * d.get('median_ttft_ms', 0):+.1f}% | {off[c].get('output_throughput', 0):.0f} -> "
            f"{on[c].get('output_throughput', 0):.0f} ({100 * d.get('throughput', 0):+.1f}%) | {p99} | "
            f"{'; '.join(why) or 'yes'} |"
        )
    return lines


def report(out: Path, control: list[int], al_min_spread: float = AL_MIN_SPREAD) -> str:
    off, on = level_numbers(out / "off"), level_numbers(out / "on")
    pairs = {c: deltas(off[c], on[c]) for c in sorted(off) if c in on}
    noise, how = drift(out, pairs, control)
    lines = [
        f"# The pair in {out}",
        "",
        f"rerun: `{(out / 'command.txt').read_text().strip() if (out / 'command.txt').is_file() else '-'}`",
        "",
        f"drift: {100 * noise:.1f}% of throughput ({how}); a gain within it is no finding",
        "",
    ]
    stalled = stalled_arms(out)
    if stalled:
        lines += [
            "## Stalled while timed: no number of these arms counts; rerun the pair, both arms in order",
            "",
        ]
        for name in stalled:
            found = stalls(out / name)
            lines.append(
                f"- {name}: {found[0]}" + (f" (and {len(found) - 1} more)" if len(found) > 1 else "")
            )
        lines.append("")
    # every pass of --repeat: a stall or a slow prefill in one leaves the other's numbers, and the two agree or not
    timed = passes(out)
    for k, sfx in enumerate(timed):
        if len(timed) > 1:
            lines += [f"## Pass {k + 1} (off{sfx} -> on{sfx})", ""]
        lines += pass_lines(out, sfx, control, noise, stalled)
        lines.append("")
    if len(timed) > 1:
        arms = [(level_numbers(out / f"off{x}"), level_numbers(out / f"on{x}")) for x in timed]
        moves = [
            f"c{c} "
            + " / ".join(
                f"{100 * deltas(a[c], b[c]).get('throughput', 0):+.1f}%" for a, b in arms if c in a and c in b
            )
            for c in sorted(pairs)
        ]
        lines += [f"throughput off -> on, pass by pass: {', '.join(moves)}", ""]
    if timed:
        lines.pop()
        lines += gate_lines(out, stalled)
    real_off, real_on = level_numbers(out / "real_off"), level_numbers(out / "real_on")
    if real_off and real_on:
        lines += ["", "## Real acceptance (drafts verified)", ""]
        if {"real_off", "real_on"} & set(stalled):
            lines += ["a real acceptance arm stalled while timed: these do not count", ""]
        lines += ["| level | throughput off -> on | decode rate | mean TTFT |", "|---|---|---|---|"]
        for c in sorted(real_off):
            if c in real_on:
                d = deltas(real_off[c], real_on[c])
                lines.append(
                    f"| c{c} | {real_off[c].get('output_throughput', 0):.0f} -> "
                    f"{real_on[c].get('output_throughput', 0):.0f} ({100 * d.get('throughput', 0):+.1f}%) | "
                    f"{100 * d.get('decode', 0):+.1f}% | {100 * d.get('mean_ttft_ms', 0):+.1f}% |"
                )
    lines += accuracy_lines(out)
    lines += acceptance_lines(out, al_min_spread)
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--control", default="", help="levels the change should not move, comma-separated")
    p.add_argument(
        "--prefill-side", action="store_true", help="print yes or no: does the gain sit in the prefills"
    )
    p.add_argument(
        "--stalled", action="store_true", help="print the timed arms whose server stalled while timed"
    )
    p.add_argument(
        "--al-min-spread",
        type=float,
        default=AL_MIN_SPREAD,
        help=f"the least spread an acceptance length's difference has to pass, a fraction ({AL_MIN_SPREAD}: "
        f"{AL_MIN_SPREAD_WHY.replace('%', '%%')}; the al runs are two phases of one server, which read almost alike)",
    )
    a = p.parse_args(argv)
    control = [int(c) for c in a.control.split(",") if c]
    if a.stalled:
        print("\n".join(stalled_arms(a.out)))
        return 0
    if a.prefill_side:
        off, on = level_numbers(a.out / "off"), level_numbers(a.out / "on")
        print("yes" if prefill_side({c: deltas(off[c], on[c]) for c in off if c in on}, control) else "no")
        return 0
    print(report(a.out, control, a.al_min_spread))
    return 0


if __name__ == "__main__":
    sys.exit(main())
