"""A milestone's pair read in one go: the levels both ways, each arm's decode share of its wall, the ops served by
level against the ops the tree registers, and the priced estimate beside what was measured.

  fuse_kernel milestone --pair DIR [--measured DIR] [--expect C=LO:HI,...] [--rows-per-request 8,7] [--out FILE]

DIR is pair.sh's output (off/ and on/ with each level's c<C>_plain.json and the server's log; acc_off/ and acc_on/
where the pair ran its accuracy). For each level: throughput off and on and the gain, the step (median ITL), TTFT
and TPOT both ways, and the levels' mean gain. Each arm's decode share of its wall (price.served_share: output
tokens a second x the step / (concurrency x the acceptance length the server logged)): the factor a decode-step
saving is weighed by at that level, read from the arm it is about. The ops served: every `[aklr op]` line of the on
arm's server log by contract and rows, a row count named for the level whose requests make it (`--rows-per-request`:
a DSpark verify's 8 rows a request and its draft's 7), the ops the tree registers (its measured copies' contracts,
--measured) each with the levels it served at, and (!) for one served at none. --expect LO:HI per level (points of
throughput gain, the pricing's estimate): each level's measured gain beside it, (!) where it is more than 3 points
outside. The accuracy as pair_report gives it.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from . import pair_report, price

_OP = re.compile(r"\[aklr op\].*?contract=(\S+).*?point=(\S+).*?result=(\w+)(?:.*?reason=(\w+))?")
_ROWS = re.compile(r"(?:^|,)(?:n_tokens|batch|m|num_tokens)=(\d+)")
_REQS = re.compile(
    r"(?:^|,)n_reqs=(\d+)"
)  # a point by requests (DSpark's sampling): a level's at its concurrency
OFF_BY = 3.0  # points a level's measured gain may sit outside its estimate before it is named


def levels(pair: Path) -> dict[int, dict]:
    """{C: {"off": numbers, "on": numbers, "gain": deltas}} of the pair's timed arms."""
    off, on = pair_report.level_numbers(pair / "off"), pair_report.level_numbers(pair / "on")
    return {
        c: {"off": off[c], "on": on[c], "gain": pair_report.deltas(off[c], on[c])}
        for c in sorted(off.keys() & on.keys())
    }


def shares(pair: Path, arm: str, numbers: dict[int, dict]) -> dict[int, tuple[float, str]]:
    """{C: (decode share of the arm's wall at C, how)} from its plain passes and its server's acceptance length."""
    out = {}
    log = pair / arm / "server.log"
    for c in numbers:
        result = pair / arm / f"c{c}_plain.json"
        step = numbers[c].get("median_itl_ms")
        if result.is_file() and step:
            out[c] = price.served_share(result, c, step, log if log.is_file() else None)
    return out


def served(log: Path) -> dict[str, dict[int | str, set]]:
    """{contract: {rows, or "n_reqs=N" for a point by requests: {results}}} of a server log's [aklr op] lines (a
    point's first call a process)."""
    found: dict[str, dict[int | str, set]] = defaultdict(lambda: defaultdict(set))
    if not log.is_file():
        return {}
    for line in log.read_text(errors="replace").splitlines():
        m = _OP.search(line)
        if not m:
            continue
        rows, reqs = _ROWS.search(m[2]), _REQS.search(m[2])
        key = int(rows[1]) if rows else f"n_reqs={reqs[1]}" if reqs else None
        if key is not None:
            found[m[1]][key].add(m[3] if m[3] == "served" else f"{m[3]}:{m[4] or '-'}")
    return {k: dict(v) for k, v in found.items()}


def registered(measured: Path | None) -> set[str]:
    """The contracts a tree's measured copies are for: the ops the milestone means to serve."""
    if measured is None:
        return set()
    out = set()
    for f in measured.rglob("*.json"):
        try:
            out.add(json.loads(f.read_text())["contract_id"])
        except (ValueError, KeyError, OSError):
            continue
    return out


def by_level(
    ops: dict[str, dict[int | str, set]], concurrencies: list[int], per_request: list[int]
) -> dict[str, dict]:
    """{contract: {"served": [levels], "declined": {level: reasons}, "other": [rows]}}: a row count is a level's
    where it is the level's requests times one of `per_request`; the rows served at no level's count are "other" (a
    prefill's or a mixed step's tokens, a capture's size): an op served only there (a prefill all-reduce) is served."""
    rows_of: dict[int | str, int] = {c * r: c for c in concurrencies for r in per_request}
    rows_of |= {f"n_reqs={c}": c for c in concurrencies}
    out = {}
    for contract, rows in ops.items():
        at, declined, other = set(), defaultdict(set), set()
        for n, results in rows.items():
            c = rows_of.get(n)
            if c is None:
                if "served" in results:
                    other.add(n)
                continue
            if "served" in results:
                at.add(c)
            else:
                declined[c] |= results
        out[contract] = {
            "served": sorted(at),
            "declined": {c: sorted(v) for c, v in declined.items() if c not in at},
            "other": sorted(other, key=lambda n: (isinstance(n, str), int(str(n).rpartition("=")[2]))),
        }
    return out


def parse_expect(text: str) -> dict[int, tuple[float, float]]:
    out = {}
    for part in filter(None, text.split(",")):
        c, rng = part.split("=")
        lo, _, hi = rng.partition(":")
        out[int(c.lstrip("c"))] = (float(lo), float(hi or lo))
    return out


def _jit_cell(jit: dict[str, dict[int, list[str]]], c: int, unread: dict[str, set[int]]) -> str:
    n = [len(jit[arm].get(c, [])) for arm in ("off", "on")]
    shown = ["not checked" if c in unread[arm] else str(k) for arm, k in zip(("off", "on"), n)]
    return f"{'(!) ' if any(n) else ''}{shown[0]} / {shown[1]}"


def _both(off: dict, on: dict, gain: dict, key: str) -> str:
    a, b = off.get(key), on.get(key)
    if a is None or b is None:
        return "-"
    ch = gain.get(key)
    return f"{a:.2f} -> {b:.2f}" + (f" ({100 * ch:+.1f}%)" if ch is not None else "")


def render(pair: Path, measured: Path | None, expect: dict, per_request: list[int]) -> str:
    lv = levels(pair)
    out = [f"# Milestone: {pair}", "", "## The levels, AKLR off -> on", ""]
    out.append(
        "| level | throughput off -> on | step (median ITL) ms | TTFT (median) ms | TPOT (median) ms "
        "| JIT compiles in the timed window off / on |"
    )
    out.append("|---|---|---|---|---|---|")
    gains = []
    jit = {arm: pair_report.jit_in_windows(pair / arm) for arm in ("off", "on")}
    unread = {arm: pair_report.jit_unread(pair / arm) for arm in ("off", "on")}
    held_levels = {
        c for by in jit.values() for c, lines in by.items() if lines and c in lv
    }  # a compile in a window
    for c, d in lv.items():
        off, on, g = d["off"], d["on"], d["gain"]
        if c not in held_levels:
            gains.append(g.get("throughput", 0.0))

        step = (
            f"{off['median_itl_ms']:.2f} -> {on['median_itl_ms']:.2f} (decode rate {100 * g['decode']:+.1f}%)"
            if "decode" in g
            else "-"
        )
        out.append(
            f"| c{c} | {off.get('output_throughput', 0):.0f} -> {on.get('output_throughput', 0):.0f} "
            f"({100 * g.get('throughput', 0):+.1f}%) | {step} | {_both(off, on, g, 'median_ttft_ms')} | "
            f"{_both(off, on, g, 'median_tpot_ms')} | {_jit_cell(jit, c, unread)} |"
        )
    if gains:
        out += [
            "",
            f"mean throughput gain over {len(gains)} levels: **{100 * statistics.fmean(gains):+.1f}%**"
            + (
                f" (c{', c'.join(map(str, sorted(held_levels)))} left out: a compile in its window)"
                if held_levels
                else ""
            ),
        ]
    elif held_levels:
        out += ["", "no mean throughput gain: every level has a compile in its window"]
    held = [
        (c, arm, line)
        for arm, by in jit.items()
        for c, lines in sorted(by.items())
        if c in lv
        for line in lines
    ]
    if held:
        out += [
            "",
            "(!) a kernel compiled inside a timed window: that level's pair is not read (run that level alone again):",
        ]
        out += [f"- c{c} {arm}: {line[-200:]}" for c, arm, line in held]
    out += [
        "",
        "## Decode steps' share of each arm's wall (the factor a decode-step saving is weighed by)",
        "",
    ]
    s_on = shares(pair, "on", {c: d["on"] for c, d in lv.items()})
    s_off = shares(pair, "off", {c: d["off"] for c, d in lv.items()})
    out.append("| level | on | off | how (on) |")
    out.append("|---|---|---|---|")
    for c in lv:
        on_f, how = s_on.get(c, (None, "-"))
        off_f = s_off.get(c, (None, ""))[0]
        show = [f"{f:.2f}" if f is not None else "-" for f in (on_f, off_f)]
        out.append(f"| c{c} | {show[0]} | {show[1]} | {how} |")
    ops = by_level(served(pair / "on" / "server.log"), list(lv), per_request)
    reg = registered(measured)
    out += [
        "",
        f"## Ops served by level (on arm; rows = requests x {' or '.join(map(str, per_request))})",
        "",
    ]
    out.append(
        "| op | registered | levels served | served at other rows (a prefill, a mixed step, a capture) "
        "| declined at a level (result:reason) |"
    )
    out.append("|---|---|---|---|---|")
    for contract in sorted(reg | set(ops)):
        o = ops.get(contract, {"served": [], "declined": {}, "other": []})
        mark = "(!) " if contract in reg and not o["served"] and not o["other"] else ""
        levels_served = ", ".join(f"c{c}" for c in o["served"]) or "none"
        other = [str(n) for n in o["other"]]
        rows = f"{other[0]}-{other[-1]} ({len(other)} sizes)" if len(other) > 1 else "".join(other)
        declined = "; ".join(f"c{c} {','.join(r)}" for c, r in sorted(o["declined"].items())) or ""
        out.append(
            f"| {mark}{contract} | {'yes' if contract in reg else ''} | {levels_served} | {rows} | {declined} |"
        )
    if expect:
        out += ["", "## Priced estimate against measured (points of throughput gain)", ""]
        out.append("| level | estimate | measured | |")
        out.append("|---|---|---|---|")
        for c, (lo, hi) in sorted(expect.items()):
            got = lv.get(c, {}).get("gain", {}).get("throughput")
            if got is None:
                out.append(f"| c{c} | {lo:+.1f} to {hi:+.1f} | - | not measured |")
                continue
            if c in held_levels:  # its pair is not read: a compile in its window moved one arm
                out.append(
                    f"| c{c} | {lo:+.1f} to {hi:+.1f} | {100 * got:+.1f} | not read: a compile in its window |"
                )
                continue
            p = 100 * got
            far = p < lo - OFF_BY or p > hi + OFF_BY
            out.append(
                f"| c{c} | {lo:+.1f} to {hi:+.1f} | {p:+.1f} | "
                + (f"(!) {min(abs(p - lo), abs(p - hi)):.1f} points outside" if far else "within 3 points")
                + " |"
            )
    out += pair_report.accuracy_lines(pair)
    return "\n".join(out)


def recorded_verify_rows(pair: Path) -> int | None:
    """The rows a request's verify reads, from the recipe the pair was run with (`--recipe` in its command.txt) where
    that file can be read here; None where it cannot."""
    import shlex

    from . import census

    try:
        words = shlex.split((pair / "command.txt").read_text())
        recipe = Path(words[words.index("--recipe") + 1])
        return census.verify_tokens(json.loads(recipe.read_text())["launch"]["command"])
    except (OSError, ValueError, IndexError, KeyError, TypeError):
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fuse_kernel milestone", description=__doc__.split("\n\n")[0])
    ap.add_argument("--pair", type=Path, required=True, help="pair.sh's output directory")
    ap.add_argument(
        "--measured", type=Path, help="the tree's measured copies (AKLR_MEASURED_DIR of the on arm)"
    )
    ap.add_argument("--expect", default="", help="C=LO:HI points of throughput gain a level, comma-separated")
    ap.add_argument(
        "--rows-per-request",
        help="rows a request makes an op see, comma-separated (verify, draft: 8,7 for a 7-token speculative config); "
        "left out, the verify rows of the recipe in the pair's command.txt where it can be read here, else required",
    )
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if not (args.pair / "off").is_dir() or not (args.pair / "on").is_dir():
        ap.error(f"{args.pair} has no off/ and on/")
    if args.rows_per_request:
        per_request = [int(r) for r in args.rows_per_request.split(",")]
    elif (verify := recorded_verify_rows(args.pair)) is not None:
        per_request = [verify]
        print(
            f"(rows a request makes: {verify}, the recipe's verify; a draft's rows count as no level's: give "
            "--rows-per-request VERIFY,DRAFT to count them)",
            file=sys.stderr,
        )
    else:
        ap.error("give --rows-per-request: the rows a request makes an op see (verify, draft), e.g. 8,7")
    text = render(args.pair, args.measured, parse_expect(args.expect), per_request)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")
    return 0
