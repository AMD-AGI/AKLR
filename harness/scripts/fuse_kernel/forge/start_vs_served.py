"""start_vs_served.py BENCH_LOG BASELINE_JSON OUT [MIN]: the starting kernel against serving before any search.

The driver's --bench-mode log (one ``case_ms: <case> <ms>`` line a workload: the starting kernel on this stack) beside
the prepared run's baseline.json (the framework's own call, what serving runs where the op's baseline is the
framework's call): each case's ratio, serving's time over the start's. Every case at MIN (0.98) or more: OK; any under
it: LOW; a case of either side missing, or no baseline: UNREAD. OUT's first line is the verdict, then a line a case.
Exit 0 OK, 1 LOW, 2 UNREAD (also a baseline or a MIN it cannot read). The 384-row mxfp8_linear forge (12-15) carried one tile configuration for three row
counts and searched from 0.925x serving: two rounds caught it up, and the checkpoint stopped it.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

MIN = 0.98
_CASE = re.compile(r"^case_ms:\s+(\S+)\s+([0-9.]+)\s*$")


def start_times(log: str) -> dict[str, float]:
    return {m.group(1): float(m.group(2)) for m in map(_CASE.match, log.splitlines()) if m}


def verdict(start: dict[str, float], baseline: dict[str, float], least: float = MIN) -> tuple[str, list[str]]:
    """(OK | LOW | UNREAD, a line a case), each case's ratio serving over start."""
    if not start or not baseline:
        return "UNREAD", [f"no {'start times' if not start else 'baseline'} to read"]
    lines, low, unread = [], [], []
    for case in sorted(set(start) | set(baseline)):
        s, b = start.get(case), baseline.get(case)
        if not s or not b:
            unread.append(case)
            lines.append(f"{case}: start {s or '-'} ms, serving {b or '-'} ms: one side missing")
            continue
        ratio = b / s
        if ratio < least:
            low.append(case)
        lines.append(f"{case}: the start {ratio:.3f}x serving ({s * 1e3:.2f} us against {b * 1e3:.2f} us)")
    if unread:
        return "UNREAD", [f"UNREAD: {len(unread)} case(s) with one side missing"] + lines
    if low:
        return "LOW", [
            f"LOW: {len(low)} of {len(lines)} case(s) under {least}x serving: {', '.join(low)}"
        ] + lines
    return "OK", [f"OK: every case at {least}x serving or more"] + lines


def main(argv: list[str]) -> int:
    if len(argv) not in (3, 4):
        print(__doc__.split("\n\n")[0], file=sys.stderr)
        return 2
    log, base, out = Path(argv[0]), Path(argv[1]), Path(argv[2])
    try:  # a file or a number it cannot read is UNREAD (2), not a crash: Python's own exit code for one is 1, which is LOW
        least = float(argv[3]) if len(argv) == 4 else MIN
        start = start_times(log.read_text(errors="replace")) if log.is_file() else {}
        baseline = json.loads(base.read_text()).get("case_times", {}) if base.is_file() else {}
        if not isinstance(baseline, dict) or not all(isinstance(v, (int, float)) for v in baseline.values()):
            raise ValueError("baseline.json's case_times is not a case -> ms object")
        word, lines = verdict(start, baseline, least)
    except (ValueError, OSError) as err:  # a JSONDecodeError is a ValueError
        word, lines = "UNREAD", [f"UNREAD: {type(err).__name__}: {err}"]
    out.write_text("\n".join(lines) + "\n")
    print(lines[0])
    return {"OK": 0, "LOW": 1}.get(word, 2)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
