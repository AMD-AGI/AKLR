"""checkpoint.py: a forge run's checkpoint, started with the run (launcher.sh --checkpoint MIN:LINE[:N]).

  python3 checkpoint.py --dashboard RUN/workspace/forge_experiments/dashboard.json --progress PROGRESS \
      --due-minutes MIN --line LINE [--no-keep N] [--weights ROWS:W,...] --stop CMD [--log FILE] [--poll S] [--now]
  (--due-minutes is not needed with --now; --line always)

At MIN minutes from its own start it reads the best kernel against the start: with --weights, each case's anchor over
its best (the case's rows, `m=<rows>` or the schema's other row axis name, weighted by W: the decode steps' calls at that row count), over the run's
search_start_mean_case_speedup; without, the best mean case speedup over the search start. Under LINE it runs CMD
with the reason appended (launcher.sh's stop: the round in progress the last). Until then and after, every POLL
seconds, N rounds in a row without a KEEP stop it the same way. It ends with the loop (a LOOP_ENDED written to PROGRESS after it started: a resume's earlier one is not the new loop's) or
once it has stopped it. Unreadable: a line, no stop. --now: one reading, said, nothing waited for or stopped.

What it closes: a checkpoint that was a script of its own, started by hand beside each run and sometimes late; and a
line on the speedup alone, which let a run with no KEEP for round after round go on to its end.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
import time
from pathlib import Path

# the row axes of a case id, in the order forge_task's schema takes them (its _ROW_AXES, which this host-side script cannot
# import; a test holds the two equal): a MoE's case is n_tokens=<rows>, not m=<rows>
ROW_AXES = ("m", "n_tokens", "n_rows", "batch", "n_requests")


def _rows(case_id: str):
    """The match of a case id's rows (the first row axis it names), or None."""
    for axis in ROW_AXES:
        m = re.search(rf"\b{axis}=(\d+)", case_id)
        if m:
            return m
    return None


def reading(dashboard: Path, weights: dict[int, float] | None) -> tuple[float | None, str]:
    """(the best over the start, how), or (None, why unreadable)."""
    try:
        d = json.loads(dashboard.read_text())
        start = d["campaign"]["search_start_mean_case_speedup"]
        if not weights:
            best = d["campaign"]["best"]["mean_case_speedup"]
            return best / start, f"best {best:.4f}x over the start {start:.4f}x"
        num = den = 0.0
        per: dict[int, list[float]] = {}
        for case in d["cases"]:
            m = _rows(case["case_id"])
            if (
                not m
                or int(m.group(1)) not in weights
                or not case.get("best_ms")
                or not case.get("anchor_ms")
            ):
                continue
            rows, r = int(m.group(1)), case["anchor_ms"] / case["best_ms"]
            num, den = num + weights[rows] * r, den + weights[rows]
            per.setdefault(rows, []).append(r)
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as err:
        return None, f"UNREADABLE {type(err).__name__}: {err}"
    if not den or not start:
        return None, f"UNREADABLE no weighted case read (start {start})"
    said = ", ".join(f"{r} rows {sum(v) / len(v):.3f}x" for r, v in sorted(per.items()))
    return num / den / start, f"weighted over the start ({said} over the anchor; the start {start:.4f}x)"


def rounds_without_keep(dashboard: Path) -> int:
    """The rounds since the last KEEP (all of them where none was kept); 0 where unreadable."""
    try:
        its = json.loads(dashboard.read_text()).get("iterations", [])
    except (OSError, ValueError):
        return 0
    n = 0
    for it in reversed(its):
        if it.get("decision") == "KEEP":
            break
        n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dashboard", type=Path, required=True)
    ap.add_argument("--progress", type=Path)
    ap.add_argument(
        "--due-minutes",
        type=float,
        help="minutes from its own start to the reading (required but with --now)",
    )
    ap.add_argument("--line", type=float, required=True)
    ap.add_argument(
        "--no-keep", type=int, default=0, help="N rounds in a row without a KEEP stop the run (0: never)"
    )
    ap.add_argument(
        "--weights",
        default="",
        help="ROWS:W,... (each case's rows: m=, n_tokens=, n_rows=, batch= or n_requests=)",
    )
    ap.add_argument("--stop", default="", help="the command that stops the run, the reason appended")
    ap.add_argument("--log", type=Path)
    ap.add_argument("--poll", type=float, default=60)
    ap.add_argument("--now", action="store_true")
    a = ap.parse_args(argv)
    if a.due_minutes is None and not a.now:
        ap.error("--due-minutes is required (but with --now)")
    weights = {int(r): float(w) for r, w in (p.split(":") for p in a.weights.split(",") if p)} or None

    def say(line: str) -> None:
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        text = f"{stamp} checkpoint: {line}"
        print(text, flush=True)
        if a.log:
            with a.log.open("a") as f:
                f.write(text + "\n")

    def stop(reason: str) -> None:
        say(f"STOP: {reason}")
        if a.stop:
            subprocess.run(["bash", "-c", f'{a.stop} "$0"', reason], check=False)

    if a.now:
        value, how = reading(a.dashboard, weights)
        say(
            f"{'-' if value is None else f'{value:.4f}'} {how}; {rounds_without_keep(a.dashboard)} round(s) since a KEEP"
        )
        return 0
    due = time.time() + a.due_minutes * 60
    say(
        f"at {dt.datetime.fromtimestamp(due, dt.timezone.utc):%H:%M} UTC, line {a.line}x"
        + (f", weights {a.weights}" if weights else "")
        + (f"; {a.no_keep} rounds in a row without a KEEP stop it" if a.no_keep else "")
    )
    judged = False
    # progress is appended to for the run's whole life: a --resume leaves the earlier loop's LOOP_ENDED in it, and a
    # checkpoint that read it ended before it judged anything. Only what is written after this one started counts.
    seen = a.progress.stat().st_size if a.progress is not None and a.progress.is_file() else 0
    while True:
        ended = False
        if a.progress is not None and a.progress.is_file():
            if a.progress.stat().st_size < seen:  # truncated: a new file
                seen = 0
            with a.progress.open("rb") as f:
                f.seek(seen)
                ended = b"LOOP_ENDED" in f.read()
        if ended:
            say("the loop ended")
            return 0
        if a.no_keep and rounds_without_keep(a.dashboard) >= a.no_keep:
            stop(f"{a.no_keep} rounds in a row without a KEEP")
            return 0
        if not judged and time.time() >= due:
            judged = True
            value, how = reading(a.dashboard, weights)
            if value is None:
                say(f"{how}: no stop")
            elif value < a.line:
                stop(f"checkpoint {a.due_minutes:g} min: {value:.4f} under {a.line}x ({how})")
                return 0
            else:
                say(f"{value:.4f} at or over {a.line}x ({how}): goes on to its end")
            if not a.no_keep:  # nothing left to watch
                return 0
        time.sleep(a.poll)


if __name__ == "__main__":
    sys.exit(main())
