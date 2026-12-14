"""accuracy_round.py <run dir>: an `ACCURACY iter N: ...` line for each round of the forge loop that ended since the
last call, from the checks the task's driver appended to <run>/accuracy.jsonl meanwhile (KernelForge keeps no
driver's stdout: its rounds' validation.txt reads "Full suite: PASS" whatever the margins).

A round's line reads the checks that passed (a kept candidate is one of them): the least margin against the
contract's reference or serving's inputs, the case and tensor where it is (the least by its share of the bound:
an SQNR's dB and a tolerance's room are not one unit), the least against the framework's baseline where the task
checks it, and the cases whose margin shrank under half the starting kernel's. Then how many checks the round ran,
how many passed, of how many kernels:

    ACCURACY iter 3: min margin 3 dB at m=8 out; baseline min margin 15 dB at m=8 out; shrank: m=8 out (4 checks,
    2 passed, 3 kernels)

What it has read is kept in <run>/accuracy_rounds.json (the rounds, the file's lines). Without it (the loop not
started yet, or a run from before the log) it is set to what is there and nothing is printed: prepare's check of
the starting kernel is no round's. Rounds that ended together share the checks: the last of them is given them."""

import json
import sys
from pathlib import Path


def _records(lines: list[str]) -> list[dict]:
    out = []
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict):
            out.append(record)
    return out


def _rounds(events: Path) -> list:
    try:
        text = events.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return [e.get("iter") for e in _records(text.splitlines()) if e.get("type") == "iteration_result"]


def _checks(records: list[dict]) -> list[tuple[dict, list[dict]]]:
    """Each check with its rows: a check's records are written together, its rows after it."""
    checks: list[tuple[dict, list[dict]]] = []
    for record in records:
        if record.get("type") == "check":
            checks.append((record, []))
        elif record.get("type") == "row" and checks:
            checks[-1][1].append(record)
    return checks


def _room(row: dict) -> float:
    """A margin's share of its bound, which sets an SQNR's dB and a tolerance's room side by side."""
    bound = row.get("bound")
    return row["margin"] / abs(bound) if bound else row["margin"]


def _least(rows: list[dict]) -> str:
    rows = [r for r in rows if isinstance(r.get("margin"), (int, float)) and r["margin"] == r["margin"]]
    if not rows:
        return "-"
    row = min(rows, key=_room)
    unit = f" {row['unit']}" if row.get("unit") else ""
    return f"{row['margin']:.3g}{unit} at {row['case']} {row['output']}"


def line(n, records: list[dict]) -> str:
    checks = [(c, rows) for c, rows in _checks(records) if c.get("mode") != "start"]
    if not checks:
        return f"ACCURACY iter {n}: no correctness check recorded in the round"
    passed = [(c, rows) for c, rows in checks if c.get("allclose")]
    kernels = len({c.get("kernel_sha256") for c, _ in checks})
    counts = (
        f"({len(checks)} check{'s' if len(checks) != 1 else ''}, {len(passed)} passed, {kernels} "
        f"kernel{'s' if kernels != 1 else ''})"
    )
    if not passed:
        return f"ACCURACY iter {n}: no check passed {counts}"
    rows = [r for _, its in passed for r in its]
    ours = [r for r in rows if r.get("against") != "baseline"]
    theirs = [r for r in rows if r.get("against") == "baseline" and r.get("state", "compared") == "compared"]
    shrank = list(dict.fromkeys(f"{r['case']} {r['output']}" for r in ours if r.get("shrank")))
    measured = (
        f"min margin {_least(ours)}"
        if ours
        else "min margin -: "
        + (
            "; ".join(sorted({c["not_measured"] for c, _ in passed if c.get("not_measured")}))
            or "no bounded tensor"
        )
    )
    baseline = f"baseline min margin {_least(theirs)}" if theirs else "baseline min margin -: not checked"
    return f"ACCURACY iter {n}: {measured}; {baseline}; shrank: {', '.join(shrank) or 'none'} {counts}"


def main(run: Path) -> int:
    log, state_file = run / "accuracy.jsonl", run / "accuracy_rounds.json"
    rounds = _rounds(run / "workspace" / "forge_experiments" / "events.jsonl")
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    lines = text[: text.rfind("\n") + 1].splitlines()  # a line still being written waits for the next call
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
        seen_rounds, seen_rows = int(state["rounds"]), int(state["rows"])
    except (OSError, ValueError, KeyError, TypeError):
        state_file.write_text(
            json.dumps({"rounds": len(rounds), "rows": len(lines)}) + "\n", encoding="utf-8"
        )
        return 0
    new = rounds[seen_rounds:]
    if not new:
        return 0
    for n in new[:-1]:
        print(f"ACCURACY iter {n}: ended with iter {new[-1]}; their checks are read on its line")
    print(line(new[-1], _records(lines[seen_rows:])))
    state_file.write_text(json.dumps({"rounds": len(rounds), "rows": len(lines)}) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
