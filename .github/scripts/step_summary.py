# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Append validation reports to a GitHub step summary within its size limit.

GitHub drops a step summary larger than 1024 KiB whole ("$GITHUB_STEP_SUMMARY upload
aborted"), and a validation of a whole plugin writes a report.md of a few MiB, its bench
table a row a workload. Reports that fit are appended as they are. Otherwise each report
is appended as a digest: every line outside its large tables, so its status, validator
table, findings, demotions and the sanitize and verify sections; of a table longer than
MAX_TABLE_ROWS rows, its header and the rows whose verdict is not "passed" (or its first
rows where it has no verdict column), with a line counting the rows left out. A digest
still too large is cut at a line under its share of the limit. Every digest says it is
one and names the artifact holding the whole report, which this script never touches.

Usage:
    step_summary.py SUMMARY REPORT.md[=ARTIFACT] [REPORT.md[=ARTIFACT] ...]
"""

import sys
from pathlib import Path

# GitHub's limit is 1024 KiB a step; the margin covers lines the step writes besides.
LIMIT = 1000 * 1024
MAX_TABLE_ROWS = 40


def _table_rows(lines, start):
    """The index past the table starting at ``lines[start]`` (a run of lines starting with "|")."""
    end = start
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    return end


def _cells(row):
    return [cell.strip() for cell in row.strip().strip("|").split("|")]


def digest(text):
    """The report without the passing rows of its large tables (see the module's docstring)."""
    lines, out, i = text.splitlines(), [], 0
    while i < len(lines):
        if not lines[i].startswith("|"):
            out.append(lines[i])
            i += 1
            continue
        end = _table_rows(lines, i)
        table = lines[i:end]
        if len(table) - 2 <= MAX_TABLE_ROWS:
            out += table
        else:
            header, rows = table[:2], table[2:]
            names = [name.lower() for name in _cells(header[0])]
            if "verdict" in names:
                column = names.index("verdict")
                kept = [r for r in rows if len(_cells(r)) <= column or _cells(r)[column] != "passed"]
                what = "passed"
            else:
                kept, what = rows[:MAX_TABLE_ROWS], "further"
            out += header + kept
            out.append(f"| … {len(rows) - len(kept)} {what} rows left out of this summary |")
        i = end
    return "\n".join(out) + "\n"


def _cut(text, budget):
    """``text`` cut at the last whole line within ``budget`` bytes."""
    data = text.encode()
    if len(data) <= budget:
        return text
    kept = data[:budget].rsplit(b"\n", 1)[0].decode(errors="ignore")
    return kept + "\n"


def summarize(summary, reports, limit=LIMIT):
    """Append ``reports`` ((path, artifact name or None)) to the file ``summary``, within ``limit``
    bytes counting what it holds already: the bytes appended."""
    summary = Path(summary)
    used = summary.stat().st_size if summary.exists() else 0
    texts = [(Path(path).read_text(errors="replace"), artifact) for path, artifact in reports]
    whole = sum(len(text.encode()) for text, _ in texts)
    if used + whole <= limit:
        parts = [text for text, _ in texts]
    else:
        share = max(0, (limit - used) // max(1, len(texts)))
        parts = []
        for text, artifact in texts:
            where = f"the artifact `{artifact}`" if artifact else "this job's artifacts"
            note = (
                f"\n> ⚠️ Shortened for the step summary (GitHub's limit is 1024 KiB; this report is "
                f"{len(text.encode()) // 1024} KiB): passing rows of large tables are left out. "
                f"The whole report is {where}.\n\n"
            )
            short = digest(text)
            body = _cut(short, max(0, share - len(note.encode()) - 256))
            cut = len(body.encode()) < len(short.encode())
            parts.append(note + body + ("\n> ⚠️ Cut here to fit the limit.\n" if cut else ""))
    out = "".join(parts)
    with summary.open("a") as handle:
        handle.write(out)
    return len(out.encode())


def main(argv):
    if len(argv) < 2:
        print(__doc__.split("Usage:")[1].strip(), file=sys.stderr)
        return 2
    reports = []
    for spec in argv[1:]:
        path, _, artifact = spec.partition("=")
        if Path(path).is_file():
            reports.append((path, artifact or None))
    summarize(argv[0], reports)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
