#!/usr/bin/env python3
"""Do the files cases/<page>.json beside this script still describe the book's case pages and the kernels of the checkout?

    python harness/scripts/kernel_book/book_case_kernels.py            # the checkout these tools are kept in
    python harness/scripts/kernel_book/book_case_kernels.py /path/to   # another checkout
    python harness/scripts/kernel_book/book_case_kernels.py --weak     # also list the weak sizes on texts no page carries
    python harness/scripts/kernel_book/book_case_kernels.py --stored <page>   # the pairs stored today with the page's whole kernels

The table says, per case page, which contracts the page is written for and patterns over the names of the kernel
definitions it covers (`advise.py` prints from it whether a page is written for a task's op and shape).
Exit 1 when an entry names a page that is not there, a contract with no kernel definition in the checkout, or a
pattern that matches none; a case page of an op other than GEMM that the table does not list is reported and does
not fail (the tool then falls back on the digits in its title). Needs no GPU.

It also reports, without failing, a page the kernels have moved away from:

- STALE: the page's `## Code` excerpts are no longer in the kernels delivered for its op. The line gives the share of
  the page's excerpt lines found in the delivered sources its patterns match. A low share means the kernels were
  rebuilt after the page was written: its Mechanism and Result describe the earlier ones.
- DRIFT: an Evidence line that cites values stored with the kernels (its bracket reads "the speedup over the baseline
  and the kernel time", one run per kernel) writes them "speedup (kernel µs)", as `1.074
  (48.0)`. Each such pair is looked for among the sizes stored with the kernels the page covers: the definitions its
  whole kernels come from, those of its contracts that its patterns match, and for a GEMM page every GEMM definition.
  A pair that is not there was measured anew or mistyped: the line names the pairs to read again. On a page whose
  Evidence lines all cite stored values, the pairs of its text and of its tables (a row or column of speedups
  beside one of times) are looked for too, reported as "the text".
- PIN: the page's front matter gives no version (`flydsl`, `triton`, `hip`) for a language one of its whole kernels
  is written in, so the index of the cases does not say the page carries a kernel in that language; or it pins a
  FlyDSL older than one of its whole kernels requires.
- WEAK (with `--weak`; the last line always gives the count): a size is one op, variant, shape and workload. Where
  the best speedup stored for it over all kernel definitions is under 1.05, a run is likely to be given that size;
  the line counts, per kernel name, the sizes whose best value is held by a source text that no case page carries
  as a whole kernel. A run on such a size is led to the page that states its shape, which describes a sibling
  text: carry the text (`cases/<page>.json`) and say on the page what differs.

`--stored <page>` prints, per whole kernel the page maps, the sizes stored with it today as `size: speedup (µs)`:
what an Evidence line of stored values holds, to write one or to correct one that DRIFT names.
"""

from __future__ import annotations

import fnmatch
import json
import re
import sys
from pathlib import Path

import book_sources

HERE = Path(__file__).resolve().parent
BOOK = HERE.parents[1] / "skills" / "kernel-optimization-book"
DATA = HERE  # the mapping files, cases/<page>.json


def checkout(argument: str | None) -> Path:
    if argument:
        return Path(argument)
    for folder in BOOK.parents:
        if (folder / "aklr" / "plugins").is_dir():
            return folder
    raise SystemExit("no checkout above the book: pass one")


def excerpt_lines(page: Path) -> set[str]:
    """The lines of a case page's `## Code` excerpts that can be looked for in a source: stripped, at least 28
    characters, no comment and no elision."""
    text = page.read_text()
    code = (
        re.split(r"\n## (?!#)", text.split("\n## Code", 1)[1], maxsplit=1)[0] if "\n## Code" in text else ""
    )
    lines = set()
    for block in re.findall(r"```[a-z]*\n(.*?)```", code, re.DOTALL):
        for line in block.splitlines():
            line = line.strip()
            if len(line) >= 28 and not line.startswith("#") and "..." not in line and "…" not in line:
                lines.add(line)
    return lines


PAIR = re.compile(r"(?<![\d.])(\d+\.\d{1,3}) \((\d+\.\d+)\)")  # a speedup, then the kernel's time in µs


NUMBER = re.compile(r"\d+\.\d+")


def table_pairs(text: str) -> list[tuple[float, float]]:
    """The (speedup, kernel µs) pairs of a page's tables: a row of speedups over a row of times, cell by cell, or a
    column of each, row by row. A cell that holds anything but one decimal is skipped."""
    tables, rows = [], []
    for line in text.splitlines() + [""]:
        if line.startswith("|"):
            rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
        elif rows:
            tables.append(rows)
            rows = []
    pairs = []
    for rows in tables:
        speedups = [row for row in rows if re.match(r"(Stored )?[Ss]peedup", row[0])]
        times = [row for row in rows if "µs" in row[0]]
        if len(speedups) == 1 and len(times) == 1 and len(speedups[0]) == len(times[0]):
            pairs += list(zip(speedups[0][1:], times[0][1:], strict=True))
        speedup = [i for i, cell in enumerate(rows[0]) if re.search(r"[Ss]peedup", cell)]
        time = [i for i, cell in enumerate(rows[0]) if "µs" in cell]
        if len(speedup) == 1 and len(time) == 1:
            pairs += [
                (row[speedup[0]], row[time[0]]) for row in rows[2:] if len(row) > max(speedup[0], time[0])
            ]
    return [(float(a), float(b)) for a, b in pairs if NUMBER.fullmatch(a) and NUMBER.fullmatch(b)]


# An Evidence line of values read from the kernels' definitions says so in its bracket, in the book's words.
STORED_MARKS = ("stored", "the speedup over the baseline and the kernel time")


def stored_pairs(page: Path) -> dict[str, list[tuple[float, float]]]:
    """Per Evidence line of a case page that cites values stored with kernels (its bracket says "stored"), the
    "speedup (kernel µs)" pairs the line writes. When every Evidence line of the page is of that kind, also the pairs
    of the page's text and tables above its Evidence, under "the text": all its numbers are then stored ones."""
    text = page.read_text()
    body, _, evidence = text.partition("\n## Evidence")
    cited, kinds = {}, []
    for line in evidence.splitlines():
        head = re.match(r"- (E\d+) \[([^\]]*)\]", line)
        if head:
            kinds.append(any(mark in head.group(2) for mark in STORED_MARKS))
            pairs = [(float(speedup), float(time)) for speedup, time in PAIR.findall(line)]
            if kinds[-1] and pairs:
                cited[head.group(1)] = pairs
    if kinds and all(kinds):
        prose = re.sub(r"```.*?```", "", body, flags=re.DOTALL)
        pairs = [(float(speedup), float(time)) for speedup, time in PAIR.findall(prose)] + table_pairs(prose)
        if pairs:
            cited["the text"] = pairs
    return cited


def read_record(path: Path) -> dict:
    """A mapping file's JSON object; the file is named when it cannot be read as one."""
    try:
        record = json.loads(path.read_text())
    except ValueError as error:
        raise SystemExit(f"{path.name}: not valid JSON: {error}") from None
    if not isinstance(record, dict):
        raise SystemExit(f"{path.name}: not a JSON object")
    return record


def whole_definitions(book: Path, page: str, root: Path | None = None) -> set[str]:
    """The definitions a page's whole kernels come from, as paths from the checkout's root (`root`, else the one
    above the book): what each entry under `sources` in its mapping file resolves to (`book_sources.resolve`)."""
    record = DATA / "cases" / f"{page}.json"
    sources = read_record(record).get("sources") or {} if record.is_file() else {}
    root = root or next((folder for folder in book.parents if (folder / "aklr" / "plugins").is_dir()), None)
    if root is None:
        return set()
    found = {
        book_sources.definition_path(root, source) for source in sources.values() if isinstance(source, dict)
    }
    return found - {""}


def case_table(book: Path) -> dict[str, dict]:
    """Per case page, the contracts it is about and the patterns over the kernel definitions it covers: the page's
    file `cases/<page>.json` (and `case_kernels.json`, where that one table is still kept)."""
    legacy = DATA / "case_kernels.json"
    table = read_record(legacy) if legacy.is_file() else {}
    table = {page: entry for page, entry in table.items() if not page.startswith("_")}
    for path in sorted((DATA / "cases").glob("*.json")):
        record = read_record(path)
        if "contracts" in record or "kernels" in record:
            table[path.stem] = record
    return table


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text))


def unpinned(
    book: Path, measured: list[tuple], needs: dict[str, str] | None = None, root: Path | None = None
) -> list[str]:
    """The case pages whose front matter gives no version for a language one of their whole kernels is written in,
    or pins a FlyDSL older than one of them requires (`needs`: per definition, the least FlyDSL its kernel
    requires): the page was not checked against a version its kernel does not run on. `measured` is as for
    `drifted`; `root` the checkout the definitions are in."""
    languages = {definition: language for definition, _, _, _, _, language in measured}
    lines = []
    for record in sorted((DATA / "cases").glob("*.json")):
        page = book / "cases" / f"{record.stem}.md"
        whole = whole_definitions(book, record.stem, root)
        if not whole or not page.is_file():
            continue
        front = page.read_text().split("\n---", 1)[0]
        written = {languages.get(definition) for definition in whole} - {None}
        missing = sorted(language for language in written if f"\n{language}: " not in front)
        if missing:
            lines.append(f"cases/{record.stem}.md: no `{'`, `'.join(missing)}` in its front matter")
        pinned = re.search(r"^flydsl: \"?([\d.]+)", front, re.MULTILINE)
        required = max(((needs or {}).get(definition, "") for definition in whole), key=_version, default="")
        if pinned and required and _version(required) > _version(pinned.group(1)):
            lines.append(
                f"cases/{record.stem}.md: pins FlyDSL {pinned.group(1)}, and a whole kernel of it requires {required}"
            )
    return lines


def drifted(book: Path, table: dict[str, dict], measured: list[tuple], root: Path | None = None) -> list[str]:
    """The Evidence lines of the case pages whose "speedup (kernel µs)" pairs are not all stored with the kernels
    the page covers, each with the pairs that are not. `measured` is, per kernel definition, its path from the
    checkout's root, contract, name, op type, the (speedup, µs) of its stored sizes, and the language its version
    is pinned in (`flydsl`, `triton`, `hip`)."""
    drift = []
    for path in sorted((book / "cases").glob("*.md")):
        cited = stored_pairs(path)
        if not cited:
            continue
        entry = table.get(path.stem, {})
        whole = whole_definitions(book, path.stem, root)
        gemm = "\nops: [gemm]" in path.read_text().split("\n---", 1)[0]
        stored = set()
        for definition, contract, name, op, sizes, _ in measured:
            covered = contract in entry.get("contracts", []) and (
                not entry.get("kernels") or any(fnmatch.fnmatchcase(name, p) for p in entry["kernels"])
            )
            if definition in whole or covered or (gemm and op == "gemm"):
                stored |= sizes
        for label, pairs in cited.items():
            missing = [f"{speedup} ({time})" for speedup, time in pairs if (speedup, time) not in stored]
            if missing:
                drift.append(
                    f"cases/{path.stem}.md {label}: {len(missing)} of its {len(pairs)} speedup (µs) pairs are not "
                    f"stored with the kernels the page covers: {', '.join(missing[:6])}"
                    + (" …" if len(missing) > 6 else "")
                )
    return drift


WON = 1.05  # the speedup over the baseline from which the case pages count a size as won
HOST_ENTRY_LINES = 40  # a host entry beside a carried kernel file: the call, no kernel


def stored_lines(book: Path, root: Path, page: str) -> list[str]:
    """Per whole kernel a case page maps: its file, the axes that tell its sizes apart, and `size: speedup (µs)`
    for every size stored with its definition, in the order of the sizes; a kernel that stores nothing says so."""
    record = DATA / "cases" / f"{page}.json"
    lines = []
    for entry, mapped in (read_record(record).get("sources", {}) if record.is_file() else {}).items():
        name = f"`{entry}`" if "." in entry else f"`{entry}/`"
        try:
            raw = json.loads(book_sources.located(root, mapped).read_text())
        except (OSError, ValueError):
            lines.append(f"{name}: its definition cannot be read")
            continue
        sizes = [size for size in raw.get("workloads") or [] if isinstance(size.get("speedup"), (int, float))]
        if not sizes:
            lines.append(f"{name}: no stored value")
            continue
        axes = [
            axis
            for axis in sizes[0].get("axes", {})
            if len({json.dumps(size["axes"].get(axis)) for size in sizes}) > 1
        ] or list(sizes[0].get("axes", {}))[:1]

        def label(size: dict, axes: list[str] = axes) -> str:
            values = [str(size["axes"].get(axis)) for axis in axes]
            return values[0] if len(values) == 1 else f"({', '.join(values)})"

        ordered = sorted(sizes, key=lambda size: [size["axes"].get(axis) for axis in axes])
        lines.append(
            f"{name}, {', '.join(axes)}: speedup (µs): "
            + "; ".join(f"{label(size)}: {size['speedup']} ({size.get('microseconds')})" for size in ordered)
        )
    return lines


def _code_lines(sources: list) -> frozenset[str]:
    """The lines of a kernel's sources that say something: stripped, no comment, longer than a bracket."""
    lines = set()
    for source in sources or []:
        for line in str(source.get("content", "")).splitlines() if isinstance(source, dict) else []:
            line = line.strip()
            if len(line) > 12 and not line.startswith("#"):
                lines.add(line)
    return frozenset(lines)


def uncarried(book: Path, root: Path) -> list[tuple[str, int]]:
    """Per kernel name: how many sizes (an op, variant, shape and workload) store their best speedup under `WON`
    in a kernel definition whose source text no case page carries as a whole kernel; the most first. A text counts
    as carried when a page maps it, when a page maps one file of it beside a host entry of a few lines, or when
    all but 2% of its lines are lines of a whole kernel a page maps (the same text but for a table or a constant)."""
    carried, files = set(), set()  # whole texts, and single files a page carries of a definition
    whole: list[frozenset[str]] = []  # the lines of each whole kernel a page maps
    for record in sorted((DATA / "cases").glob("*.json")):
        for entry in read_record(record).get("sources", {}).values():
            try:
                raw = json.loads(book_sources.located(root, entry).read_text())
            except (OSError, ValueError):
                continue
            carried.add(json.dumps(raw.get("kernel", {}).get("sources"), sort_keys=True))
            if not entry.get("source"):
                whole.append(_code_lines(raw.get("kernel", {}).get("sources")))
            for source in raw.get("kernel", {}).get("sources") or []:
                if entry.get("source") and source.get("path") == entry["source"]:
                    files.add(source.get("content"))

    def held(sources: list) -> bool:
        """The text is a carried one: the same sources, or a carried file beside a host entry of a few lines."""
        if json.dumps(sources, sort_keys=True) in carried:
            return True
        for source in sources:
            rest = sum(
                len(str(other.get("content", "")).splitlines()) for other in sources if other is not source
            )
            if source.get("content") in files and rest <= HOST_ENTRY_LINES:
                return True
        return False

    nearly: dict[str, bool] = {}

    def almost(sources: list) -> bool:
        """All but 2% of the text's lines are lines of one whole kernel a page maps."""
        key = json.dumps(sources, sort_keys=True)
        if key not in nearly:
            mine = _code_lines(sources)
            nearly[key] = bool(mine) and any(len(mine - theirs) <= 0.02 * len(mine) for theirs in whole)
        return nearly[key]

    best: dict[tuple, tuple[float, str, bool, list]] = {}
    for path in root.glob("aklr/**/impls/**/*.json"):
        try:
            raw = json.loads(path.read_text())
        except ValueError:
            continue
        sources = raw.get("kernel", {}).get("sources") if isinstance(raw, dict) else None
        if not sources or not raw.get("contract_id"):
            continue
        fixed = {
            name: axis.get("value")
            for name, axis in raw.get("axes", {}).items()
            if axis.get("type") == "const"
        }
        shape = (
            raw["contract_id"],
            json.dumps(raw.get("attrs", {}), sort_keys=True),
            json.dumps(fixed, sort_keys=True),
        )
        text = held(sources)
        for size in raw.get("workloads") or []:
            if isinstance(size.get("speedup"), (int, float)):
                point = (*shape, json.dumps(size.get("axes", {}), sort_keys=True))
                if point not in best or size["speedup"] > best[point][0]:
                    best[point] = (size["speedup"], raw.get("name", ""), text, sources)
    weak: dict[str, int] = {}
    for speedup, name, text, sources in best.values():
        if speedup < WON and not text and not almost(sources):
            weak[name] = weak.get(name, 0) + 1
    return sorted(weak.items(), key=lambda item: (-item[1], item[0]))


def main() -> int:
    arguments = [argument for argument in sys.argv[1:] if not argument.startswith("--")]
    if "--stored" in sys.argv:
        page = sys.argv[sys.argv.index("--stored") + 1] if sys.argv[-1] != "--stored" else ""
        lines = stored_lines(BOOK, checkout(None), Path(page).stem)
        print("\n".join(lines) if lines else f"cases/{Path(page).stem}.md maps no whole kernel")
        return 0 if lines else 1
    root = checkout(arguments[0] if arguments else None)
    table = case_table(BOOK)
    names: dict[str, set[str]] = {}
    delivered: dict[str, set[str]] = {}  # per kernel definition name, the stripped lines of its sources
    measured = []  # per kernel definition: path, contract, name, op type, (speedup, µs) of its sizes, language
    needs: dict[str, str] = {}  # per FlyDSL kernel definition, the least FlyDSL it requires
    for path in root.glob("aklr/**/impls/**/*.json"):
        try:
            raw = json.loads(path.read_text())
        except ValueError:
            continue
        if raw.get("contract_id") and raw.get("name"):
            contract = raw["contract_id"].split("@")[0]
            names.setdefault(contract, set()).add(raw["name"])
            sizes = {
                (float(size["speedup"]), float(size["microseconds"]))
                for size in raw.get("workloads") or []
                if size.get("speedup") is not None and size.get("microseconds") is not None
            }
            language = raw.get("kernel", {}).get("language")
            least = re.search(
                r">=\s*([\d.]+)", (raw.get("kernel", {}).get("requires") or {}).get("flydsl", "")
            )
            if language == "flydsl" and least:
                needs[path.relative_to(root).as_posix()] = least.group(1)
            language = "hip" if language == "hsaco" else language  # a built HIP kernel: pinned as HIP
            measured.append(
                (
                    path.relative_to(root).as_posix(),
                    contract,
                    raw["name"],
                    raw.get("op_type"),
                    sizes,
                    language,
                )
            )
            for source in raw.get("kernel", {}).get("sources") or []:
                delivered.setdefault(raw["name"], set()).update(
                    line.strip() for line in source.get("content", "").splitlines()
                )
    every = set().union(*names.values()) if names else set()
    wrong = []
    for page, entry in sorted(table.items()):
        if not (BOOK / "cases" / f"{page}.md").is_file():
            wrong.append(f"{page}: no such case page")
        for contract in entry.get("contracts", []):
            if contract not in names:
                wrong.append(f"{page}: contract {contract} has no kernel definition in {root}")
        for pattern in entry.get("kernels", []):
            if not fnmatch.filter(every, pattern):
                wrong.append(f"{page}: pattern {pattern} matches no kernel definition")
    unlisted = []
    for path in sorted((BOOK / "cases").glob("*.md")):
        front = path.read_text().split("\n---", 1)[0]
        if "\nkind: case" in front and "\nops: [gemm]" not in front and path.stem not in table:
            unlisted.append(path.stem)
    stale = []
    for page, entry in sorted(table.items()):
        path = BOOK / "cases" / f"{page}.md"
        wanted = excerpt_lines(path) if path.is_file() else set()
        source = set().union(
            *(
                lines
                for name, lines in delivered.items()
                if any(fnmatch.fnmatchcase(name, p) for p in entry.get("kernels", []))
            )
        )
        if len(wanted) >= 10 and source and len(wanted & source) < 0.5 * len(wanted):
            stale.append(
                f"cases/{page}.md: {len(wanted & source)} of its {len(wanted)} excerpt lines are in the kernels delivered "
                "for its op: the kernels were rebuilt after the page was written"
            )
    drift = drifted(BOOK, table, measured, root)
    for line in wrong:
        print(f"WRONG {line}")
    for line in stale:
        print(f"STALE {line}")
    for line in drift:
        print(f"DRIFT {line}")
    pins = unpinned(BOOK, measured, needs, root)
    for line in pins:
        print(f"PIN {line}")
    for page in unlisted:
        print(f"UNLISTED cases/{page}.md (not a GEMM page): add its contracts and kernels")
    print(
        f"{len(table)} case pages listed, {len(wrong)} wrong entries, {len(unlisted)} pages not listed, "
        f"{len(stale)} with excerpts no longer delivered, {len(drift)} Evidence lines with pairs no longer stored, "
        f"{len(pins)} pages with a language not pinned, against {root}"
    )
    weak = uncarried(BOOK, root)
    if "--weak" in sys.argv:
        for name, count in weak:
            print(f"WEAK {name}: {count} size{'s' if count > 1 else ''}")
    print(
        f"{sum(count for _, count in weak)} sizes store their best speedup under {WON} in a text no case page "
        f"carries, over {len(weak)} kernel names (--weak lists them)"
    )
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
