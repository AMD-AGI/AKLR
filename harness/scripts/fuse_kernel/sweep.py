"""Variants of a kernel as directories `opcheck --kernel` takes: the sources of a committed schema (or a directory)
copied once per combination of module-level constants set anew.

    python3 -m fuse_kernel sweep --schema JSON --out DIR --set QHEADS=96 --set 'MAXSPLIT=4|6|8'
    python3 -m fuse_kernel opcheck --schema JSON --kernel "$(cat DIR/list)" --rows ...

Each --set NAME=V1|V2|... replaces the value of every top-level assignment of NAME in every source file, one line or
a table over several (`_CONFIGS = (...)`: write the new table as the value, or --set NAME=@file to read it from a
file; several files take one @ before them all: --set '_GEMM_CFG=@bm16.py|bm32.py|bm32n64.py'), and a name that no
file assigns stops the sweep: a typo would time the unchanged kernel. The variants are
the product of the sets, named by their values (QHEADS96_MAXSPLIT4; a value read from a file by its name);
`DIR/list` holds their paths comma-separated, and `--set` of a single value makes one variant. A function's body
is edited by hand. With --cold [K] (and --cold-min-mb, --cold-span-gb) the opcheck command it prints, and
DIR/opcheck.args, time the variants on the cold clocks (opcheck's --cold).
"""

from __future__ import annotations

import itertools
import json
import re
import shutil
from pathlib import Path


def sources_of(schema: Path | None, kernel: Path | None) -> dict[str, str]:
    """{file name: text} of a schema's kernel sources, or of a directory's .py files."""
    if schema is not None:
        data = json.loads(schema.read_text())
        return {s["path"]: s["content"] for s in data["kernel"]["sources"]}
    return {f.name: f.read_text() for f in sorted(kernel.glob("*.py")) if f.name != "__init__.py"}


def parse_sets(sets: list[str]) -> list[tuple[str, list[str]]]:
    """[(NAME, [values])] from NAME=V1|V2 arguments; a value @path is the file's text (a table)."""
    out = []
    for item in sets:
        name, _, values = item.partition("=")
        if not name.isidentifier() or not values:
            raise SystemExit(f"--set {item!r}: write NAME=V1|V2|... or NAME=@file")
        if values.startswith("@"):
            out.append((name, [f"@{path}" for path in values[1:].split("|")]))
        else:
            out.append((name, values.split("|")))
    return out


def _value(value: str) -> tuple[str, str]:
    """A --set value's text and its label: a file's text, named by the file."""
    if value.startswith("@"):
        path = Path(value[1:])
        return path.read_text().strip(), path.stem
    return value, re.sub(r"[^0-9A-Za-z.-]", "", value)


def assign(text: str, name: str, value: str) -> tuple[str, int]:
    """`text` with every top-level assignment of `name` (`name = ...` or `name: type = ...`, its value on one line
    or spread over several, a table) given `value` in its place, a one-line value's trailing comment kept; and how
    many assignments changed."""
    import ast

    try:
        tree = ast.parse(text)
    except SyntaxError:
        tree = None
    lines = text.splitlines(keepends=True)
    spans = []
    for node in tree.body if tree is not None else ():
        target = (
            node.targets[0]
            if isinstance(node, ast.Assign) and len(node.targets) == 1
            else getattr(node, "target", None)
        )
        if (
            isinstance(node, (ast.Assign, ast.AnnAssign))
            and isinstance(target, ast.Name)
            and target.id == name
        ):
            if node.value is not None:
                spans.append(node.value)
    for value_node in reversed(spans):  # from the end, so that earlier offsets hold
        first, last = value_node.lineno - 1, value_node.end_lineno - 1
        head = lines[first][: value_node.col_offset]
        tail = lines[last][value_node.end_col_offset :]
        lines[first : last + 1] = [head + value + tail]
    if tree is None:  # a source ast cannot read: one-line assignments by pattern
        pattern = re.compile(rf"^({re.escape(name)}\s*(?::[^=]+)?=\s*)([^#\n]*?)(\s*#.*)?$", re.M)
        return pattern.subn(lambda m: f"{m[1]}{value}{m[3] or ''}", text)
    return "".join(lines), len(spans)


def variants(sources: dict[str, str], sets: list[tuple[str, list[str]]]) -> dict[str, dict[str, str]]:
    """{variant name: {file: text}} for every combination of the sets' values."""
    for name, _ in sets:
        if not any(assign(text, name, "0")[1] for text in sources.values()):
            raise SystemExit(f"no source assigns {name} at a line's start: nothing to sweep")
    out = {}
    for combo in itertools.product(*(values for _, values in sets)):
        files = dict(sources)
        for (name, _), value in zip(sets, combo):
            files = {path: assign(text, name, _value(value)[0])[0] for path, text in files.items()}
        label = "_".join(f"{name}{_value(value)[1]}" for (name, _), value in zip(sets, combo))
        out[label or "copy"] = files
    return out


def run(args) -> int:
    sources = sources_of(args.schema, args.kernel)
    out = Path(args.out)
    made = []
    for label, files in variants(sources, parse_sets(args.set)).items():
        target = out / label
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        for path, text in files.items():
            (target / path).write_text(text)
        made.append(str(target.resolve()))
    (out / "list").write_text(",".join(made) + "\n")
    print(f"{len(made)} variants under {out} (paths in {out / 'list'})")
    # the command that times them, with the cold clocks when asked (opcheck's --cold: a sweep's gain on warm
    # weights need not hold where serving reads them cold)
    cold = opcheck_cold_args(args)
    (out / "opcheck.args").write_text(" ".join(cold) + "\n")
    schema = args.schema or "<the committed schema>"
    print(
        f'time them: python3 -m fuse_kernel opcheck --schema {schema} --kernel "$(cat {out / "list"})" {" ".join(cold)}'.rstrip()
    )
    return 0


def opcheck_cold_args(args) -> list[str]:
    """opcheck's --cold arguments a sweep was given (none without --cold)."""
    cold = getattr(args, "cold", 0)
    if not cold:
        return []
    out = ["--cold"] + ([str(cold)] if cold > 0 else [])
    if getattr(args, "cold_min_mb", 16) != 16:
        out += ["--cold-min-mb", str(args.cold_min_mb)]
    if getattr(args, "cold_span_gb", 8.0) != 8.0:
        out += ["--cold-span-gb", f"{args.cold_span_gb:g}"]
    return out
