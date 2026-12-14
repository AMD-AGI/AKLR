"""The framework's own fused paths for a model that the served recipe does not run: a model package's kernels gated by
a flag (vLLM's `--monokernel`: `kernel_config.monokernel`) and the refusals that keep a deployment off them.

survey prices the kernels serving launches; a path the image ships and the recipe never enters is in no trace.
MiniMax-M3.1-Flash's vLLM 0.35 image holds a launch for each sparse layer's whole FFN (the attention all-reduce to
the MoE all-reduce, 1-16 rows at TP4) that the daily recipe is refused for its NVFP4 KV, DSpark drafts and DBO,
none of which the launch reads: a candidate to carry in before pricing anything it covers (SKILL.md, step 3).

Reads the package's Python on the CPU: each function whose name says it refuses (`refus`) with the strings in it,
and each `kernel_config.<flag>` a module reads, by directory. Which refusals touch the kernel itself is the reader's
call: the package's own comments and executors say what each path reads.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

FLAG = re.compile(r"\bkernel_config\.([a-z_]+)\b")
REFUSES = re.compile(r"refus", re.IGNORECASE)


def _strings(node: ast.AST) -> list[str]:
    """The string constants under `node`, an f-string's literal parts joined around a `{}`; a name alone (an
    attribute a getattr reads) is left out."""
    found = []
    stack = [node]
    while stack:
        sub = stack.pop(0)
        if isinstance(sub, ast.JoinedStr):
            found.append("".join(v.value if isinstance(v, ast.Constant) else "{}" for v in sub.values))
            continue
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", sub.value):
                found.append(sub.value)
            continue
        stack.extend(ast.iter_child_nodes(sub))
    return found


def scan(src: Path) -> list[dict]:
    """[{dir, flags: {flag: [file:line]}, refusals: [{at, function, reasons}]}] by directory, under `src`."""
    by_dir: dict[str, dict] = {}
    for path in sorted(Path(src).rglob("*.py")):
        text = path.read_text(errors="replace")
        rel = path.relative_to(src)
        entry = by_dir.setdefault(str(rel.parent), {"dir": str(rel.parent), "flags": {}, "refusals": []})
        for number, line in enumerate(text.splitlines(), 1):
            for flag in FLAG.findall(line):
                entry["flags"].setdefault(flag, []).append(f"{rel}:{number}")
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and REFUSES.search(node.name):
                body = node.body[1:] if ast.get_docstring(node) else node.body
                reasons = []
                for statement in body:
                    for s in _strings(statement):
                        s = " ".join(s.split())
                        if len(s) > 3 and s not in reasons and not s.startswith("_"):
                            reasons.append(s)
                entry["refusals"].append(
                    {"at": f"{rel}:{node.lineno}", "function": node.name, "reasons": reasons}
                )
    return [e for e in by_dir.values() if e["flags"] or e["refusals"]]


def render(found: list[dict], command: str = "") -> str:
    flags = sorted({f for e in found for f in e["flags"]})
    lines = [
        "the framework's gated paths in this package and what refuses them (a path the recipe does not enter is in "
        "no trace; carry in one whose refusals do not touch its kernel: SKILL.md, step 3)",
        "flags: " + (", ".join(f"--{f.replace('_', '-')}" for f in flags) or "none"),
    ]
    if command:
        given = [f for f in flags if f"--{f.replace('_', '-')}" in command.split()]
        lines.append(
            "the recipe passes: " + (", ".join(f"--{f.replace('_', '-')}" for f in given) or "none of them")
        )
    for e in found:
        lines.append(f"{e['dir']}/")
        for flag, at in sorted(e["flags"].items()):
            lines.append(f"  reads kernel_config.{flag}: {', '.join(at[:3])}{' ...' if len(at) > 3 else ''}")
        for r in e["refusals"]:
            lines.append(f"  {r['at']} {r['function']}: " + ("; ".join(r["reasons"][:24]) or "(no strings)"))
    return "\n".join(lines)


def run(args) -> int:
    src = Path(args.src)
    if not src.is_dir():
        print(f"no directory {src}")
        return 1
    found = scan(src)
    print(render(found, args.served_command or ""))
    return 0 if found else 1
