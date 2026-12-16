"""Whether a route may sit where `scaffold --from-trace` found the kernel's entry, by the rule the framework's hook
states (`aklr/plugins/vllm/hook.py`'s docstring; for sglang, the plugins' README): a route never replaces a
function of a kernel library AKLR serves through a provider (aiter's: `aklr/plugins/<library>/provider`), nor a
framework function that only calls one; the exception is an op that fuses the framework's own work into the same
launch.

- `rule`: the rule and its exception, quoted from the checkout; `providers`: the libraries it covers (those AKLR has
  a provider package for);
- `work`: what a framework function does, read from source: the library functions it calls and the work of its own
  (a kernel it launches, a torch op it calls), down the framework functions it calls;
- `judge`: the verdict on one route from those facts (nothing is read: the facts in, the verdict out); `check`:
  the verdicts on the route as chosen and on the framework function around it;
- `neighbours`: where the route breaks the rule, the kernels next to the site on its stream past those its own call
  launches, each with whose it is (the framework's own: an op fusing it into the same launch is the exception),
  its launches a step, its time a launch and the function launching it in source.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import chains, entry

# where each framework's plugin states the rule, relative to the checkout
_STATED = {"vllm": "aklr/plugins/vllm/hook.py", "sglang": "aklr/plugins/README.md"}
_SENTENCE = re.compile(r"(?<=[.])\s+(?=[A-Z`])")


@dataclass(frozen=True)
class Rule:
    text: str  # the rule, quoted
    exception: str  # its exception, quoted (the example it gives left out)
    where: str  # the file quoted, relative to the checkout; "" when no checkout holds it

    def as_json(self) -> dict:
        return {"text": self.text, "exception": self.exception, "where": self.where}


def _checkouts(aklr: Path | None) -> list[Path]:
    """The AKLR checkout given, then the one this tool is in."""
    return [Path(p) for p in (aklr, Path(__file__).resolve().parents[3]) if p is not None]


def quote(text: str) -> tuple[str, str]:
    """The rule's sentence and its exception's out of a hook's docstring or the plugins' README: the sentence saying a
    route never replaces a provider library's function (or that the frameworks call nothing under its plugin), and the
    one about fusing the framework's own work, without the example in parentheses that ends it."""
    sentences = _SENTENCE.split(" ".join(text.split()))
    found = next((s for s in sentences if "never replaces" in s or "and nothing under" in s), "")
    exception = next((s for s in sentences if "own work into the same launch" in s), "")
    return found.lstrip("- "), re.sub(r"\s*\([^()]*\)\.$", ".", exception)


def rule(framework: str, aklr: Path | None = None) -> Rule | None:
    """The rule as the framework's plugin states it, or None where no checkout holds that file."""
    relative = _STATED.get(framework)
    for root in _checkouts(aklr) if relative else []:
        path = root / relative
        if not path.is_file():
            continue
        text = path.read_text(errors="replace")
        if path.suffix == ".py":
            text = ast.get_docstring(ast.parse(text)) or ""
        else:  # the README's bullet on the plugin interface
            text = next((p for p in text.split("\n- ") if "own work into the same launch" in p), "")
        said, exception = quote(text)
        if said:
            return Rule(said, exception, relative)
    return None


def providers(aklr: Path | None = None) -> set[str]:
    """The libraries AKLR serves through a provider: those with `aklr/plugins/<library>/provider/`."""
    for root in _checkouts(aklr):
        found = {p.parent.parent.name for p in (root / "aklr" / "plugins").glob("*/provider/__init__.py")}
        if found:  # a checkout of AKLR (a directory a package is being written into holds none)
            return found
    return set()


@dataclass
class Work:
    """What a framework function does: `calls` the library functions it calls (as it looks them up), `own` its own
    work (each kernel it launches by label, each torch op it calls), its framework callees' included."""

    calls: list[str] = field(default_factory=list)
    own: list[str] = field(default_factory=list)


def _top(dotted: str) -> str:
    return dotted.split(".", 1)[0]


def work(source: entry.Source, function: entry.Def, depth: int = 2, seen: set | None = None) -> Work:
    """What `function` does, read from its source: the calls into other packages it makes, and its own kernels and
    torch ops, through the framework functions it calls `depth` deep. A call source cannot resolve (a method of an
    object, a tensor's) counts as neither."""
    seen = set() if seen is None else seen
    found = Work()
    if function.dotted in seen or not isinstance(function.node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return found
    seen.add(function.dotted)
    for call in entry._own_calls(function.node):
        dotted = entry._dotted(call.func)
        if dotted.startswith("torch.ops."):
            # a custom op of the framework's: its impl's work (an op whose impl only calls a library's function is
            # that call, not the framework's own work); one source does not register (C++) is the framework's own
            impl = source.op_impl(dotted.rsplit(".", 1)[-1])
            below = (
                work(source, impl, depth, seen)
                if impl is not None and source.is_framework(impl.module)
                else None
            )
            if below is None or not (below.calls or below.own):  # not one of source's, or nothing read in it
                found.own.append(dotted)
                continue
            found.calls += below.calls  # the op is no level of its own: its impl at this depth
            found.own += below.own
            continue
        label = source._launched_kernel(function, call)
        if label is not None:
            found.own.append(label)
            continue
        callee, binding = source.resolve_call(function, call.func)
        if callee is None:
            # a function imported from another package whose source is not held, or whose held release lacks it (a
            # method importing a library op newer than the image's library): the import still says whose call it is
            origin = _imported_origin(source, function, call.func)
            if origin and not source.is_framework(origin):
                found.calls.append(origin)
            continue
        if not source.is_framework(callee.module):
            found.calls.append(binding or callee.dotted)
        elif depth > 0:
            below = work(source, callee, depth - 1, seen)
            found.calls += below.calls
            found.own += below.own
    return found


def _imported_origin(source: entry.Source, function: entry.Def, func: ast.expr) -> str | None:
    """The dotted name a called name is imported as, from the function's own imports or its module's, else None."""
    if not isinstance(func, ast.Name):
        return None
    tree = source.module_tree(function.module)
    for scope in (function.node.body, tree[1].body if tree else []):
        origin = source.imported(function.module, scope, func.id)
        if origin:
            return f"{origin[0]}.{origin[1]}" if origin[1] else origin[0]
    return None


@dataclass
class Verdict:
    ok: bool
    route: str  # the route judged: "<caller> -> <target>"
    why: str
    breaks: bool = False  # the rule broken, as opposed to not applying or met by its exception

    def as_json(self) -> dict:
        return {"ok": self.ok, "route": self.route, "why": self.why}


def judge(
    *,
    caller: str,
    target: str,
    package: str,
    framework: str,
    providers: set[str],
    work: Work | None = None,
    fused: list[str] | tuple[str, ...] = (),
) -> Verdict:
    """The verdict on a route on `target` (of `package`) where `caller` looks it up: it breaks the rule when the
    target is a function of a library AKLR serves through a provider (`providers`), or a framework function whose
    `work` is one call into such a library and nothing of its own; an op that fuses the framework's own work (`fused`:
    the framework calls it takes over beside the target, a prologue) is the exception."""
    route = f"{caller} -> {target}"
    framework_own = (
        f"the op fuses {', '.join(fused)} ({framework}'s own work) into the same launch: the exception"
    )
    if package in providers:
        if fused:
            return Verdict(True, route, f"{target} is {package}'s, and {framework_own}")
        return Verdict(False, route, f"{target} is {package}'s function: the route would replace it", True)
    if package != framework:
        return Verdict(
            True,
            route,
            f"{target} is {package}'s, a library AKLR serves through no provider (the rule covers "
            f"{', '.join(sorted(providers)) or 'none: no provider package in the checkout'})",
        )
    library = list(dict.fromkeys(c for c in (work.calls if work else []) if _top(c) in providers))
    if work is not None and len(library) == 1 and not work.own and not fused:
        return Verdict(
            False,
            route,
            f"{target} only calls {library[0]} ({_top(library[0])}'s) and does no work of {framework}'s own: the "
            f"route would replace a {framework} function that only calls one",
            True,
        )
    if fused:
        return Verdict(True, route, f"{target} is {framework}'s, and {framework_own}")
    own = ", ".join(dict.fromkeys(work.own)) if work and work.own else ""
    return Verdict(
        True, route, f"{target} is {framework}'s" + (f", with work of its own ({own})" if own else "")
    )


@dataclass
class Checked:
    verdicts: list[Verdict]  # the route as chosen first; the framework function around a library target next
    rule: Rule | None
    providers: set[str]

    @property
    def ok(self) -> bool:
        return self.verdicts[0].ok

    def as_json(self) -> dict:
        return {
            "ok": self.ok,
            "verdicts": [v.as_json() for v in self.verdicts],
            "rule": self.rule.as_json() if self.rule else None,
        }


def check(
    source: entry.Source,
    chosen: entry.Entry,
    prologue: entry.Prologue | None,
    aklr: Path | None = None,
    up: int = 3,
) -> Checked:
    """The verdicts on the route `scaffold --from-trace` chose (on `chosen.binding` where `chosen.caller` looks it up,
    `prologue` the framework call it takes over first), and, where its target is a library's, on a route one up: on
    the framework caller itself, where its own callers look it up; where that breaks the rule too, on each framework
    function up its callers, `up` levels, a custom op's callers included, until one keeps to it."""
    covered = providers(aklr)
    framework = source.package
    fused = [prologue.binding] if prologue and source.is_framework(prologue.function.module) else []
    package = _top(chosen.callee.module)
    first = judge(
        caller=chosen.caller.dotted,
        target=chosen.binding,
        package=package,
        framework=framework,
        providers=covered,
        work=work(source, chosen.callee) if package == framework else None,
        fused=fused,
    )
    verdicts = [first]
    if package != framework and source.is_framework(chosen.caller.module):
        verdicts.append(
            judge(
                caller="its callers",
                target=chosen.caller.dotted,
                package=framework,
                framework=framework,
                providers=covered,
                work=work(source, chosen.caller),
                fused=fused,
            )
        )
        if verdicts[-1].breaks:  # up the framework's callers, across a custom op to those calling it
            _climb(source, [chosen.caller], verdicts, {chosen.caller.dotted}, covered, framework, up)
    return Checked(verdicts, rule(framework, aklr), covered)


def _climb(source, level, verdicts, seen, covered, framework, up) -> None:
    """Verdicts on each framework function up `level`'s callers, `up` levels, until one keeps to the rule."""
    for _ in range(up):
        above = []
        for function in level:
            for caller in _callers(source, function):
                if caller.dotted in seen or not source.is_framework(caller.module):
                    continue
                seen.add(caller.dotted)
                above.append(caller)
                verdicts.append(
                    judge(
                        caller="its callers",
                        target=caller.dotted,
                        package=framework,
                        framework=framework,
                        providers=covered,
                        work=work(source, caller),
                    )
                )
        if not above or any(v.ok for v in verdicts[1:]):
            return
        level = above


def named(source: entry.Source, dotted: str) -> entry.Def | None:
    """The framework function `dotted` names (`module.function` or `module.Class.method`), from source."""
    parts = dotted.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        module, rest = ".".join(parts[:cut]), parts[cut:]
        found = source.module_tree(module)
        if not found:
            continue
        path, tree = found
        body, parents, node = tree.body, [], None
        for name in rest:
            node = next(
                (
                    n
                    for n in body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == name
                ),
                None,
            )
            if node is None:
                break
            parents.append(node)
            body = node.body
        if node is not None and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            outer = tuple(n for n in parents[:-1] if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
            return entry.Def(module, ".".join(rest), path, node, outer)
        return None
    return None


def _callers(source: entry.Source, function: entry.Def) -> list[entry.Def]:
    """The framework functions calling `function`: resolved where source can tell; for a custom op's impl, those
    calling the op (`torch.ops.<namespace>.<op>(...)`: the impl is registered, not called by name, and the function
    that may hold the route is a caller of the op, such as a linear kernel's `apply_weights` that quantizes first);
    else, for a method, every function calling a method of that name on any object (`moe.run_sorted(...)`: the
    receiver's type is not in source)."""
    found = [caller for caller, _, _ in source.callers(function)]
    op = source.opaque_op(function)
    if op:
        name = op.split("::")[-1]
        for path in source.grep(name):
            module = source.module_of(path)
            if not source.is_framework(module):
                continue
            for node, parents, qual in entry._functions(source.tree(path)):
                if any(
                    entry._dotted(c.func).startswith("torch.ops.")
                    and entry._dotted(c.func).endswith("." + name)
                    for c in entry._own_calls(node)
                ):
                    found.append(entry.Def(module, qual, path, node, tuple(parents)))
    if found or "." not in function.qualname:
        return found
    for path in source.grep(function.name):
        module = source.module_of(path)
        if not source.is_framework(module):
            continue
        for node, parents, qual in entry._functions(source.tree(path)):
            if any(
                isinstance(c.func, ast.Attribute) and c.func.attr == function.name
                for c in entry._own_calls(node)
            ):
                found.append(entry.Def(module, qual, path, node, tuple(parents)))
    return found


def check_named(source: entry.Source, dotted: str, aklr: Path | None = None, up: int = 3) -> Checked:
    """The verdict on a route on the framework function `dotted` (one the static walk from a kernel cannot reach: a
    library that calls its stages through objects it builds at run time, as aiter's fused MoE holds its stages as
    partials), and, where it breaks the rule, on each framework function up its callers, `up` levels: the first that
    keeps to it is where a route may sit, by its own work or the exception's."""
    covered = providers(aklr)
    framework = source.package
    target = named(source, dotted)
    if target is None:
        raise entry.EntryError(f"{dotted}: no such function in {framework}'s source")
    verdicts = [
        judge(
            caller="its callers",
            target=target.dotted,
            package=framework,
            framework=framework,
            providers=covered,
            work=work(source, target),
        )
    ]
    if verdicts[0].breaks:
        _climb(source, [target], verdicts, {target.dotted}, covered, framework, up)
    return Checked(verdicts, rule(framework, aklr), covered)


def lines(checked: Checked, framework: str) -> tuple[list[str], list[str]]:
    """The report's lines and the warnings on the verdicts."""
    report, warnings = [], []
    first = checked.verdicts[0]
    r = checked.rule
    if first.breaks:
        warnings.append(
            f"hook: the route {first.route} breaks the rule {r.where if r else 'the plugin'} states: {first.why}"
            + (f'; the rule: "{r.text}"' if r else "")
            + ": no route package (scaffold writes none): --provider writes the library's op as AKLR's provider "
            f"op, or the op fuses {framework}'s own work next to it"
            + (f' ("{r.exception}")' if r and r.exception else "")
        )
    else:
        report.append(f"hook: the route {first.route} keeps to the rule: {first.why}")
    for i, other in enumerate(checked.verdicts[1:]):
        where = "one up" if i == 0 else "further up"
        if other.ok:
            report.append(
                f"  {where}, a route on {other.route.split(' -> ', 1)[1]} would keep to it: {other.why}"
            )
        else:
            report.append(
                f"  {where}, a route on {other.route.split(' -> ', 1)[1]} breaks it too: {other.why}"
            )
    return report, warnings


@dataclass
class Neighbour:
    family: str
    side: str  # "before" or "after" the site, on its stream
    share: (
        float  # of the site's calls it is the nearest kernel on that side not launched by the op's own call
    )
    per_step: dict  # rows -> its launches a step (every stream)
    us: float  # its mean time a launch
    whose: str  # the framework, a library's name, or "" (found nowhere)
    how: str  # what it is: a Triton kernel of a module, a C++ kernel behind a torch op
    launchers: list[str] = field(default_factory=list)  # the functions launching it, as source has them
    framework: str = ""
    past: tuple = ()  # the op's own kernels between it and the site, where it has any most often
    past_share: float = 0.0  # of the site's calls

    @property
    def candidate(self) -> bool:
        return bool(self.whose) and self.whose == self.framework

    def as_json(self) -> dict:
        return {
            "family": self.family,
            "side": self.side,
            "share": round(self.share, 3),
            "per_step": {str(r): round(v, 2) for r, v in sorted(self.per_step.items())},
            "us": round(self.us, 2),
            "whose": self.whose,
            "how": self.how,
            "launchers": self.launchers,
            "candidate": self.candidate,
            **({"past": list(self.past), "past_share": round(self.past_share, 3)} if self.past else {}),
        }


_TORCH_OP = re.compile(r"torch\.ops\.(\w+)\.(\w+)")
_NAMESPACE = re.compile(r"(?:^|\s)(\w+)::")


def _normal(name: str) -> str:
    """A name without case or underscores, and without a trailing `kernel`: a C++ kernel's name against its op's."""
    text = re.sub(r"[^a-z0-9]", "", name.lower())
    return text[: -len("kernel")] if text.endswith("kernel") and len(text) > len("kernel") else text


def torch_op_callers(source: entry.Source, label: str) -> tuple[str, list[str]]:
    """The torch op a C++ kernel `label` runs behind, matched by name (`fusedFooKernel` and `torch.ops._C.fused_foo`
    alike without case and underscores), and the functions calling it: ("", []) when no op's name matches."""
    want = _normal(label)
    op, callers = "", []
    for path in source.grep("torch.ops."):
        names = {m[0] for m in _TORCH_OP.finditer(source.text(path)) if _normal(m[2]) == want}
        if not names:
            continue
        module = source.module_of(path)
        for node, _, qual in entry._functions(source.tree(path)):
            for call in entry._own_calls(node):
                dotted = entry._dotted(call.func)
                hit = next((n for n in names if dotted == n or dotted.startswith(n + ".")), None)
                if hit:
                    op = op or hit
                    callers.append(f"{module}.{qual}")
    return op, list(dict.fromkeys(callers))


def whose(source: entry.Source, raw: str) -> tuple[str, str, list[str]]:
    """Whose a kernel the trace names `raw` is, what it is and the functions launching it: a Triton, Gluon or FlyDSL
    kernel by its definition's package (the framework's first where a library defines one of that name too), a C++
    kernel by the torch op its name matches and the namespace it is in."""
    label = chains.label(raw)
    kernels = source.kernels(label)
    if kernels:
        own = [k for k in kernels if source.is_framework(k.definition.module)] or kernels
        top = own[0].definition.module.split(".", 1)[0]
        others = sorted({k.definition.module.split(".", 1)[0] for k in kernels} - {top})
        launchers = [launcher.dotted for k in own for launcher, _ in source.launches(k.definition)]
        how = f"a {own[0].kind} kernel of {own[0].definition.module}" + (
            f" ({', '.join(others)} defines one of that name too)" if others else ""
        )
        return top, how, list(dict.fromkeys(launchers))
    op, callers = torch_op_callers(source, label)
    m = _NAMESPACE.search(raw)
    namespace = m[1] if m else ""
    if callers:
        tops = {c.split(".", 1)[0] for c in callers}
        top = source.package if source.package in tops else sorted(tops)[0]
    else:
        top = namespace if namespace in source.roots else ""
    how = (
        "a C++ kernel"
        + (f" of namespace {namespace}" if namespace else "")
        + (f", behind {op} (matched by name)" if op else ": no torch op of its name found")
    )
    return top, how, callers


def _nearest(runs, own: set[str]) -> dict[str, tuple[int, dict[tuple, int]]]:
    """Each family that is the nearest on a side not of the op's own call: in how many calls, and the op's own
    kernels between it and the site in them (by how many calls each run of them)."""
    first: dict[str, tuple[int, dict[tuple, int]]] = {}
    for run, n in runs.items():
        i = next((i for i, f in enumerate(run) if f not in own), len(run))
        family = run[i] if i < len(run) else "|"
        count, past = first.get(family, (0, {}))
        past[run[:i]] = past.get(run[:i], 0) + n
        first[family] = (count + n, past)
    return first


def neighbours(source: entry.Source, site, chosen: entry.Entry) -> list[Neighbour]:
    """The kernels next to the site on its stream, past those its own call launches (the target's, a split's
    reduction), each with its share of the site's calls, its launches a step and time a launch, whose it is and who
    launches it; the framework's own first, by their share, those before the site first among equals (a prologue
    the op can take over), then by time."""
    own = {site.family} | {chains.family(label) for label, _ in source.launched(chosen.callee, depth=8)}
    runs = {
        "before": site.runs_before or {(f,): n for f, n in site.before.items()},
        "after": site.runs_after or {(f,): n for f, n in site.after.items()},
    }
    found = []
    for side, by_run in runs.items():
        total = sum(by_run.values()) or 1
        for family, (n, between) in _nearest(by_run, own).items():
            if family == "|":
                continue
            past, k = max(((r, c) for r, c in between.items() if r), key=lambda x: x[1], default=((), 0))
            stats = site.kernels.get(family, {})
            top, how, launchers = whose(source, stats.get("raw", family))
            found.append(
                Neighbour(
                    family,
                    side,
                    n / total,
                    stats.get("per_step", {}),
                    stats.get("us", 0.0),
                    top,
                    how,
                    launchers,
                    framework=source.package,
                    past=past,
                    past_share=k / total,
                )
            )
    found.sort(key=lambda b: (not b.candidate, -round(b.share, 2), b.side != "before", -b.us))
    return found


def _per_step(per_step: dict) -> str:
    if not per_step:
        return "launches a step not in the trace"
    if len(set(per_step.values())) == 1:
        rows = ", ".join(str(r) for r in sorted(per_step))
        return f"{next(iter(per_step.values())):g} a step (at {rows} rows)"
    return ", ".join(f"{v:g} a step at {r} rows" for r, v in sorted(per_step.items()))


def neighbour_lines(found: list[Neighbour], own: list[str] | None = None) -> list[str]:
    """The report's lines on the neighbours: the framework's own numbered, as candidates, the rest after."""
    framework = found[0].framework if found else ""
    out = [
        f"hook: {framework}'s own kernels next to it on its stream (past those its own call launches), any of which "
        "an op fusing it into the same launch keeps to the rule (the exception); by their share of its calls:"
    ]
    candidates = [n for n in found if n.candidate]
    for i, n in enumerate(candidates, 1):
        launched = ", ".join(n.launchers[:3]) + (
            f" and {len(n.launchers) - 3} more" if len(n.launchers) > 3 else ""
        )
        out.append(
            f"  {i}. {n.family}: {n.side} it in {n.share:.0%} of its calls"
            + (f" (past {', '.join(n.past)}, the op's own, in {n.past_share:.0%})" if n.past else "")
            + f"; {_per_step(n.per_step)}, {n.us:.1f} us a "
            f"launch; {n.how}; "
            + (f"launched by {launched}" if launched else "its launching function not found in source")
        )
    if not candidates:
        out.append(f"  none: no kernel next to it is {framework}'s own by its source")
    rest = [n for n in found if not n.candidate]
    if rest:
        out.append(
            "  not the framework's: "
            + "; ".join(
                f"{n.family} {n.side} it in {n.share:.0%} ({n.whose + chr(39) + 's' if n.whose else 'whose: not found'})"
                for n in rest
            )
        )
    return out
