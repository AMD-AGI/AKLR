"""`scaffold --from-trace`: a new op's spec and starting kernel from a served trace, the framework's source and the
shapes the model sends (a capture's calls, or the model's adapter).

1. The site (trace_site): the kernel family's calls a step at each row count, its neighbour on its stream.
2. The entry (entry): the kernel's definition and launcher, up to the opaque op whose impl calls it (the route's
   caller and callee), the prologue the caller runs first whose kernel is the trace's neighbour (a quantizer), the
   statements the stretch needs and the branch it sits on.
3. The shapes (shapes): axes, tensors and points from the calls.
4. The rule (hook_rule): whether a route may sit there, by what the framework's hook states (a route never replaces
   a function of a library AKLR serves through a provider, nor a framework function that only calls one, unless the
   op fuses the framework's own work into the same launch); where it may not, no route package is written.

The spec is the one `scaffold SPEC` renders (scaffold.py), with `callees`, `prologue`, `out`, `baseline`, `points`,
`rows` and `kernel` filled; the starting kernel is the framework's own code for the stretch, carried (carry).
Nothing is imported from the framework; nothing names a model: the model's knowledge is in its adapter.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import adapters, carry, entry, hook_rule, provider_op, shapes, trace_site
from .entry import Source


class FromTraceError(ValueError):
    pass


# a parameter a function that returns nothing writes its result into, by its name
_OUTPUT_NAME = re.compile(r"^(o|out|output|outs|outputs|dst)(_\w+)?$|_(out|output)$")
_UNKNOWN = object()
_DTYPE_NAME = re.compile(r"^(bfloat16|float(16|32|64)|float8_\w+|u?int(8|16|32|64)|bool)$")


def _tuple_parts(calls: list[dict], names: list[str]) -> dict[str, int]:
    """The arguments the calls pass as a tuple of tensors (a capture documents one element by element): each with
    its length, the same in every call."""
    parts = {}
    for name in names:
        values = [c.get("args", {}).get(name) for c in calls]
        if all(isinstance(v, list) and v and all(isinstance(e, dict) for e in v) for v in values):
            if len({len(v) for v in values}) != 1:
                raise FromTraceError(
                    f"{name}: a tuple of {sorted({len(v) for v in values})} tensors across calls"
                )
            parts[name] = len(values[0])
    return parts


def _flat(name: str, parts: dict[str, int]) -> list[str]:
    """The op's tensors an argument is: itself, or a tuple's elements `<name>_<i>`."""
    return [f"{name}_{i}" for i in range(parts[name])] if name in parts else [name]


def _mapped(name: str, param: str, parts: dict[str, int]) -> dict[str, str]:
    """Each op tensor of the caller's `name` -> the expression of the callee's parameter it is."""
    if name not in parts:
        return {name: param}
    return {f"{name}_{i}": f"{param}[{i}]" for i in range(parts[name])}


def _flat_calls(calls: list[dict], parts: dict[str, int], written: list[str]) -> list[dict]:
    """The calls with each tuple argument's elements as arguments of their own, and the parameters written in
    place (`written`, the caller returning nothing) as their results."""
    out = []
    for call in calls:
        args = dict(call.get("args", {}))
        for name, n in parts.items():
            value = args.pop(name)
            args.update({f"{name}_{i}": value[i] for i in range(n)})
        result = list(call.get("result") or [])
        result += [args[f] for name in written for f in _flat(name, parts)]
        out.append({**call, "args": args, "result": result})
    return out


def _range(index: dict) -> str:
    """What the calls say of an index input's values."""
    if index["kind"] == "bytes":
        return "values a format's, not any bytes"
    values = index["values"]
    if values is None:
        return "values not captured" + (
            ": whether -1 pads it is not known" if index["kind"] == "slots" else ""
        )
    pads = "-1 pads it" if index["pads"] else "no -1 in it"
    return f"values in [{values['min']}, {values['max']}]: {pads}"


def _scalar_line(name: str, value) -> str:
    """`name = value` as the caller's code has it: a dtype's name as the torch dtype."""
    if isinstance(value, str) and _DTYPE_NAME.match(value):
        return f"{name} = torch.{value}"
    return f"{name} = {value!r}"


@dataclass
class Built:
    spec: dict
    kernel: str  # the starting kernel's source
    report: list[str] = field(default_factory=list)  # what was found, chosen and left to the author
    warnings: list[str] = field(default_factory=list)  # what was not done: (!) lines


def _negate(condition: str) -> str:
    if condition.startswith("not (") and condition.endswith(")"):
        return condition[5:-1]
    return f"not ({condition})"


def _params(function: ast.FunctionDef) -> list[str]:
    a = function.args
    return [p.arg for p in (*a.posonlyargs, *a.args, *a.kwonlyargs)]


def _defaults(function: ast.FunctionDef) -> dict[str, str]:
    a = function.args
    positional = [*a.posonlyargs, *a.args]
    found = {
        p.arg: ast.unparse(d) for p, d in zip(positional[len(positional) - len(a.defaults) :], a.defaults)
    }
    found.update({p.arg: ast.unparse(d) for p, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None})
    return found


def _is_tensor(function: ast.FunctionDef, name: str) -> bool | None:
    for p in (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs):
        if p.arg == name and p.annotation is not None:
            text = ast.unparse(p.annotation)
            return "Tensor" in text
    return None


def _returns_value(function: ast.FunctionDef) -> bool:
    return any(isinstance(n, ast.Return) and n.value is not None for n in ast.walk(function))


def _passed(callee: ast.FunctionDef, call: ast.Call) -> set[str]:
    """The callee's parameters `call` hands an argument (a capture binds these alone: a default is not recorded)."""
    a = callee.args
    positional = [p.arg for p in (*a.posonlyargs, *a.args)]
    return {*positional[: len(call.args)], *(k.arg for k in call.keywords if k.arg)}


def _through_callee(chosen: entry.Entry, document: dict) -> tuple[entry.Entry, dict, str]:
    """`--calls` of the route's callee itself (a capture of the function the caller calls, as the route receives
    it): the op takes the callee's parameters, so the stretch is a caller that hands each one on as it is. The
    callee's own signature and the caller's import of it, a call of it by keyword; the captured calls kept to the
    ones this call site makes (another caller passing other parameters, a bf16 output for a quantized one, is not
    this route's)."""
    callee, call = chosen.callee.node, chosen.call
    params = _params(callee)
    name = ast.unparse(call.func)
    imports = [
        s
        for s in chosen.caller.node.body
        if isinstance(s, (ast.Import, ast.ImportFrom)) and name in {(n.asname or n.name) for n in s.names}
    ]
    through = ast.Call(
        func=call.func, args=[], keywords=[ast.keyword(arg=p, value=ast.Name(p, ast.Load())) for p in params]
    )
    wrapper = ast.FunctionDef(
        name=chosen.caller.node.name,
        args=copy.deepcopy(callee.args),
        body=[*imports, ast.Expr(through)],
        decorator_list=[],
        returns=None,
        type_params=[],
    )
    ast.fix_missing_locations(ast.copy_location(wrapper, chosen.caller.node))
    passed = _passed(callee, call)
    nones = {
        p
        for p, e in (entry.bind(callee, call) or {}).items()
        if isinstance(e, ast.Constant) and e.value is None
    }
    kept = [
        c
        for c in document["calls"]
        if set(c.get("args", {})) == passed and all(c["args"].get(p) is None for p in nones & passed)
    ]
    if not kept:
        raise FromTraceError(
            f"none of the {len(document['calls'])} captured calls of {chosen.binding} passes what "
            f"{ast.unparse(call)} passes: {sorted(passed)}"
        )
    note = (
        f"--calls are of the callee {chosen.binding}: the op takes its parameters as the route receives them; "
        f"{len(kept)} of {len(document['calls'])} calls made as {chosen.caller.name} makes them"
    )
    stretch = dataclasses.replace(
        chosen, caller=dataclasses.replace(chosen.caller, node=wrapper), call=through
    )
    return stretch, {**document, "calls": kept}, note


def choose(entries: list[entry.Entry], source: Source, site: trace_site.Site, caller: str | None):
    """The entry serving runs: the one `caller` names, else the one whose prologue launches the kernel the trace
    has in front of the site (or, with nothing in front, the one with no prologue); and why."""
    if caller:
        picked = [e for e in entries if e.caller.dotted == caller or e.caller.name == caller]
        if not picked:
            raise FromTraceError(
                f"--caller {caller}: not among {', '.join(sorted({e.caller.dotted for e in entries}))}"
            )
        entries = picked
    scored = []
    before = site.predecessor()
    for e in entries:
        found, notes = entry.prologues(source, e)
        labels = {label for p in found for label, _ in p.kernels}
        scored.append((e, found, notes, labels))
    if before:
        match = [s for s in scored if before in s[3]]
        why = f"its prologue launches {before}, the kernel in front of every {site.family} in the trace"
    else:
        match = [s for s in scored if not s[1]]
        why = "it runs no prologue, and the trace has no one kernel in front of the site"
    if not match and len({id(s[0].call) for s in scored}) == 1 and not scored[0][1]:
        match = scored  # one call reaches the kernel: what runs in front of it is not this caller's
        why = f"it is the one call into the kernel (no prologue: {before} in front is launched before it)"
    if len(match) > 1:  # the same call twice on two branches: the one whose prologue the trace saw
        calls = {id(s[0].call) for s in match}
        if len(calls) > 1:
            raise FromTraceError(
                "several callers fit the trace: "
                + "; ".join(f"{s[0].caller.dotted} ({ast.unparse(s[0].call)})" for s in match)
                + ": name one with --caller"
            )
    if not match and len(scored) > 1:
        # no prologue tells them apart (what runs in front is built at run time): the call whose callee's name
        # shares the most words with the kernel's, where one does (vLLM's decode and prefill top-k hosts over one
        # builder, the trace's kernel `..._decode_indices_w16`)
        words = set(re.split(r"[^a-z0-9]+", site.family.lower()))
        shared = [(len(words & set(re.split(r"[^a-z0-9]+", s[0].callee.name.lower()))), s) for s in scored]
        best = max(n for n, _ in shared)
        top = [s for n, s in shared if n == best]
        if best and len(top) == 1:
            match = top
            why = f"its callee {top[0][0].callee.name} shares the most words with {site.family}"
    if not match:
        raise FromTraceError(
            "no caller's prologue fits the trace "
            f"(in front of {site.family}: {dict(site.before.most_common(3))}); callers: "
            + "; ".join(f"{s[0].caller.dotted} prologue kernels {sorted(s[3]) or 'none'}" for s in scored)
            + ": name one with --caller"
        )
    return match[0], why, [s for s in scored if s is not match[0]]


def tensor_row_calls(document: dict) -> tuple[dict, str]:
    """The captured calls whose rows were read, and what was left out: a call whose rows the capture could not read
    takes its activation as no tensor (an object kept as its repr, an activation already quantized): not a call
    the op takes, and the route declines it (its argument is no tensor)."""
    others = [c for c in document["calls"] if c.get("rows") is None]
    if not others:
        return document, ""
    kept = {**document, "calls": [c for c in document["calls"] if c.get("rows") is not None]}
    kinds = sorted({f"{k}: {v}" for c in others for k, v in c.get("args", {}).items() if isinstance(v, str)})
    return kept, (
        f"{len(others)} of the captured calls hold no tensor rows ({'; '.join(kinds[:3])}): not the op's, the route "
        "declines a call whose argument is no tensor"
    )


def kernel_made(source: Source, caller: entry.Def) -> set[str]:
    """The names `caller` assigns a call's results to where the call launches kernels (a quantizer's): what the
    caller computes on the GPU itself."""
    made = set()
    for statement in ast.walk(caller.node):
        if isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Call):
            function, _ = source.resolve_call(caller, statement.value.func)
            if (
                function is not None
                and isinstance(function.node, ast.FunctionDef)
                and source.launched(function)
            ):
                made |= entry._assigned(statement)
    return made


def unhanded_locals(binding: dict[str, ast.expr], handed: set[str], made: set[str]) -> dict[str, str]:
    """The callee's parameters bound to what the caller computes on the GPU itself (`made`, kernel_made) and the op
    is not handed: a route on the callee gets those values, which the op does not take."""
    return {p: ast.unparse(e) for p, e in binding.items() if p not in handed and entry._names(e) & made}


def _call_into(source: Source, caller: entry.Def, function: entry.Def) -> ast.Call | None:
    """`caller`'s call of `function`: by its name (a function, a method through any object), or, for a custom op's
    impl, of the op (`torch.ops.<namespace>.<op>(...)`)."""
    op = (source.opaque_op(function) or "").split("::")[-1]
    for call in entry._own_calls(caller.node):
        dotted = entry._dotted(call.func)
        if op and dotted.startswith("torch.ops.") and dotted.endswith("." + op):
            return call
        if entry._call_name(call) == function.name and not dotted.startswith("torch.ops."):
            return call
    return None


def descend(source: Source, site: trace_site.Site, caller: str) -> list[entry.Entry]:
    """Entries whose caller is `caller`, a framework function on the way from the kernel to an entry the walk merged
    it into: the walk keeps a function once, so a wrapper the decoder layer calls (an all-reduce's, which then calls
    the norm the layer also calls directly) is no entry of its own. Each is a call `caller` makes whose callee
    launches the site's kernel down the framework functions it calls."""
    function = hook_rule.named(source, caller)
    if function is None:
        return []
    labels = {k.label for k in source.kernels(site.label)} | {site.label}
    kernel = next(iter(source.kernels(site.label)), None)
    out = []
    for call in entry._own_calls(function.node):
        callee, binding = source.resolve_call(function, call.func)
        if (
            callee is None
            or kernel is None
            or not isinstance(callee.node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ):
            continue
        down = next((hops for label, hops in source.launched(callee) if label in labels), None)
        if down is None and not any(
            source._launched_kernel(callee, c) in labels for c in entry._own_calls(callee.node)
        ):
            continue
        out.append(
            entry.Entry(
                function,
                source.opaque_op(function) or "",
                callee,
                binding or callee.dotted,
                call,
                down or [],
                kernel,
                package="" if source.is_framework(callee.module) else callee.module.split(".", 1)[0],
            )
        )
    return out


def climb(source: Source, found: list[entry.Entry], caller: str, levels: int = 3) -> list[entry.Entry]:
    """Entries whose caller is `caller`, a framework function up the framework callers of the walk's entries
    (hook_rule's: a custom op's impl to the functions calling the op, a method to those calling it on any object):
    where the walk from the kernel stops at a function that only calls a library (an op's impl calling aiter), the
    route a hook keeps to sits higher, at a caller that runs work of its own first (a quantizer: the prologue). Each
    is the call `caller` makes on the way down, its hops down to the kernel the walk's own."""
    out, seen = [], set()
    frontier = [
        (
            e.caller,
            [entry.Hop(e.caller, e.callee, e.call, entry.conditions(e.caller.node, e.call)), *e.down],
            e,
        )
        for e in found
        if source.is_framework(e.caller.module)
    ]
    for _ in range(levels):
        after = []
        for function, down, base in frontier:
            for above in hook_rule._callers(source, function):
                if not source.is_framework(above.module) or (above.dotted, function.dotted) in seen:
                    continue
                seen.add((above.dotted, function.dotted))
                call = _call_into(source, above, function)
                if call is None:
                    continue
                if above.dotted == caller or above.qualname == caller:
                    resolved, binding = source.resolve_call(above, call.func)
                    out.append(
                        entry.Entry(
                            above,
                            source.opaque_op(above) or "",
                            function,
                            binding
                            if resolved is not None and resolved.dotted == function.dotted
                            else function.dotted,
                            call,
                            down,
                            base.kernel,
                        )
                    )
                    continue
                hop = entry.Hop(above, function, call, entry.conditions(above.node, call))
                after.append((above, [hop, *down], base))
        frontier = after
        if (
            out or not frontier
        ):  # the level `caller` is at: none higher is looked at (a method's callers by its name
            break  # alone, `forward`, are every module's)
    return out


def coverage(site: trace_site.Site, calls: list[dict], report: list[str]) -> list[str]:
    """Whether the calls account for every launch of the family the trace runs: at each row count, the calls'
    `per_step` (how many times a step makes that call: the model's layers that have the linear) summed against the
    trace's launches a step. A shortfall is a shape the calls do not list (another linear of the model reaching the
    same kernel), which the op then never serves; a surplus, a count set too high. Rows whose calls give no
    `per_step` are not checked, and the report says so."""
    counted, uncounted, warnings = {}, set(), []
    for call in calls:
        rows = int(call["rows"])
        if "per_step" in call:
            counted[rows] = counted.get(rows, 0.0) + float(call["per_step"])
        else:
            uncounted.add(rows)
    for rows, launches in sorted(site.per_step.items()):
        if rows in uncounted or rows not in counted:
            continue
        if launches > counted[rows] + 0.5:
            warnings.append(
                f"at {rows} rows the trace runs {launches:g} launches of {site.family} a step and the calls account "
                f"for {counted[rows]:g}: {launches - counted[rows]:g} a step are of shapes the calls do not list "
                "(another linear of the model: add it to the calls, or to the model's adapter)"
            )
        elif launches < counted[rows] - 0.5:
            warnings.append(
                f"at {rows} rows the calls account for {counted[rows]:g} launches of {site.family} a step and the "
                f"trace runs {launches:g}: a call's per_step is too high, or those calls launch another kernel"
            )
    if uncounted & set(site.per_step):
        report.append(
            f"the calls give no per_step at {sorted(uncounted & set(site.per_step))} rows: whether they account "
            f"for every launch of {site.family} is not checked"
        )
    return warnings


def build(
    traces: list[str],
    kernel: str,
    source_root: Path,
    *,
    framework: str = "",
    contract: str,
    package: str = "",
    description: str = "",
    versions: list[str] | None = None,
    rows: list[int] | None = None,
    caller: str | None = None,
    calls: Path | None = None,
    model: str = "",
    config: Path | None = None,
    tp: int = 1,
    row_axis: str = "n_tokens",
    phase: str = "decode",
    extra: dict[str, Path] | None = None,
    aklr: Path | None = None,
    provider: bool = False,
    hook_only: bool = False,
) -> Built:
    """`hook_only`: stop once the route is chosen and judged by the hook's rule (no shapes are read: the verdict
    needs none), the spec holding the verdict alone."""
    report, warnings = [], []
    site = trace_site.find(traces, kernel, rows, phase)
    report.append(
        f"site: {site.family} ({site.raw}), calls a step "
        + ", ".join(f"{v:g} at {r} rows" for r, v in sorted(site.per_step.items()))
        + f"; in front of it: {dict(site.before.most_common(2))}"
    )
    framework = framework or site.framework
    if framework not in ("vllm", "sglang"):
        raise FromTraceError(f"framework {framework!r}: give --framework vllm or sglang")
    source = Source(source_root, framework, extra)
    try:
        found, notes = entry.entries(source, site.label, provided=provider)
    except entry.EntryError as missing:
        if not (hook_only and caller):
            raise
        # a kernel named at run time (a FlyDSL build key's name) is in no source: the caller is judged by its own
        checked = hook_rule.check_named(source, caller, aklr)
        report.append(f"entry: {caller}, as --caller names it, judged by its own source ({missing})")
        said, broken = hook_rule.lines(checked, framework)
        return Built({"hook": checked.as_json(), "caller": caller}, "", report + said, warnings + broken)
    warnings += [f"entry: {n}" for n in notes]
    if not found:
        raise FromTraceError(
            f"{site.label}: no opaque op's impl reaches it"
            + (f" ({'; '.join(notes)})" if notes else "")
            + ": a route needs a function the framework runs eagerly (whole_layer.md for a whole-layer kernel)"
        )
    document = shapes.load(calls) if calls else None
    if document:
        document, said = tensor_row_calls(document)
        if said:
            report.append(said)
        if not document["calls"]:
            raise FromTraceError(f"{calls}: no captured call holds tensor rows")
    named = (document or {}).get("function", "").replace(":", ".")
    if not caller and named and any(e.caller.dotted == named for e in found):
        caller = named  # the function the calls were captured of
    if hook_only and caller and not any(e.caller.dotted == caller for e in found):
        # a caller the static walk from the kernel does not reach (a library calling its stages through objects
        # it builds at run time): judged by its own source, then up its callers where it breaks the rule
        checked = hook_rule.check_named(source, caller, aklr)
        report.append(
            f"entry: {caller}, as --caller names it: the walk from {site.label} reaches "
            f"{', '.join(sorted({e.caller.dotted for e in found}))} only (a library's run-time dispatch hides the "
            "rest): the route is judged by the caller's own source"
        )
        said, broken = hook_rule.lines(checked, framework)
        return Built({"hook": checked.as_json(), "caller": caller}, "", report + said, warnings + broken)
    if caller and not any(e.caller.dotted == caller or e.caller.name == caller for e in found):
        below = descend(source, site, caller)
        if below:
            report.append(
                f"entry: {caller}, as --caller names it, on the way down to the kernel (the walk merged it into "
                f"{', '.join(sorted({e.caller.dotted for e in found}))}): its call {ast.unparse(below[0].call)}"
            )
            found = [*found, *below]
    if caller and not any(e.caller.dotted == caller or e.caller.name == caller for e in found):
        climbed = climb(source, found, caller)
        if climbed:
            report.append(
                f"entry: {caller}, as --caller names it, up the framework's callers of "
                f"{', '.join(sorted({e.caller.dotted for e in found}))} (a custom op's callers included): its call "
                f"{ast.unparse(climbed[0].call)}"
            )
            found = [*found, *climbed]
    (chosen, prologues, prologue_notes, _), why, others = choose(found, source, site, caller)
    if chosen.package:
        report.append(
            f"entry: {chosen.caller.dotted} calls into {chosen.package} there: {chosen.binding}"
            + (f" (defined {chosen.callee.dotted})" if chosen.callee.dotted != chosen.binding else "")
            + " -> "
            + "".join(f"{h.callee.qualname} -> " for h in chosen.down)
            + f"launches {chosen.kernel.label} ({chosen.kernel.kind}, {chosen.kernel.definition.dotted}); chosen "
            f"as {why}"
        )
        above = sorted({c.dotted for c, _, _ in source.callers(chosen.caller)})
        if not chosen.op:
            warnings.append(
                f"{chosen.caller.dotted} is no opaque op's impl: the route runs where the framework calls it "
                f"eagerly (inside an opaque op, or a model's uncompiled code: `served` shows it called); called "
                f"by {', '.join(above) or 'nothing found by name'}"
            )
    else:
        report.append(
            f"entry: {chosen.caller.dotted} (opaque op {chosen.op}) calls {chosen.binding} -> ... -> launches "
            f"{chosen.kernel.label} ({chosen.kernel.kind}); chosen as {why}"
        )
    for e, p, _, labels in others:
        if e.call is chosen.call:  # the same call: the callee launches the kernel on another branch too
            report.append(
                f"  the same call reaches it another way: {e.callee.qualname} -> "
                + "".join(f"{h.callee.qualname} -> " for h in e.down)
                + "launches it"
            )
            continue
        report.append(
            f"  not chosen: {e.caller.dotted}: {ast.unparse(e.call)} (prologue kernels {sorted(labels) or 'none'})"
        )
    warnings += prologue_notes
    if len(prologues) > 1:
        raise FromTraceError(
            f"{len(prologues)} prologues ({', '.join(p.binding for p in prologues)}): one is supported"
        )
    prologue = prologues[0] if prologues else None
    # where the route sits, by the rule the framework's hook states
    checked = hook_rule.check(source, chosen, prologue, aklr)
    said, broken = hook_rule.lines(checked, framework)
    report += said
    warnings += broken
    near = hook_rule.neighbours(source, site, chosen) if checked.verdicts[0].breaks else []
    if near:  # the framework's own work an op could fuse with it, which the exception allows
        report += hook_rule.neighbour_lines(near)
    # a function of a library AKLR has a provider for: whether the library's plugin interface routes it
    routed = provider_op.route_on_path(source, chosen) if chosen.package in checked.providers else None
    if routed:
        report += provider_op.lines(routed)
    if hook_only:
        return Built({"hook": checked.as_json(), "caller": chosen.caller.dotted}, "", report, warnings)
    through = bool(document) and named == chosen.callee.dotted
    if (
        through
    ):  # the stretch, the baseline and the starting kernel all from the callee's call as it is handed
        chosen, document, note = _through_callee(chosen, document)
        report.append(note)
    function = chosen.caller.node
    callee = chosen.callee.node
    call = chosen.call
    callee_params = _params(callee)
    binding = entry.bind(callee, call)
    if binding is None:
        raise FromTraceError(f"{ast.unparse(call)}: *args or **kwargs, or a parameter left out")
    produced = entry.outputs(function, call)
    out_names = list(produced)
    # the caller's tensors the stretch reads: its parameters, through the prologue or straight into the callee
    reads = entry._names(call) | (entry._names(prologue.statement) if prologue else set())
    stretch_slice, unbound = entry.slice_for(function, call, set(out_names))
    for statement in stretch_slice:
        reads |= entry._names(statement)
    caller_params = _params(function)
    candidates = [p for p in caller_params if p in reads]
    tensors = []
    for name in candidates:
        typed = _is_tensor(function, name)
        if typed is None and document:
            typed = isinstance(document["calls"][0]["args"].get(name), dict)
        if typed:
            tensors.append(name)
    scalars = [p for p in candidates if p not in tensors]
    if document is None:
        if not model:
            raise FromTraceError("the shapes: give --calls (fk-calls/1) or --model with its adapter")
        adapter = adapters.load(model)
        if config is None:
            raise FromTraceError(f"--model {model} reads the model's config: give --config")
        document = adapter.calls(
            op=chosen.op,
            caller=chosen.caller.dotted,
            params=caller_params,
            tensors=tensors,
            config=adapters.read_config(config),
            tp=tp,
            rows=site.rows,
            source=source,
        )
        report.append(f"shapes: adapter {model}, tp {tp}: {len(document['calls'])} calls")
    elif named and named != chosen.caller.dotted and not through:
        warnings.append(f"--calls are of {document['function']}, the caller is {chosen.caller.dotted}")
    # a tensor parameter no call passes (None in each, or left at its default) is not the op's: a scalar's value
    absent = [n for n in tensors if all(c.get("args", {}).get(n) is None for c in document["calls"])]
    if absent:
        tensors = [t for t in tensors if t not in absent]
        scalars += absent
        report.append(
            f"not passed in any call (None or the default): {', '.join(absent)}: not the op's tensors"
        )
    if not out_names and not _returns_value(function):
        # the caller returns nothing: what it computes goes into the parameters it is handed to write
        out_names = [t for t in tensors if _OUTPUT_NAME.search(t)]
        tensors = [t for t in tensors if t not in out_names]
        if out_names:
            report.append(
                f"outputs: {', '.join(out_names)}, written in place ({chosen.caller.name} returns nothing; taken by "
                "their names: check)"
            )
    parts = _tuple_parts(document["calls"], [*tensors, *out_names])
    flat_calls = _flat_calls(document["calls"], parts, out_names if not produced else [])
    flat_tensors = [f for t in tensors for f in _flat(t, parts)]
    flat_outputs = [f for t in out_names for f in _flat(t, parts)]
    held = {int(c["rows"]) for c in document["calls"]}
    if set(site.rows) - held:
        warnings.append(
            f"the calls hold no call at {sorted(set(site.rows) - held)} rows, which the trace serves"
        )
    warnings += coverage(site, document["calls"], report)
    # names of dims: the caller's, then the callee's through what the caller hands it
    rename = {}
    for param, expr in binding.items():
        if isinstance(expr, ast.Name):
            rename[param] = expr.id
    if prologue:
        passes = _passes(prologue)
        rename.update(
            {p: passes for p, e in binding.items() if isinstance(e, ast.Name) and e.id == prologue.results[0]}
        )
    names = shapes.dim_names([function, callee], rename)
    dotted = any(
        ".dot" in ast.unparse(n)
        for n in ast.walk(chosen.kernel.definition.node)
        if isinstance(n, ast.Attribute)
    )
    found_shapes = shapes.infer(flat_calls, flat_tensors, flat_outputs, names, row_axis, dotted_kernel=dotted)
    # a tensor the op takes as [rows, k] that the framework's code holds flat: viewed back where that code runs
    flat = {
        n: s.pop("flat")
        for group in (found_shapes["inputs"], found_shapes["outputs"])
        for n, s in group.items()
        if "flat" in s
    }
    if flat:
        report.append(
            "taken as rows and entries a row, held flat by the framework: "
            + ", ".join(
                f"{n} {found_shapes['inputs'].get(n, found_shapes['outputs'].get(n))['shape']}" for n in flat
            )
            + " (the starting kernel and the baseline view them flat)"
        )
    # the integer inputs that address others; the pools they address, drawn small (serving's are gigabytes)
    index = shapes.indices(found_shapes, flat_calls, row_axis)
    pools = shapes.pools(found_shapes, index, row_axis)
    for axis, pool in pools.items():
        report.append(
            f"pool {axis} ({pool['tensor']}'s dim 0, which {pool['index']} addresses): {pool['served']} served, "
            f"drawn {pool['drawn']} (room for each row's entries apart; the author's to set): a capture's indices "
            "are moved into it to time on serving's (as forge_task's calls maker does)"
        )
    for pair in found_shapes["mx"]:
        report.append(
            f"MX output pair: {pair['values']} the values, {pair['scales']} a scale a {pair['group']}: compared "
            "decoded together (reference.py's check), not each under a tolerance"
        )
    for p in found_shapes["points"]:
        report.append(f"point: {p['axes']} {', '.join(p['labels'])}")
    for group in found_shapes["apart"]:
        report.append(
            f"axes kept apart though equal in every call: {', '.join(group)} (nothing in the source names them "
            "alike, and their values do not change together): merge them in the spec where they are one"
        )
    # what the index inputs hold is the op's to state, from AKLR's distributions
    available = shapes.distributions(aklr) if index else []
    for name, info in index.items():
        info["choices"] = shapes.choices(info["kind"], available)
        fits = [c["use"].split("(", 1)[0] for c in info["choices"] if c["fits"]]
        report.append(
            f"index input {name} ({found_shapes['inputs'][name]['dtype']}): "
            f"{shapes.describe(info, found_shapes['inputs'][name]['shape'], found_shapes['axes'])}; "
            + _range(info)
            + f"; its distribution to pick: {', '.join(fits) or 'none of AKLR fits by its doc'}"
            + (f" (or {len(info['choices']) - len(fits)} more)" if len(info["choices"]) > len(fits) else "")
        )
    if index and not available:
        warnings.append("index inputs: no AKLR checkout to list the distributions from (--aklr)")
    # the byte inputs (a format's codes and scales): theirs too, from AKLR's that draw uint8 in their shape
    packed = shapes.packed(found_shapes)
    held = shapes.byte_distributions(aklr) if packed else []
    first = found_shapes["points"][0]["axes"] if found_shapes["points"] else {}
    for name, info in packed.items():
        dims = [
            first.get(a, found_shapes["rows"][0] if a == row_axis else 1)
            for a in found_shapes["inputs"][name]["shape"]
        ]
        info["choices"] = shapes.byte_choices(dims, held)
        fits = [
            c["use"].split("(", 1)[0] + (f" ({c['note']})" if c["note"] else "")
            for c in info["choices"]
            if c["fits"]
        ]
        report.append(
            f"packed input {name} ({found_shapes['inputs'][name]['dtype']}, {dims}): "
            f"{shapes.describe(info, found_shapes['inputs'][name]['shape'], found_shapes['axes'])}; its distribution "
            f"to pick: {'; '.join(fits) or 'none of AKLR takes its shape: one to add to aklr.core.contract.semantics'}"
        )
    index.update(packed)
    # the route: each op input as the callee receives it, the outputs as its parameters (a tuple's by element)
    call_map, out_map = {}, {}
    for param, expr in binding.items():
        if isinstance(expr, ast.Name) and expr.id in tensors:
            call_map.update(_mapped(expr.id, param, parts))
        if isinstance(expr, ast.Name) and expr.id in out_names:
            out_map.update(_mapped(expr.id, param, parts))
    spec_prologue = None
    callees = []
    module = chosen.caller.module
    if prologue:
        passes = _passes(prologue)
        into = []
        for result in prologue.results:
            param = next((p for p, e in binding.items() if isinstance(e, ast.Name) and e.id == result), None)
            if param is None:
                raise FromTraceError(f"the prologue's {result} reaches the callee only through an expression")
            into.append(param)
        call_map[passes] = into[0]
        prologue_def = prologue.function
        spec_prologue = {
            "callee": prologue.binding,
            "passes": _param_of(prologue, passes),
            "into": into,
        }
        if prologue_def.dotted != prologue.binding:
            spec_prologue["defined_in"] = prologue_def.dotted
        callees.append(spec_prologue["callee"])
    missing = set(flat_tensors) - set(call_map)
    if missing:
        raise FromTraceError(
            f"{sorted(missing)} reach the callee only through expressions: a route cannot hand them on"
        )
    unhanded = unhanded_locals(
        binding,
        {*call_map.values(), *out_map.values(), *(spec_prologue or {}).get("into", [])},
        kernel_made(source, chosen.caller),
    )
    if unhanded:
        raise FromTraceError(
            f"{chosen.binding} takes "
            + ", ".join(f"{p} = {e}" for p, e in unhanded.items())
            + f", which {chosen.caller.name} computes itself and the op takes nothing of"
            + (
                f" (no prologue it can defer: {'; '.join(prologue_notes)})"
                if prologue_notes
                else " (no prologue)"
            )
            + ": a route there serves no call; one on the caller itself takes what it is handed"
        )
    callees.append(chosen.binding)
    # the baseline: the caller's own statements, on the branch serving takes
    conditions = entry.conditions(function, call)
    allocate = {n: produced[n] for n in out_names if n in produced}
    emitted = [call, *allocate.values(), *([prologue.statement] if prologue else [])]
    needed = set().union(*(entry._names(n) for n in emitted))
    for condition in conditions:
        needed |= entry._names(ast.parse(condition, mode="eval").body)
    kept = _defining(function, call, needed, set(out_names))
    statements = [s for s in kept if s not in emitted]
    output_dtypes = {n: found_shapes["outputs"][n]["dtype"] for n in allocate}
    allocations = {}
    for name, statement in allocate.items():
        value = statement.value
        for keyword in value.keywords:
            if keyword.arg == "dtype" and entry._names(keyword.value) & (set(caller_params) - set(tensors)):
                keyword.value = ast.parse(f"torch.{output_dtypes[name]}", mode="eval").body
        allocations[name] = ast.unparse(value)
    module_names = sorted(
        {
            n
            for s in [*statements, *allocate.values(), *([prologue.statement] if prologue else []), call]
            for n in entry._names(s)
        }
        - set(caller_params)
        - {a for s in statements for a in entry._assigned(s)}
        - set(out_names)
        - ({*prologue.results} if prologue else set())
        - set(entry._BUILTINS)
        - {"torch"}
    )
    needs_scalars = {
        n
        for n in scalars
        if any(n in entry._names(s) for s in [*statements, call, *([prologue.statement] if prologue else [])])
    }
    defaults = _defaults(function)
    scalar_values = {}
    for n in sorted(needs_scalars):
        if n in found_shapes["scalars"]:
            scalar_values[n] = found_shapes["scalars"][n]
        elif not any(n in c.get("args", {}) for c in document["calls"]) and n in defaults:
            try:  # left at its default in every call
                scalar_values[n] = ast.literal_eval(defaults[n])
            except ValueError:
                warnings.append(
                    f"the stretch reads the caller's {n}, at its default {defaults[n]}: the baseline needs it"
                )
        else:
            warnings.append(
                f"the stretch reads the caller's {n}, which varies across the calls: the baseline needs it"
            )
    packed = [f"{n} = ({', '.join(_flat(n, parts))},)" for n in [*tensors, *out_names] if n in parts]
    elsewhere: dict[str, list[str]] = {}  # names the caller imports itself, from where it imports them
    for n in list(module_names):
        origin = source.imported(module, function.body, n)
        if origin and origin[1]:
            module_names.remove(n)
            elsewhere.setdefault(origin[0], []).append(origin[1] if origin[1] == n else f"{origin[1]} as {n}")
    # the outputs the caller is handed (it writes them in place): the baseline allocates them where none is handed,
    # as validate calls it with the inputs alone
    handed = [o for o in flat_outputs if o not in allocate]
    given = {}
    if handed:
        dims = shapes.allocations(flat_calls, found_shapes, flat_tensors, flat_outputs, skip=set(flat))
        source_tensor = next(
            (t for t in flat_tensors if t not in flat), flat_tensors[0] if flat_tensors else ""
        )
        for name in handed:
            if dims.get(name) and source_tensor:
                dtype = found_shapes["outputs"][name]["dtype"]
                shape = ", ".join(dims[name]) + ("," if len(dims[name]) == 1 else "")
                given[name] = f"{source_tensor}.new_empty(({shape}), dtype=torch.{dtype})"
            else:
                warnings.append(
                    f"the baseline is handed {name} and no expression of the inputs' shapes is its shape in every "
                    "call: allocate it in baseline.py by hand"
                )
        if given:
            report.append(
                "the baseline allocates what the caller is handed, where validate hands it none: "
                + "; ".join(f"{n} = {e}" for n, e in given.items())
                + " (shapes from the inputs': check a dim found by its values alone)"
            )
    baseline = {
        "module": module,
        "imports": module_names,
        **({"imports_from": elsewhere} if elsewhere else {}),
        "statements": [*packed, *(ast.unparse(s) for s in statements)],
        "when": " and ".join(conditions),
        "unless": " or ".join(_negate(c) for c in conditions),
        "allocate": allocations,
        **({"given": given} if given else {}),
        "calls": [*([ast.unparse(prologue.statement)] if prologue else []), ast.unparse(call)],
        "scalars": scalar_values,
    }
    stored = {n: s["stored_as"] for n, s in found_shapes["inputs"].items() if "stored_as" in s}
    held = [n for n, s in found_shapes["inputs"].items() if s.get("held_0d")]
    # the starting kernel
    kernel_text, carried, kernel_notes = _starting_kernel(
        source,
        chosen,
        prologue,
        site,
        flat_tensors,
        flat_outputs,
        stored,
        contract,
        framework,
        versions,
        head=[*(_scalar_line(n, v) for n, v in scalar_values.items()), *packed],
        flat=flat,
    )
    report += kernel_notes
    warnings += [f"starting kernel: {u}" for u in carried.unresolved]
    warnings += [
        f"starting kernel: {n.replace(' is not carried (no definition found)', ' is defined nowhere carry follows')}: "
        "define it by hand"
        for n in carried.notes
        if "is not carried (no definition found)" in n
    ]
    version_list = versions or ([v] if (v := source.version()) else [])
    if not version_list:
        raise FromTraceError(
            "the framework's release: give --versions (the source tree has no _version.py or tag)"
        )
    spec = {
        "framework": framework,
        "target": chosen.binding,
        "caller": chosen.caller.dotted,
        "versions": version_list,
        "package": package or f"layers/{contract}",
        "contract": contract,
        "description": description
        or f"{chosen.op or chosen.caller.name}'s {' and '.join(c.rsplit('.', 1)[-1] for c in callees)} as one op "
        "(say what it computes)",
        "axes": found_shapes["axes"],
        "inputs": {
            n: {k: v for k, v in s.items() if k not in ("stored_as", "held_0d")}
            for n, s in found_shapes["inputs"].items()
        },
        "outputs": found_shapes["outputs"],
        # a 0-dim tensor the framework holds (a global scale) is one value of the op's: the route views it as [1]
        "call": {n: call_map[n] + (".view(1)" if n in held else "") for n in flat_tensors},
        **({"held_0d": held} if held else {}),
        "out": out_map,
        "returns": "None" if not _returns_value(callee) else "",
        "callees": callees,
        "baseline": baseline,
        "stored_as": stored,
        **({"mx": found_shapes["mx"]} if found_shapes["mx"] else {}),
        **({"flat": flat} if flat else {}),
        "points": found_shapes["points"],
        "rows": site.rows,
        "row_axis": row_axis,
        "language": chosen.kernel.kind,
        "site": site.as_json(),
        "carried": {"modules": carried.modules, "changes": carried.changes, "unresolved": carried.unresolved},
        "hook": {
            **checked.as_json(),
            **({"neighbours": [n.as_json() for n in near]} if near else {}),
            **({"provider": routed} if routed else {}),
        },
    }
    for name, info in index.items():
        spec["inputs"][name]["index"] = info
    spec["todo"] = [
        "reference.py: the arithmetic, from the math",
        "contract.py: each axis's and tensor's doc (generated from their names)",
        *(
            f"spec: {', '.join(group)} are equal in every call and kept apart: one axis where they are one"
            for group in found_shapes["apart"]
        ),
        *(
            f"spec: the pool {axis} drawn {pool['drawn']} rows ({pool['served']} served): the size the op is timed at"
            for axis, pool in pools.items()
        ),
        *(["contract.py: the description (what the op computes)"] if not description else []),
        *(
            f"contract.py: {name}'s distribution ({_range(info)}; the TODO above it says what it holds): one of "
            + ", ".join(c["use"].split("(", 1)[0] for c in info["choices"] if c["fits"])
            + " (aklr.core.contract.semantics), in place of "
            + ("TODO_BYTES_DISTRIBUTION" if info["kind"] == "bytes" else "TODO_INDEX_DISTRIBUTION")
            for name, info in index.items()
        ),
    ]
    if chosen.callee.dotted != chosen.binding:
        spec["defined_in"] = chosen.callee.dotted
    if source.extra:  # where scaffold reads a target or prologue of another package
        spec["source_extra"] = {p: str(source.roots[p]) for p in source.extra}
    if spec_prologue:
        spec["prologue"] = spec_prologue
    if not spec["returns"]:
        warnings.append(f"{chosen.binding} returns a value: write the spec's `returns` from the op's output")
    taken = {
        n.id
        for e in [*call_map.values(), *out_map.values()]
        for n in ast.walk(ast.parse(e, mode="eval"))
        if isinstance(n, ast.Name)
    }
    ignored = [p for p in callee_params if p not in taken and p not in (spec_prologue or {}).get("into", [])]
    report.append(f"route: {chosen.binding} takes {dict(call_map)} out {out_map}; ignores {ignored}")
    # a parameter the op does not take that every call passes alike (a softmax scale, a mode): the op assumes that
    # value (the baseline replays it), so the route serves a call only at it; the rest must be at the callee's default
    callee_defaults = _defaults(callee)
    pinned = {}
    for p in ignored:
        expr = binding.get(p)
        if expr is None:
            continue
        value = scalar_values.get(expr.id, _UNKNOWN) if isinstance(expr, ast.Name) else _UNKNOWN
        if isinstance(expr, ast.Constant):
            value = expr.value
        if value is not _UNKNOWN and _pinnable(value):
            if p in callee_defaults and repr(value) == callee_defaults[p]:
                continue  # at its default: the default's check says the same
            pinned[p] = value
    if pinned:
        spec["pinned"] = pinned
        report.append(
            "pinned: every call passes "
            + ", ".join(f"{p}={v!r}" for p, v in pinned.items())
            + f" to {chosen.binding.rsplit('.', 1)[-1]}, which the op does not take: it assumes those values, and the "
            "route (or a provider's selector) serves a call only at them; an attr of the op where they vary"
        )
    return Built(spec, kernel_text, report, warnings)


def _pinnable(value) -> bool:
    """A value a route's condition can state as a literal: a number, a bool, None, a string (not a dtype's name)."""
    if isinstance(value, str):
        return not _DTYPE_NAME.match(value)
    return value is None or isinstance(value, (bool, int, float))


def _release(source: Source, package: str) -> str:
    """A package's release as its tree says it (a `_version.py`, a git tag), else the commit it is at."""
    version = source.version(package)
    if version:
        return version
    commit = source.commit(package)
    return f"at commit {commit[:12]}" if commit else "(its release unknown)"


def flat_lines(flat: dict[str, int]) -> list[str]:
    """The statements that view each tensor the op takes as [.., rows, k, ..] as the framework's flat one."""
    return [f"{n} = {n}.view(-1)" if i == 0 else f"{n} = {n}.flatten({i}, {i + 1})" for n, i in flat.items()]


def _passes(prologue: entry.Prologue) -> str:
    """The caller's tensor the prologue preprocesses: its first argument."""
    first = prologue.statement.value.args[0] if prologue.statement.value.args else None
    if not isinstance(first, ast.Name):
        raise FromTraceError(f"{ast.unparse(prologue.statement)}: its first argument is not a name")
    return first.id


def _param_of(prologue: entry.Prologue, name: str) -> str:
    """The prologue's parameter the caller's `name` is passed as."""
    bound = entry.bind(prologue.function.node, prologue.statement.value) or {}
    return next((p for p, e in bound.items() if isinstance(e, ast.Name) and e.id == name), name)


def _defining(function, call, needed: set[str], given: set[str]) -> list[ast.stmt]:
    """The statements before `call` that compute the names `needed` reads, in order."""
    needed = set(needed) - given
    kept = []
    for statement in reversed(entry.before(function, call)):
        if (
            isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign))
            and entry._assigned(statement) & needed
        ):
            kept.append(statement)
            needed = (needed - entry._assigned(statement)) | (
                entry._names(statement) - given - entry._assigned(statement)
            )
    return list(reversed(kept))


def _starting_kernel(
    source,
    chosen,
    prologue,
    site,
    tensors,
    outputs,
    stored,
    contract,
    framework,
    versions,
    head=(),
    flat=None,
):
    """The framework's own code for the stretch as an AKLR kernel file: `run` takes the op's tensors and runs the
    caller's statements, the prologue's call replaced by the function down it that launches the trace's kernel.
    `head` are statements `run` starts with (the caller's scalars every call passes alike, a tuple from its
    elements). Another package's functions the stretch reaches are carried too, each file said where from."""
    function, call = chosen.caller.node, chosen.call
    notes = []
    given = {t.id for line in head for t in ast.walk(ast.parse(line)) if isinstance(t, ast.Name)}
    statements, _ = entry.slice_for(function, call, set(tensors) | set(outputs) | given)
    if prologue:
        statements = [s for s in statements if s is not prologue.statement]
    lines = [f"    {n} = {n}.view(torch.{d})" for n, d in stored.items()]
    lines += [f"    {line}" for line in flat_lines(flat or {})]
    lines += [f"    {line}" for line in head]
    lines += [f"    {line}" for s in statements for line in ast.unparse(s).splitlines()]
    wanted = []
    module = chosen.caller.module
    path_conditions = []
    if prologue:
        target = site.predecessor()
        down = entry.deepest(prologue, target) if target else None
        if down is None:
            lines.append(f"    {ast.unparse(prologue.statement)}")
            notes.append(
                f"starting kernel: calls {prologue.binding} whole (no plain path down it to {target})"
            )
        else:
            launcher, launch_call, path_conditions = down
            lines.append(f"    {', '.join(prologue.results)} = {ast.unparse(launch_call)}")
            wanted.append((launcher.module, launcher.name))
            notes.append(
                f"starting kernel: the prologue as {launcher.dotted} (launches {target}), on the path "
                + (" and ".join(path_conditions) or "with no branch")
            )
    lines.append(f"    {ast.unparse(call)}")
    body = "\n".join(lines)
    params = [*tensors, *outputs]
    entry_text = f"def run(*, {', '.join(params)}):\n{body}\n"
    reads = {
        n.id
        for n in ast.walk(ast.parse(entry_text))
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    assigned = {
        n.id
        for n in ast.walk(ast.parse(entry_text))
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    taken = {name for _, name in wanted}
    renames = {}
    for name in sorted(reads - assigned - set(params) - set(entry._BUILTINS) - taken):
        if name == "torch":
            continue
        origin = source.imported(module, function.body, name)  # the caller imports it itself
        if origin and origin[1] and source.known(origin[0]):
            wanted.append((origin[0], origin[1]))
            if origin[1] != name:
                renames[name] = origin[1]
        else:
            wanted.append((module, name))
    version = (versions or [_release(source, framework)])[0]
    commit = source.commit()
    others = [p for p in source.extra if any(m.split(".", 1)[0] == p for m, _ in wanted)]
    whose = " and ".join([f"{framework} {version}'s", *(f"{p} {_release(source, p)}'s" for p in others)])
    doc_lines = [
        f"{contract}'s starting kernel: {whose} own code for the stretch, carried as it is.",
        "",
        f"`run` runs what {chosen.caller.name} does for the call{f' ({chosen.op})' if chosen.op else ''}: "
        + (f"{prologue.binding.rsplit('.', 1)[-1]}, then " if prologue else "")
        + f"{chosen.binding.rsplit('.', 1)[-1]}, which launches {chosen.kernel.label}. The same kernels with the same"
        " tiles as the framework, so it reads about 1.0x its baseline: the point a fused kernel starts from.",
    ]
    if path_conditions:
        doc_lines += [
            "",
            "The prologue's path the framework takes for these calls: " + "; ".join(path_conditions) + ".",
        ]
    header = f'"""{chr(10).join(doc_lines)}\n\nCHANGES\n"""\n'
    if renames:
        entry_text = ast.unparse(carry._Rename(renames).visit(ast.parse(entry_text))) + "\n"
    carried = carry.bundle(source, wanted, entry_text, header)
    changes = carried.changes or ["none"]
    change_text = "Changes from the source:\n" + "\n".join(f"- {c}" for c in changes)
    if carried.unresolved:
        change_text += "\n\nState left in (the audit rejects it; take it out by hand):\n" + "\n".join(
            f"- {u}" for u in carried.unresolved
        )
    text = carried.text.replace("CHANGES\n", _wrap(change_text) + "\n", 1)
    if (
        "torch" not in {line.split()[1] for line in text.splitlines() if line.startswith("import ")}
        and "torch." in entry_text
    ):
        text = text.replace('"""\n', '"""\n\nimport torch\n', 1)
    modules = list(dict.fromkeys([module, *carried.copied]))
    files = [p for m in modules if (p := source.path_of(m))]
    where = ", ".join(
        str(f.relative_to(source.root)) for f in files if source.is_framework(source.module_of(f))
    )
    origin = (
        f"# Carried from {framework} {version}"
        + (f" (commit {commit[:12]})" if commit else "")
        + f": {where}\n"
    )
    for package in source.extra:
        held = [f for f in files if source.module_of(f).split(".", 1)[0] == package]
        if not held:
            continue
        o = source.origin(package)
        facts = [
            f"commit {o['commit'][:12]}" if o["commit"] else "its release unknown: no tag, no commit",
            o["repository"],
            o["license"],
        ]
        origin += (
            f"# and from {package}"
            + (f" {o['version']}" if o["version"] else "")
            + f" ({', '.join(f for f in facts if f)})"
            + ": "
            + ", ".join(str(f.relative_to(source.roots[package])) for f in held)
            + "\n"
        )
        notes.append(
            f"starting kernel: carries {len(held)} files of {package}: "
            + ", ".join(str(f.relative_to(source.roots[package])) for f in held)
        )
    return tidy(origin + _notice(source, files) + text), carried, notes


def _notice(source: Source, files: list[Path]) -> str:
    """The leading comment blocks of the carried files (their licences), each once."""
    blocks = []
    for path in files:
        lines = []
        for line in source.text(path).splitlines():
            if not line.startswith("#"):
                break
            lines.append(line)
        block = "\n".join(lines)
        if block and block not in blocks:
            blocks.append(block)
    return "\n#\n".join(blocks) + ("\n" if blocks else "")


def tidy(text: str) -> str:
    """Trailing spaces off, at most two blank lines between definitions and one inside them, one final newline:
    what AKLR's schema files take (and what a removed statement leaves behind)."""
    out: list[str] = []
    blank = 0
    for line in text.splitlines():
        line = line.rstrip()
        if not line:
            blank += 1
            continue
        allowed = 1 if line[:1].isspace() else 2
        out.extend([""] * min(blank, allowed) if out else [])
        out.append(line)
        blank = 0
    return "\n".join(out) + "\n"


def _wrap(text: str, width: int = 110) -> str:
    import textwrap

    out = []
    for line in text.splitlines():
        if line.startswith("- "):
            out.extend(textwrap.wrap(line, width, subsequent_indent="  ") or [""])
        else:
            out.extend(textwrap.wrap(line, width) or [""])
    return "\n".join(out)


def write(built: Built, out: Path) -> tuple[Path, Path]:
    """The spec and the starting kernel under `out`: spec.json, kernel/kernel.py."""
    out.mkdir(parents=True, exist_ok=True)
    kernel_dir = out / "kernel"
    kernel_dir.mkdir(exist_ok=True)
    (kernel_dir / "kernel.py").write_text(built.kernel)
    built.spec["kernel_dir"] = str(kernel_dir.resolve())
    spec_path = out / "spec.json"
    spec_path.write_text(json.dumps(built.spec, indent=1) + "\n")
    return spec_path, kernel_dir
