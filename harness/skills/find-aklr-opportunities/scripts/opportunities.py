"""What AKLR can do about each hotspot of a diagnosis.

python3 opportunities.py draft  <hotspots.json>                       # what the stacks and the checkout show, as JSON
python3 opportunities.py report <hotspots.json> [<opportunities.json>]  # the same for people, with the answers given
python3 opportunities.py check  <hotspots.json> <opportunities.json>  # ends with 1 when an answer does not hold

Run it in the checkout that the workload was served from. It needs no torch and no GPU. The draft settles what a stack
settles and names what is open for the rest. `check` holds the answers to the stacks, the schema files and the cited
lines. Whether a contract computes what the call computes, and whether its conditions admit the call, it cannot see: that
stays the judgement of who answers. AKLR's validation holds a kernel to its contract's reference and never to the native
kernel, so the errors of both on the same inputs are asked for here.
"""

import argparse
import ast
import json
import math
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ANSWERS = {
    "reuse": "a qualified kernel has this Point, the call does not reach it",
    "measure": "the kernel for this Point has no measurement",
    "kernel": "a contract takes the call, no qualified kernel has this Point",
    "contract": "no contract computes this",
    "served": "a kernel of AKLR runs: a faster one is kernel work on its schema",
    "waiting": "the time is a wait",
    "unknown": "the evidence does not settle it",
}
ON_A_CONTRACT = ("reuse", "measure", "kernel")
WORK = (*ON_A_CONTRACT, "contract")
# What two kernels' errors against one reference may be compared in: each is 0 for no error and grows with it. A ratio in
# dB or a similarity runs the other way.
METRICS = {
    "max_abs": "the largest absolute difference",
    "mean_abs": "the mean absolute difference",
    "rmse": "the root of the mean squared difference",
    "relative_l2": "the norm of the difference over the reference's; an SQNR of d dB is 10 ** (-d / 20)",
    "max_ulp": "the largest difference in units in the last place",
    "mismatches": "how many elements differ",
}
# One of them goes with the largest difference: a kernel can be better in one and worse in the other.
AVERAGES = ("mean_abs", "rmse", "relative_l2")
# The reasons of AKLR's log that go with each answer. Any other says the opposite, such as that no qualified kernel has the
# Point of a reuse, or nothing of the cited line, as `disabled`. `out_of_contract` of an op is a call that no Point of the
# contract describes; of a plugin's route it is one that the route did not ask about.
FITTING = {
    "reuse": {"not_warmed"},
    "measure": {"not_measured"},
    "kernel": {"no_schema", "no_workload", "not_qualified", "inaccurate"},
    "contract": {"no_schema", "out_of_contract"},
}
# The outcomes in which AKLR was asked and did not serve.
DECLINED = ("handed back", "dispatched without a kernel")
EVIDENCE = ("stack", "shapes", "dtypes")
FRAME = re.compile(
    r"(?P<path>\S.*?):(?P<line>0*[1-9]\d*)\s+(?:(?P<class>\w+)\.)?(?P<function><\w+>|[^\s(<]+)(?:\s+\((?P<owner>\w+)\))?.*"
)
# What a trace has between the functions, and tells nothing of them.
BETWEEN = re.compile(r"<built-in .+|nn\.Module: .+")
# Files whose functions only pass a call on: module calls, decorators, and SGLang's wrapper around a hooked function.
FORWARDS = re.compile(
    r"(?:.*/)?(?:torch/nn/modules/module|torch/utils/_contextlib|sglang/srt/plugins/hook_registry)\.py"
    r"|(?!.*\b(?:sglang|vllm|aiter|aklr)/)(?:.*/)?(?:contextlib|functools)\.py"
)
# A line of AKLR_TRACE, as `aklr/core/runtime/dispatch/_trace.py` writes it.
TRACED = re.compile(
    r".*\[aklr (?P<layer>op|plugin)\] (?P<said>.*\bresult=(?P<result>\w+)\b.*\breason=(?P<reason>\S+)).*"
)
CONTRACT = re.compile(r"<api:(?P<contract>\w+@[\w.]+)>.*")
# Only this call runs a kernel of AKLR's. The dispatcher also answers why it runs none, and vLLM's hook shell lies in the
# same package.
RUNNABLE = ("aklr/core/runtime/builder/runnable.py", "__call__")
RUNTIME = "aklr/core/runtime/"
HOOK_SHELL = "aklr/core/runtime/_vllm_hook_registry.py"
HOOK = re.compile(r"aklr/plugins/\w+/hook\.py|" + re.escape(HOOK_SHELL))
ENGINES = ("sglang/", "vllm/")
# The path of a package from its root on, wherever it is installed.
INSTALLED = re.compile(
    r"(?:.*?/)??(aklr/(?:core|plugins)/.*)|(?!aklr/|sglang/|vllm/|aiter/).*/((?:sglang|vllm|aiter)/.*)"
)
VERSION = re.compile(r"\S*(\d+\.\d+|[0-9a-f]{7,40})\S*")
FORMAT = re.compile(
    r"(?i)(?<![a-z0-9])(?:(?P<kind>bfloat|bf|float|fp|f|uint|int|mxfp|nvfp)(?P<bits>\d+)(?!\d)|(?P<split>e\dm\d))"
)
COMMIT = re.compile(r"(?:.*\+g)?([0-9a-f]{7,40})")
# What tells one Point of a contract from another: the dispatcher's key.
POINT = ("axes", "attrs", "dtypes", "layout")


class Mismatch(ValueError):
    """An answer that the evidence contradicts or does not carry."""


def need(holds, reason):
    if not holds:
        raise Mismatch(reason)


def is_text(value):
    return isinstance(value, str) and bool(value.strip())


def table_of(entry, name):
    """A part of an answer that has names and values, empty when it is anything else."""
    value = entry.get(name)
    return value if isinstance(value, dict) else {}


def formats_in(text):
    """The number formats that a text names, in its order: bf16 and bfloat16 are one."""
    short = {"bfloat": "bf", "float": "f", "fp": "f"}
    found = [
        (found["split"] or short.get(kind := found["kind"].lower(), kind) + found["bits"]).lower()
        for found in FORMAT.finditer(text)
    ]
    return list(dict.fromkeys(found))


# The stack


class Frame:
    def __init__(self, text):
        self.text = str(text).strip()
        found = FRAME.fullmatch(self.text)
        self.path = found["path"] if found else ""
        if installed := INSTALLED.fullmatch(self.path):
            self.path = installed[1] or installed[2]
        self.line = int(found["line"]) if found else None
        self.function = found["function"] if found else ""
        self.owner = (found["owner"] or found["class"]) if found else None

    @property
    def is_hook(self):
        return bool(HOOK.fullmatch(self.path))

    @property
    def is_between(self):
        """It only passes the call on."""
        return bool(BETWEEN.fullmatch(self.text) or FORWARDS.fullmatch(self.path))

    @property
    def is_readable(self):
        """It names a place. One of AKLR's is written from `aklr/` on, or nothing can be said of it."""
        if not self.path:
            return bool(CONTRACT.fullmatch(self.text) or BETWEEN.fullmatch(self.text))
        return self.path.startswith(("aklr/", "<")) or not re.search(r"\baklr\b", self.path)

    def is_same(self, other):
        """One place, whether its class is written before the function or behind it."""
        places = [(frame.path, frame.line, frame.function) for frame in (self, other)]
        return bool(self.path) and places[0] == places[1] and len({self.owner, other.owner} - {None}) < 2

    def is_target(self, dotted):
        """The function that a route names: `module.function` or `module.Class.function`."""
        module = self.path.removesuffix(".py").replace("/", ".")
        rest = dotted.removeprefix(module + ".")
        named = rest != dotted and rest.split(".")[-1] == self.function
        return named and (not self.owner or rest.split(".")[0] in (self.owner, self.function))


def read_diagnosis(path):
    """Validate the diagnosis before interpreting any of its stacks."""
    diagnosis = json.loads(path.read_text())
    if not isinstance(diagnosis, dict) or type(diagnosis.get("complete")) is not bool:
        raise ValueError("expected a diagnosis with a boolean complete flag")
    if not diagnosis["complete"] and not is_text(diagnosis.get("missing")):
        raise ValueError("an incomplete diagnosis must say what is missing")
    if not isinstance(diagnosis.get("hotspots"), list):
        raise ValueError("expected a list of hotspots")
    seen = set()
    for index, spot in enumerate(diagnosis["hotspots"]):
        if not isinstance(spot, dict):
            raise ValueError(f"hotspot {index} must be an object")
        for key in ("id", "metric", "where", "why", "call_site", "evidence"):
            if not is_text(spot.get(key)):
                raise ValueError(f"hotspot {index} needs a nonempty {key}")
        name = spot["id"]
        if name in seen:
            raise ValueError(f"duplicate hotspot id {name}")
        seen.add(name)
        if spot.get("confidence") not in ("confirmed", "hypothesis"):
            raise ValueError(f"{name} needs a confidence of confirmed or hypothesis")
        if not has_texts(spot, "stack"):
            raise ValueError(f"{name} needs a stack of frames")
        for key in ("shapes", "dtypes"):
            values = spot.get(key)
            if not isinstance(values, list) or not all(map(is_text, values)):
                raise ValueError(f"{name} needs {key} as a list of strings")
        share, gain = spot.get("share"), spot.get("max_gain")
        if type(share) not in (int, float) or not 0 < share < 1:
            raise ValueError(f"{name} needs a time share between zero and one")
        # Allow one percentage point of rounding on a reported throughput bound.
        if type(gain) not in (int, float) or not 0 <= gain <= share / (1 - share) + 0.01:
            raise ValueError(f"{name} has an invalid max_gain for its time share")
    return diagnosis


def read_stack(hotspot):
    return [Frame(entry) for entry in hotspot["stack"]] if has_texts(hotspot, "stack") else []


def has_texts(hotspot, name):
    """The diagnosis has it: a list, and each entry says something."""
    given = hotspot.get(name)
    return isinstance(given, list) and bool(given) and all(map(is_text, given))


def outcome_of(stack):
    """What became of the call, as far as its stack shows."""
    if not stack:
        return "no stack"
    if any((frame.path, frame.function) == RUNNABLE for frame in stack):
        return "served"
    if any(frame.path.startswith(RUNTIME) and not frame.is_hook for frame in stack):
        return "dispatched without a kernel"
    if any(frame.is_hook or frame.path.startswith("aklr/plugins/") for frame in stack):
        return "handed back"
    return "no frame of AKLR"


def hooked_functions(stack):
    """The engine's functions that a hook of AKLR stands right around and that ran all the same."""
    found, stack = [], [frame for frame in stack if not frame.is_between]
    for above, frame in zip(stack, stack[1:]):
        if frame.path.startswith(ENGINES) and (above.is_hook or above.path.startswith("aklr/plugins/")):
            found.append(frame)
    return found


# The checkout


def read_routes(root):
    """[(framework, its function, file, line, whether it only stands around the function)] of the checkout's routes."""
    found = []
    for path in sorted((root / "aklr/plugins").glob("**/*.py")):
        text = path.read_text()
        if "_route(" not in text:
            continue
        tree = ast.parse(text)
        names = {
            node.targets[0].id: node.value.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)
        }
        for node in ast.walk(tree):
            for made in getattr(node, "decorator_list", []):
                if isinstance(made, ast.Call) and ast.unparse(made.func) in ("sglang_route", "vllm_route"):
                    framework = made.func.id.removesuffix("_route")
                    is_around = "around=True" in map(ast.unparse, made.keywords)
                    for given in made.args:
                        if (target := written(given, names)) and "." in target:
                            found.append(
                                (framework, target, str(path.relative_to(root)), made.lineno, is_around)
                            )
    return found


def written(node, names):
    """A string of the source: a literal, a name of the module that is one, or an f-string of these."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.Name):
        return names.get(node.id) if isinstance(names.get(node.id), str) else None
    if isinstance(node, ast.JoinedStr):
        parts = [
            written(part.value if isinstance(part, ast.FormattedValue) else part, names)
            for part in node.values
        ]
        return None if None in parts else "".join(parts)
    return None


def read_schemas(root):
    """{contract: {file: schema}} of the checkout. A Shepherd branch serves with its own measurements in place of a file's."""
    found = {}
    for path in sorted((root / "aklr/plugins").glob("**/impls/**/*.json")):
        name = path.relative_to(root)
        measured = root / "measured/schemas" / name
        schema = json.loads((measured if measured.is_file() else path).read_text())
        found.setdefault(schema["contract_id"], {})[str(name)] = schema
    return found


def read_any_size(root):
    """The axes that a kernel does not depend on: a schema with one size of them serves every size.

    {contract: names}, or {op's directory: names} for a contract whose axes are not written out where it is made."""
    found = {}
    for path in sorted((root / "aklr/plugins").glob("**/contract.py")):
        tree = ast.parse(path.read_text())
        named = {
            node.targets[0].id: node.value
            for node in tree.body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        }

        def free(axes, named=named):
            return {
                name.value
                for name, value in zip(axes.keys, axes.values)
                if isinstance(name, ast.Constant)
                and "any_size=True" in ast.unparse(named.get(getattr(value, "id", None), value))
            }

        found[str(path.parent.relative_to(root))] = set().union(
            *(free(node) for node in ast.walk(tree) if isinstance(node, ast.Dict))
        )
        for node in ast.walk(tree):
            given = {word.arg: word.value for word in getattr(node, "keywords", [])}
            contract, axes = given.get("contract_id"), given.get("axes")
            if isinstance(contract, ast.Constant) and isinstance(axes, ast.Dict) and None not in axes.keys:
                found[contract.value] = free(axes)
    return found


def read_written(root):
    """{contract: the inputs that its kernel may write in place, such as a cache}: their errors count like an output's.
    None instead of the names where the source does not show which."""
    found = {}
    for path in sorted((root / "aklr/plugins").glob("**/contract.py")):
        tree = ast.parse(path.read_text())
        named, helpers = {}, {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                named[node.targets[0].id] = node.value
            elif isinstance(node, ast.FunctionDef):
                helpers[node.name] = ast.unparse(node)

        def writes(tensor, named=named, helpers=helpers):
            """True, False, or None where it does not show."""
            tensor = named.get(getattr(tensor, "id", None), tensor)
            if not isinstance(tensor, ast.Call):
                return None
            given = {word.arg: word.value for word in tensor.keywords}
            if "mutable" in given:
                return {True: True, False: False}.get(getattr(given["mutable"], "value", None))
            maker = ast.unparse(tensor.func)
            is_whole = None not in given and maker in ("TensorSpec", "ScalarSpec")
            return False if is_whole or "mutable" not in helpers.get(maker, "mutable") else None

        for node in ast.walk(tree):
            given = {word.arg: word.value for word in getattr(node, "keywords", [])}
            if isinstance(given.get("contract_id"), ast.Constant):
                inputs = given.get("inputs")
                is_read = isinstance(inputs, ast.Dict) and None not in inputs.keys
                held = (
                    {name.value: writes(t) for name, t in zip(inputs.keys, inputs.values)} if is_read else {}
                )
                is_read = is_read and None not in held.values()
                found[given["contract_id"].value] = {n for n, w in held.items() if w} if is_read else None
    return found


def min_speedup(root):
    """The speedup from which AKLR serves a kernel."""
    for node in ast.parse((root / "aklr/core/platform/env.py").read_text()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "DEFAULT_MIN_SPEEDUP":
            return ast.literal_eval(node.value)
    raise SystemExit("aklr/core/platform/env.py has no DEFAULT_MIN_SPEEDUP")


def read_enum(root, file, name):
    """The values of an enum of AKLR's."""
    for node in ast.parse((root / file).read_text()).body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return {made.value.value for made in node.body if isinstance(made, ast.Assign)}
    raise SystemExit(f"{file} has no {name}")


def own_file(root, name):
    """The path of a file of the checkout's `aklr/`, or None: a stack and an answer may name any path."""
    path, own = (root / name).resolve(), (root / "aklr").resolve()
    is_own = ".." not in Path(name).parts and path.is_relative_to(own) and path.is_file()
    return path if is_own else None


def is_in_checkout(root, frame):
    """The frame's line lies in a function of its name, decorators included."""
    if not (path := own_file(root, frame.path)):
        return False
    if frame.function.startswith("<"):
        return frame.line <= len(path.read_text().splitlines())
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == frame.function:
            first = min([node.lineno, *(made.lineno for made in node.decorator_list)])
            if first <= frame.line <= node.end_lineno:
                return True
    return False


def head_of(root):
    """The commit, or None when AKLR's files are not that commit's."""
    asked = (["rev-parse", "HEAD"], ["status", "--porcelain", "--", "aklr", "measured"])
    head, changed = (
        subprocess.run(["git", "-C", root, *words], capture_output=True, text=True) for words in asked
    )
    return (
        head.stdout.strip()
        if head.returncode == changed.returncode == 0 and not changed.stdout.strip()
        else None
    )


class Checkout:
    def __init__(self, root):
        self.root = root
        self.routes, self.schemas = read_routes(root), read_schemas(root)
        self.any_size, self.written = read_any_size(root), read_written(root)
        self.dtypes = read_enum(root, "aklr/core/contract/semantics/_dtypes.py", "DType")
        self.reasons = read_enum(root, "aklr/core/runtime/dispatch/_dispatcher.py", "FallbackReason")
        self.bar, self.head = min_speedup(root), head_of(root)

    def is_served_by(self, version):
        """The version's commit has the same AKLR as the checkout."""
        if not (commit := COMMIT.fullmatch(version)):
            return False
        words = ("diff", "--quiet", commit[1], "HEAD", "--", "aklr", "measured")
        return subprocess.run(["git", "-C", self.root, *words], capture_output=True).returncode == 0

    def contract_source(self, file):
        path = self.root / file.split("/impls/")[0] / "contract.py"
        return path.read_text() if path.is_file() else ""

    def foreign(self, stack):
        """The AKLR frames that are not of this checkout: the workload was served from another version."""
        ours = [frame for frame in stack if frame.path.startswith("aklr/")]
        return [frame.text for frame in ours if not is_in_checkout(self.root, frame)]

    def is_beside(self, contract, file):
        """The contract's op lies in the directory of the file."""
        return any(name.startswith(f"{Path(file).parent}/impls/") for name in self.schemas[contract])

    def cited(self, place, what):
        need(isinstance(place, dict) and is_text(place.get("file")), f"{what} names no file")
        path = own_file(self.root, place["file"])
        need(path, f"{what} is no file of the checkout's aklr/: {place['file']!r}")
        lines, number = path.read_text(errors="replace").splitlines(), place.get("line")
        in_file = type(number) is int and 0 < number <= len(lines)
        need(in_file, f"{what}: {place['file']} has no line {number}")
        return lines[number - 1]


def standing(schema, works, bar):
    """What a schema has for a Point that these workloads of it measure."""
    if not schema["kernel"].get("sources"):
        return "no kernel"
    if any(work.get("accuracy") == "failed" for work in works):
        return "not qualified"
    if any(work.get("accuracy") == "passed" and work.get("speedup", 0) >= bar for work in works):
        return "usable"
    return "not qualified" if any("speedup" in work for work in works) else "not measured"


def points_of(schema):
    """[(workload, its Point)], a Point as {(group, name): value}."""
    tensors = {**schema["inputs"], **schema["outputs"]}
    (layout,) = schema["layout_variants"]["by_name"]
    fixed = {name: axis["value"] for name, axis in schema["axes"].items() if axis["type"] == "const"}
    rest = {
        **{("attrs", name): value for name, value in schema["attrs"].items()},
        **{("dtypes", name): tensor["dtype"] for name, tensor in tensors.items()},
        ("layout", ""): layout,
    }
    return [
        (work, {**{("axes", name): value for name, value in {**fixed, **work["axes"]}.items()}, **rest})
        for work in schema["workloads"]
    ]


def is_equal(one, other):
    """JSON's equality, in which true is not 1."""
    if isinstance(one, list) and isinstance(other, list):
        return len(one) == len(other) and all(map(is_equal, one, other))
    return isinstance(one, bool) == isinstance(other, bool) and one == other


def read_call(call, contract, checkout):
    """The call's Point, in the words of the contract's files.

    It has to name all that any of them names: else no schema is shown to fit. A value that no file could have, such as
    another spelling of a dtype, would make every kernel look like one for another Point."""
    need(isinstance(call, dict), "call: the call's axes, attrs, dtypes and layout")
    found = {("layout", ""): call["layout"]} if is_text(call.get("layout")) else {}
    for group in POINT[:3]:
        need(isinstance(call.get(group) or {}, dict), f"call: {group} gives a value for each name")
        found |= {(group, name): value for name, value in (call.get(group) or {}).items()}
    schemas = checkout.schemas[contract]
    points = [point for schema in schemas.values() for _, point in points_of(schema)]
    known = {key for point in points for key in point}
    for keys, what in ((known - set(found), "leaves out"), (set(found) - known, "has what no schema has:")):
        need(not keys, f"the call {what} " + ", ".join(" ".join(key).strip() for key in sorted(keys)))
    for key, value in found.items():
        what = " ".join(key).strip()
        theirs = [point[key] for point in points if key in point]
        if value is None:
            need(len(theirs) < len(points), f"{what} is null, and every schema of the contract has it")
        elif key[0] == "axes":
            need(type(value) is int and value >= 0, f"{what} is no size: {value!r}")
        elif key[0] == "attrs":
            need(type(value) in map(type, theirs), f"{what} is {value!r}, and the schemas have {theirs[0]!r}")
        elif key[0] == "dtypes":
            need(value in checkout.dtypes, f"{what}: AKLR has no dtype {value!r}")
        else:
            sources = "".join(checkout.contract_source(file) for file in schemas)
            is_layout = value in theirs or f'"{value}"' in sources
            need(is_layout, f"the contract has no layout {value!r}, but {', '.join(sorted(set(theirs)))}")
    return found


def state_of(file, schema, call, any_size, bar):
    """What a schema has for the call: its standing, None for another Point, or undecided when the source has to say."""
    free = {("axes", name) for name in any_size.get(schema["contract_id"], ())}
    maybe_free = {("axes", name) for name in any_size.get(file.split("/impls/")[0], ())}
    same, is_open = [], False
    for work, point in points_of(schema):
        written = {**{key: None for key in call if key[0] == "dtypes"}, **point}
        other = {key for key, value in written.items() if not is_equal(call[key], value)} - free
        silent = {key for key in set(call) - set(written) if call[key] is not None} - free
        if not other and not silent:
            same.append(work)
        elif schema["contract_id"] in any_size:
            is_open |= not other
        else:
            is_open |= other <= maybe_free
    if same:
        return standing(schema, same, bar)
    return "undecided" if is_open else None


# What is known without an answer


def summary(schemas, bar):
    """How many of a contract's Points are in which state."""
    states = Counter(
        standing(schema, [work], bar) for schema in schemas.values() for work in schema["workloads"]
    )
    return dict(states)


def gaps_of(hotspot, stack, checkout):
    """Why the hotspot carries no answer but unknown."""
    found = []
    if absent := [name for name in EVIDENCE if not has_texts(hotspot, name)]:
        found.append(f"the diagnosis has no {', '.join(absent)}: capture it again with them")
    if strange := [frame.text for frame in stack if not frame.is_readable]:
        found.append(f"the stack has an entry that is no `path:line function`: {strange[0]!r}")
    elif stack and not any(Frame(hotspot["call_site"]).is_same(frame) for frame in stack):
        found.append(f"the call site {hotspot['call_site']} is not on the stack")
    if stack and len([frame for frame in stack if not (frame.is_between or frame.is_hook)]) < 2:
        found.append("the stack is one function: neither who calls it nor what launches the kernel is shown")
    if stack and stack[-1].is_hook:
        found.append("the stack ends in a hook of AKLR: the function that launches the kernel is missing")
    if foreign := checkout.foreign(stack):
        found.append(f"served from another version of AKLR than this checkout: {foreign[0]}")
    return found


def facts_of(hotspot, checkout):
    """What the hotspot's stack and the checkout settle, and what they leave open."""
    stack = read_stack(hotspot)
    outcome, gaps, open_ = outcome_of(stack), gaps_of(hotspot, stack, checkout), []
    site = Frame(hotspot["call_site"])
    routes = [
        {"framework": framework, "target": target, "file": file, "line": line}
        for framework, target, file, line, is_around in checkout.routes
        if any(frame.is_target(target) for frame in stack) and (site.is_target(target) or not is_around)
    ]
    engine = [n for n, f in enumerate(stack) if f.path.startswith(ENGINES) and not f.is_between]
    below = stack[engine[-1] + 1 :] if engine else []
    under = next((f for f in below if f.path and not f.is_between and not f.path.startswith("torch/")), None)
    calls_aiter = under is not None and under.path.startswith("aiter/")
    contracts = sorted({m["contract"] for frame in stack if (m := CONTRACT.match(frame.text))})
    if outcome == "handed back":
        around = ", ".join(frame.text for frame in hooked_functions(stack)) or "a function"
        open_.append(f"AKLR stands around {around} and the native code ran: find the line that hands it back")
    elif outcome == "dispatched without a kernel":
        open_.append("the stack enters AKLR's dispatcher and shows no kernel of AKLR's: it is not served")
    elif outcome == "no frame of AKLR":
        if routes:
            open_.append(
                "the checkout has a route on this stack, and the stack shows no hook. Look in the trace whether AKLR was "
                "asked: the stack in the diagnosis may start below the hook"
            )
        open_.append("search aklr/plugins for an op that computes this, also under other models and engines")
    if calls_aiter and outcome != "served":
        open_.append(f"{stack[engine[-1]].text} calls AITER itself: see whether it does anything else")
    return {
        "outcome": outcome if not gaps else "not shown",
        "contracts": {c: summary(checkout.schemas.get(c, {}), checkout.bar) for c in contracts},
        "routes": routes,
        "calls_aiter": stack[engine[-1]].text if calls_aiter else None,
        "gaps": gaps,
        "open": open_,
    }


# The answers


def check_answer(entry, hotspot, facts, checkout):
    """Raises Mismatch when the answer does not hold."""
    answer = entry["answer"]
    need(is_text(answer) and answer in ANSWERS, f"answer must be one of {', '.join(ANSWERS)}: {answer!r}")
    need(is_text(entry.get("why")), "why says what the answer rests on")
    if answer == "unknown":
        need(is_text(entry.get("missing")), "an unknown names the missing evidence")
        return
    need(not facts["gaps"], f"the only answer is unknown: {'; '.join(facts['gaps'])}")
    is_served = facts["outcome"] == "served"
    need(
        answer != "waiting" or is_text(entry.get("waits_for")),
        "waits_for: what the time waits for, and what shows it",
    )
    need(answer != "served" or is_served, f"the stack shows no kernel of AKLR's: {facts['outcome']}")
    need(answer == "served" or not is_served, "a kernel of AKLR's launched this: the answer is served")
    if answer in WORK:
        check_work(entry, hotspot, facts, checkout)


def unseen_in(seen, call, any_size, hotspot):
    """What of the call neither the diagnosis shows nor `seen_in` names."""
    sizes, dtypes = (
        set(re.findall(r"\w+", " ".join(map(str, hotspot[name])))) for name in ("shapes", "dtypes")
    )
    found = []
    for (group, name), value in call.items():
        is_shown = {
            "axes": name in any_size or str(value) in sizes,
            "dtypes": value is None or str(value) in dtypes,
        }
        if not is_shown.get(group) and not re.search(rf"\b{name}\b", str(seen.get(group) or "")):
            found.append(f"{group} {name}".strip())
    return sorted(found)


def check_decline(entry, hotspot, facts, checkout):
    """`declined_by` is a line of code on the call's way through AKLR."""
    place = entry.get("declined_by")
    line = checkout.cited(place, "declined_by, the line where AKLR hands the call back,").strip()
    need(place.get("source") == line and line, f"declined_by: that line is {line!r}")
    file = Path(place["file"])
    code = ast.walk(ast.parse((checkout.root / file).read_text())) if file.suffix == ".py" else ()
    functions = [node for node in code if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    is_inside = any(node.body[0].lineno <= place["line"] <= node.end_lineno for node in functions)
    need(not line.startswith("#"), "declined_by: a comment declines nothing")
    need(is_inside or file.name == "contract.py", "declined_by: the line is in no function and no contract")
    ways = [
        frame.path for frame in read_stack(hotspot) if frame.path.startswith("aklr/") and not frame.is_hook
    ]
    ways += [route["file"] for route in facts["routes"]]
    ways += [
        name.split("/impls/")[0] + "/contract.py" for name in checkout.schemas.get(entry.get("contract"), ())
    ]
    near = {Path(way).parent for way in ways}
    need(
        not near or file.parent in near, f"declined_by: neither the stack nor a route leads to {file.parent}"
    )


def traced(entry, facts, checkout):
    """Why AKLR's own log says it did not serve this call, or None: `declined_by.trace` is that line of AKLR_TRACE. A line
    of the source shows where a call can be handed back, and never that this one was."""
    said = table_of(entry, "declined_by").get("trace")
    if said is None:
        return None
    line = TRACED.fullmatch(str(said).strip())
    need(line, "declined_by.trace is no line of AKLR_TRACE: `[aklr op] ... result=... reason=...`")
    need(line["result"] == "fallback", f"declined_by.trace says result={line['result']}, no fallback")
    need(line["reason"] in checkout.reasons, f"declined_by.trace: AKLR has no reason {line['reason']!r}")
    fits = FITTING[entry["answer"]] | ({"out_of_contract"} if line["layer"] == "plugin" else set())
    need(
        line["reason"] in fits,
        f"declined_by.trace: {line['reason']} contradicts the answer {entry['answer']!r}",
    )
    words = dict(re.findall(r"(\w+)=(\S+)", line["said"]))
    if line["layer"] == "op":
        met = (
            [entry["contract"]]
            if entry.get("contract")
            else [*table_of(entry, "looked_at"), *facts["contracts"]]
        )
        need(words.get("contract") in met, f"declined_by.trace is of the contract {words.get('contract')}")
        axes = table_of(table_of(entry, "call"), "axes")
        asked = dict(re.findall(r"(\w+)=(-?\d+)(?=,|$)", words.get("point", "")))
        other = sorted(name for name in asked if name in axes and str(axes[name]) != asked[name])
        need(not other, f"declined_by.trace is of a call with another {', '.join(other)}")
    else:
        # the vLLM plugin writes every target of the route, joined
        asked = {(words.get("framework"), target) for target in words.get("target", "").split(",")}
        hooked = {(route["framework"], route["target"]) for route in facts["routes"]}
        need(
            asked & hooked,
            f"declined_by.trace: no route on the stack is {words.get('framework')}'s for {words.get('target')}",
        )
    return line["reason"]


def check_work(entry, hotspot, facts, checkout):
    for name in ("contract", "schema"):
        need(entry.get(name) is None or is_text(entry[name]), f"{name} is a name")
    if facts["outcome"] in DECLINED:
        check_decline(entry, hotspot, facts, checkout)
        traced(entry, facts, checkout)
    if entry["answer"] == "contract":
        looked = entry.get("looked_at")
        need(
            isinstance(looked, dict) and looked,
            "looked_at: the nearest contracts, each with why it is another",
        )
        unknown = [name for name in looked if name not in checkout.schemas]
        need(not unknown, f"the checkout has no schema of {', '.join(unknown)}")
        skipped = [name for name in facts["contracts"] if name not in looked]
        need(not skipped, f"looked_at says nothing of {', '.join(skipped)}, which the stack shows")
        for route in facts["routes"]:
            own = [name for name in checkout.schemas if checkout.is_beside(name, route["file"])]
            need(
                not own or set(own) & set(looked),
                f"looked_at has no contract of {route['file']}, a route on the stack: {', '.join(own)}",
            )
        return
    contract, file, seen = entry.get("contract"), entry.get("schema"), table_of(entry, "seen_in")
    schemas = checkout.schemas.get(contract)
    need(schemas, f"the checkout has no schema of the contract {contract!r}")
    call = read_call(entry.get("call"), contract, checkout)
    any_size = checkout.any_size
    need("/impls/" not in str(seen), "seen_in: a schema says what a kernel is for, not what the call passes")
    unseen = unseen_in(seen, call, any_size.get(contract, ()), hotspot)
    need(
        not unseen, f"seen_in says nothing of {', '.join(unseen)}: where was it seen, other than in a schema?"
    )
    states = {name: state_of(name, schema, call, any_size, checkout.bar) for name, schema in schemas.items()}
    need(file is None or file in states, f"schema: {contract} has no file {file}")
    if entry["answer"] == "reuse":
        need(file, "a reuse names the schema that has this Point")
        need(
            states[file] == "usable",
            f"{file} has no qualified kernel for this call: {states[file] or 'another Point'}",
        )
        return
    better = [name for name, state in states.items() if state in ("usable", "undecided")]
    need(
        not better,
        f"{better and better[0]} is {better and states[better[0]]} for this call: undecided where the file does not "
        "name one of its values, or differs in a size that contract.py may leave free",
    )
    waiting = [name for name, state in states.items() if state == "not measured"]
    if entry["answer"] == "measure":
        need(file, "a measure names the schema that has the kernel")
        need(
            file in waiting,
            f"{file} is not a kernel that waits for a measurement: {states[file] or 'another Point'}",
        )
        return
    need(not waiting, f"a kernel of this Point waits for its measurement: {waiting and waiting[0]}")
    need(file is None or states[file], f"{file} has another Point than this call")
    need(is_text(entry.get("accepts")), "accepts: how the contract's ranges and conditions admit this call")


def is_explained(text, passed, checkout):
    """A dtype of the diagnosis is one of the call's. `uint8 (e8m0)` stores a float8_e8m0: a note may name the format."""
    words = re.findall(r"\w+", text)
    parts = {part for dtype in passed for part in (dtype, *dtype.split("_")[1:])}
    return not set(words) & checkout.dtypes or any(word.startswith(part) for word in words for part in parts)


def unmet(schema, versions):
    """What the schema's kernel requires and the served stack does not show to have."""
    wants = schema["kernel"].get("requires") or {}
    try:
        from packaging.specifiers import SpecifierSet
        from packaging.version import InvalidVersion, Version
    except ImportError:
        return (
            ["the Python module packaging is missing: the kernel's requirements are not checked"]
            if wants
            else []
        )

    found = []
    for name, wanted in wants.items():
        have = versions.get(name)
        try:
            is_met = SpecifierSet(wanted).contains(Version(str(have)), prereleases=True)
        except InvalidVersion:
            found.append(f"the kernel requires {name} {wanted}, and {have!r} is no version number")
        else:
            if not is_met:
                found.append(f"the kernel requires {name} {wanted}, the workload had {have}")
    return found


def errors_against(entry, schema, written):
    """Why a kernel that exists may not take the native one's place: both errors on the same inputs, or their absence.
    That the answer calls the two the same shows nothing."""
    if written is None:
        return [
            "errors: contract.py does not show which inputs the kernel writes in place, whose errors count as well"
        ]
    said, outputs = (
        table_of(entry, "errors"),
        sorted({*schema["outputs"], *(written & set(schema["inputs"]))}),
    )
    asked = (
        "errors: AKLR's validation compares the kernel with its reference and not with the native one. Measure the error "
        "of both on the same inputs, and give inputs, source, and native and aklr under max_abs and under one of "
        f"{', '.join(AVERAGES)}, with a number for each of {', '.join(outputs)}"
    )
    given = {metric: said[metric] for metric in METRICS if metric in said}
    if not all(is_text(said.get(name)) for name in ("inputs", "source")):
        return [asked]
    if "max_abs" not in given or not given.keys() & set(AVERAGES):
        return [asked]
    if strange := sorted(set(said) - {*METRICS, "inputs", "source"}):
        return [
            f"errors.{strange[0]}: a metric is one that is smaller for the better kernel: {', '.join(METRICS)}"
        ]
    found = []
    for metric in given:
        sides = [table_of(given, metric).get(side) for side in ("native", "aklr")]
        if len(outputs) == 1:
            sides = [side if isinstance(side, dict) else {outputs[0]: side} for side in sides]
        if not all(is_error_of(side, outputs) for side in sides):
            return [asked]
        native, aklr = sides
        found += [
            f"another precision: the kernel's {metric} {aklr[name]:g} of {name} is above the native {native[name]:g}"
            for name in outputs
            if aklr[name] > native[name]
        ]
    return found


def is_error_of(side, outputs):
    """A number that can be an error for each of ``outputs`` and for nothing else."""
    return (
        isinstance(side, dict)
        and sorted(side) == outputs
        and all(type(size) in (int, float) and math.isfinite(size) and size >= 0 for size in side.values())
    )


def notes_on(entry, facts, checkout):
    """What a reader of the answer has to know beside it: what AKLR's log said of the call, and what the work has to show
    before its kernel may serve."""
    found = []
    if facts["outcome"] in DECLINED and (reason := traced(entry, facts, checkout)):
        found.append(f"AKLR's log: {reason}. The cited line is a reading of the source")
        if "point=-" in str(entry["declined_by"]["trace"]) or "[aklr plugin]" in str(
            entry["declined_by"]["trace"]
        ):
            found.append("That line names no sizes: see that it is this call's")
    if entry["answer"] != "reuse":
        found.append(
            "Condition: on the same inputs the kernel's measured error is not above the native kernel's. Passing the "
            "contract's error bounds alone is not enough: they are against its reference"
        )
    return found


def holds_of(entry, hotspot, facts, versions, checkout, missing):
    """Why an answer that holds starts no work yet."""
    found = []
    if hotspot["confidence"] != "confirmed":
        found.append("the diagnosis is a hypothesis")
    if missing:
        found.append(f"the diagnosis is not complete: {missing}")
    if not hotspot["max_gain"]:
        found.append("the diagnosis sees nothing to gain")
    passed = [value for value in ((entry.get("call") or {}).get("dtypes") or {}).values() if value]
    if passed and len(hotspot["shapes"]) > len(passed):
        found.append(
            f"the diagnosis shows {len(hotspot['shapes'])} tensors and the call names {len(passed)}: does the contract take "
            "all that the engine passes?"
        )
    if passed and (
        strange := [text for text in hotspot["dtypes"] if not is_explained(text, passed, checkout)]
    ):
        found.append(f"the diagnosis shows a tensor of {strange[0]}, and the call has none")
    absent = [n for n in ("aklr", "engine", "aiter") if not VERSION.fullmatch(str(versions.get(n)))]
    if absent:
        found.append(f"the served version of {', '.join(absent)} is not given")
    if not checkout.head:
        found.append("the checkout's AKLR is no commit: whether the workload was served from it is not shown")
    elif "aklr" not in absent and not checkout.is_served_by(versions["aklr"]):
        found.append(f"AKLR {versions['aklr']} served the workload: the checkout is not shown to be the same")
    numerics = table_of(entry, "numerics")
    native, aklr = (formats_in(str(numerics.get(side) or "")) for side in ("native", "aklr"))
    if not native:
        found.append("numerics: native, the precision that has to be kept, is not named")
    elif entry["answer"] in ON_A_CONTRACT and not aklr:
        found.append("numerics: aklr, what the contract's reference sums in and rounds to, is not named")
    elif aklr and set(aklr) == set(native) and aklr != native:
        found.append(
            "numerics: name the formats of both sides in one order, of the sums and then of what is rounded"
        )
    elif aklr and aklr != native:
        found.append(f"another format: native {numerics['native']}; AKLR {numerics['aklr']}")
    if entry["answer"] == "reuse":
        contract = entry["contract"]
        found += errors_against(
            entry, checkout.schemas[contract][entry["schema"]], checkout.written.get(contract)
        )
    if facts["outcome"] in DECLINED and not traced(entry, facts, checkout):
        found.append(
            "declined_by: a line of the source does not show that this call took that branch. Run the workload once with "
            "AKLR_TRACE=all and give the logged line as declined_by.trace"
        )
    if entry["answer"] in ("reuse", "measure"):
        found += unmet(checkout.schemas[entry["contract"]][entry["schema"]], versions)
    if facts["outcome"] == "no frame of AKLR" and facts["routes"]:
        found.append(
            "a route of the checkout is on the stack without its hook: whether AKLR was asked is not shown"
        )
    wrapper = Frame(facts["calls_aiter"] or "")
    is_routed = any(wrapper.is_target(route["target"]) for route in facts["routes"])
    if wrapper.path and not is_routed and not is_text(entry.get("attach")):
        found.append(
            "attach: a route may not replace a function that only wraps one AITER call. Say what else it does"
        )
    return found


def read_answers(path, found, checkout, missing=""):
    """[(hotspot, facts, entry, mismatch, holds, notes)] in the diagnosis's order; an entry without an answer stays
    open."""
    given = json.loads(path.read_text()) if path else {"opportunities": []}
    entries = given.get("opportunities") if isinstance(given, dict) else None
    if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
        raise SystemExit("the answers are a list `opportunities`, one object for each hotspot")
    by_id = {entry.get("hotspot"): entry for entry in entries}
    known = {hotspot["id"] for hotspot in found}
    if len(by_id) != len(entries) or set(by_id) - known:
        raise SystemExit("each hotspot of the diagnosis is answered once, and no other")
    rows = []
    for hotspot in found:
        entry, facts = by_id.get(hotspot["id"]) or {}, facts_of(hotspot, checkout)
        mismatch, holds, notes = None, [], []
        if entry.get("answer") is not None:
            try:
                check_answer(entry, hotspot, facts, checkout)
                if entry["answer"] in WORK:
                    holds = holds_of(entry, hotspot, facts, table_of(given, "versions"), checkout, missing)
                    notes = notes_on(entry, facts, checkout)
            except Mismatch as error:
                mismatch = str(error)
        rows.append((hotspot, facts, entry, mismatch, holds, notes))
    return rows


def draft(found, checkout):
    """The file to fill in: the facts of each hotspot, and the answer where they settle it."""
    entries = []
    for hotspot in found:
        facts = facts_of(hotspot, checkout)
        is_served = facts["outcome"] == "served"
        why = "a kernel of AKLR's launched this" if is_served else ""
        entries.append(
            {
                "hotspot": hotspot["id"],
                "answer": "served" if is_served else None,
                "why": why,
                "facts": facts,
            }
        )
    return {"versions": {"aklr": None, "engine": None, "aiter": None}, "opportunities": entries}


def report(rows):
    """The list for people: what to start, what waits for what, and what is not settled."""
    ready, held, open_, done = [], [], [], []
    for hotspot, facts, entry, mismatch, holds, notes in rows:
        tensors = "; ".join(f"{name} {', '.join(map(str, hotspot[name]))}" for name in ("shapes", "dtypes"))
        head = (
            f"**{hotspot['id']}**, `{hotspot['call_site']}`\n"
            f"  - {hotspot['where']}. {hotspot['share']:.1%} of the time, at most {hotspot['max_gain']:.1%} to gain\n"
            f"  - {tensors}\n"
            "  - "
        )
        answer = entry.get("answer")
        if mismatch:
            open_.append(f"- {head}the answer {answer!r} does not hold: {mismatch}")
        elif answer in WORK:
            what = f"{ANSWERS[answer]}. {entry['why']}" + (
                f" (`{entry['contract']}`)" if entry.get("contract") else ""
            )
            said = "".join(f"\n  - {note}" for note in [*notes, *holds])
            (held if holds else ready).append(f"- {head}{what}{said}")
        elif answer in ("served", "waiting") or (answer is None and facts["outcome"] == "served"):
            contracts = ", ".join(f"`{name}`" for name in facts["contracts"])
            done.append(f"- {head}{ANSWERS[answer or 'served']}" + (f", {contracts}" if contracts else ""))
        else:
            missing = [
                *([entry["missing"]] if is_text(entry.get("missing")) else facts["open"]),
                *facts["gaps"],
            ]
            routes = [f"route {r['file']}:{r['line']} on {r['target']}" for r in facts["routes"]]
            open_.append(
                f"- {head}{facts['outcome']}" + "".join(f"\n  - {why}" for why in [*missing, *routes])
            )
    parts = (
        ("Ready to start", ready),
        ("Held", held),
        ("Not settled", open_),
        ("Served already, or a wait", done),
    )
    return "\n".join(
        f"## {title} ({len(lines)})\n\n" + "\n".join(lines or ["None."]) + "\n" for title, lines in parts
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=("draft", "report", "check"))
    parser.add_argument("hotspots", type=Path)
    parser.add_argument("opportunities", type=Path, nargs="?")
    parser.add_argument("--checkout", type=Path, default=Path("."), help="where the workload was served from")
    arguments = parser.parse_args(argv)
    if arguments.command == "check" and not arguments.opportunities:
        parser.error("check needs the answers: opportunities.json")
    try:
        diagnosis = read_diagnosis(arguments.hotspots)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    checkout, found = Checkout(arguments.checkout), diagnosis["hotspots"]
    if arguments.command == "draft":
        print(json.dumps(draft(found, checkout), indent=2))
        return
    missing = "" if diagnosis["complete"] else diagnosis["missing"]
    rows = read_answers(arguments.opportunities, found, checkout, missing)
    if arguments.command == "report":
        print((f"The diagnosis is not complete: {missing}\n\n" if missing else "") + report(rows))
        return
    if wrong := [f"{hotspot['id']}: {mismatch}" for hotspot, _, _, mismatch, *_ in rows if mismatch]:
        sys.exit("\n".join(wrong))
    answered = sum(entry.get("answer") is not None for _, _, entry, *_ in rows)
    print(f"{answered} answers hold, {len(rows) - answered} hotspots are open")


if __name__ == "__main__":
    main()
