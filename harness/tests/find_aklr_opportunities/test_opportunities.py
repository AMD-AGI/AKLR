"""What AKLR can do about each hotspot of a diagnosis: the answers that the evidence carries, and those it does not."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
INFERENCE = ROOT / "harness/skills/find-aklr-opportunities/scripts"
sys.path.insert(0, str(INFERENCE))

import opportunities

ENGINE = "sglang/srt/layers/attention.py:40 paged_attention"
CALLER = "sglang/srt/models/llm.py:7 forward (Decoder)"
LINE_0 = ENGINE.replace(":40 ", ":0 ")
AITER = "aiter/ops/attention.py:12 paged_attention"
ROUTE = "aklr/plugins/sglang/layers/attention/api.py"
RUNNABLE = "aklr/core/runtime/builder/runnable.py"
DISPATCHER = "aklr/core/runtime/dispatch/_dispatcher.py"
VLLM_SHELL = "aklr/core/runtime/_vllm_hook_registry.py"
OP = "aklr/plugins/sglang/layers/attention"
NORM = "aklr/plugins/sglang/layers/norm/impls/triton/norm.json"
OPEN, WINDOW = f"{OP}/impls/triton/open.json", f"{OP}/impls/triton/window.json"
CONTRACT = "paged_attention@1.0"
SOURCES = {
    "aklr/core/platform/env.py": "DEFAULT_MIN_SPEEDUP = 1.05\n",
    "aklr/core/contract/semantics/_dtypes.py": (
        'class DType(str, Enum):\n    """A dtype."""\n\n'
        + "".join(
            f"    {name.upper()} = {name!r}\n"
            for name in ("float32", "float16", "bfloat16", "float8_e8m0", "int32")
        )
    ),
    RUNNABLE: (
        "class Runnable:\n    def __init__(self, fn):\n        self.fn = fn\n\n"
        "    def __call__(self, **call):\n        return self.fn(**call)\n"
    ),
    DISPATCHER: (
        "def dispatch(call):\n    return None\n\n\n"
        'class FallbackReason(str, Enum):\n    """Why."""\n\n'
        + "".join(
            f"    {name.upper()} = {name!r}\n"
            for name in (
                "no_schema",
                "no_workload",
                "out_of_contract",
                "not_measured",
                "not_warmed",
                "disabled",
            )
        )
    ),
    VLLM_SHELL: "def wrapper(*args):\n    return args\n",
    "aklr/plugins/sglang/hook.py": "def around(*args):\n    return args\n",
    ROUTE: (
        '_TARGET = "sglang.srt.layers.attention"\n\n\n'
        '@sglang_route(f"{_TARGET}.paged_attention")\n'
        "def _paged_attention(orig, q, window):\n"
        "    if window != (-1, -1):\n"
        "        return FallbackReason.OUT_OF_CONTRACT\n"
        "    # the rest goes on\n"
        "    return serve(q)\n"
    ),
    "aklr/plugins/sglang/capture.py": (
        '@sglang_route("sglang.srt.models.llm.Decoder.forward", around=True)\n'
        "def _forward(forward, *args):\n    return forward(*args)\n"
    ),
    f"{OP}/contract.py": (
        'PAGES = axis("Pages of the cache.", 1, 99, is_var=True, any_size=True)\n'
        "ATTENTION = OpContract(\n"
        f'    contract_id="{CONTRACT}",\n'
        '    inputs={"q": TensorSpec()},\n'
        '    axes={"rows": axis("Rows.", 1, 99, is_var=True), "head_dim": axis("Width.", 64, 64), "pages": PAGES},\n'
        ")\n"
        'LAYOUTS = ("split_pages", "one_block")\n'
    ),
}
ROWS, HEAD_DIM = 24, 64
TARGET = "sglang.srt.layers.attention.paged_attention"
PLUGIN_LINE = (
    f"W aklr.trace.plugin: [aklr plugin] pid=7 framework=sglang target={TARGET} route=api._paged_attention "
)
FALLBACK = PLUGIN_LINE + "result=fallback reason=out_of_contract"


def schema(window, *works, **changes):
    tensor = {"shape": ["rows", "head_dim"], "dtype": "bfloat16"}
    return {
        "contract_id": CONTRACT,
        "axes": {
            "rows": {"type": "var"},
            "head_dim": {"type": "const", "value": HEAD_DIM},
            "pages": {"type": "var"},
        },
        "attrs": {"window_size": window, "causal": True},
        "inputs": {"q": tensor},
        "outputs": {"out": tensor},
        "layout_variants": {"by_name": {"split_pages": {}}},
        "kernel": {"sources": ["kernel.py"], "requires": {"aiter": ">=0.1.10"}},
        "workloads": [{"axes": {"rows": ROWS, "pages": 65536}, **work} for work in works],
        **changes,
    }


def git(root, *words):
    who = ("-c", "user.name=test", "-c", "user.email=test@example.com")
    ran = subprocess.run(["git", "-C", root, *who, *words], check=True, capture_output=True, text=True)
    return ran.stdout.strip()


@pytest.fixture
def root(tmp_path):
    """A checkout with one contract and two kernels of the same sizes: only the one without a window qualifies."""
    root = tmp_path / "checkout"
    fast, slow = ({"accuracy": "passed", "speedup": speedup} for speedup in (1.383, 0.997))
    files = {
        **SOURCES,
        OPEN: json.dumps(schema([-1, -1], fast)),
        WINDOW: json.dumps(schema([2047, 0], slow)),
        NORM: json.dumps(schema([0, 0], fast, contract_id="norm@1.0", inputs={"x": {"dtype": "float32"}})),
    }
    for path, text in files.items():
        write(root, path, text)
    write(tmp_path, "outside.py", "def outside():\n    return 'not of the checkout'\n")
    (root / "aklr/plugins/link.py").symlink_to(tmp_path / "outside.py")
    git(root, "init", "-q")
    commit(root)
    return root


def write(root, path, text):
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).write_text(text if isinstance(text, str) else json.dumps(text))


def commit(root):
    git(root, "add", "-A")
    git(root, "commit", "-q", "--allow-empty", "-m", "version")


def frame(root, path, function):
    lines = (root / path).read_text().splitlines()
    return f"{path}:{next(n for n, line in enumerate(lines, 1) if f'def {function}(' in line)} {function}"


def hotspot(stack, **changes):
    return {
        "id": "attention",
        "metric": "total_token_throughput",
        "where": "decode",
        "why": "one launch for each layer",
        "call_site": ENGINE,
        "stack": stack,
        "shapes": [f"q [{ROWS}, {HEAD_DIM}]"],
        "dtypes": ["bfloat16"],
        "calls_per_step": 60,
        "share": 0.1,
        "max_gain": 0.05,
        "confidence": "confirmed",
        "evidence": "2.1 ms of a 21 ms step",
        **changes,
    }


def handed_back(root):
    return [frame(root, "aklr/plugins/sglang/hook.py", "around"), ENGINE, "torch/_ops.py:7 __call__"]


def reuse(root):
    """An answer that holds, for a call that the route hands back although a kernel has its Point."""
    return {
        "hotspot": "attention",
        "answer": "reuse",
        "why": "the route's check is wider than the contract's",
        "contract": CONTRACT,
        "schema": OPEN,
        "call": {
            "axes": {"rows": ROWS, "head_dim": HEAD_DIM, "pages": 777},
            "attrs": {"window_size": [-1, -1], "causal": True},
            "dtypes": {"q": "bfloat16", "out": "bfloat16"},
            "layout": "split_pages",
        },
        "seen_in": {
            "attrs": "window_size, causal: the call's arguments",
            "layout": "the cache's allocation",
        },
        "declined_by": {"file": ROUTE, "line": 6, "source": "if window != (-1, -1):", "trace": FALLBACK},
        "numerics": {"native": "sums in float32", "aklr": "sums in float32"},
        "errors": {
            "max_abs": {"native": 1.2e-3, "aklr": 1.1e-3},
            "relative_l2": {"native": 1.2e-3, "aklr": 1.1e-3},
            "inputs": "seed 0, the contract's distributions",
            "source": "a run of both on one card",
        },
    }


def versions(root):
    return {"aklr": f"0.1.dev7+g{git(root, 'rev-parse', 'HEAD')[:9]}", "engine": "0.5.6", "aiter": "0.1.12"}


def section_of(root, found, entry=None, served=None):
    """(the report's section of the hotspot, the whole report)."""
    directory = root.parent
    write(directory, "hotspots.json", {"complete": True, "hotspots": [found]})
    answers = {"versions": served or versions(root), "opportunities": [entry] if entry else []}
    write(directory, "opportunities.json", answers)
    checkout = opportunities.Checkout(root)
    rows = opportunities.read_answers(directory / "opportunities.json", [found], checkout)
    text = opportunities.report(rows)
    (section,) = [part for part in text.split("## ") if f"**{found['id']}**" in part]
    return section.split(" (")[0], text


def test_an_answer_with_all_of_its_evidence_is_ready(root):
    assert section_of(root, hotspot(handed_back(root)), reuse(root))[0] == "Ready to start"


@pytest.mark.parametrize(
    "path, function, outcome",
    [
        (RUNNABLE, "__call__", "served"),
        (RUNNABLE, "__init__", "dispatched without a kernel"),
        (DISPATCHER, "dispatch", "dispatched without a kernel"),
        (VLLM_SHELL, "wrapper", "handed back"),
        ("aklr/plugins/sglang/hook.py", "around", "handed back"),
        (None, None, "no frame of AKLR"),
    ],
)
def test_only_a_call_of_the_runnable_is_served(root, path, function, outcome):
    found = hotspot([CALLER, *([frame(root, path, function)] if path else []), ENGINE])
    assert opportunities.facts_of(found, opportunities.Checkout(root))["outcome"] == outcome
    entry = {"hotspot": "attention", "answer": "served", "why": "AKLR is on the stack"}
    section, _ = section_of(root, found, entry)
    assert section == ("Served already, or a wait" if outcome == "served" else "Not settled")


@pytest.mark.parametrize(
    "changes, gap",
    [
        ({"stack": []}, "has no stack"),
        ({"shapes": []}, "has no shapes"),
        ({"dtypes": []}, "has no dtypes"),
        ({"stack": ["", ENGINE]}, "has no stack"),
        ({"stack": ENGINE}, "has no stack"),
        ({"shapes": ["", " "]}, "has no shapes"),
        ({"shapes": [f"q [{ROWS}, {HEAD_DIM}]", ""]}, "has no shapes"),
        ({"shapes": f"q [{ROWS}, {HEAD_DIM}]"}, "has no shapes"),
        ({"dtypes": [""]}, "has no dtypes"),
        ({"dtypes": [None]}, "has no dtypes"),
        ({"call_site": LINE_0, "stack": [LINE_0]}, "is no `path:line function`"),
        ({"call_site": LINE_0}, "is not on the stack"),
        ({"stack": ["[not a frame]"]}, "is no `path:line function`"),
        ({"stack": [ENGINE, "[not a frame]"]}, "is no `path:line function`"),
        ({"stack": [ENGINE, f"{VLLM_SHELL}:1 wrapper"]}, "the stack ends in a hook"),
        ({"stack": [CALLER, AITER]}, "is not on the stack"),
        ({"stack": [ENGINE]}, "the stack is one function"),
        ({"stack": [ENGINE, "nn.Module: Linear_0"]}, "the stack is one function"),
        ({"stack": [ENGINE, "torch/nn/modules/module.py:1775 _call_impl"]}, "the stack is one function"),
        ({"stack": [ENGINE, "aklr.core.runtime.builder.runnable:5 __call__"]}, "is no `path:line function`"),
        ({"call_site": "sglang/srt/layers/attention.py:41 paged_attention"}, "is not on the stack"),
        ({"call_site": "sglang/srt/layers/attention.py:40 other"}, "is not on the stack"),
        ({"call_site": "paged_attention"}, "is not on the stack"),
        ({"stack": [ENGINE, f"{RUNNABLE}:900 __call__"]}, "another version of AKLR"),
        ({"stack": [ENGINE, f"{RUNNABLE}:2 __call__"]}, "another version of AKLR"),
        ({"stack": [ENGINE, "aklr/plugins/sglang/gone.py:3 serve"]}, "another version of AKLR"),
        ({"stack": [ENGINE, "aklr/../../outside.py:1 outside"]}, "another version of AKLR"),
        ({"stack": [ENGINE, "aklr/plugins/link.py:1 outside"]}, "another version of AKLR"),
    ],
)
def test_a_gap_in_the_evidence_leaves_only_unknown(root, changes, gap):
    found = hotspot(handed_back(root)) | changes
    for answer in (reuse(root), {"hotspot": "attention", "answer": "served", "why": "on the stack"}, None):
        section, text = section_of(root, found, answer)
        assert section == "Not settled" and gap in text
    unknown = {"hotspot": "attention", "answer": "unknown", "why": "a gap", "missing": "a new capture"}
    checkout = opportunities.Checkout(root)
    opportunities.check_answer(unknown, found, opportunities.facts_of(found, checkout), checkout)


def test_the_class_may_stand_before_the_function_or_behind_it():
    site = opportunities.Frame("sglang/a.py:3 MoE.forward")
    assert site.is_same(opportunities.Frame("sglang/a.py:3 forward (MoE)"))
    assert site.is_same(opportunities.Frame("/opt/sglang/python/sglang/a.py:3 forward"))
    assert not site.is_same(opportunities.Frame("sglang/a.py:3 forward (MLP)"))


def test_a_dtype_is_seen_only_by_its_whole_name(root):
    write(
        root,
        OPEN,
        schema([-1, -1], {"accuracy": "passed", "speedup": 1.4}, inputs={"q": {"dtype": "float16"}}),
    )
    commit(root)
    entry = reuse(root)
    entry["call"]["dtypes"]["q"] = "float16"
    section, text = section_of(root, hotspot(handed_back(root)), entry)
    assert section == "Not settled" and "seen_in says nothing of dtypes q" in text
    assert (
        section_of(root, hotspot(handed_back(root), dtypes=["float16", "bfloat16"]), entry)[0]
        == "Ready to start"
    )


def spoil(entry, path, value):
    *groups, name = path.split(".")
    for group in groups:
        entry = entry[group]
    if value is None:
        del entry[name]
    else:
        entry[name] = value


@pytest.mark.parametrize(
    "path, value, reason",
    [
        ("call", {}, "leaves out attrs causal"),
        ("call", None, "call: the call's axes"),
        ("call.axes", {}, "leaves out axes head_dim, axes pages, axes rows"),
        ("call.axes", [ROWS], "axes gives a value for each name"),
        ("call.axes.rows", None, "leaves out axes rows"),
        ("call.axes.pages", None, "leaves out axes pages"),
        ("call.axes.rows", HEAD_DIM, "another Point"),
        ("call.axes.rows", "24", "axes rows is no size"),
        ("call.axes.width", 7, "what no schema has: axes width"),
        ("call.attrs.window_size", None, "leaves out attrs window_size"),
        ("call.attrs.window_size", [2047, 0], "another Point"),
        ("call.attrs.causal", False, "another Point"),
        ("call.attrs.causal", 1, "attrs causal is 1, and the schemas have True"),
        ("call.attrs.causal", "true", "attrs causal is 'true', and the schemas have True"),
        ("call.dtypes.q", None, "leaves out dtypes q"),
        ("call.dtypes.q", "float32", "another Point"),
        ("call.dtypes.q", "bf16", "AKLR has no dtype 'bf16'"),
        ("call.layout", None, "leaves out layout"),
        ("call.layout", "one_block", "another Point"),
        ("call.layout", "split-pages", "the contract has no layout 'split-pages'"),
        ("seen_in", None, "seen_in says nothing of attrs causal, attrs window_size, layout"),
        ("seen_in.attrs", "causal: the call's arguments", "seen_in says nothing of attrs window_size"),
        ("seen_in.layout", None, "seen_in says nothing of layout"),
        ("schema", WINDOW, "no qualified kernel for this call: another Point"),
        ("schema", None, "names the schema"),
        ("schema", "aklr/plugins/none.json", "has no file aklr/plugins/none.json"),
        (
            "declined_by",
            {"file": ROUTE, "line": 8, "source": "# the rest goes on"},
            "a comment declines nothing",
        ),
        ("contract", "other@1.0", "no schema of the contract"),
        ("declined_by", None, "names no file"),
        ("declined_by.line", 5, "declined_by: that line is"),
        ("declined_by.source", "if", "declined_by: that line is"),
        ("declined_by.line", 900, "has no line 900"),
        ("declined_by.file", "../outside.py", "is no file of the checkout's aklr/"),
        ("declined_by.file", "aklr/../../outside.py", "is no file of the checkout's aklr/"),
        ("declined_by.file", "aklr/plugins/link.py", "is no file of the checkout's aklr/"),
        ("declined_by.file", "/etc/hostname", "is no file of the checkout's aklr/"),
        (
            "declined_by",
            {"file": ROUTE, "line": 5, "source": "def _paged_attention(orig, q, window):"},
            "in no function",
        ),
        (
            "declined_by",
            {"file": RUNNABLE, "line": 3, "source": "self.fn = fn"},
            "neither the stack nor a route",
        ),
        ("call.axes.pages", "any", "axes pages is no size"),
        ("call.axes.pages", -3, "axes pages is no size"),
        ("seen_in.attrs", f"window_size, causal: {OPEN}", "a schema says what a kernel is for"),
        ("contract", [CONTRACT], "contract is a name"),
        ("answer", ["reuse"], "answer must be one of"),
        ("why", "", "why says"),
        ("answer", "faster", "answer must be one of"),
    ],
)
def test_an_answer_that_the_evidence_does_not_carry(root, path, value, reason):
    entry = reuse(root)
    if path in ("call.axes.rows", "call.dtypes.q"):
        entry["seen_in"] |= {"axes": "rows", "dtypes": "q"}
    spoil(entry, path, value)
    section, text = section_of(root, hotspot(handed_back(root)), entry)
    assert section == "Not settled" and reason in text


def test_equal_sizes_do_not_make_a_kernel_fit(root):
    """`unified_attention@1.0` has such a pair: all axes equal, and only the kernel without a window qualifies."""
    entry = reuse(root)
    entry["call"]["attrs"]["window_size"] = [2047, 0]
    for file in (OPEN, WINDOW):
        section, _ = section_of(root, hotspot(handed_back(root)), entry | {"schema": file})
        assert section == "Not settled"
    work = {"answer": "kernel", "schema": None, "accepts": "the contract has any window as an attr"}
    assert section_of(root, hotspot(handed_back(root)), entry | work)[0] == "Ready to start"
    assert (
        section_of(root, hotspot(handed_back(root)), entry | work | {"schema": WINDOW})[0] == "Ready to start"
    )
    assert section_of(root, hotspot(handed_back(root)), entry | work | {"schema": OPEN})[0] == "Not settled"


@pytest.mark.parametrize(
    "difference",
    [
        {"attrs": {"window_size": [2047, 0], "causal": True}},
        {"inputs": {"q": {"dtype": "float16"}}},
        {"inputs": {"q": {"dtype": "bfloat16"}, "mask": {"dtype": "bool"}}},
        {"layout_variants": {"by_name": {"one_block": {}}}},
    ],
)
def test_a_kernel_of_another_configuration_is_not_reused(root, difference):
    write(root, OPEN, schema([-1, -1], {"accuracy": "passed", "speedup": 1.4}, **difference))
    commit(root)
    entry = reuse(root)
    if "mask" in str(difference):
        entry["call"]["dtypes"]["mask"] = None
    section, text = section_of(root, hotspot(handed_back(root)), entry)
    assert section == "Not settled" and "another Point" in text


@pytest.mark.parametrize(
    "work, answer, section",
    [
        ({"accuracy": "passed", "speedup": 1.383}, "reuse", "Ready to start"),
        ({"accuracy": "passed", "speedup": 1.383}, "measure", "Not settled"),
        ({"accuracy": "passed", "speedup": 1.383}, "kernel", "Not settled"),
        ({"accuracy": "passed", "speedup": 1.01}, "reuse", "Not settled"),
        ({"accuracy": "passed", "speedup": 1.01}, "kernel", "Ready to start"),
        ({"accuracy": "failed", "speedup": 1.383}, "reuse", "Not settled"),
        ({}, "reuse", "Not settled"),
        ({}, "measure", "Ready to start"),
        ({}, "kernel", "Not settled"),
    ],
)
def test_the_answer_follows_the_measurement(root, work, answer, section):
    write(root, OPEN, schema([-1, -1], work))
    commit(root)
    entry = reuse(root) | {"answer": answer, "accepts": "the contract's ranges hold these sizes"}
    assert section_of(root, hotspot(handed_back(root)), entry)[0] == section


def test_a_measure_names_the_kernel_that_waits_for_it(root):
    write(root, OPEN, schema([-1, -1], {}))
    commit(root)
    entry = reuse(root) | {"answer": "measure"}
    for file in (None, WINDOW):
        assert section_of(root, hotspot(handed_back(root)), entry | {"schema": file})[0] == "Not settled"


def test_an_unknown_names_what_is_missing(root):
    entry = {"hotspot": "attention", "answer": "unknown", "why": "open"}
    _, text = section_of(root, hotspot(handed_back(root)), entry)
    assert "an unknown names the missing evidence" in text
    _, text = section_of(root, hotspot(handed_back(root)), entry | {"missing": "the window at run time"})
    assert "does not hold" not in text and "the window at run time" in text


def test_a_schema_without_a_kernel_asks_for_one(root):
    write(root, OPEN, schema([-1, -1], {}, kernel={"sources": []}))
    commit(root)
    entry = reuse(root) | {"accepts": "the contract's ranges hold these sizes"}
    found = hotspot(handed_back(root))
    assert section_of(root, found, entry)[0] == "Not settled"
    assert section_of(root, found, entry | {"answer": "kernel"})[0] == "Ready to start"
    del entry["accepts"]
    assert section_of(root, found, entry | {"answer": "kernel"})[0] == "Not settled"


def test_what_the_files_leave_open_is_not_decided(root):
    """A size that contract.py may leave free, and an attr that a file does not write."""
    spread = SOURCES[f"{OP}/contract.py"].replace("axes={", 'axes={**OTHER, "pages": PAGES, ')
    write(root, f"{OP}/contract.py", spread)
    commit(root)
    entry = reuse(root) | {"accepts": "the contract's ranges hold these sizes"}
    entry["seen_in"]["axes"] = "pages: the cache's allocation"
    for answer in ("reuse", "kernel"):
        assert section_of(root, hotspot(handed_back(root)), entry | {"answer": answer})[0] == "Not settled"
    entry["call"]["axes"]["pages"] = 65536
    assert section_of(root, hotspot(handed_back(root)), entry)[0] == "Ready to start"
    write(root, OPEN, schema([-1, -1], {"accuracy": "passed", "speedup": 1.383}, attrs={"causal": True}))
    commit(root)
    for answer in ("reuse", "kernel"):
        section, _ = section_of(root, hotspot(handed_back(root)), entry | {"answer": answer})
        assert section == "Not settled"


@pytest.mark.parametrize(
    "served, reason",
    [
        ({"aklr": "{head[0]}"}, "the served version of aklr is not given"),
        ({"aklr": "{head[:6]}"}, "the served version of aklr is not given"),
        ({"aklr": None}, "the served version of aklr is not given"),
        ({"aklr": "0.1.dev7+gdeadbeef0"}, "not shown to be the same"),
        ({"aklr": "0.1.dev7+g{head[:9]}.d20260101"}, "not shown to be the same"),
        ({"engine": ""}, "the served version of engine is not given"),
        ({"aiter": "main"}, "the served version of aiter is not given"),
        ({"engine": "not recorded, host 6.5"}, "the served version of engine is not given"),
        ({"aiter": "581579ab5"}, "'581579ab5' is no version number"),
        ({"aiter": "0.1.9"}, "the kernel requires aiter >=0.1.10, the workload had 0.1.9"),
    ],
)
def test_a_version_that_is_not_shown_to_fit_holds_the_work(root, served, reason):
    head = git(root, "rev-parse", "HEAD")
    served = {name: value and value.replace("{head[0]}", head[0]) for name, value in served.items()}
    served = {name: value and value.replace("{head[:6]}", head[:6]) for name, value in served.items()}
    served = {name: value and value.replace("{head[:9]}", head[:9]) for name, value in served.items()}
    found = hotspot(handed_back(root))
    section, text = section_of(root, found, reuse(root), versions(root) | served)
    assert section == "Held" and reason in text


def test_only_the_files_of_aklr_make_another_version(root):
    served = versions(root)
    write(root, "docs/new.md", "another commit")
    commit(root)
    assert section_of(root, hotspot(handed_back(root)), reuse(root), served)[0] == "Ready to start"
    write(root, "aklr/plugins/new.py", "")
    commit(root)
    assert section_of(root, hotspot(handed_back(root)), reuse(root), served)[0] == "Held"


def test_requirements_that_cannot_be_checked_hold_the_work(root, monkeypatch):
    monkeypatch.setitem(sys.modules, "packaging.specifiers", None)
    section, text = section_of(root, hotspot(handed_back(root)), reuse(root))
    assert section == "Held" and "packaging is missing" in text


def test_a_changed_checkout_holds_the_work(root):
    served = versions(root)
    write(root, "aklr/plugins/new.py", "")
    section, text = section_of(root, hotspot(handed_back(root)), reuse(root), served)
    assert section == "Held" and "is no commit" in text


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"errors": None}, "Measure the error of both on the same inputs"),
        ({"errors": {"native": 1e-3, "aklr": 1e-3}}, "Measure the error of both"),
        ({"errors.max_abs": None}, "Measure the error of both"),
        ({"errors.max_abs.native": "small"}, "Measure the error of both"),
        ({"errors.max_abs.native": True}, "Measure the error of both"),
        ({"errors.relative_l2.aklr": float("nan")}, "Measure the error of both"),
        ({"errors.max_abs.aklr": -1}, "Measure the error of both"),
        ({"errors.inputs": " "}, "Measure the error of both"),
        ({"errors.max_abs.aklr": 1.3e-3}, "max_abs 0.0013 of out is above the native 0.0012"),
        ({"errors.relative_l2.aklr": 1.3e-3}, "relative_l2 0.0013 of out is above the native 0.0012"),
        ({"errors.max_ulp": {"native": 1, "aklr": 2}}, "max_ulp 2 of out is above the native 1"),
        (
            {"errors.SQNR (dB)": {"native": 52, "aklr": 31}},
            "smaller for the better kernel",
        ),
        (
            {"errors.cosine similarity": {"native": 1, "aklr": 0.9}},
            "smaller for the better kernel: max_abs",
        ),
        ({"numerics": {"native": "the same"}}, "native, the precision that has to be kept, is not named"),
        ({"numerics": {"native": "sums in fp32"}}, "aklr, what the contract's reference sums in"),
        ({"numerics.aklr": "sums in float8"}, "another format: native sums in float32; AKLR sums in float8"),
        (
            {"numerics": {"native": "sums in f32, gives bf16", "aklr": "sums in bf16, gives f32"}},
            "in one order",
        ),
        ({"numerics": {"native": "f32, bf16", "aklr": "float32, e4m3, bfloat16"}}, "another format"),
        ({"numerics": {"native": "fp32", "aklr": "MXFP4"}}, "another format"),
        ({"numerics": None}, "native, the precision that has to be kept, is not named"),
    ],
)
def test_a_kernel_that_exists_is_held_until_its_error_was_compared_with_the_native_one(root, changes, reason):
    entry = reuse(root)
    for path, value in changes.items():
        spoil(entry, path, value)
    section, text = section_of(root, hotspot(handed_back(root)), entry)
    assert section == "Held" and reason in text


@pytest.mark.parametrize("left_out", ["max_abs", "relative_l2"])
def test_the_largest_error_and_an_average_are_both_asked_for(root, left_out):
    """A kernel can be better in one of them and worse in the other."""
    entry = reuse(root)
    entry["errors"]["mismatches"] = {"native": 0, "aklr": 0}
    assert section_of(root, hotspot(handed_back(root)), entry)[0] == "Ready to start"
    del entry["errors"][left_out]
    section, text = section_of(root, hotspot(handed_back(root)), entry)
    assert section == "Held" and "under max_abs and under one of mean_abs, rmse, relative_l2" in text


@pytest.mark.parametrize("same", [True, "yes", None])
def test_that_an_answer_calls_the_precision_the_same_shows_nothing(root, same):
    said = {"native": "sums in float32", "aklr": "sums in float32", "same": same}
    entry = reuse(root) | {"numerics": said, "errors": None}
    section, text = section_of(root, hotspot(handed_back(root)), entry)
    assert section == "Held" and "Measure the error of both" in text


@pytest.mark.parametrize(
    "answer, work", [("measure", {}), ("kernel", {"accuracy": "passed", "speedup": 1.01})]
)
def test_work_on_a_kernel_may_start_and_has_to_stay_within_the_native_error(root, answer, work):
    """The measurement and the new kernel are the way to the comparison: they are not held for want of it."""
    write(root, OPEN, schema([-1, -1], work))
    commit(root)
    entry = reuse(root) | {"answer": answer, "accepts": "the contract's ranges hold these sizes"}
    del entry["errors"]
    section, text = section_of(root, hotspot(handed_back(root)), entry)
    assert section == "Ready to start" and "is not above the native kernel's" in text


def test_no_contract_is_exempt_from_the_comparison(root):
    """Whatever its bounds say: a reference may compare in another way, such as ids in any order."""
    zero = "ToleranceBound(absolute_tolerance=0, relative_tolerance=0)"
    outputs = f'    outputs={{"out": TensorSpec(error_bounds={zero})}},\n'
    source = SOURCES[f"{OP}/contract.py"].replace("    axes={", f"{outputs}    axes={{")
    write(root, f"{OP}/contract.py", source)
    commit(root)
    entry = reuse(root) | {"errors": None}
    assert section_of(root, hotspot(handed_back(root)), entry)[0] == "Held"


@pytest.mark.parametrize(
    "cache, errors, section, reason",
    [
        ("TensorSpec(mutable=True)", {"out": 1, "cache": 1}, "Ready to start", ""),
        ("CACHE", {"out": 1, "cache": 1}, "Ready to start", ""),
        ("TensorSpec(mutable=True)", 1, "Held", "a number for each of cache, out"),
        ("TensorSpec(mutable=False)", 1, "Ready to start", ""),
        ("_read_only()", 1, "Ready to start", ""),
        ("_cache()", 1, "Held", "does not show which inputs the kernel writes in place"),
        ("imported()", 1, "Held", "does not show which inputs"),
        ("TensorSpec(mutable=WRITES)", 1, "Held", "does not show which inputs"),
        ("TensorSpec(**COMMON)", 1, "Held", "does not show which inputs"),
    ],
)
def test_what_a_kernel_writes_in_place_is_compared_like_an_output(root, cache, errors, section, reason):
    helpers = "CACHE = TensorSpec(mutable=True)\n\n\ndef _read_only():\n    return TensorSpec()\n\n\n"
    helpers += "def _cache(mutable=True):\n    return TensorSpec(mutable=mutable)\n\n\n"
    given = f'inputs={{"q": TensorSpec(), "cache": {cache}}}'
    source = SOURCES[f"{OP}/contract.py"].replace('inputs={"q": TensorSpec()}', given)
    write(root, f"{OP}/contract.py", helpers + source)
    inputs = {name: {"dtype": "bfloat16"} for name in ("q", "cache")}
    write(root, OPEN, schema([-1, -1], {"accuracy": "passed", "speedup": 1.4}, inputs=inputs))
    commit(root)
    entry = reuse(root)
    entry["call"]["dtypes"]["cache"] = "bfloat16"
    entry["errors"] |= dict.fromkeys(("max_abs", "relative_l2"), {"native": errors, "aklr": errors})
    got, text = section_of(root, hotspot(handed_back(root)), entry)
    assert got == section and reason in text


@pytest.mark.parametrize(
    "native, aklr, section, reason",
    [
        ({"out": 1e-3, "ids": 0}, {"out": 1e-3, "ids": 0}, "Ready to start", ""),
        ({"out": 1e-3, "ids": 0}, {"out": 1e-4, "ids": 2}, "Held", "max_abs 2 of ids is above the native 0"),
        ({"out": 1e-3}, {"out": 1e-4}, "Held", "a number for each of ids, out"),
        (1e-3, 1e-4, "Held", "a number for each of ids, out"),
    ],
    ids=["each", "one is worse", "one is left out", "one number"],
)
def test_each_output_is_compared(root, native, aklr, section, reason):
    outputs = {"out": {"dtype": "bfloat16"}, "ids": {"dtype": "int32"}}
    write(root, OPEN, schema([-1, -1], {"accuracy": "passed", "speedup": 1.4}, outputs=outputs))
    commit(root)
    entry = reuse(root)
    entry["call"]["dtypes"]["ids"] = "int32"
    entry["seen_in"]["dtypes"] = "ids: the call's arguments"
    entry["errors"] |= dict.fromkeys(("max_abs", "relative_l2"), {"native": native, "aklr": aklr})
    got, text = section_of(root, hotspot(handed_back(root)), entry)
    assert got == section and reason in text


OP_LINE = (
    f"[aklr op] pid=7 contract={CONTRACT} scenario=open point=rows={ROWS},pages=777 result=fallback kernel=- "
)


@pytest.mark.parametrize(
    "trace, section, reason",
    [
        (None, "Held", "does not show that this call took that branch"),
        (FALLBACK, "Ready to start", "AKLR's log: out_of_contract"),
        (OP_LINE + "reason=not_warmed", "Ready to start", "AKLR's log: not_warmed"),
        (OP_LINE + "reason=out_of_contract", "Not settled", "out_of_contract contradicts the answer"),
        (OP_LINE.replace("rows=24", "rows=8") + "reason=not_warmed", "Not settled", "another rows"),
        (
            OP_LINE.replace(CONTRACT, "norm@1.0") + "reason=not_warmed",
            "Not settled",
            "of the contract norm@1.0",
        ),
        (OP_LINE.replace("pages=777", "pages=7") + "reason=not_warmed", "Not settled", "another pages"),
        (
            OP_LINE.replace(f"rows={ROWS},pages=777", "-") + "reason=not_warmed",
            "Ready to start",
            "names no sizes",
        ),
        (OP_LINE + "reason=no_workload", "Not settled", "no_workload contradicts the answer 'reuse'"),
        (PLUGIN_LINE + "result=served reason=-", "Not settled", "says result=served, no fallback"),
        (FALLBACK.replace("fallback", "pending"), "Not settled", "says result=pending, no fallback"),
        (PLUGIN_LINE + "result=fallback reason=-", "Not settled", "AKLR has no reason '-'"),
        (PLUGIN_LINE + "result=fallback reason=slow", "Not settled", "AKLR has no reason 'slow'"),
        (
            FALLBACK.replace("framework=sglang", "framework=vllm"),
            "Not settled",
            "no route on the stack is vllm's for",
        ),
        (
            FALLBACK.replace(TARGET, "sglang.srt.other.f"),
            "Not settled",
            "no route on the stack is sglang's for sglang.srt.other.f",
        ),
        ("it returned at that line", "Not settled", "is no line of AKLR_TRACE"),
    ],
)
def test_a_cited_line_is_no_proof_of_the_branch_a_call_took(root, trace, section, reason):
    entry = reuse(root)
    entry["declined_by"] = {k: v for k, v in entry["declined_by"].items() if k != "trace"} | (
        {"trace": trace} if trace else {}
    )
    got, text = section_of(root, hotspot(handed_back(root)), entry)
    assert got == section and reason in text


@pytest.mark.parametrize(
    "answer, reason, section",
    [
        ("reuse", "not_warmed", "Ready to start"),
        ("reuse", "not_measured", "Not settled"),
        ("reuse", "no_schema", "Not settled"),
        ("reuse", "disabled", "Not settled"),
        ("kernel", "out_of_contract", "Not settled"),
        ("measure", "out_of_contract", "Not settled"),
        ("measure", "not_measured", "Ready to start"),
        ("measure", "no_workload", "Not settled"),
        ("kernel", "no_workload", "Ready to start"),
        ("kernel", "not_measured", "Not settled"),
        ("kernel", "not_warmed", "Not settled"),
    ],
)
def test_the_logged_reason_has_to_go_with_the_answer(root, answer, reason, section):
    works = {
        "reuse": {"accuracy": "passed", "speedup": 1.4},
        "kernel": {"accuracy": "passed", "speedup": 1.01},
    }
    write(root, OPEN, schema([-1, -1], works.get(answer, {})))
    commit(root)
    entry = reuse(root) | {"answer": answer, "accepts": "the contract's ranges hold these sizes"}
    entry["declined_by"]["trace"] = OP_LINE + f"reason={reason}"
    assert section_of(root, hotspot(handed_back(root)), entry)[0] == section


def test_a_vllm_route_is_known_by_any_of_the_targets_it_logs(root):
    """vLLM's hook shell on the stack, and one route for two functions of the engine."""
    route = "aklr/plugins/vllm/layers/attention/api.py"
    source = SOURCES[ROUTE].replace("sglang.srt.layers", "vllm.layers").replace("@sglang", "@vllm")
    write(root, route, source.replace('paged_attention")', 'paged_attention", f"{_TARGET}.other")'))
    commit(root)
    site = "vllm/layers/attention.py:40 paged_attention"
    found = hotspot(
        [CALLER, frame(root, VLLM_SHELL, "wrapper"), site, "torch/_ops.py:7 __call__"], call_site=site
    )
    entry = reuse(root)
    logged = "[aklr plugin] pid=7 framework=vllm target={} route=api._paged_attention result=fallback reason=out_of_contract"
    targets = "vllm.layers.attention.other,vllm.layers.attention.paged_attention"
    entry["declined_by"] = {
        "file": route,
        "line": 6,
        "source": "if window != (-1, -1):",
        "trace": logged.format(targets),
    }
    assert section_of(root, found, entry)[0] == "Ready to start"
    entry["declined_by"]["trace"] = logged.format("vllm.layers.attention.other").replace("other", "third")
    assert section_of(root, found, entry)[0] == "Not settled"
    del entry["declined_by"]["trace"]
    assert section_of(root, found, entry)[0] == "Held"


@pytest.mark.parametrize(
    "engine",
    ["sglang/srt/layers/attention.py:40 paged_attention", "vllm/layers/attention.py:40 paged_attention"],
)
@pytest.mark.parametrize(
    "passes_on",
    [
        "torch/utils/_contextlib.py:120 decorate_context",
        "/opt/venv/lib/python3.12/site-packages/torch/utils/_contextlib.py:120 decorate_context",
        "/usr/lib/python3.12/site-packages/torch/nn/modules/module.py:1775 _call_impl",
        "/usr/lib/python3.12/contextlib.py:81 inner",
        "functools.py:981 __call__",
        "sglang/srt/plugins/hook_registry.py:386 wrapper",
        "<built-in method apply of type object>",
        "nn.Module: Attention_0",
        "aklr/plugins/sglang/hook.py:1 around",
        "aklr/core/runtime/_vllm_hook_registry.py:1 wrapper",
    ],
)
def test_a_frame_that_only_passes_the_call_on_shows_neither_caller_nor_launch(root, engine, passes_on):
    for stack in ([engine, passes_on], [passes_on, engine]):
        found = hotspot(stack, call_site=engine)
        assert opportunities.facts_of(found, opportunities.Checkout(root))["outcome"] == "not shown"
        assert section_of(root, found, reuse(root))[0] == "Not settled"
    assert not opportunities.gaps_of(
        hotspot([], call_site=engine),
        [opportunities.Frame(text) for text in (CALLER, passes_on, engine)],
        opportunities.Checkout(root),
    )[1:]


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"confidence": "hypothesis"}, "a hypothesis"),
        ({"max_gain": 0}, "nothing to gain"),
        ({"dtypes": ["bfloat16", "int32"]}, "shows a tensor of int32, and the call has none"),
        ({"shapes": ["q [24, 64]", "out [24, 64]", "bias [64]"]}, "shows 3 tensors and the call names 2"),
    ],
)
def test_a_diagnosis_that_does_not_carry_the_work_holds_it(root, changes, reason):
    section, text = section_of(root, hotspot(handed_back(root), **changes), reuse(root))
    assert section == "Held" and reason in text


@pytest.mark.parametrize(
    "dtypes", [["bfloat16 (on the wire)"], ["bf16 activations"], ["int32 (bfloat16 pairs)", "bfloat16"]]
)
def test_a_note_on_a_dtype_is_no_other_tensor(root, dtypes):
    entry = reuse(root)
    entry["seen_in"]["dtypes"] = "q, out: the call's arguments"
    assert section_of(root, hotspot(handed_back(root), dtypes=dtypes), entry)[0] == "Ready to start"


def test_an_incomplete_diagnosis_starts_no_work(root):
    files = [root.parent / name for name in ("hotspots.json", "opportunities.json")]
    section_of(root, hotspot(handed_back(root)), reuse(root))
    diagnosis = json.loads(files[0].read_text()) | {"complete": False, "missing": "the captures of rank 0"}
    write(root.parent, "hotspots.json", diagnosis)
    run = [sys.executable, INFERENCE / "opportunities.py", "report", *files, "--checkout", root]
    text = subprocess.run(run, check=True, capture_output=True, text=True).stdout
    assert "## Ready to start (0)" in text and text.count("not complete: the captures of rank 0") == 2


def test_a_dtype_that_no_file_has_yet_can_ask_for_a_kernel(root):
    entry = reuse(root) | {"answer": "kernel", "schema": None, "accepts": "the contract takes float16"}
    entry["call"]["dtypes"] = {"q": "float16", "out": "float16"}
    assert section_of(root, hotspot(handed_back(root), dtypes=["float16"]), entry)[0] == "Ready to start"


def test_a_wait_names_what_it_waits_for(root):
    entry = {"hotspot": "attention", "answer": "waiting", "why": "it is a wait"}
    assert section_of(root, hotspot(handed_back(root)), entry)[0] == "Not settled"
    entry["waits_for"] = "rank 3's prefill: the same call ends together on all ranks"
    assert section_of(root, hotspot(handed_back(root)), entry)[0] == "Served already, or a wait"


@pytest.mark.parametrize("where", ["/opt/venv/lib/site-packages/", "../AKLR/", "AKLR/", "…/", "aklr/", ""])
@pytest.mark.parametrize(
    "function", ["__call__", "Runnable.__call__", "__call__ (Runnable)", "__call__ <runnable>"]
)
def test_a_served_call_is_recognized_wherever_aklr_is_installed(root, where, function):
    line = frame(root, RUNNABLE, "__call__").split()[0]
    found = hotspot([CALLER, ENGINE, "<built-in method apply of type object>", f"{where}{line} {function}"])
    assert section_of(root, found)[0] == "Served already, or a wait"
    assert section_of(root, found, reuse(root))[0] == "Not settled"


def test_a_step_around_the_engine_is_no_interface_of_the_call(root):
    """A route with `around` calls the engine's function in any case: that it is on the stack says nothing."""
    site = "sglang/srt/layers/mix.py:9 mix"
    entry = reuse(root) | {"attach": "it is the engine's own function"}
    assert section_of(root, hotspot([CALLER, site], call_site=site), entry)[0] == "Ready to start"


def test_a_value_that_every_schema_has_is_not_left_empty(root):
    for group, name in (("axes", "rows"), ("attrs", "window_size"), ("dtypes", "q")):
        entry = reuse(root) | {"answer": "kernel", "schema": None, "accepts": "its ranges hold the sizes"}
        entry["call"][group][name] = None
        section, text = section_of(root, hotspot(handed_back(root)), entry)
        assert section == "Not settled" and f"{name} is null" in text


def test_a_size_that_does_not_matter_may_be_missing_in_a_file(root):
    works = {"axes": {"rows": ROWS}, "accuracy": "passed", "speedup": 1.383}
    axes = {"rows": {"type": "var"}, "head_dim": {"type": "const", "value": HEAD_DIM}}
    write(root, OPEN, schema([-1, -1], works, axes=axes))
    commit(root)
    assert section_of(root, hotspot(handed_back(root)), reuse(root))[0] == "Ready to start"


def test_the_measurements_of_a_shepherd_branch_take_the_place_of_the_committed_ones(root):
    write(root, OPEN, schema([-1, -1], {}))
    commit(root)
    assert section_of(root, hotspot(handed_back(root)), reuse(root))[0] == "Not settled"
    write(root, f"measured/schemas/{OPEN}", schema([-1, -1], {"accuracy": "passed", "speedup": 1.2}))
    commit(root)
    assert section_of(root, hotspot(handed_back(root)), reuse(root))[0] == "Ready to start"


@pytest.mark.parametrize(
    "between",
    [
        [],
        ["torch/nn/modules/module.py:1775 _call_impl"],
        ["<built-in method apply>"],
        ["/usr/lib/python3.12/contextlib.py:81 inner"],
        ["sglang/srt/plugins/hook_registry.py:386 wrapper"],
    ],
)
def test_a_function_that_only_wraps_an_aiter_call_is_no_place_to_attach(root, between):
    wrapper = "sglang/srt/layers/linear.py:9 gemm"
    found = hotspot([CALLER, wrapper, *between, "aiter/ops/gemm.py:88 gemm"], call_site=wrapper)
    entry = {
        "hotspot": "attention",
        "answer": "contract",
        "why": "no op of AKLR multiplies these",
        "looked_at": {CONTRACT: "attention, no product of two matrices"},
        "numerics": {"native": "sums in float32, rounds to bfloat16"},
    }
    section, text = section_of(root, found, entry)
    assert section == "Held" and "attach" in text
    entry["attach"] = "it also normalizes the product, which the op would fuse"
    assert section_of(root, found, entry)[0] == "Ready to start"
    assert section_of(root, found, entry | {"numerics": {}})[0] == "Held"
    for looked_at in ({}, None, {"other@1.0": "gone"}):
        assert section_of(root, found, entry | {"looked_at": looked_at})[0] == "Not settled"


def test_a_missing_contract_is_compared_with_those_that_the_call_met(root):
    entry = {
        "hotspot": "attention",
        "answer": "contract",
        "why": "the window",
        "looked_at": {"norm@1.0": "a norm"},
        "declined_by": reuse(root)["declined_by"],
        "numerics": {"native": "sums in float32"},
    }
    dispatched = [CALLER, frame(root, DISPATCHER, "dispatch"), f"<api:{CONTRACT}> paged_attention <api>"]
    met_by_stack = hotspot(
        [*dispatched, "sglang/a.py:3 other", "sglang/b.py:4 last"], call_site="sglang/a.py:3 other"
    )
    logged = OP_LINE + "reason=out_of_contract"
    declined = {"file": DISPATCHER, "line": 2, "source": "return None", "trace": logged}
    entry_there = entry | {"declined_by": declined}
    for found, given in ((hotspot(handed_back(root)), entry), (met_by_stack, entry_there)):
        section, text = section_of(root, found, given)
        assert section == "Not settled" and "looked_at" in text and CONTRACT in text
        both = given["looked_at"] | {CONTRACT: "it has no such window"}
        assert section_of(root, found, given | {"looked_at": both})[0] == "Ready to start"


def test_a_route_without_its_hook_on_the_stack_does_not_show_whether_aklr_was_asked(root):
    entry = reuse(root)
    owned = ENGINE.replace("paged_attention", "Attention.paged_attention")
    for site in (ENGINE, owned):
        section, text = section_of(root, hotspot([CALLER, site], call_site=site), entry)
        assert section == "Held" and "whether AKLR was asked" in text
    section, text = section_of(root, hotspot([CALLER, ENGINE]))
    assert section == "Not settled" and f"route {ROUTE}:4" in text


def test_a_diagnosis_alone_gives_a_report(root):
    """Nothing is filled in: what the stacks settle, and what is open for the rest."""
    kernel = "sglang/srt/layers/attention.py:90 other"
    served = hotspot([kernel, frame(root, RUNNABLE, "__call__")], id="served", call_site=kernel)
    write(root.parent, "hotspots.json", {"complete": True, "hotspots": [hotspot(handed_back(root)), served]})
    run = [sys.executable, INFERENCE / "opportunities.py"]
    files = [root.parent / "hotspots.json", "--checkout", root]
    text = subprocess.run([*run, "report", *files], check=True, capture_output=True, text=True).stdout
    open_, done = text.split("## Not settled (1)")[1].split("## Served already, or a wait (1)")
    assert f"AKLR stands around {ENGINE}" in open_ and "**served**" in done
    for shown in (
        "decode. 10.0% of the time, at most 5.0% to gain",
        f"shapes q [{ROWS}, {HEAD_DIM}]; dtypes bfloat16",
    ):
        assert shown in open_
    draft = subprocess.run([*run, "draft", *files], check=True, capture_output=True, text=True).stdout
    entries = json.loads(draft)["opportunities"]
    assert [entry["answer"] for entry in entries] == [None, "served"]

    write(root.parent, "opportunities.json", draft)
    assert subprocess.run([*run, "check", *files], capture_output=True).returncode == 2
    files.insert(1, root.parent / "opportunities.json")
    ran = subprocess.run([*run, "check", *files], check=True, capture_output=True, text=True)
    assert ran.stdout == "1 answers hold, 1 hotspots are open\n"
    for nothing in ({}, [], {"opportunities": ["attention"]}):
        write(root.parent, "opportunities.json", json.dumps(nothing))
        assert subprocess.run([*run, "check", *files], capture_output=True).returncode == 1
    wrong = copy.deepcopy(json.loads(draft))
    wrong["opportunities"][0] |= {"answer": "served", "why": "AKLR's hook is on the stack"}
    write(root.parent, "opportunities.json", wrong)
    ran = subprocess.run([*run, "check", *files], capture_output=True, text=True)
    assert ran.returncode == 1 and "attention: the stack shows no kernel of AKLR's" in ran.stderr


def test_every_kernel_of_this_checkout_is_found_by_its_own_point_alone():
    """The checkout's files with equal sizes: a Point of one is never taken for the other's configuration."""
    checkout = opportunities.Checkout(ROOT)
    differing = 0
    for schemas in checkout.schemas.values():
        names = {
            key
            for schema in schemas.values()
            for _, point in opportunities.points_of(schema)
            for key in point
        }
        by_sizes = {}
        for file, schema in schemas.items():
            for _, point in opportunities.points_of(schema)[:1]:
                sizes = str(sorted((key, value) for key, value in point.items() if key[0] == "axes"))
                by_sizes.setdefault(sizes, []).append((file, schema, point))
        for group in by_sizes.values():
            for file, schema, point in group:
                call = {**dict.fromkeys(names), **point}
                fits = opportunities.state_of(file, schema, call, checkout.any_size, checkout.bar)
                assert fits not in (None, "undecided"), file
                for other, theirs, their_point in group:
                    if their_point != point:
                        differing += 1
                        state = opportunities.state_of(other, theirs, call, checkout.any_size, checkout.bar)
                        assert state in (None, "undecided"), (file, other)
    assert differing


@pytest.mark.parametrize(
    "change, message",
    [
        ({"max_gain": 1.0}, "max_gain"),
        ({"share": True}, "time share"),
        ({"stack": []}, "stack"),
        ({"confidence": "likely"}, "confidence"),
        ({"dtypes": None}, "dtypes"),
        ({"shapes": [1]}, "shapes"),
    ],
)
def test_invalid_evidence_is_rejected_before_classification(tmp_path, change, message):
    row = hotspot([ENGINE]) | change
    write(tmp_path, "hotspots.json", {"complete": True, "hotspots": [row]})
    with pytest.raises(ValueError, match=message):
        opportunities.read_diagnosis(tmp_path / "hotspots.json")


def test_two_hotspots_cannot_share_an_answer_id(tmp_path):
    row = hotspot([ENGINE])
    write(tmp_path, "hotspots.json", {"complete": True, "hotspots": [row, row]})
    with pytest.raises(ValueError, match="duplicate hotspot id"):
        opportunities.read_diagnosis(tmp_path / "hotspots.json")


def test_an_incomplete_diagnosis_must_name_the_gap(tmp_path):
    write(tmp_path, "hotspots.json", {"complete": False, "hotspots": []})
    with pytest.raises(ValueError, match="missing"):
        opportunities.read_diagnosis(tmp_path / "hotspots.json")
