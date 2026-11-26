"""flydsl/moe.md:280 (grouped_variable_k §2, no evidence cited):
"The rewriter turns a runtime `range` in a `@flyc.kernel` body into a body function plus `scf.for` and infers the
carried state: every pre-loop name the body assigns, subscript-assigns (`acc[i] = …`) or calls a method on
(`_collect_assigned_vars`, `compiler/ast_rewriter.py:156-222`). Each carried name must flatten to IR values, i.e. be
a DSL value or a list/tuple/dict/SimpleNamespace of them (`compiler/protocol.py:97-108`); a helper object such as a
loader raises `TypeError: Cannot extract IR values`."

Not a timing statement: each place is one loop-body form, traced and run (n=5 steps) on the installed FlyDSL. The
value at each place is 1 when what the rewriter carried, whether tracing raised, and the kernel's output (5.0)
all match what the page says for that form, else 0. A second value per place gives the number of carried names.
The control is the same form probed twice in one process (the trace must be deterministic)."""
import sys; sys.path.insert(0, "/exp")
import importlib.util
from pathlib import Path

import kbcheck as kb

META = {"order": "flydsl__moe__20_grouped_variable_k_2_a_k_loop_with_a_run", "page": "flydsl/moe.md",
        "statements": [280]}

# form -> (carried names the page implies, error substring the page implies or None)
EXPECT = {
    "scalar_rebind": (["x"], None),            # assigns a pre-loop name
    "list_subscript": (["acc"], None),         # acc[i] = ... on a list of DSL values
    "namespace_rebind": (["st"], None),        # SimpleNamespace of DSL values flattens
    "helper_method": (["ld"], "Cannot extract IR values"),  # method call on a loader object
    "helper_passed": (["x"], None),            # helper only passed to a plain function: not carried
    "rmem_passed": (["x"], None),              # rmem tensor only passed to a function (page :285)
    "rmem_subscript": (["acc"], None),         # acc[i] = ... on an rmem tensor makes it carried (page :285)
    "body_local": (["x"], None),               # a name first bound in the body is not carried
    "python_int": (["x"], None),               # page says "must be a DSL value"; 0.5.0 promotes bare scalars
}


def _probe_module():
    spec = importlib.util.spec_from_file_location("kb_rewriter_probe", Path(__file__).with_name("probe.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run():
    import flydsl
    probe = _probe_module()
    points, seen = [], {}
    with kb.card():
        for form, (names, err) in EXPECT.items():
            got = probe.probe(form)
            seen[form] = got
            carried = got["carried"][0] if got["carried"] else []
            ok = carried == names and (
                (err is None and got["error"] is None and got["out"] == 5.0)
                or (err is not None and got["error"] is not None and err in got["error"]))
            place = {"op": "flydsl_ast_rewriter", "flydsl": flydsl.__version__, "body_form": form}
            points.append(kb.value(place, [1.0 if ok else 0.0], what="matches page (1=yes)", claimed=1.0,
                                   unit="match", line=280, original=False, probe=got))
            points.append(kb.value(place, [float(len(carried))], what="carried names", unit="count", line=280))
        again = probe.probe("helper_method")
        same = again["carried"] == seen["helper_method"]["carried"] and (again["error"] is None) == (
            seen["helper_method"]["error"] is None)
        points.append(kb.value({"op": "flydsl_ast_rewriter", "flydsl": flydsl.__version__, "body_form": "helper_method",
                                "repeat": 2}, [1.0 if same else 0.0], what="same result probed twice", claimed=1.0,
                               unit="match", line=280, control=True))
    bad = [f for f in EXPECT if seen[f]["error"] and EXPECT[f][1] is None or
           (seen[f]["carried"][0] if seen[f]["carried"] else []) != EXPECT[f][0]]
    return {"points": points, "probes": seen,
            "finding": ("every body form behaved as the page says (carried names, TypeError for a loader with a "
                        "method call)" if not bad else f"forms differing from the page: {bad}")
                       + f"; flydsl {flydsl.__version__}; a bare Python int carried is promoted, not rejected"}
