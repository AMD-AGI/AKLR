"""flydsl/debug-flydsl-kernel.md, section "Loop-carried state typing", line 351 (evidence E7):

  "Through `init=` a slot can carry any value of one MLIR type, a raw `ir.Value` included. The inferred forms (a
   plain `range` loop, a runtime `if`, `while`) carry only `fx` numerics, `Vector` and raw scalar or `index` values
   such as an `ArithValue`; any other raw `ir.Value`, such as a buffer resource or a raw vector, raises
   `TypeError: as_dsl_value cannot wrap ir.Value ...` at trace time, so carry it through `init=` (field, E7).
   The inferred forms also carry a name bound to a `list`, `tuple`, `dict` or `SimpleNamespace` of such values,
   nested, as one `iter_arg` per leaf, and rebuild it after the region; a bare Python initial value is promoted
   (`0` to `fx.Int32`, `0.0` to `fx.Float32`). A body that changes a leaf's type, a sequence's length or a dict's
   keys raises `TypeError: ... does not match the region entry`. `init=` does not unpack containers: pass one
   value per slot."

  E7: [2026-11, gfx950, FlyDSL 0.3.2, N=1 per form and value, outputs read back] raw vector<4xf32> and
      !llvm.ptr<8> buffer resource: correct through init=, TypeError in plain range, runtime if and while;
      raw ArithValue (i32, f32): correct in all four forms.

A compiler fact, not a timing. Every probe kernel (kernels.py, beside this file) carries one value through one
region form; x = arange(16), y = 100 + arange(16), n = 3 (a runtime Int32), the value starts at 2*x[1] and each
iteration (or the taken branch) adds x[1]: a carried value reads 5 after the loops and 3 after the `if`, one
not carried reads 2. The buffer resource starts on x and is rebound to y: carried reads y[1] = 101. Each case is
two kb.value points: the output (claimed = the value a correct carry gives; -1 when it raised) and whether it
raised the statement's TypeError (1/0; claimed 1 where the statement says it raises, 0 where it says it works).
No timing, so no ruler control.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import flydsl.compiler as flyc  # noqa: E402
import flydsl.expr as fx  # noqa: E402
from flydsl.expr.typing import Int32  # noqa: E402
import kernels as K  # noqa: E402

META = {"order": "flydsl__debug-flydsl-kernel__22_loop_carried_state_typing", "page": "flydsl/debug-flydsl-kernel.md",
        "statements": [351]}

WRAP = "as_dsl_value cannot wrap ir.Value"
MISMATCH = "does not match the region entry"
FORMS = ("init", "range", "if", "while")
# value -> (what it is, does the statement say the inferred forms raise on it)
VALUES = {
    "rawvec": ("raw vector<4xf32> (arith.AddFOp result)", True),
    "rsrc": ("buffer resource !llvm.ptr<8>", True),
    "fxvec": ("fx Vector<4xf32>", False),
    "arith_f32": ("ArithValue f32", False),
    "arith_i32": ("ArithValue i32", False),
    "opres_f32": ("raw f32 OpResult (not ArithValue)", False),
    "index": ("raw index OpResult", False),
}


def _launcher(kernel):
    @flyc.jit
    def launch(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32, stream: fx.Stream):
        kernel(x_ptr, y_ptr, o_ptr, n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)
    return launch


def _try(kernel, n=3):
    x = torch.arange(16, dtype=torch.float32, device="cuda")
    y = x + 100.0
    o = torch.full((16,), -1.0, dtype=torch.float32, device="cuda")
    try:
        _launcher(kernel)(x, y, o, n, torch.cuda.current_stream())
        torch.cuda.synchronize()
        return o[:4].tolist(), None
    except Exception as e:  # noqa: BLE001 - the error is the reading
        return None, f"{type(e).__name__}: {e}"


def run():
    kb.take_gpu()
    points, errors, facts = [], {}, []

    def v(place, what, x, claimed, unit):
        points.append(kb.value({"op": "flydsl_loop_carry", **place}, [float(x)], what=what, claimed=claimed,
                               unit=unit, line=351, original=True, tolerance_pct=0.1))

    for vn, (desc, raises_inferred) in VALUES.items():
        for form in FORMS:
            name = f"k_{vn}_{form}"
            out, err = _try(getattr(K, name))
            errors[name] = (err or "")[:400]
            want = 101.0 if vn == "rsrc" else (3.0 if form == "if" else 5.0)
            got = -1.0 if out is None else out[1 if vn in ("rawvec", "fxvec") else 0]
            claim_raise = raises_inferred and form != "init"
            raised = bool(err) and err.startswith("TypeError") and WRAP in err
            place = {"value": desc, "form": form}
            v(place, f"output (carried: {want:g}, not carried: {1 if vn == 'rsrc' else 2})", got,
              None if claim_raise else want, "value")
            v(place, "raises TypeError as_dsl_value cannot wrap (1=yes)", raised, 1.0 if claim_raise else None, "fact")
            if vn not in ("rawvec", "fxvec", "rsrc") and out is not None:
                v(place, "an fx Numeric after the region (1=yes, 0=still raw)", out[1], None, "fact")
            facts.append(f"{vn}/{form}: {'raised ' + err[:60] if err else got}"
                         + (f" (fx Numeric after: {out[1]:g})" if out is not None and vn not in ("rawvec", "fxvec", "rsrc") else ""))
            print(f"--- {name}: out={out} err={err and err[:200]}")

    def case(name, place, expect_out=None, expect_err=None, idx=0):
        out, err = _try(getattr(K, name))
        errors[name] = (err or "")[:400]
        print(f"--- {name}: out={out} err={err and err[:300]}")
        if expect_out is not None:
            got = -1.0 if out is None else out[idx]
            v(place, f"output[{idx}] (expect {expect_out:g})", got, expect_out, "value")
            facts.append(f"{name}[{idx}]: {got}")
        if expect_err is not None:
            raised = bool(err) and err.startswith("TypeError") and expect_err in err
            v(place, f"raises TypeError '{expect_err}' (1=yes)", raised, 1.0, "fact")
            facts.append(f"{name}: {err[:80] if err else 'no error'}")
        return out, err

    out, err = _try(K.k_rawop_on_carried_range)
    errors["k_rawop_on_carried_range"] = (err or "")[:400]
    print(f"--- k_rawop_on_carried_range: out={out} err={err and err[:300]}")
    v({"value": "ArithValue f32, raw arith.AddFOp on it in the body", "form": "range"},
      "raises at trace time (1=yes)", bool(err), None, "fact")
    facts.append(f"raw op on carried ArithValue in range body: {err[:80] if err else out}")

    nested = "dict{p: (Float32, SimpleNamespace(q=Float32)), l: [Float32]}"
    for form, want in (("range", (4.0, 5.0, 6.0)), ("if", (2.0, 3.0, 4.0)), ("while", (4.0, 5.0, 6.0))):
        for idx in range(3):
            if idx == 0:
                out, _ = case(f"k_cont_{form}", {"value": nested, "form": form}, want[0], idx=0)
            else:
                got = -1.0 if out is None else out[idx]
                v({"value": nested, "form": form}, f"output[{idx}] (expect {want[idx]:g})", got, want[idx], "value")
    out, _ = case("k_promote_int", {"value": "bare 0, += fx.Int32(2)", "form": "range"}, 6.0)
    v({"value": "bare 0, += fx.Int32(2)", "form": "range"}, "result is fx.Int32 after loop (1=yes)",
      -1.0 if out is None else out[1], 1.0, "fact")
    out, _ = case("k_promote_float", {"value": "bare 0.0, += fx.Float32", "form": "range"}, 3.0)
    v({"value": "bare 0.0, += fx.Float32", "form": "range"}, "result is fx.Float32 after loop (1=yes)",
      -1.0 if out is None else out[1], 1.0, "fact")
    case("k_bad_type", {"value": "acc = 0 reassigned to Float32", "form": "range"}, expect_err=MISMATCH)
    case("k_bad_len", {"value": "list length 1 -> 2", "form": "range"}, expect_err=MISMATCH)
    case("k_bad_keys", {"value": "dict keys {a} -> {b}", "form": "range"}, expect_err=MISMATCH)
    out, err = _try(K.k_init_container)
    errors["k_init_container"] = (err or "")[:400]
    print(f"--- k_init_container: out={out} err={err and err[:300]}")
    v({"value": "list of 2 Float32 in one init= slot", "form": "init"}, "raises at trace time (1=yes)", bool(err),
      1.0, "fact")
    facts.append(f"init=[list]: {err[:80] if err else 'no error'}")
    out, err = _try(K.k_rawvec_in_list_range)
    errors["k_rawvec_in_list_range"] = (err or "")[:400]
    print(f"--- k_rawvec_in_list_range: out={out} err={err and err[:300]}")
    v({"value": "[raw vector<4xf32>] (list leaf)", "form": "range"}, "raises TypeError as_dsl_value cannot wrap (1=yes)",
      bool(err) and WRAP in err, None, "fact")
    facts.append(f"[rawvec]/range: {err[:80] if err else out}")
    return {"points": points, "finding": "; ".join(facts), "errors": errors}


if __name__ == "__main__":
    import json
    print(json.dumps(run()["finding"], indent=1))
