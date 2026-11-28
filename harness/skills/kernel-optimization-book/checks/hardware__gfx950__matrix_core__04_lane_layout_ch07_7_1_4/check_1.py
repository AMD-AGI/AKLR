"""matrix_core.md, section "Lane layout (ch07 §7.1.4)", line 119 (unmarked, no evidence id):

  "- **F8F6F4** (§7.1.5.1 tables). FP4 and FP6 follow the formula: in 16x16x128, lane group l/16 holds
  k = 32·(l/16) … +31. The FP8 tables do not: in 16x16x128, lanes 0–15 hold "k=0-15" in v0–v3 and "k=64-79" in
  v4–v7; in 32x32x64, lanes 0–31 hold k = 0–15 and 32–47. Check PDF pages 59–60 before you build FP8 fragments
  from either source."

A layout is not a time: this check reads it from the hardware. k is only observable where two operands of
different layouts meet, so two probes, on v_mfma_scale_f32_16x16x128_f8f6f4 and _32x32x64_f8f6f4:
  scale probe:   the scale of A's lane group s multiplies A's k block s (32 k each); A item q of lane group g one-hot,
                 B all 1.0, scale_a = 2^s in lane group s: D = 2^(k block of that item). Run for A in FP8, FP6, FP4.
  pairing probe: B in FP4 laid out by the formula, with B[k][j] = bit j of k: D spells the k an A item meets.
                 Run for A in FP8, FP6, FP4 (FP4 x FP4 is the self-consistency control).
The values reported are counts of A items (of 2048 at 16x16x128, 2048 at 32x32x64 since 64 lanes x 32 items) whose
k (pairing) or k block (scale) agrees with the formula k = 32·(l/MN) + q and with the FP8 table of the PDF
(16x16x128: lane group g, item q -> k = 16g + q for q < 16, 64 + 16g + (q-16) for q >= 16; 32x32x64: 16g + q,
32 + 16g + (q-16)). No timing: the readings are exact integers and repeat in every run.
"""
import ctypes
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402  (import before torch: it registers AKLR's tracer)
import torch  # noqa: E402

META = {"order": "hardware__gfx950__matrix_core__04_lane_layout_ch07_7_1_4", "page": "hardware/gfx950/matrix_core.md",
        "statements": [119]}
HERE = os.path.dirname(os.path.abspath(__file__))
FORMATS = {0: "fp8", 2: "fp6", 4: "fp4"}


def build():
    out = os.path.join(tempfile.mkdtemp(prefix="kbcheck_lane_"), "probe.so")
    subprocess.run(["hipcc", "--offload-arch=gfx950", "-O2", "-shared", "-fPIC", os.path.join(HERE, "probe.hip"),
                    "-o", out], check=True)
    return ctypes.CDLL(out)


def dmat(o, mn):
    """[blocks, 64 lanes, 16 regs] -> D[block, i, j] by the output layout of §7.1.4.2 (checked in the docstring
    of the page's table: 16x16: i = 4(l/16) + r; 32x32: i = 8(r/4) + 4(l/32) + r%4; j = l % MN)."""
    d = torch.full((o.shape[0], mn, mn), float("nan"))
    for l in range(64):
        for r in range(4 if mn == 16 else 16):
            i = 4 * (l // 16) + r if mn == 16 else 8 * (r // 4) + 4 * (l // 32) + r % 4
            d[:, i, l % mn] = o[:, l, r]
    return d


def formula_k(mn, g, q):
    return 32 * g + q


def table_k(mn, g, q):  # the PDF's FP8 tables as the page quotes them
    groups = 64 // mn
    return 16 * g + q if q < 16 else 16 * groups + 16 * g + (q - 16)


def run():
    lib = build()
    points, lines = [], []
    for mn in (16, 32):
        blocks, bits = (128, 7) if mn == 16 else (64, 6)
        for scale in (1, 0):
            for fa, name in FORMATS.items():
                out = torch.zeros(blocks * 64 * 16, dtype=torch.float32, device="cuda")
                torch.cuda.synchronize()
                assert lib.launch(mn, scale, fa, ctypes.c_void_p(out.data_ptr())) == 0
                d = dmat(out.view(blocks, 64, 16).cpu(), mn)
                n_formula = n_table = n_bad = 0
                seen = {}
                for w in range(blocks):
                    g, q = w // 32, w % 32
                    for i in range(mn):
                        row = d[w, i]
                        if scale:
                            vals = set(round(v, 4) for v in row.tolist())
                            if len(vals) != 1:
                                n_bad += 1
                                continue
                            got = round(torch.log2(row[0]).item())       # k block
                            n_formula += got == formula_k(mn, g, q) // 32
                            n_table += got == table_k(mn, g, q) // 32
                        else:
                            if abs(row[bits].item() - 1.0) > 1e-6 or any(
                                    abs(row[j].item() - round(row[j].item())) > 1e-6 for j in range(bits)):
                                n_bad += 1
                                continue
                            got = sum(int(round(row[j].item())) << j for j in range(bits))
                            n_formula += got == formula_k(mn, g, q)
                            n_table += got == table_k(mn, g, q)
                        if i == 0 and q in (0, 15, 16, 31):
                            seen[(g, q)] = got
                probe = "scale block" if scale else "k met in fp4 B"
                total = blocks * mn
                place = {"op": "mfma_f8f6f4", "atom": f"{mn}x{mn}x{128 if mn == 16 else 64}", "a_format": name,
                         "probe": probe}
                lines.append(f"{place['atom']} A={name} {probe}: formula {n_formula}/{total}, fp8 table "
                             f"{n_table}/{total}, unreadable {n_bad}; (g,q)->{seen}")
                claim_formula = name != "fp8"   # the page: FP4 and FP6 follow the formula, FP8 the tables
                key = (lambda k: k // 32) if scale else (lambda k: k)
                said = [table_k, formula_k][claim_formula]   # the layout the page gives this format
                exp_f = sum(key(said(mn, w // 32, w % 32)) == key(formula_k(mn, w // 32, w % 32))
                            for w in range(blocks)) * mn
                exp_t = sum(key(said(mn, w // 32, w % 32)) == key(table_k(mn, w // 32, w % 32))
                            for w in range(blocks)) * mn
                points.append(kb.value(place, [float(n_formula)], what="A items whose k agrees with the formula "
                                       "k = 32*(l/MN) + item", claimed=float(exp_f), unit="items",
                                       tolerance_pct=0.0, line=119, original=True))
                points.append(kb.value(place, [float(n_table)], what="A items whose k agrees with the PDF FP8 "
                                       "table (16g+q, then 16*groups+16g+q-16)", claimed=float(exp_t),
                                       unit="items", tolerance_pct=0.0, line=119, original=True))
                points.append(kb.value(place, [float(n_bad)], what="A items whose D row could not be read",
                                       claimed=None, unit="items", line=119, original=True))
    # control: the FP4 x FP4 pairing probe reads every item at the formula's k (both operands in one layout)
    for line in lines:
        print(line)
    return {"points": points, "lines": lines,
            "finding": " | ".join(lines)}
