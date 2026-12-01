"""flydsl/kernels/flydsl_knob_space.md, section "bf16/fp16 HGEMM: flydsl_hgemm", unmarked statements (no evidence ids):

  43 `b_to_lds` default False: "B through LDS; False loads B straight into registers and allows only 2 stages
     (kernels/splitk_hgemm.py:949). The catalog always sets True."
  55 "Fixed by the kernel: bf16 or fp16 in, the same dtype out; the 16x16x32 MFMA; at most 16 waves per workgroup"
  66 "tile_m*tile_k, tile_n*tile_k and tile_m*tile_n are multiples of 8 x the workgroup's thread count"
  70 "A 256x256 tile needs tile_k 64, split_k 1 and 2 stages (splitk_hgemm.py:115-116)"

The page cites aiter dbd8bf5. Its splitk_hgemm.py is carried verbatim by the delivered kernel
aiter/gemm/impls/flydsl/gemm_n3584_k512/243648f4674e3d98 and copied to hgemm/ (byte-identical). Its
gemm_kernels.py (flydsl_hgemm, the catalog, selection_filter) is in no repository on this machine (the installed
aiter has a different flydsl_hgemm API with no b_to_lds), so the probes call the builder directly.

Part 1, legality probes (values, unit "as_page": 1 = the launch did what the page says, i.e. raised AssertionError where
the page forbids the config, or ran with output matching an fp64 matmul to >= 30 dB SNR where it allows it; 0 otherwise). Part 2, the decision line 43 informs: B through LDS or straight into registers, at the
same tile and 2 stages, timed on AKLR's ruler. The delivered gemm_n3584_k512 kernel itself uses B_TO_LDS=False at
m <= 64 and True at m = 128, against the page's "the catalog always sets True".
"""
import math
import os
import sys
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__kernels__flydsl_knob_space__01_bf16_fp16_hgemm_flydsl_hgemm_aiter_ops_f",
        "page": "flydsl/kernels/flydsl_knob_space.md", "statements": [43, 55, 66, 70]}
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n3584_k512/243648f4674e3d98.json"
MIN_SNR = 30.0

def cfg(tm, tn, tk, wm, wn, wk=1, stages=2, split=1, blds=False):
    return dict(TILE_M=tm, TILE_N=tn, TILE_K=tk, BLOCK_M_WARPS=wm, BLOCK_N_WARPS=wn, BLOCK_K_WARPS=wk,
                STAGES=stages, SPLIT_K=split, B_TO_LDS=blds)

# (line, what, m, n, k, dtype, config, raises expected)
PROBES = [
    (43, "B_TO_LDS=False, 3 stages", 64, 512, 512, "bf16", cfg(64, 64, 64, 2, 2, stages=3), 1),
    (43, "B_TO_LDS=True, 3 stages", 64, 512, 512, "bf16", cfg(64, 64, 64, 2, 2, stages=3, blds=True), 0),
    (43, "B_TO_LDS=False, 2 stages", 64, 512, 512, "bf16", cfg(64, 64, 64, 2, 2, stages=2), 0),
    (55, "fp16 in, fp16 out", 64, 512, 512, "fp16", cfg(64, 64, 64, 2, 2), 0),
    (55, "16 waves 4x4x1, tile 128x128x64", 128, 512, 512, "bf16", cfg(128, 128, 64, 4, 4), 0),
    (55, "17 waves 17x1x1", 272, 512, 512, "bf16", cfg(272, 64, 64, 17, 1), 1),
    (55, "32 waves 4x4x2, tile 128x128x64", 128, 512, 512, "bf16", cfg(128, 128, 64, 4, 4, wk=2), 1),
    (66, "16 waves, tile 64x64x64: 4096 elems < 8*1024 threads", 64, 512, 512, "bf16", cfg(64, 64, 64, 4, 4), 1),
    (66, "4 waves, tile 16x64x64: m*n 1024 < 8*256", 16, 512, 512, "bf16", cfg(16, 64, 64, 1, 4), 1),
    (66, "4 waves, tile 32x64x64: m*n 2048 = 8*256", 32, 512, 512, "bf16", cfg(32, 64, 64, 1, 4), 0),
    (70, "256x256x64, 2 stages, split 1", 256, 512, 512, "bf16", cfg(256, 256, 64, 2, 4, blds=True), 0),
    (70, "256x256x128, 2 stages", 256, 512, 512, "bf16", cfg(256, 256, 128, 2, 4, blds=True), 1),
    (70, "256x256x64, 3 stages", 256, 512, 512, "bf16", cfg(256, 256, 64, 2, 4, stages=3, blds=True), 1),
    (70, "256x256x64, split 2", 256, 512, 1024, "bf16", cfg(256, 256, 64, 2, 4, split=2, blds=True), 1),
]

SMALL = (32, 32, 256, 1, 2)       # the delivered gemm_n3584_k512 config at m <= 64
MID = (32, 64, 128, 1, 4)         # its config at m = 128 (there with 3 stages and B_TO_LDS=True)
BIG = (128, 128, 64, 2, 2)        # flydsl_hgemm's default tile
# (n, k, m, tile, original)
PLACES = [
    (3584, 512, 32, SMALL, True), (3584, 512, 64, SMALL, True), (3584, 512, 128, MID, False),
    (4096, 4096, 32, SMALL, False), (4096, 4096, 2048, BIG, False), (8192, 8192, 64, SMALL, False),
]


def probe(hg, m, n, k, dtype, c):
    import torch
    dt = torch.bfloat16 if dtype == "bf16" else torch.float16
    g = torch.Generator(device="cuda").manual_seed(m + n + k)
    a = torch.randn(m, k, generator=g, device="cuda").to(dt)
    b = torch.randn(n, k, generator=g, device="cuda").to(dt)
    out = torch.zeros(m, n, device="cuda", dtype=dt)
    try:
        with kb.card():
            hg.launch(a, b, out, c)
            torch.cuda.synchronize()
    except AssertionError:
        return 1, None
    ref = a.double() @ b.double().t()
    noise = float(((out.double() - ref) ** 2).sum())
    snr = math.inf if noise == 0 else 10 * math.log10(float((ref ** 2).sum()) / noise)
    return 0, snr


def run():
    hg = kb.load_dir(os.path.join(HERE, "hgemm"))
    points, notes = [], []
    for line, what, m, n, k, dtype, c, expect in PROBES:
        raised, snr = probe(hg, m, n, k, dtype, c)
        if raised == 0 and not snr >= MIN_SNR:
            raised = -1   # ran but wrong
        notes.append(f"{what}: raised={raised} snr={snr}")
        points.append(kb.value({"op": "gemm", "probe": what, "m": m, "n": n, "k": k, "dtype": dtype},
                               [1 if raised == expect else 0],
                               what=f"outcome as the page says ({what}: {'raises' if expect else 'runs'})",
                               claimed=1, unit="as_page", tolerance_pct=0.0, line=line, snr_db=snr,
                               raised=raised, expected_raise=expect))
    for n, k, m, (tm, tn, tk, wm, wn), original in PLACES:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        regs = hg.make(**cfg(tm, tn, tk, wm, wn, blds=False))
        lds = hg.make(**cfg(tm, tn, tk, wm, wn, blds=True))
        ok = True
        for label, r in (("regs", regs), ("lds", lds)):
            acc = kb.accuracy(task, r, case)["out"]
            notes.append(f"n={n} k={k} m={m} {label} snr={acc.get('snr_db')}")
            ok = ok and acc.get("snr_db", 0) >= MIN_SNR
        if not ok:
            continue
        times = kb.time_kernels(task, case, {"regs": regs, "lds": lds, "regs2": regs})
        place = {"op": "gemm", "n": n, "k": k, "m": m, "tile": f"{tm}x{tn}x{tk} w{wm}x{wn}x1 2 stages"}
        points.append(kb.point(place, times["regs"], times["lds"],
                               labels=("B straight to registers (B_TO_LDS=False)", "B through LDS (B_TO_LDS=True)"),
                               claim=None, original=original, line=43))
        if (n, k, m) == (3584, 512, 64):
            points.append(kb.point(place, times["regs"], times["regs2"],
                                   labels=("B to registers", "B to registers, again"), control=True, line=43))
    return {"points": points, "finding": "; ".join(notes)}
