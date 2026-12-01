"""moe/grouped_lowprec.md section 2 "The scale preshuffle is a per-call helper kernel", line 58 (evidence E2, E3, E32).

  58: "E8M0 repack (MXFP8) is dispatch- and latency-bound. ... Only cutting the workgroup count paid: one workgroup
       taking two 64-row slabs halved the A-side workgroups, +1.04% on the scored total ...; a palindrome probe of
       the pairing alone read within its 1.3% same-arm spread. More threads per workgroup (256 -> 512, same
       workgroup count) read 7-28% slower on that build ...; an MXFP4 repack with no LDS barrier was not slower at
       512 threads; dword -> dwordx4 reads were net zero. The binding budget is LDS per resident workgroup
       (160 KB / 8 = 20 KB at eight per CU), not the 160 KB total: pair slabs only while eight still fit."

Turbo's MXFP8 grouped GEMM and its preshuffle kern_0 (E2, E3) and the MXFP4 one (E32) are not on this machine.
repack.hip is a minimal LDS-staged E8M0 repack of the same kind: [M][K/32] scale bytes in, per 64-row slab a
dword-granular transpose out (4 scales of one row per dword, rows contiguous per k-group), SLABS slabs per
workgroup staged in LDS (row pitch K/32/4 + 1 dwords), one barrier, coalesced writes. The general relations of the
statement are measured on it: slabs per workgroup 1 / 2 / 4 (workgroup count halved / quartered), 256 vs 512
threads at the same workgroup count, dwordx4 vs dword reads. Axes: M (slabs = M/64 against 256 CUs x 8 resident)
and K/32 (LDS per slab: 6.4 KB at K/32 = 96, 12.5 KB at 192, against the 20 KB per workgroup that keeps 8 per CU).
Ruler: kbcheck graph timer, cache flushed before each call, the repack alone (not its share of a GEMM call).
Every arm's output is checked bit-exact against torch's transpose before timing.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb
import torch

from hipmod import Module

META = {"order": "moe__grouped_lowprec__02_2_the_scale_preshuffle_is_a_per_call_hel", "page": "moe/grouped_lowprec.md",
        "statements": [58]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
PLACES = [(16384, 96), (131072, 96), (524288, 96), (16384, 192), (131072, 192), (524288, 192)]
ARMS = {"1 slab/WG, 256 thr": (1, 256, 0), "2 slabs/WG, 256 thr": (2, 256, 0), "4 slabs/WG, 256 thr": (4, 256, 0),
        "1 slab/WG, 512 thr": (1, 512, 0), "1 slab/WG, 256 thr, dwordx4 reads": (1, 256, 1)}
REF = "1 slab/WG, 256 thr"


def lds_kb(ksb, slabs):
    return slabs * 64 * (ksb // 4 + 1) * 4 / 1024


def run():
    torch.manual_seed(0)
    mods, timed, keep = {}, {}, []
    for m, ksb in PLACES:
        kd = ksb // 4
        src = torch.randint(-2**31, 2**31 - 1, (m, kd), dtype=torch.int32, device="cuda")
        ref = src.view(m // 64, 64, kd).transpose(1, 2).contiguous().view(-1)
        keep.append(src)
        for name, (slabs, blk, r4) in ARMS.items():
            key = (ksb, slabs, blk, r4)
            if key not in mods:
                mods[key] = Module(HERE / "repack.hip", (f"KSB={ksb}", f"SLABS={slabs}", f"BLK={blk}", f"READ4={r4}"))
            dst = torch.empty_like(src)
            keep.append(dst)
            launch = mods[key].launcher("repack", m // 64 // slabs, blk, src, dst)
            dst.fill_(0)
            launch()
            torch.cuda.synchronize()
            if not torch.equal(dst.view(-1), ref):
                raise RuntimeError(f"M={m} K/32={ksb} {name}: wrong output")
            timed[f"M{m} ks{ksb} {name}"] = launch
        del ref
    timed[f"M131072 ks96 {REF} (again)"] = timed[f"M131072 ks96 {REF}"]
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    t = kb.time_arms(task, timed, rounds=16)
    points = []
    for m, ksb in PLACES:
        base = {"op": "e8m0_scale_repack_probe", "m": m, "k": ksb * 32, "slabs": m // 64}
        orig = (m == 131072 and ksb == 96)
        r = t[f"M{m} ks{ksb} {REF}"]
        for name, claim in (("2 slabs/WG, 256 thr", "a" if lds_kb(ksb, 2) <= 20 else None),
                            ("4 slabs/WG, 256 thr", "a" if lds_kb(ksb, 4) <= 20 else None)):
            slabs = ARMS[name][0]
            place = dict(base, workgroups_ref=m // 64, workgroups_arm=m // 64 // slabs,
                         lds_kb_per_wg=round(lds_kb(ksb, slabs), 1), compare="slabs_per_workgroup")
            points.append(kb.point(place, t[f"M{m} ks{ksb} {name}"], r, labels=(name, REF), claim=claim,
                                   original=orig and slabs == 2, line=58))
        points.append(kb.point(dict(base, compare="threads_per_workgroup"), r, t[f"M{m} ks{ksb} 1 slab/WG, 512 thr"],
                               labels=(REF, "1 slab/WG, 512 thr"), claim="a", original=orig, line=58))
        points.append(kb.point(dict(base, compare="read_width"), t[f"M{m} ks{ksb} 1 slab/WG, 256 thr, dwordx4 reads"], r,
                               labels=("1 slab/WG, 256 thr, dwordx4 reads", REF + ", dword reads"), claim="tie",
                               original=orig, line=58))
        nbytes = 2 * m * ksb
        points.append(kb.value(dict(base, compare="effective_bandwidth"), [nbytes / us / 1e6 for us in r],
                               what=f"effective TB/s of {REF} (2*M*K/32 bytes over its time)", unit="TB/s", line=58))
    points.append(kb.point({"op": "e8m0_scale_repack_probe", "m": 131072, "k": 3072, "slabs": 2048,
                            "compare": "control"}, t[f"M131072 ks96 {REF}"], t[f"M131072 ks96 {REF} (again)"],
                           labels=(REF, REF + " again"), control=True, line=58))
    med = {k: sorted(v)[len(v) // 2] for k, v in t.items()}
    return {"points": points, "finding": "median us: " + ", ".join(f"{k}={v:.2f}" for k, v in med.items())}
