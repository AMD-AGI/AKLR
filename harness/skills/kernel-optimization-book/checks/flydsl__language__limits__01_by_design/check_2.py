"""flydsl/language/limits.md, section "By design", line 76 (evidence E15, E24):
"`waves_per_eu` can split the register file between arch VGPRs and AGPRs. At `rocdl.waves_per_eu` 4 a lane gets
512 / 4 = 128 registers; with no AGPR budget the allocator gave a kernel that needed 128 arch VGPRs 64 arch and 64
AGPRs and spilled [...] With "llvm.passthrough": [["amdgpu-agpr-alloc", "0"]] beside it the same kernel compiled to
128 arch VGPRs and no spill (E15). The split needs something that stops LLVM inferring no AGPR use: MFMA alone did
not, an empty rocdl.asyncmark / wait_asyncmark pair did, and a VALU-only kernel so split ran 1.46x as long as with
amdgpu-agpr-alloc 0 (E24)."

Arms (valu_split/kern.py, a VALU-only kernel keeping NV f32x4 values live through 48 rounds of mul/add):
  "VALU, asyncmark pair, AGPR split allowed"  vs  "VALU, asyncmark pair + amdgpu-agpr-alloc 0".
Also "VALU, no asyncmark" (plain waves_per_eu) is compiled and its register numbers recorded. Places along the
axes register demand (NV 12, 20, 24, 48) and waves_per_eu (4, 2). ISA numbers from the compile's own dump.
"""
import os, sys, glob, re, tempfile
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "valu_split"))
META = {"order": "flydsl__language__limits__01_by_design", "page": "flydsl/language/limits.md", "statements": [76]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
PLACES = [(18, 4), (12, 4), (6, 8), (40, 2), (20, 4), (24, 4), (48, 2)]   # (NV live f32x4 values, waves_per_eu)
ORIGINAL = (18, 4)   # E24's kernel had 64 arch VGPRs + 36/54 AGPRs at waves_per_eu 4: a demand just under 128
LABELS = {"mark": "VALU, asyncmark pair, AGPR split allowed", "mark_agpr0": "VALU, asyncmark pair + amdgpu-agpr-alloc 0",
          "plain": "VALU, no asyncmark, waves_per_eu only"}


def isa_numbers(folder):
    text = "\n".join(Path(p).read_text() for p in glob.glob(f"{folder}/*/*_final_isa.s"))
    get = lambda key: int(re.search(rf"\.{key}:\s+(\d+)", text).group(1))
    acc = int(re.search(r"\.amdhsa_accum_offset (\d+)", text).group(1))
    return {"vgpr_count": get("vgpr_count"), "agpr_count": get("agpr_count"), "spills": get("vgpr_spill_count"),
            "scratch": get("private_segment_fixed_size"), "accum_offset": acc}


def reference(a, nv):
    """The kernel's arithmetic in torch, same order of operations (no contraction in either)."""
    import torch
    x = a.view(-1, nv, 4)
    vals = [x[:, j] for j in range(nv)]
    for _ in range(48):
        vals = [vals[j] * 0.5 + vals[(j + 1) % nv] * vals[(j + 5) % nv] * 0.25 for j in range(nv)]
    acc = vals[0]
    for j in range(1, nv):
        acc = acc + vals[j]
    return acc.reshape(-1)


def run():
    import torch
    import kern
    scratch = Path(tempfile.mkdtemp(prefix="kb_valusplit_"))
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(scratch / "cache")   # compile here, so the dump is written
    os.environ["FLYDSL_DUMP_IR"] = "1"
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 64}]))
    points, notes = [], []
    for nv, wpe in PLACES:
        nblk = 4 * 256 * 4 * wpe // (kern.BLOCK // 64)   # 4 full occupancy waves of workgroups at this wpe
        a, _ = kern.inputs(nblk, NV=nv)
        outs, fns, isa = {}, {}, {}
        for v in ("plain", "mark", "mark_agpr0"):
            os.environ["FLYDSL_DUMP_DIR"] = str(scratch / f"dump_{v}_{nv}_{wpe}")
            f = kern.build(v, NV=nv, waves_per_eu=wpe)
            o = torch.empty(nblk * kern.BLOCK * 4, device="cuda")
            with kb.card():
                f(a, o, nblk, torch.cuda.current_stream()); torch.cuda.synchronize()
            outs[v], isa[v] = o, isa_numbers(scratch / f"dump_{v}_{nv}_{wpe}")
            fns[v] = (lambda f=f, o=o: f(a, o, nblk, torch.cuda.current_stream()))
        ref = reference(a, nv)
        right = {v: float((outs[v] == ref).float().mean()) for v in outs}   # share of outputs bit-equal to torch
        same = all(r == 1.0 for r in right.values())
        notes.append(f"NV={nv} wpe={wpe}: share of outputs equal to the torch reference {right}; ISA {isa}")
        place = {"op": "valu_live_registers", "nv_f32x4": nv, "waves_per_eu": wpe}
        for v in ("plain", "mark", "mark_agpr0"):
            points.append(kb.value(place | {"variant": LABELS[v], "what": "share correct"}, [right[v]],
                                   what=f"share of outputs bit-equal to torch ({LABELS[v]})", unit="share",
                                   line=76, original=(nv, wpe) == ORIGINAL))
            for key in ("agpr_count", "spills", "accum_offset"):
                points.append(kb.value(place | {"variant": LABELS[v], "what": key}, [float(isa[v][key])],
                                       what=f"{key} ({LABELS[v]})", unit="count", line=76,
                                       original=(nv, wpe) == ORIGINAL))
        if not same:
            continue
        arms = {"split": fns["mark"], "agpr0": fns["mark_agpr0"]}
        if (nv, wpe) == ORIGINAL:
            arms["agpr0_again"] = fns["mark_agpr0"]
        t = kb.time_arms(task, arms, rounds=16)
        points.append(kb.point(place, t["agpr0"], t["split"], labels=(LABELS["mark_agpr0"], LABELS["mark"]),
                               claim="a", original=(nv, wpe) == ORIGINAL, line=76))
        if "agpr0_again" in t:
            points.append(kb.point(place, t["agpr0"], t["agpr0_again"],
                                   labels=(LABELS["mark_agpr0"], LABELS["mark_agpr0"] + " (same arm)"),
                                   control=True, line=76))
    return {"points": points, "finding": " | ".join(notes)}
