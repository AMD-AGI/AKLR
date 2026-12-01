"""attention/schedule_sync.md, section 2 "`sched_group_barrier` recipes" (order
attention__schedule_sync__02_2_sched_group_barrier_recipes):

L47 "A recipe places only the classes it names; the others land where the scheduler and their dependences put
     them, possibly behind every group." (E1: -7.7% on gpt-oss D=64 attention backward)
L51 "Naming a class pins it. ... A 1-read-per-MFMA group placed each LDS read beside its consumer ... 3.48% slower.
     To issue reads early, lead with a group larger than the region's read count." (E2)
L54 "Count every MFMA in the region, row-sum MFMAs included. ... Sweep per head_dim" (E3)
L60 "A recipe governs only its own region. sched_barrier(0) ... cut regions ... a recipe placed after an internal
     sched_barrier(0) ... moving or deleting it left the final opcode sequence unchanged" (E4, E8, E47)

The evidence kernels (gpt-oss FlyDSL bf16 attention fwd/bwd) are not on this machine. Arms here: aiter's FlyDSL
gfx950 fp8 dualwave_swp forward (aiter/ops/flydsl/kernels/fmha_gfx950), whose main-loop QK region (K/V LDS reads,
8 QK MFMAs at D=128 / 4 at D=64, DMA buffer_load->LDS, VALU) carries the recipe
  r(n_ds/2) m1 r(n_ds/2) m(n_mfma-1)     per qk() call, sync id 12 (deployed)
make_variants.py writes one package per one-change variant of those four lines.
"""
import os, sys, json, tempfile
sys.path.insert(0, "/exp")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kbcheck as kb
import common as C
import isa_check
import torch

META = {"order": "attention__schedule_sync__02_2_sched_group_barrier_recipes", "page": "attention/schedule_sync.md",
        "statements": [47, 51, 54, 60]}

CLOCK_TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/mla_prefill/impls/flydsl/"
                  "mla_prefill_varlen_n_heads12_qk_head_dim192_v_head_dim128/f11f028bedd82c4a.json")
MIN_SNR_DB = 30.0  # deployed reads 32.8 dB against bf16 SDPA of the same fp8 inputs (fp8 P); every arm must match it within 0.5 dB

ARMS = {  # label -> variant package
    "deployed: r(n/2) m1 r(n/2) m(rest), names reads+MFMA only": "deployed",
    "no recipe in the QK region": "none",
    "pinned: 2 reads beside each MFMA (r2 m1)xn": "pin_r2m1",
    "leading read group > read count (r2n m n)": "lead_big",
    "MFMA anchors cover half the region's MFMAs": "mfma_short",
    "loop s_barrier without its sched_barrier(0) fences": "bar_nofence",
}
DEP, NONE, PIN, LEAD, SHORT, NOFENCE = list(ARMS)
CONTROL = DEP + " [2nd label]"

PLACES = [  # (B, S, H, HKV, D, causal)
    (4, 8192, 64, 8, 64, True),     # gpt-oss heads, E1-E4's B/S/H, D=64 as in E1-E3 (fp8 fwd, not bf16 bwd)
    (4, 8192, 64, 8, 128, True),    # D=128: twice the MFMAs and reads in the region
    (1, 1024, 8, 1, 128, True),     # 32 workgroups on 256 CUs: one wave pair per CU, no co-resident cover
    (2, 4096, 64, 8, 128, False),   # non-causal: no mask VALU, every tile full
    (1, 2048, 16, 2, 64, False),    # small D=64 non-causal grid (128 WGs < 256 CUs)
    (8, 2048, 64, 8, 128, True),    # mid-length causal D=128, many short q-blocks
]


def run():
    points = []
    # ISA facts first (one small launch per variant in a child process, before any reading)
    isa = isa_check.isa(tempfile.mkdtemp(prefix="fa8isa_"), ["deployed", "fence_recipe", "fence_only", "mfma_over",
                                                             "name_vmem", "none", "pin_r2m1", "lead_big", "mfma_short",
                                                             "bar_nofence", "bar_mask8"])
    iplace = {"op": "attention_fwd_fp8", "B": 1, "S": 1024, "H": 8, "HKV": 1, "D": 128, "causal": True, "what": "final ISA"}
    same = lambda a, b: 1.0 if isa[a]["stream_md5"] == isa[b]["stream_md5"] else 0.0
    points.append(kb.value(dict(iplace, arms="recipe after sched_barrier(0) vs fence alone"), [same("fence_recipe", "fence_only")],
                           what="instruction stream (registers normalised) identical, 1=yes", claimed=1.0, unit="bool", line=60))
    points.append(kb.value(dict(iplace, arms="MFMA anchors n+1 vs n"), [same("mfma_over", "deployed")],
                           what="instruction stream identical, 1=yes", claimed=None, unit="bool", line=54))
    points.append(kb.value(dict(iplace, arms="deployed + 2 VMEM-read (0x020) groups per qk vs deployed"), [same("name_vmem", "deployed")],
                           what="instruction stream identical, 1=yes", claimed=None, unit="bool", line=47))
    for v in ("bar_nofence", "bar_mask8"):
        points.append(kb.value(dict(iplace, arms=f"{v} vs deployed fences"), [1.0 if isa[v]["segments"] == isa["deployed"]["segments"] else 0.0],
                               what="per-s_barrier-segment counts of MFMA/VALU/exp/DS/VMEM identical (1=nothing crossed)", claimed=None, unit="bool", line=60))
        points.append(kb.value(dict(iplace, arms=f"{v} vs deployed fences, opcode order"), [1.0 if isa[v]["opcode_md5"] == isa["deployed"]["opcode_md5"] else 0.0],
                               what="opcode sequence identical, 1=yes", unit="bool", line=60))
    for v in ("deployed", "none", "pin_r2m1", "lead_big", "mfma_short"):
        points.append(kb.value(dict(iplace, arm=v), [float(isa[v]["vgpr"])], what="VGPR count", unit="regs", line=51))

    task = kb.Task.of_file(CLOCK_TEMPLATE)
    snrs = {}
    for (B, S, H, HKV, D, causal) in PLACES:
        place = {"op": "attention_fwd_fp8", "B": B, "S": S, "H": H, "HKV": HKV, "D": D, "causal": causal}
        x = C.inputs(B, S, H, HKV, D)
        ref = C.reference(x, causal)
        calls = {}
        snr0 = None
        for label, v in ARMS.items():
            call, out = C.arm(v, x, causal)
            out.zero_(); call(); torch.cuda.synchronize()
            s = C.snr_db(out, ref)
            snrs[f"{B},{S},{H},{D},{causal}:{v}"] = round(s, 2)
            snr0 = s if snr0 is None else snr0
            assert s >= MIN_SNR_DB and abs(s - snr0) < 0.5, (place, v, s)
            calls[label] = call
        calls[CONTROL] = calls[DEP]
        del ref
        t = kb.time_arms(task, calls, rounds=16)
        orig = False
        points.append(kb.point(place, t[DEP], t[CONTROL], labels=(DEP, CONTROL), control=True, line=47))
        # L47: E1's direction is "the partial recipe is slower than leaving the region unhinted"
        points.append(kb.point(place, t[NONE], t[DEP], labels=(NONE, DEP), claim="a", original=orig, line=47))
        # L51: pinning reads beside their MFMAs is slower than the deployed split; a big leading group beats pinning
        if D == 128:  # at D=64 (n_ds 4, n_mfma 2) the deployed recipe already is (r2 m1)x2
            points.append(kb.point(place, t[DEP], t[PIN], labels=(DEP, PIN), claim="a", original=orig, line=51))
        points.append(kb.point(place, t[LEAD], t[PIN], labels=(LEAD, PIN), claim="a", original=orig, line=51))
        # L54: anchors that miss MFMAs of the region cost time
        points.append(kb.point(place, t[DEP], t[SHORT], labels=(DEP, SHORT), claim="a", original=orig, line=54))
        # L60 (E8): dropping the fences around s_barrier read faster on the bf16 forward
        points.append(kb.point(place, t[NOFENCE], t[DEP], labels=(NOFENCE, "loop s_barrier fenced by sched_barrier(0) both sides (deployed)"),
                               claim="a", original=orig, line=60))
        del x, calls
        torch.cuda.empty_cache()
    return {"points": points, "isa": isa, "snr_db": snrs,
            "finding": "recipe variants of aiter's FlyDSL fp8 dualwave forward QK region; see verdict lines"}
