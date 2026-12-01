"""attention/schedule_sync.md §6 "LLVM scheduler strategy and options", lines 132, 135, 137 (strategies part on a
hand-scheduled forward; SLP threshold on the same forward).

L132: "On a forward that already carried hand recipes, priority windows and hazard fences: (E20) `max-memory-clause`
with post-RA scheduling +0.6-0.7%, `max-ilp` +0.4%; `iterative-ilp` was fastest but reordered hand fences and hazard
guards into NaN."
L135: "On other hand-scheduled bodies no strategy paid: (E21, E42) backward -0.13% to -0.85%, (E22) forward -0.1% to
-0.8%. Price strategies per body."
L137 (part): `slp-threshold=100000` "is no general win".

E20's kernel (a bf16 hd64 FlyDSL forward of another project) is not on this machine. Measured on the hand-scheduled
forward that is here: aiter's FlyDSL gfx950 fp8 dualwave_swp forward (sched_group_barrier recipes, 5 s_setprio,
sched_barrier fences around the loop barriers), at E20's shape (B1 S16384 Hq128 Hkv16 D64 causal, fp8 instead of bf16),
E22's (B4 S8192 Hq64 Hkv8 D64) and three more. Arms differ only in the launcher's llvm_options dict
(make_variants.py; the deployed dict is {enable-post-misched: False, lsr-drop-solution, disable-machine-sink}):
  fa8_base      deployed options
  fa8_mmc_post  + amdgpu-sched-strategy=max-memory-clause, enable-post-misched=True (E20's kept arm)
  fa8_mmc       + max-memory-clause, post-RA scheduling still off
  fa8_ilp       + max-ilp
  fa8_iterilp   + iterative-ilp
  fa8_slp       + slp-threshold=100000
  (fa8_maxocc   + max-occupancy: ISA only, see check_2)
Every arm is held to the deployed arm's SNR against bf16 SDPA of the same fp8 inputs (within 0.5 dB, >= 30 dB) and
must give bit-identical output on two calls; an arm that fails is reported as a value and not timed.
Control at every place: the deployed arm a second time, with its own output buffer."""
import os, sys
sys.path.insert(0, "/exp")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch
import kbcheck as kb
import common as C

META = {"order": "attention__schedule_sync__06_6_llvm_scheduler_strategy_and_options",
        "page": "attention/schedule_sync.md", "statements": [132, 135, 137]}

CLOCK_TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/mla_prefill/impls/flydsl/"
                  "mla_prefill_varlen_n_heads12_qk_head_dim192_v_head_dim128/f11f028bedd82c4a.json")
MIN_SNR_DB = 30.0
ARMS = {
    "base": "hand-scheduled fp8 fwd, default strategy, post-RA sched off (deployed)",
    "mmc_post": "same + max-memory-clause + post-RA sched",
    "mmc": "same + max-memory-clause, post-RA sched off",
    "ilp": "same + max-ilp",
    "iterilp": "same + iterative-ilp",
    "slp": "same + slp-threshold=100000",
}
PLACES = [  # (B, S, H, HKV, D, causal)
    (1, 16384, 128, 16, 64, True),   # E20's shape (bf16 there, fp8 here)
    (4, 8192, 64, 8, 64, True),      # E22's gpt-oss forward B4 (S assumed 8192)
    (4, 8192, 64, 8, 128, True),     # D128: twice the MFMAs and reads per region
    (2, 4096, 64, 8, 128, False),    # non-causal, no mask VALU
    (1, 1024, 8, 1, 128, True),      # 32 workgroups on 256 CUs: one wave pair per CU
]


def run():
    points, notes = [], []
    task = kb.Task.of_file(CLOCK_TEMPLATE)
    for (B, S, H, HKV, D, causal) in PLACES:
        place = {"op": "attention_fwd_fp8", "B": B, "S": S, "H": H, "HKV": HKV, "D": D, "causal": causal,
                 "kernel": "aiter flydsl dualwave_swp"}
        orig = (S == 16384)
        x = C.inputs(B, S, H, HKV, D)
        ref = C.reference(x, causal)
        calls, snr0 = {}, None
        for v in ARMS:
            call, out = C.arm(v, x, causal)
            out.zero_(); call(); torch.cuda.synchronize()
            first = out.clone()
            call(); torch.cuda.synchronize()
            s = C.snr_db(out, ref)
            det = bool(torch.equal(first, out))
            nan = bool(torch.isnan(out).any())
            snr0 = s if snr0 is None else snr0
            ok = det and not nan and s >= MIN_SNR_DB and abs(s - snr0) < 0.5
            notes.append(f"{B},{S},{H},{D},{'c' if causal else 'nc'} {v}: snr {s:.2f} dB, deterministic {det}, nan {nan}")
            if v in ("iterilp", "mmc_post"):
                points.append(kb.value(dict(place, arm=ARMS[v]), [1.0 if ok else 0.0], unit="bool",
                                       what="output correct (SNR within 0.5 dB of deployed) and bit-deterministic, 1=yes",
                                       claimed=(None if v == "iterilp" else 1.0), line=132))  # L132 says iterative-ilp gave NaN (0)
            assert v != "base" or ok, (place, s, det, nan)
            if ok:
                calls[v] = call
            del first
        # control at every place: the deployed arm again, with its own output buffer (another allocation)
        calls["base_again"], _out2 = C.arm("base", x, causal)
        del ref
        t = kb.time_arms(task, calls, rounds=16)
        b = t["base"]
        if "base_again" in t:
            points.append(kb.point(place, b, t["base_again"], labels=(ARMS["base"], ARMS["base"] + " [2nd label]"),
                                   control=True, line=132))
        # L132: E20 kept max-memory-clause + post-RA (+0.6-0.7%) and max-ilp (+0.4%) on its hand-scheduled forward
        for v in ("mmc_post", "ilp", "iterilp"):
            if v in t:
                points.append(kb.point(place, b, t[v], labels=(ARMS["base"], ARMS[v]), claim="b", original=orig, line=132))
        # L135: on other hand-scheduled bodies no strategy paid (E21/E42 max-memory-clause -0.13..-0.59%)
        if "mmc" in t:
            points.append(kb.point(place, b, t["mmc"], labels=(ARMS["base"], ARMS["mmc"]), claim="a", line=135))
        # L137: the SLP threshold is no general win (claim: not faster)
        if "slp" in t:
            points.append(kb.point(place, b, t["slp"], labels=(ARMS["base"], ARMS["slp"]), claim=None, line=137))
        del x, calls
        torch.cuda.empty_cache()
    return {"points": points, "snr": notes,
            "finding": "LLVM strategy / SLP-threshold arms of aiter's FlyDSL fp8 dualwave forward; see verdict lines"}
