"""Shared driver of the section-9 checks: builds the arms of gqa.py at one place, gates each on SNR against SDPA,
times them all in one kbcheck time_arms call (paired rounds) and returns the readings with each arm's resources."""
import os
import sys
sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import gqa

# any task gives AKLR's clock (graph timer, cache flush); the arms build their own tensors
CLOCK_TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/mla_prefill/impls/flydsl/"
                  "mla_prefill_varlen_n_heads12_qk_head_dim192_v_head_dim128/f11f028bedd82c4a.json")
MIN_SNR_DB = 35.0   # every arm read 41.8-62.8 dB against SDPA in the screen; all arms share the math

# label -> (G sharers, BM rows per head, W waves, DUP)
ARMS = {
    "1 head/WG, 4 waves, bm128": (1, 128, 4, 0),
    "2 sharers/WG, 8 waves, bm128": (2, 128, 8, 0),
    "4 sharers/WG, 8 waves, bm64": (4, 64, 8, 0),
    "1 head/WG, 8 waves, bm256": (1, 256, 8, 0),
    "2 sharers/WG, 4 waves, bm64": (2, 64, 4, 0),
    "4 sharers/WG, 16 waves, bm128": (4, 128, 16, 0),
    "8 sharers/WG, 16 waves, bm64": (8, 64, 16, 0),
    "1 head/WG, 4 waves, bm128, K/V read twice": (1, 128, 4, 1),
}
CONTROL = "1 head/WG, 4 waves, bm128 (2nd label)"

_task = None


def task():
    global _task
    if _task is None:
        _task = kb.Task.of_file(CLOCK_TEMPLATE)
    return _task


def snr_db(out, ref):
    err = (out.float() - ref).pow(2).mean()
    return (10 * (ref.pow(2).mean() / err).log10()).item()


def measure(B, S, HQ, HKV, D, causal, arms=None):
    import torch
    arms = arms or list(ARMS)
    t = gqa.make(B, S, HQ, HKV, D, seed=B * 131 + S + HQ + D)
    ref = gqa.reference(t, causal).float()
    calls, info = {}, {}
    for label in arms:
        G, BM, W, DUP = ARMS[label]
        f = gqa.arm(t, G, BM, W, DUP, causal=causal)
        s = snr_db(f(), ref)
        assert s >= MIN_SNR_DB, f"{label} wrong at B{B} S{S} Hq{HQ} D{D}: {s:.1f} dB"
        res = gqa.resources(t, G, BM, W, DUP, causal=causal)
        res["snr_db"] = round(s, 1)
        calls[label], info[label] = f, res
    del ref
    torch.cuda.empty_cache()
    calls[CONTROL] = calls[arms[0]]
    times = kb.time_arms(task(), calls, rounds=16)
    return times, info


def place(B, S, HQ, HKV, D, causal):
    return {"op": "gqa_attention_fwd", "batch": B, "seq": S, "n_heads": HQ, "n_kv_heads": HKV, "head_dim": D,
            "causal": bool(causal)}
