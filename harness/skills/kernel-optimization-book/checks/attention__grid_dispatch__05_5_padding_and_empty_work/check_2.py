"""attention/grid_dispatch.md, section 5, line 122 (E16):
"`num_q_tiles * BLOCK_M - Sq` rows of overshoot anchored at row 0 all land in the last tile, the one with the
longest causal range. Move the origin down by `floor(pad / BLOCK_KV) * BLOCK_KV` so they land on tile 0. The dq
kernel 1.0% faster (kv-block visits 7481 -> 7396); the full backward moved within its noise. It needs
`BLOCK_M % BLOCK_KV == 0`, the first tile clamped to row 0, and the store bounded by the rows the tile owns."

The original kernel (Primus-Turbo FlyDSL attention dq) is not on this machine. The relation (fewer kv-block visits
for the same rows under causal) is measured on a minimal Triton causal forward with the same loop structure
(origin.py: q-tile outer, kv loop to the diagonal, BLOCK_M 128, BLOCK_KV 64, head dim 128, bf16, longest tile first),
origin at row 0 against origin shifted. Axes: Sq (the visit saving is (num_q_tiles-1)*shift/BLOCK_KV, relatively
large at small Sq), batch*heads (grid against 256 CUs).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import origin  # noqa: E402
import torch  # noqa: E402

META = {"order": "attention__grid_dispatch__05_5_padding_and_empty_work", "page": "attention/grid_dispatch.md",
        "statements": [122]}
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/attention/impls/triton/unified_attention_max_q8_kv_split_pages_n_heads16_n_kv_heads2_head_dim64_block_size16/6a75fb72aaa797fc.json"

PLACES = [(8, 8193), (64, 1025), (1, 1025), (256, 1025), (32, 2049), (16, 4097), (4, 16385)]  # (batch*heads, Sq)


def snr(o, ref):
    e = (o.float() - ref.float()).pow(2).mean()
    return float("inf") if e == 0 else (10 * torch.log10(ref.float().pow(2).mean() / e)).item()


def run():
    task = kb.Task.of_file(CLOCK)
    points, notes = [], []
    for i, (BH, S) in enumerate(PLACES):
        arms, (q, k, v) = origin.make(BH, S)
        ref = origin.reference(q, k, v)
        acc = {n: snr(f(), ref) for n, f in arms.items()}
        torch.cuda.synchronize()
        assert min(acc.values()) > 50, (BH, S, acc)   # bf16 output against SDPA: both arms read ~60 dB in probes
        timed = {"shifted": arms["shifted"], "row0": arms["row0"]}
        if i == 0:
            timed["row0_twin"] = arms["row0"]
        t = kb.time_arms(task, timed)
        sh = origin.shift_for(S)
        place = {"op": "causal_attn_fwd_triton", "batch_heads": BH, "sq": S, "block_m": 128, "block_kv": 64,
                 "head_dim": 128, "shift": sh}
        points.append(kb.point(place, t["shifted"], t["row0"], line=122, claim="a", original=False,
                               labels=("origin shifted, overshoot on tile 0", "origin at row 0, overshoot on last tile")))
        if i == 0:
            points.append(kb.point(place, t["row0"], t["row0_twin"], line=122, control=True,
                                   labels=("origin at row 0", "origin at row 0 (twin)")))
        med = lambda x: sorted(x)[len(x) // 2]
        notes.append(f"BH {BH} Sq {S}: visits {origin.visits(S, 0)}->{origin.visits(S, sh)}, row0 {med(t['row0']):.1f} us,"
                     f" shifted {med(t['shifted']):.1f} us, snr {acc['row0']:.0f}/{acc['shifted']:.0f} dB")
    return {"points": points, "finding": "; ".join(notes)}
