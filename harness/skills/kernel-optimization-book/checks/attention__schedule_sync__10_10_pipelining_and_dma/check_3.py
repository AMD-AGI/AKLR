"""attention/schedule_sync.md, section 10 "Pipelining and DMA".

Line 239: "Gather prefetch depth in a split-KV producer (few query rows per head): whether a prologue depth of 2
pays depends on the kernel and the grid; measure it per grid. (E40) ... (E54) on a minimal HIP gather producer it
was 1.0-5.6% slower on every grid from 0.75 CTAs per CU up to one full resident round, faster only on some
larger grids."

Line 211: "An LDS DMA in flight forces vmcnt(0) before each ds_read the compiler cannot prove disjoint from the
DMA's destination ... With compiler-visible reads, DMA overlaps only register-resident work."

Measured on the delivered DSA sparse-MLA decode producer (sglang dsa_backend, 16 heads, kv_dim 576, top-k 2048):
a split-KV producer that gathers each wave's 32-key chunks of a token's top-k rows into a wave-private 2-slot LDS
ring by buffer_load ... lds, reads them with compiler-visible ds_read_b128 / ds_read_b64_tr_b8, and waits by hand
(s_waitcnt vmcnt(NDMA): chunk c landed, c+1 still in flight). Splits S per token from its own table (16 at <= 8
tokens, 8 at <= 32, 2 at <= 128, 1 above; chunks per wave 1/2/8/16), at most 256 workgroups, one resident per CU
(151 KiB of LDS); S is forced at two places to put the grid at 2 workgroups per CU (two rounds).
Arms (output checked against the baseline before timing):
  - "DMA prologue 2 chunks in flight (delivered)";
  - "DMA prologue 1 chunk in flight" (dsa_prime1/): chunk 1's DMA issued after chunk 0 has landed;
  - "drain: vmcnt(0) before each chunk's reads" (dsa_drain/): what the drain of line 211 would cost here;
  - "DMA to an LDS pointer off the allocation (compiler-tracked)" (dsa_tracked/): the delivered kernel builds the
    DMA's LDS pointer by inttoptr of an integer address; this arm takes it as a GEP off the ring allocation's own
    pointer. Line 211's mechanism is read in the final ISA of each arm (isa_count.py, a separate process with
    FlyDSL's ISA dump on): the count of s_waitcnt vmcnt(0) in the producer.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "attention__schedule_sync__10_10_pipelining_and_dma", "page": "attention/schedule_sync.md",
        "statements": [239, 211]}

HERE = Path(__file__).resolve().parent
TEMPLATE = ("/exp/aklr/aklr/plugins/sglang/layers/dsa_backend/impls/flydsl/"
            "dsa_sparse_mla_decode_n_heads16_kv_dim576_topk2048/087d92e54bd5df50.json")
NATURAL_S = lambda t: 16 if t <= 8 else 8 if t <= 32 else 2 if t <= 128 else 1
# (n_tokens, forced splits or None)
PLACES = [(64, None), (128, None), (136, None), (256, None), (128, 4), (256, 2)]
D = "DMA prologue 2 chunks in flight (delivered)"
P1 = "DMA prologue 1 chunk in flight"
DR = "drain: vmcnt(0) before each chunk's reads"
TR = "DMA to an LDS pointer off the allocation (compiler-tracked)"


def _load(folder, splits):
    mod = kb.load_dir(folder)
    if splits is not None:
        mod._config = lambda n_tokens, s=splits: (s, 4)
    return mod


def run():
    points = []
    task = kb.Task.of_file(TEMPLATE)
    cases = {int(c.split(",")[0].split("=")[1]): c for c in task.cases}
    delivered_dir = kb.unpack_impl(TEMPLATE)
    for tokens, forced in PLACES:
        case = cases[tokens]
        s = forced or NATURAL_S(tokens)
        arms = {D: _load(delivered_dir, forced).run, P1: _load(HERE / "dsa_prime1", forced).run,
                DR: _load(HERE / "dsa_drain", forced).run, TR: _load(HERE / "dsa_tracked", forced).run}
        if (tokens, forced) == (128, None):
            arms[D + ", copy"] = _load(delivered_dir, forced).run
        snrs = {label: kb.accuracy(task, fn, case)["output"]["snr_db"] for label, fn in arms.items()}
        for label, snr in snrs.items():
            if snr < snrs[D] - 0.5:
                raise RuntimeError(f"{label} at {tokens} tokens S={s}: output SNR {snr:.2f} dB under {snrs[D]:.2f}")
        times = kb.time_kernels(task, case, arms)
        wgs = tokens * s
        place = {"op": "dsa_sparse_mla_decode", "n_heads": 16, "topk": 2048, "n_tokens": tokens, "splits": s,
                 "chunks_per_wave": 2048 // s // 4 // 32, "workgroups": wgs, "workgroups_per_cu": round(wgs / 256, 3),
                 "resident_per_cu": 1, "grid": "forced" if forced else "kernel's own"}
        # E54: prologue depth 2 slower on every grid up to one resident round, faster only beyond
        points.append(kb.point(place, times[P1], times[D], labels=(P1, D),
                               claim="a" if wgs <= 256 else "b", line=239))
        # line 211: the drain stops the DMA overlapping the reads; the hand waits keep the next chunk in flight
        points.append(kb.point(place, times[D], times[DR], labels=(D, DR), claim="a", line=211))
        # line 211: an LDS DMA the compiler tracks gets vmcnt(0) before the ds_reads: the hand-waited delivered
        # kernel (DMA pointer by inttoptr: untracked) is faster
        points.append(kb.point(place, times[D], times[TR], labels=(D + ", DMA pointer by inttoptr", TR),
                               claim="a", line=211))
        if (tokens, forced) == (128, None):
            points.append(kb.point(place, times[D], times[D + ", copy"], labels=(D, D + ", copy"), control=True,
                                   line=239))
    import json, subprocess
    for label, folder in ((D + ", DMA pointer by inttoptr", delivered_dir), (TR, HERE / "dsa_tracked"),
                          (DR, HERE / "dsa_drain")):
        for tokens in (64, 256):
            out = subprocess.run([sys.executable, str(HERE / "isa_count.py"), str(folder), str(tokens)],
                                 capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
            counts = json.loads(out)
            place = {"op": "dsa_sparse_mla_decode", "n_heads": 16, "topk": 2048, "n_tokens": tokens,
                     "splits": NATURAL_S(tokens), "arm": label}
            points.append(kb.value(place, [counts["vmcnt0"]], what="s_waitcnt vmcnt(0) in the producer's final ISA",
                                   unit="count", line=211))
            points.append(kb.value(place, [counts["vmcnt_nonzero"]],
                                   what="s_waitcnt vmcnt(N>0) in the producer's final ISA", unit="count", line=211))
    return {"points": points, "finding": "gather DMA prologue depth and the cost of a vmcnt(0) drain on the DSA "
                                         "sparse-MLA decode producer, per grid"}
