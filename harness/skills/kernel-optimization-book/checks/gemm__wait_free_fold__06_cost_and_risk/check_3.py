"""gemm/wait_free_fold.md, Cost and risk, line 256 (E19) and the tag half of line 250:

  "A launch tag can replace the zeroing; a 32-bit tag is known to be unsafe, and a wider one is only as safe as no
   leftover word equalling this launch's tag ... A stale word carrying this launch's tag harms each counter
   differently (field, E19): where the count only adds (the reset-then-add counter), a word at SPLIT or more means
   no split sees SPLIT - 1 and the tile is never written; ... on both, a word left part-way can let a split fold
   before its partners have published, and the tile is written wrong."
  line 250: "Per-call and launch-tagged counters do not carry it over."

E19 used HIP replicas. Here the relation is measured on a delivered FlyDSL kernel with a reset-then-add counter
(bf16 GEMM N 64, K 4096, split 4 at m 4096: 64 tiles x 4 splits; the counter word's high 56 bits hold the launch
tag, a stale tag is reset by compare-and-swap, then each split adds 1 and the one that sees tag|3 folds).
The variant (tagfixed_n64/) only adds two knobs: FIXED_TAG replaces the dispatch-derived tag by a constant, so a
check can preset a word carrying "this launch's" tag, and WS_HOOK supplies the workspace (reused across calls).
Each arm: ROUNDS calls alternating two inputs on one reused workspace, output prefilled with NaN; a call is wrong
if its output is not bit for bit the output of the same input with a fresh workspace (or is non-finite).
The CAS-modulo-SPLIT counter of E19 is not covered.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__wait_free_fold__06_cost_and_risk", "page": "gemm/wait_free_fold.md", "statements": [256, 250]}

HERE = Path(__file__).resolve().parent
M, N, K, S, BM = 4096, 64, 4096, 4, 64
TAG = 0x00ABCDEF12345
ROUNDS = 40


def run():
    import torch
    points, notes = [], []
    with kb.card():
        g = torch.Generator(device="cuda").manual_seed(3)
        b = (torch.randn(N, K, generator=g, device="cuda") * 0.05).to(torch.bfloat16)
        a = [torch.randn(M, K, generator=g, device="cuda").to(torch.bfloat16) for _ in range(2)]
        tagged = kb.load_dir(HERE / "tagfixed_n64")        # dispatch-derived tag
        fixed = kb.load_dir(HERE / "tagfixed_n64")         # constant tag
        fixed.FIXED_TAG = TAG
        out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)

        def call(mod, i):
            mod.run(a=a[i], b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=out)

        ref = []
        for i in range(2):
            call(tagged, i)
            torch.cuda.synchronize()
            ref.append(out.clone())
        exact = torch.matmul(a[0].float(), b.float().t())
        snr = 10 * torch.log10((exact ** 2).sum() / ((ref[0].float() - exact) ** 2).sum())
        notes.append(f"fresh-workspace output against fp32 a@b.T: SNR {float(snr):.1f} dB")

        m_tiles = M // BM
        keep = {}

        def hook(n_floats, dev):
            return keep.setdefault(n_floats, torch.zeros(n_floats, dtype=torch.float32, device=dev))

        def words():
            ws = next(iter(keep.values()))
            ctr_off = S * m_tiles * BM * N * 4
            return ws.view(torch.int64)[ctr_off // 8: ctr_off // 8 + m_tiles * 32: 32]   # 256 B apart

        def arm(mod, preset, every_call):
            mod.WS_HOOK = hook
            call(mod, 0)                     # build, and create the workspace
            torch.cuda.synchronize()
            bad, unwritten, wrong_calls = 0, 0, []
            for r in range(ROUNDS):
                i = r % 2
                if preset is not None and (every_call or r == 0):
                    words().copy_(preset() if callable(preset) else torch.full_like(words(), preset))
                out.fill_(float("nan"))
                call(mod, i)
                torch.cuda.synchronize()
                if not torch.equal(out, ref[i]):
                    bad += 1
                    wrong_calls.append(r)
                    unwritten += int(torch.isnan(out).any(dim=1).view(m_tiles, BM).any(dim=1).sum())
            mod.WS_HOOK = None
            keep.clear()
            return bad, unwritten, wrong_calls

        rnd = lambda: torch.randint(-2**62, 2**62, (m_tiles,), device="cuda", dtype=torch.int64)
        arms = [
            ("dispatch tag, workspace reused, zeroed once", tagged, 0, False, 250),
            ("dispatch tag, workspace reused, random words before every call", tagged, rnd, True, 250),
            ("constant tag, workspace reused, zeroed once (a tag that repeats)", fixed, 0, False, 256),
            ("constant tag, words preset to another tag before every call", fixed, (TAG + 1) << 8, True, 256),
            ("constant tag, words preset to this tag | SPLIT before every call", fixed, (TAG << 8) | S, True, 256),
            ("constant tag, words preset to this tag | 1 (part-way) before every call", fixed, (TAG << 8) | 1, True, 256),
            ("constant tag, words preset to this tag | 2 (part-way) before every call", fixed, (TAG << 8) | 2, True, 256),
        ]
        for name, mod, preset, every, line in arms:
            bad, unwritten, calls = arm(mod, preset, every)
            place = {"op": "gemm", "n": N, "k": K, "m": M, "split_k": S, "counter": "reset-then-add, 56-bit tag",
                     "arm": name}
            points.append(kb.value(place, [bad], what=f"wrong calls of {ROUNDS}", unit="calls", line=line))
            notes.append(f"{name}: {bad} wrong calls (first {calls[:3]}), {unwritten} unwritten tiles summed")
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    print(run())
