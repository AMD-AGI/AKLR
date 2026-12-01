"""gemm/wait_free_fold.md, Cost and risk: correctness statements, measured as counts of wrong outputs.

  line 233: "Each call owns its counters and partials, so overlapping calls do not share synchronization memory."
  line 234 (E23): "A workspace cached per (device, stream) is shared by every CUDA graph captured on that stream ...
      eager calls on the capture stream beside replays on another stream gave 30-33 wrong outputs of 400, and two
      graphs replayed on two streams 164-214 of 400 ...; eager calls on one or two streams ... none."
  line 250: "Counters kept across calls, zeroed once and returned to 0 by the split that folds ... a launch that
      aborts after some splits have counted in leaves a counter non-zero, and every later call on that tile starts
      from the wrong count. Per-call and launch-tagged counters do not carry it over."
  line 256 (E19, reset-then-add half): "a word at SPLIT or more means no split sees SPLIT - 1 and the tile is never
      written; ... a word left part-way can let a split fold before its partners have published".
  line 264 (E10): the per-(tile, wave) launch-tagged slot kernel (N 2048, K 7168) gave no wrong output with calls on
      a second stream and graph replays; E10's checks not run: 0xFF-prefilled workspace, reused workspace with
      alternating inputs.

E23's kernel (Triton, sglang image) is not on this machine: the relation of line 234 is measured on the delivered
FlyDSL N 6144 x K 16384 split-K kernel (reset-then-add counter, per-call torch.zeros) and on a two-line variant of it
that caches partials and counters per (device, stream, m), as E23's Triton kernel did (cached_n6144/).
A third arm (carved_n6144/) tests the fix the page lists as untested: each capture takes its own slice of a
region zeroed once before capture (no zeroing captured), eager calls keep the per-stream cache.
A wrong output: not bit for bit equal to the same call made alone (both kernels fold in fixed split order), or
non-finite. Outputs are prefilled with NaN before every call, so an unwritten tile counts as wrong.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__wait_free_fold__06_cost_and_risk", "page": "gemm/wait_free_fold.md",
        "statements": [233, 234, 250, 256, 264]}

HERE = Path(__file__).resolve().parent
N6144 = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k16384/bcdd859c59f09017.json"
ROUNDS = 200


def inputs(m, n, k, seed):
    import torch
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(m, k, generator=g, device="cuda", dtype=torch.float32).to(torch.bfloat16)


class Rig:
    """Two input sets, their serial reference outputs, and the counting of wrong outputs."""

    def __init__(self, run, m, n, k):
        import torch
        self.torch, self.run, self.m, self.n = torch, run, m, n
        g = torch.Generator(device="cuda").manual_seed(7)
        self.b = (torch.randn(n, k, generator=g, device="cuda") * 0.05).to(torch.bfloat16)
        self.a = [inputs(m, n, k, 1), inputs(m, n, k, 2)]
        self.out = [torch.empty(m, n, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
        self.ref = []
        for i in range(2):
            self.call(i)
            torch.cuda.synchronize()
            self.ref.append(self.out[i].clone())
        self.max_rel = 0.0

    def call(self, i, out=None):
        self.run(a=self.a[i], b=self.b, trans_b=True, bias=None, out_dtype=self.torch.bfloat16,
                 out=self.out[i] if out is None else out)

    def wrong(self, i, out=None):
        torch = self.torch
        got = self.out[i] if out is None else out
        if torch.equal(got, self.ref[i]):
            return 0
        g, r = got.float(), self.ref[i].float()
        rel = float(((g - r).abs().max() / r.abs().max()).nan_to_num(nan=float("inf")))
        self.max_rel = max(self.max_rel, rel)
        return 1


def race_arms(rig):
    """{arm: wrong outputs of 2 * ROUNDS}."""
    torch = rig.torch
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    graphs = []
    for i in range(2):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):           # torch's one default capture stream of the process
            rig.call(i)
        graphs.append(g)
    cap = torch.cuda.graph.default_capture_stream
    torch.cuda.synchronize()
    out = {}
    extra = torch.empty_like(rig.out[1])

    def tally(pairs):
        bad = 0
        for _ in range(ROUNDS):
            for stream, i, action, buf in pairs:
                with torch.cuda.stream(stream):
                    buf.fill_(float("nan"))
            torch.cuda.synchronize()
            for stream, i, action, buf in pairs:
                with torch.cuda.stream(stream):
                    action()
            torch.cuda.synchronize()
            bad += sum(rig.wrong(i, buf) for stream, i, action, buf in pairs)
        return bad

    out["eager, one stream"] = tally([(s1, 0, lambda: rig.call(0), rig.out[0]),
                                      (s1, 1, lambda: rig.call(1, extra), extra)])
    out["eager, two streams"] = tally([(s1, 0, lambda: rig.call(0), rig.out[0]),
                                       (s2, 1, lambda: rig.call(1, extra), extra)])
    out["replay on a stream beside eager on the capture stream"] = tally(
        [(s1, 0, graphs[0].replay, rig.out[0]), (cap, 1, lambda: rig.call(1, extra), extra)])
    out["two graphs of one capture stream replayed on two streams"] = tally(
        [(s1, 0, graphs[0].replay, rig.out[0]), (s2, 1, graphs[1].replay, rig.out[1])])
    return out


def stale_counter(cached, m):
    """The cached-counter variant (reset-then-add, split 4) with tile 0's counter word preset as an aborted launch
    would leave it; 2 x ROUNDS/2 calls alternating two inputs on one stream: wrong outputs, and the word after."""
    torch = __import__("torch")
    rig = Rig(cached.run, m, 6144, 16384)
    stream = torch.cuda.current_stream().cuda_stream
    _, ws_numel = cached._compiled(m, rig.a[0].device)
    _, counters = cached._workspace(m, rig.a[0].device, stream, ws_numel)
    words = counters.view(torch.int64)
    out = {}
    for preset in (0, 1, 3, 4):
        words.zero_()
        words[0] = preset
        torch.cuda.synchronize()
        bad, calls, first_word = 0, [], None
        for r in range(ROUNDS):
            i = r % 2
            rig.out[i].fill_(float("nan"))
            rig.call(i)
            torch.cuda.synchronize()
            if r == 0:
                first_word = int(words[0])
            if rig.wrong(i):
                bad += 1
                calls.append(r)
        out[preset] = (bad, int(words[0]), first_word, calls[:3] + (["..", calls[-1]] if len(calls) > 3 else []))
    words.zero_()
    return out, rig.max_rel


def run():
    import torch
    points, notes = [], []
    with kb.card():
        m = 64
        delivered = kb.load_impl(N6144)
        cached = kb.load_dir(HERE / "cached_n6144")
        carved = kb.load_dir(HERE / "carved_n6144")
        for label, kern, line in (("delivered: partials torch.empty and counters torch.zeros per call", delivered, 233),
                                  ("variant: partials and counters cached per (device, stream)", cached, 234),
                                  ("variant: cached per stream eager, each capture its own slice of a region "
                                   "zeroed once before capture", carved, 234)):
            rig = Rig(kern.run, m, 6144, 16384)
            if hasattr(kern, "prepare_capture"):
                kern.prepare_capture(m, rig.a[0].device)
            for arm, bad in race_arms(rig).items():
                points.append(kb.value({"op": "gemm", "n": 6144, "k": 16384, "m": m, "workspace": label, "arm": arm},
                                       [bad], what=f"wrong outputs of {2 * ROUNDS}", unit="outputs", line=line))
            notes.append(f"{label}: worst relative error {rig.max_rel:.3g}")
        counts, rel = stale_counter(cached, m)
        for preset, (bad, after, first_word, calls) in counts.items():
            place = {"op": "gemm", "n": 6144, "k": 16384, "m": m, "counter": "reset-then-add, kept across calls",
                     "tile0_word_preset": preset}
            points.append(kb.value(place, [bad], what=f"wrong outputs of {ROUNDS}", unit="outputs",
                                   line=250 if preset in (0, 1) else 256))
            notes.append(f"preset {preset}: {bad} wrong of {ROUNDS} (calls {calls}), tile 0 word after call 0 "
                         f"{first_word}, after the last {after}")
        notes.append(f"stale counter worst relative error {rel:.3g}")

        # line 264: the per-(tile, wave) launch-tagged slot kernel, N 2048 K 7168, split 4 at m 16..128
        tagged = kb.load_dir(HERE / "tagged_n2048")
        for mt in (16, 128):
            rig = Rig(tagged.run, mt, 2048, 7168)
            for arm, bad in race_arms(rig).items():
                points.append(kb.value({"op": "gemm", "n": 2048, "k": 7168, "m": mt, "fold": "per-wave tag slots",
                                        "arm": arm}, [bad], what=f"wrong outputs of {2 * ROUNDS}", unit="outputs",
                                       claimed=None, line=264))
            for hook_name, hook in (
                    ("workspace prefilled 0xFF each call",
                     lambda nbytes, dev: torch.full((nbytes,), 255, dtype=torch.uint8, device=dev)),
                    ("one workspace reused, inputs alternating", None)):
                if hook is None:
                    keep = {}
                    hook = lambda nbytes, dev: keep.setdefault(nbytes, torch.empty(nbytes, dtype=torch.uint8, device=dev))
                tagged.WS_HOOK = hook
                bad = 0
                for r in range(ROUNDS):
                    i = r % 2
                    rig.out[i].fill_(float("nan"))
                    rig.call(i)
                    torch.cuda.synchronize()
                    bad += rig.wrong(i)
                tagged.WS_HOOK = None
                points.append(kb.value({"op": "gemm", "n": 2048, "k": 7168, "m": mt, "fold": "per-wave tag slots",
                                        "arm": hook_name}, [bad], what=f"wrong outputs of {ROUNDS}", unit="outputs",
                                       line=264))
            notes.append(f"tagged n2048 m{mt}: worst relative error {rig.max_rel:.3g}")
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    print(run())
