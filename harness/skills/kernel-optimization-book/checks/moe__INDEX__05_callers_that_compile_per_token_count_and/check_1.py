"""moe/INDEX.md line 209 (section "Callers that compile per token count and capture the call", unmarked, no evidence):
"- **Scratch.** Scratch kept per shape holds what an earlier call left: every call rewrites it whole before reading
it. The persistent split-K bands of `grouped_variable_k.md` §9, sized for the deepest geometry, do not meet that as
written: allocate them per call, or have every call write every band the kernel can read."

The kernel §9 describes (Primus-Turbo FP8 `kernel_grouped_tn_wgrad_reduce`, `_wgrad_split_ws`) is not on this
machine. The relation is a general one, so it is measured on a minimal device-side split-K grouped wgrad built here
(torch, no host sync, capturable): dW_g = X_g^T dY_g, groups = contiguous token ranges from `group_offs` on the
device, each group cut into pieces of CH tokens; piece 0 writes C, piece s>=1 writes band s-1 only where the piece
exists in this call (as a kernel that skips absent pieces does); a reduce folds the bands into C. Arms differ only in
the scratch protocol:
  persistent, fold all bands      bands allocated once (zeroed), the fold reads every band the deepest geometry has
  persistent, fold this call's    bands allocated once, the fold reads band s only where this call's group_offs cut s
  persistent, write every band    bands allocated once, every call writes every band (zeros for absent pieces)
  per-call zeros, fold all        bands torch.zeros per call (inside the graph: graph-pool address, memset replayed)
Readings: error of C against an fp32 per-group matmul on the second call of a sequence (deep geometry, then a
shallower one), eager and as a CUDA graph captured on the first geometry and replayed after group_offs.copy_.
Timing (AKLR's graph ruler): the per-call band memset that "allocate them per call" adds, against the split-K
whole emulated call it serves (for scale; the emulation is unfused torch, so its
time is not a kernel's).
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb
import torch

META = {"order": "moe__INDEX__05_callers_that_compile_per_token_count_and", "page": "moe/INDEX.md",
        "statements": [209]}
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/attention/impls/triton/unified_attention_max_q8_kv_split_pages_n_heads16_n_kv_heads2_head_dim64_block_size16/6a75fb72aaa797fc.json"

T, G, M, N, CH = 8192, 8, 1024, 512, 1024
S = T // CH                           # deepest geometry: one group holding every token
GEOM = {
    "deep": [T] + [0] * (G - 1),
    "heavy": [4096, 2048, 1024, 512, 256, 128, 64, 64],
    "balanced": [T // G] * G,
}
SEQS = [("deep", "balanced"), ("heavy", "balanced"), ("deep", "heavy")]
ARMS = ("persistent, fold all bands", "persistent, fold this call's bands", "persistent, write every band",
        "per-call zeros, fold all bands")


def offs_of(sizes, dev):
    o = [0]
    for s in sizes:
        o.append(o[-1] + s)
    return torch.tensor(o, dtype=torch.int32, device=dev)


class WGrad:
    def __init__(self, arm, X, dY, offs):
        self.arm, self.X, self.dY, self.offs = arm, X, dY, offs
        dev = X.device
        self.Xp = torch.cat([X, torch.zeros(1, M, device=dev)])     # row T is the zero row for padding
        self.dYp = torch.cat([dY, torch.zeros(1, N, device=dev)])
        self.bands = torch.zeros(S - 1, G, M, N, device=dev)          # persistent, sized for the deepest geometry
        self.j = torch.arange(CH, device=dev)
        self.s = torch.arange(S, device=dev)
        self.C = torch.empty(G, M, N, device=dev)

    def pieces(self):
        lo, hi = self.offs[:-1].long(), self.offs[1:].long()
        start = lo[:, None, None] + self.s[None, :, None] * CH + self.j[None, None, :]       # G,S,CH
        idx = torch.where(start < hi[:, None, None], start, torch.full_like(start, T))
        a = self.Xp[idx].view(G * S, CH, M)
        b = self.dYp[idx].view(G * S, CH, N)
        part = torch.bmm(a.transpose(1, 2), b).view(G, S, M, N)
        exists = (self.s[None, :] * CH) < (hi - lo)[:, None]                                  # G,S (this call's cut)
        return part, exists

    def __call__(self):
        part, exists = self.pieces()
        self.C.copy_(part[:, 0])
        cut = exists[:, 1:].T[:, :, None, None]                                                # S-1,G,1,1
        if self.arm == "per-call zeros, fold all bands":
            bands = torch.zeros(S - 1, G, M, N, device=self.X.device)
        else:
            bands = self.bands
        newp = part[:, 1:].transpose(0, 1)
        if self.arm == "persistent, write every band":
            bands.copy_(newp)                         # absent pieces are all-zero partials: zeros written
        else:
            bands.copy_(torch.where(cut, newp, bands))   # a kernel writes only the pieces it cut this call
        if self.arm == "persistent, fold this call's bands":
            self.C.add_((bands * cut).sum(0))
        else:
            self.C.add_(bands.sum(0))
        return self.C


def ref(X, dY, sizes):
    out, o = [], 0
    for s in sizes:
        out.append(X[o:o + s].T @ dY[o:o + s])
        o += s
    return torch.stack(out)


def rel_err(C, R):
    return float((C - R).abs().max() / R.abs().max().clamp_min(1e-30))


def run():
    dev = "cuda"
    torch.manual_seed(0)
    X = torch.randn(T, M, device=dev)
    dY = torch.randn(T, N, device=dev)
    points, worst = [], {}
    for first, second in SEQS:
        R = ref(X, dY, GEOM[second])
        for arm in ARMS:
            for mode in ("eager", "graph"):
                offs = offs_of(GEOM[first], dev)
                k = WGrad(arm, X, dY, offs)
                if mode == "eager":
                    k()
                    offs.copy_(offs_of(GEOM[second], dev))
                    C = k().clone()
                else:
                    k(); torch.cuda.synchronize()             # warm-up outside capture (first, uncaptured call)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        k()
                    g.replay()
                    offs.copy_(offs_of(GEOM[second], dev))
                    g.replay()
                    C = k.C.clone()
                torch.cuda.synchronize()
                e = rel_err(C, R)
                worst[(arm, first, second, mode)] = e
                place = {"op": "grouped_wgrad_splitk_scratch", "groups": G, "m": M, "n": N, "tokens": T,
                         "piece_tokens": CH, "first_call": first, "second_call": second, "replay": mode,
                         "scratch": arm}
                points.append(kb.value(place, [e], what="rel max error of second call", unit="rel_err",
                                       line=209))
    # cost of the per-call memset the prescription adds, on AKLR's graph ruler
    task = kb.Task.of_file(CLOCK)
    offs = offs_of(GEOM["heavy"], dev)
    k = WGrad("persistent, fold this call's bands", X, dY, offs)
    band_bytes = (S - 1) * G * M * N * 4
    scratch = torch.empty(S - 1, G, M, N, device=dev)
    t = kb.time_arms(task, {"band memset": lambda: scratch.zero_(),
                            "band memset twin": lambda: scratch.zero_(),
                            "split-K wgrad, persistent, fold this call's": k})
    base = {"op": "grouped_wgrad_splitk_scratch", "groups": G, "m": M, "n": N, "tokens": T, "piece_tokens": CH,
            "band_MiB": band_bytes / 2**20, "geometry": "heavy"}
    points.append(kb.point(base, t["band memset"], t["band memset twin"], labels=("band memset", "band memset twin"),
                           control=True, line=209))
    points.append(kb.value(base, t["band memset"], what="per-call band memset time", line=209))
    # for scale only: this torch emulation's whole call (unfused bmm + where + fold), not a kernel's time
    points.append(kb.value(base, t["split-K wgrad, persistent, fold this call's"],
                           what="whole torch-emulated split-K wgrad call (scale only)", line=209))
    bad = sorted({(a, f, s, m) for (a, f, s, m), e in worst.items() if e > 1e-4})
    return {"points": points,
            "finding": f"stale second-call outputs (rel err > 1e-4): {bad}; band memset "
                       f"{sorted(t['band memset'])[8]:.1f} us for {band_bytes / 2**20:.0f} MiB"}
