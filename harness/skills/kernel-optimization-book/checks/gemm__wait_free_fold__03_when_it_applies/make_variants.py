"""Builds the arms of check_1 from the delivered N 6144 x K 16384 one-launch split-K kernel (field kernel of E1/E4).

  fold_k<K>   : the delivered kernel (wait-free last-arrival fold, counters zeroed per call), K patched,
                plus an m<=256 row (128x192 tiles, split 4: 64 tiles x 4 = 256 workgroups)
  sk1_k<K>    : the same tiles with split_k = 1 (no fold, no counters; a tile walks all of K)
  reduce_k<K> : the same tiles and splits, each split stores its fp32 partial row-major to a workspace
                and exits; a separate reduce (torch sum over the split axis, fixed order) writes out
Run once: python3 make_variants.py   (writes the folders beside this file)
"""
import json, re, sys
from pathlib import Path

SRC = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k16384/bcdd859c59f09017.json"
HERE = Path(__file__).resolve().parent

CONF_OLD = """        32: (32, 96, 2, 2, 8, 4, 1),
        64: (64, 96, 4, 2, 6, 4, 1),
        128: (128, 192, 4, 2, 4, 8, 3),
"""
CONF_FOLD = CONF_OLD + "        256: (128, 192, 4, 2, 4, 4, 3),\n"
CONF_SK1 = """        32: (32, 96, 2, 2, 8, 1, 1),
        64: (64, 96, 4, 2, 6, 1, 1),
        128: (128, 192, 4, 2, 4, 1, 3),
        256: (128, 192, 4, 2, 4, 1, 3),
"""

FOLD_START = "        counter = _global_ptr(S, bid * (_COUNTER_LINE * 4))\n"
FOLD_END = "    @flyc.jit\n"
REDUCE_EPI = """        # separate-reduce arm: each split stores its fp32 partial row-major into plane s_idx
        for f in range_constexpr(NF):
            frag = fx.arith.unwrap(c_frags[f])
            col = n_off + warp_n + (f % NS) * 16 + lane % 16
            r0 = row0(warp_m, f)
            for e in range_constexpr(4):
                row = r0 + e
                ok = row < fx.Int32(m)
                woff = arith.select(
                    ok, fx.Int32(((s_idx * m + row) * n + col) * 4), fx.Int32(_OOB)
                )
                _bstore(vector.extract(frag, [], [e]), w_rsrc, woff)

"""
RUN_OLD = """    if ws_numel:
        ws = torch.empty((ws_numel,), dtype=torch.float32, device=a.device)
        counters = torch.zeros((_COUNTER_BYTES,), dtype=torch.uint8, device=a.device)
    compiled("""
RUN_RED = """    if ws_numel:
        ws = torch.empty((ws_numel,), dtype=torch.float32, device=a.device)
    compiled("""
RUN_TAIL_OLD = """        fx.Stream(torch.cuda.current_stream(a.device)),
    )
"""


def main():
    src = json.load(open(SRC))["kernel"]["sources"][0]["content"]
    assert CONF_OLD in src and FOLD_START in src and RUN_OLD in src
    for K in (16384, 4096):
        base = src.replace("_K = 16384\n", f"_K = {K}\n")
        variants = {"fold": base.replace(CONF_OLD, CONF_FOLD), "sk1": base.replace(CONF_OLD, CONF_SK1)}
        red = base.replace(CONF_OLD, CONF_FOLD)
        i, j = red.index(FOLD_START), red.index(FOLD_END)
        red = red[:i] + REDUCE_EPI + red[j:]
        red = red.replace("ws_numel = SPLIT * PLANE * _WARP * LANE_BYTES // 4",
                          "ws_numel = SPLIT * m * n")
        red = red.replace(RUN_OLD, RUN_RED)
        k_tail = red.rindex(RUN_TAIL_OLD)
        red = red[:k_tail] + RUN_TAIL_OLD + (
            "    if ws_numel:\n"
            "        m = a.shape[0]\n"
            "        out.copy_(ws[: ws_numel].view(-1, m, _N).sum(0))\n") + red[k_tail + len(RUN_TAIL_OLD):]
        variants["reduce"] = red
        for name, text in variants.items():
            d = HERE / f"{name}_k{K}"
            d.mkdir(exist_ok=True)
            (d / "kernel.py").write_text(text)
            print(d)


if __name__ == "__main__" and "full" not in sys.argv:
    main()


# check_3: split-K 1 with tiles small enough to fill all 256 CUs (m 128: 32x96 -> 256 tiles; m 256: 64x96 -> 256 tiles)
CONF_SK1_FULL = """        32: (32, 96, 2, 2, 8, 1, 1),
        64: (64, 96, 4, 2, 6, 1, 1),
        128: (32, 96, 2, 2, 8, 1, 1),
        256: (64, 96, 4, 2, 6, 1, 1),
"""


def full():
    src = json.load(open(SRC))["kernel"]["sources"][0]["content"]
    for K in (16384, 4096):
        d = HERE / f"sk1full_k{K}"
        d.mkdir(exist_ok=True)
        (d / "kernel.py").write_text(src.replace("_K = 16384\n", f"_K = {K}\n").replace(CONF_OLD, CONF_SK1_FULL)
                                    .replace("_COUNTER_BYTES = 64 *", "_COUNTER_BYTES = 256 *"))
        print(d)


if __name__ == "__main__" and "full" in sys.argv:
    full()
