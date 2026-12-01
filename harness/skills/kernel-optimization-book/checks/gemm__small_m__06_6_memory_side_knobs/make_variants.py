"""Writes the one-knob variants of delivered kernels the checks of this order load (run once; the folders it
writes are kept beside it). Every variant is the delivered kernel.py with one textual change, asserted to apply."""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMPLS = Path("/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl")
K6144 = IMPLS / "gemm_n6144_k6144/feac6650c272c5eb.json"
K4096 = IMPLS / "gemm_n6144_k4096/c735728bd507cf29.json"
K2048 = IMPLS / "gemm_n4096_k2048/1e5f6ad3b4de2f6f.json"
K1536 = IMPLS / "gemm_n6144_k1536/2ad128ac8ad9facc.json"
K512 = IMPLS / "gemm_n28672_k512/9849ffb29977d6f1.json"
N2048 = IMPLS / "gemm_n2048_k2048/340a6d0c546989bc.json"
N1024 = IMPLS / "gemm_n1024_k7168/339a1e8f35d37e20.json"
K1792 = IMPLS / "gemm_n7168_k1792/7d7726114b81911d.json"
K16384 = IMPLS / "gemm_n6144_k16384/bcdd859c59f09017.json"
N512 = IMPLS / "gemm_n512_k4096/2b317e922d5da7e6.json"
K7168 = IMPLS / "gemm_n3584_k7168/f3de6a469554a6d5.json"
K256 = IMPLS / "gemm_n163840_k256/23e2302f084044da.json"


def source(json_path):
    (src,) = [s["content"] for s in json.loads(Path(json_path).read_text())["kernel"]["sources"]
              if s["path"] == "kernel.py"]
    return src


def sub(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


def write(name, text):
    folder = HERE / name
    folder.mkdir(exist_ok=True)
    (folder / "kernel.py").write_text(text)


def main():
    s = source(K6144)
    write("k6144_b_sc0", sub(s, '_B_POL = "sc0 nt"', '_B_POL = "sc0"'))
    ks = "kstart = (bid >> fx.Int32(_XCD_BITS)) % fx.Int32(K_LOOPS)"
    for bk, st in ((512, 4), (1024, 2)):
        t = sub(s, "        8: (256, 10),", f"        8: ({bk}, {st}),")
        write(f"k6144_bk{bk}_b_nt", t)
        write(f"k6144_bk{bk}_b_sc0", sub(t, '_B_POL = "sc0 nt"', '_B_POL = "sc0"'))
    write("k6144_kstart_none", sub(s, ks, "kstart = (bid >> fx.Int32(_XCD_BITS)) * fx.Int32(0)", 2))
    write("k6144_kstart_block", sub(s, ks, "kstart = bid % fx.Int32(K_LOOPS)", 2))

    s = source(K4096)
    write("k4096_b_sc0", sub(s, '_NT = "sc0 nt"', '_NT = "sc0"'))
    write("k4096_a_nt", sub(s, 'k_bytes).result, "sc0")', 'k_bytes).result, "sc0 nt")'))
    table = re.search(r"_SKINNY = types.MappingProxyType\(\n    \{\n(.*?)\n    \}", s, re.S).group(1)

    def retable(fn):
        rows = []
        for line in table.splitlines():
            key, vals = line.strip().rstrip(",").split(": ")
            v = list(eval(vals))
            v = fn(v)
            rows.append(f"        {key}: {tuple(v)},")
        return s.replace(table, "\n".join(rows))

    write("k4096_kstart_none", retable(lambda v: v[:4] + [0] + v[5:]))      # rotate 0: every strip starts at 0
    write("k4096_kstart_r1", retable(lambda v: v[:4] + [1] + v[5:]))      # same groups, R = 1: adjacent starts
    write("k4096_kstart_block", retable(lambda v: v[:3] + [1, 1] + v[5:]))  # group 1, rotate 1: per strip
    write("k4096_plain_order", sub(s, "_as_i32(t % _XCDS * (_CUS // _XCDS) + t // _XCDS)", "_as_i32(t)"))
    write("k4096_no_preload", sub(s, '"amdgpu-kernarg-preload-count": 3', '"amdgpu-kernarg-preload-count": 0'))

    s = source(K2048)
    write("k2048_b_plain", sub(s, 'b_lds + j * threads * 16, " nt")', 'b_lds + j * threads * 16, "")'))
    s = source(K1536)
    write("k1536_b_plain", sub(s, 'b_lds + j * threads * 16, " nt")', 'b_lds + j * threads * 16, "")'))
    s = source(K512)
    write("k512_b_plain", sub(s, "buffer_load_dwordx4 $1, $2, 0 offen nt lds", "buffer_load_dwordx4 $1, $2, 0 offen lds"))

    s = source(N2048)
    write("n2048_all_nt", sub(s, "offset:{imm} sc0 lds", "offset:{imm} sc0 nt lds"))
    write("n2048_preload_flip", sub(sub(s, "return _compile_skw8(n, k, 4), False", "return _compile_skw8(n, k, 4), True"),
                                    "MT, R, lrot), MT > 1", "MT, R, lrot), not (MT > 1)"))

    s = source(N1024)
    t = sub(s, "    4: (4, 4, 8),\n    8: (4, 4, 6),\n    16: (4, 8, 6, 16, 8, 1),\n    32: (4, 8, 6, 16, None, 1),\n"
               "    64: (4, 16, 6, 16, None, 1),",
            "    4: (4, 4, 8, 16, None, 1),\n    8: (4, 4, 6, 16, None, 1),\n    16: (4, 8, 6, 16, 8, 0),\n"
            "    32: (4, 8, 6, 16, None, 0),\n    64: (4, 16, 6, 16, None, 0),")
    write("n1024_rot_flip", t)  # rotation R=1 added at m 4, 8; removed at m 16, 32, 64
    write("n1024_rot_g8r7", sub(s, "rot = fx.Int32((fx.Index(pid) * ROT) % J)",
                                "rot = fx.Int32(((fx.Index(pid) // 8) * 7) % J)"))  # 4 distinct starts, one per 8 blocks
    write("n1024_no_preload", sub(s, '"amdgpu-kernarg-preload-count": 16', '"amdgpu-kernarg-preload-count": 0'))

    s = source(K1792)
    write("k1792_no_preload", sub(s, '"amdgpu-kernarg-preload-count": 6', '"amdgpu-kernarg-preload-count": 0'))
    write("k1792_c_nt", sub(s, "aux=ir.IntegerAttr.get(T.i32, 0)", "aux=ir.IntegerAttr.get(T.i32, 2)"))
    write("k1792_pf_flip", s + (
        "\n\n_config_delivered = _config\n\n\n"
        "def _config(m):\n"
        "    # prefetch workgroups removed where the delivered table has them; first prefetched tile 7 of 14 added at m <= 14\n"
        "    c = list(_config_delivered(m))\n"
        "    c[4] = 7 if (m <= 14) else 0\n"
        "    return tuple(c)\n"))

    s = source(K256)
    for name, aux in (("k256_b_nt", 2), ("k256_b_sc0", 1)):
        t = sub(s, "\n\ndef _bstore(", "\n\ndef _bload_b(rsrc, elem_off):\n"
                f"    return rocdl.raw_ptr_buffer_load(T.bf16x8, rsrc, elem_off * _ELEM_BYTES, 0, aux={aux})\n\n\ndef _bstore(")
        write(name, sub(t, "[_bload(b_rsrc, ", "[_bload_b(b_rsrc, "))
    write("k256_xcd_runs1", sub(s, "_GROUP = 8  #", "_GROUP = 1  #"))
    write("k256_xcd_runs80", sub(s, "_GROUP = 8  #", "_GROUP = 80  #"))

    s = source(K16384)
    cfg = ("        32: (32, 96, 2, 2, 8, 4, 1),\n        64: (64, 96, 4, 2, 6, 4, 1),\n"
           "        128: (128, 192, 4, 2, 4, 8, 3),")
    sk = "_SKINNY = types.MappingProxyType({16: (128, 12, 32, 1)})"
    write("k16384_stagger0", sub(sub(s, cfg, cfg.replace(", 1),", ", 0),").replace(", 3),", ", 0),")),
                                 sk, sk.replace(", 1)}", ", 0)}")))
    write("k16384_stagger16", sub(s, cfg, cfg.replace(", 1),", ", 16),").replace(", 3),", ", 16),")))
    s = source(N512)
    write("n512_no_rot", sub(s, "rot32 = arith.index_cast(T.i32, (fx.Index(m_blk) % 2) * (NWIN // 2))",
                             "rot32 = arith.index_cast(T.i32, (fx.Index(m_blk) % 2) * 0)"))

    s = source(K7168)
    write("k7168_b_sc0", sub(s, 'pol="sc0 nt",', 'pol="sc0",'))
    write("k7168_b_first", sub(s, "return [em_a(i) for i in range(A_CNT)] + [em_b(i) for i in range(B_CNT)]",
                               "return [em_b(i) for i in range(B_CNT)] + [em_a(i) for i in range(A_CNT)]"))


if __name__ == "__main__":
    main()
