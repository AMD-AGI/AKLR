"""Writes the kernel variants this order's checks load: the delivered bf16 GEMM N6144 K7168
(d0569f6d21f1ccad) with one knob changed each. Run once; the folders are kept beside the checks."""
import json, pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent
SRC = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k7168/d0569f6d21f1ccad.json"
src = json.loads(pathlib.Path(SRC).read_text())["kernel"]["sources"][0]["content"]

def must(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)

KNOBS = '_DMA_MODE = "{dma}"  # 4-wave: "slot" (delivered), "head", "icount"\n_RD_SHIFT = {rd}\n_SPREAD8 = {sp}\n_FORCE8 = {f8}\n_NOSCHED = {ns}\n_FORCE4 = {f4}\n'

def variant(name, dma="slot", rd=0, sp=0, f8=False, ns=False, k=7168, f4=False):
    t = must(src, "_GROUP_M = 4\n", "_GROUP_M = 4\n" + KNOBS.format(dma=dma, rd=rd, sp=sp, f8=f8, ns=ns, f4=f4))
    t = must(t, "_K = 7168\n", f"_K = {k}\n")
    # 4-wave: where the fragment reads and the G2S DMAs of a half go
    t = must(t, "            rd0 = _RD_OFF if dmas else 0\n",
             "            rd0 = (_RD_OFF if dmas else 0) + (_RD_SHIFT if dmas else 0)\n")
    t = must(t, "                slots.setdefault(q * (total // len(dmas)), []).append((dmas[q], False))\n",
             "                slots.setdefault(_dma_slot(q, len(dmas), total, rd0, len(reads)), []).append((dmas[q], False))\n")
    t = must(t, "def _build4(m, BM, BN, GROUP_N):\n", '''def _dma_slot(q, nd, total, rd0, nr):
    """MFMA slot after which DMA q of nd goes."""
    if _DMA_MODE == "head":
        return 0
    if _DMA_MODE == "icount":
        # even over the instruction stream (MFMAs and fragment reads), not over the MFMAs
        stream = []
        reads = {min(rd0 + i * _RD_GAP, total - 1) for i in range(nr)}
        for t in range(total):
            stream.append(t)
            stream += [t] * sum(1 for i in range(nr) if min(rd0 + i * _RD_GAP, total - 1) == t)
        return stream[q * len(stream) // nd]
    return q * (total // nd)


def _build4(m, BM, BN, GROUP_N):
''')
    # 8-wave: the step's G2S DMAs either at the head (delivered) or emitted between its MFMAs, one after every
    # _SPREAD8 MFMAs from the first on (a tail DMA that only some waves issue stays at the head)
    t = must(t, '''        def dma(rsrc, lds_ptr, goff, pol="sc0"):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, goff, rsrc],
                f"s_mov_b32 m0, $0\\n\\tbuffer_load_dwordx4 $1, $2, 0 offen {pol} lds",
                "s,v,s",
                has_side_effects=True,
            )
''', '''        _q = {"on": False, "ops": []}

        def dma_now(rsrc, lds_ptr, goff, pol="sc0"):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, goff, rsrc],
                f"s_mov_b32 m0, $0\\n\\tbuffer_load_dwordx4 $1, $2, 0 offen {pol} lds",
                "s,v,s",
                has_side_effects=True,
            )

        def dma(rsrc, lds_ptr, goff, pol="sc0"):
            if const_expr(_SPREAD8 > 0 and _q["on"]):
                _q["ops"].append(functools.partial(dma_now, rsrc, lds_ptr, goff, pol))
            else:
                dma_now(rsrc, lds_ptr, goff, pol)
''')
    t = must(t, '''                if const_expr(ii == count - 1 and tail < WAVES):
                    if wid_s < fx.Int32(tail):
                        dma(rsrc, lds_p, goff, pol)
''', '''                if const_expr(ii == count - 1 and tail < WAVES):
                    if wid_s < fx.Int32(tail):
                        dma_now(rsrc, lds_p, goff, pol)
''')
    t = must(t, '''                        out[i * NS + j] = rocdl.mfma_f32_16x16x32_bf16(
                            T.vec(4, T.f32),
                            [a_fr[i], b_fr[j], out[i * NS + j], 0, 0, 0],
                        )
''', '''                        out[i * NS + j] = rocdl.mfma_f32_16x16x32_bf16(
                            T.vec(4, T.f32),
                            [a_fr[i], b_fr[j], out[i * NS + j], 0, 0, 0],
                        )
                        if const_expr(_SPREAD8 > 0 and (i * NS + j + 1) % _SPREAD8 == 0 and _q["ops"]):
                            _q["ops"].pop(0)()
                            rocdl.sched_barrier(0)
            for op in _q["ops"]:
                op()
            _q["ops"].clear()
''')
    t = must(t, '''                barrier((STAGES - 2) * WAIT)
                dma_b(kpos(k_offset + (STAGES - 1)), wst)
                dma_a(kpos(k_offset + (STAGES - 1)), wst)
''', '''                barrier((STAGES - 2) * WAIT)
                _q["on"] = True
                dma_b(kpos(k_offset + (STAGES - 1)), wst)
                dma_a(kpos(k_offset + (STAGES - 1)), wst)
                _q["on"] = False
''')
    # the delivered step's sched_group_barrier list puts every VMEM first: a spread step fences instead
    t = must(t, """                new = compute(cur, frags)
                hot_loop_scheduler()
""", """                new = compute(cur, frags)
                if const_expr(_SPREAD8 == 0 and not _NOSCHED):
                    hot_loop_scheduler()
                else:
                    rocdl.sched_barrier(0)
""")
    t = must(t, "    if m > max(_CONFIGS):\n", "    if (m > max(_CONFIGS) or _FORCE4) and not _FORCE8:\n")
    t = must(t, "            m, *_CONFIGS[min(bound for bound in _CONFIGS if m <= bound)]\n",
             "            m, *_CONFIGS[min([bound for bound in _CONFIGS if m <= bound] or [max(_CONFIGS)])]\n")
    d = HERE / name
    d.mkdir(exist_ok=True)
    (d / "kernel.py").write_text(t)

variant("w4_slot")                    # delivered placement (copy)
variant("w4_head", dma="head")
variant("w4_icount", dma="icount")
variant("w4_late2", rd=2)
variant("w8_head", f8=True)
variant("w8_spread1", sp=1, f8=True)
variant("w8_spread4", sp=4, f8=True)
variant("w8_head_nosched", ns=True, f8=True)  # head placement under the spread arms' fences: their control
for v, kw in (("w4_slot", {}), ("w4_head", {"dma": "head"}), ("w4_icount", {"dma": "icount"}), ("w4_late2", {"rd": 2})):
    variant(v + "_k2048", k=2048, **kw)
for v, kw in (("w4_slot", {}), ("w4_head", {"dma": "head"}), ("w4_icount", {"dma": "icount"}), ("w4_late2", {"rd": 2})):
    variant(v + "_f4", f4=True, **kw)  # the 4-wave build at every m, below the 8-wave's range too
