"""How mixed_moe_gemm_2stage_common_kb.py was made from the installed aiter (0.1.30.dev236+ga6c759b1f): run once.

Stage 2 (compile_mixed_moe_gemm2_common) only:
  1. ``del b_nt`` removed, and ``cache_modifier=b_nt`` put on the w2 load (``load_cell`` of ``load_b_packs_k64``):
     the builder then does what the tuned row's ``b_nt`` asks;
  2. a new argument ``bscale_cache`` (default 0) is the cache modifier of the w2-scale loads (``load_b_scale_tile``);
  3. a new argument ``block_policy``: 0 as aiter (one policy for every M-block); 1 per M-block, the w2 loads cached
     on a block whose neighbour in sorted order has the same expert (``sorted_expert_ids[blk +- 1] == expert``)
     and ``b_nt`` elsewhere: the GEMM body is emitted twice under a run-time branch; 2 a timing probe that skips
     those repeated blocks altogether (its output is wrong by design).
Every anchor must be found exactly once in the stage-2 builder, or this fails.
"""
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text()
head, sep, s2 = src.partition("def compile_mixed_moe_gemm2_common(")
assert sep


def once(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


s2 = once(s2, "    use_global_a: bool = True,\n):",
          "    use_global_a: bool = True,\n    bscale_cache: int = 0,\n    block_policy: int = 0,\n):")
s2 = once(s2, "    del b_nt\n", "    _bnt_now = [b_nt]  # the w2 loads' cache modifier, read when the body is traced\n")
s2 = once(s2, """                            offset_in_bytes=(b_elem_bytes == 1),
                        )
                        b_i64x2 = fx.Vector(b16).bitcast(i64_t)""", """                            offset_in_bytes=(b_elem_bytes == 1),
                            cache_modifier=_bnt_now[0],
                        )
                        b_i64x2 = fx.Vector(b16).bitcast(i64_t)""")
s2 = once(s2, """                @flyc.jit
                def _gemm2_valid_dispatch():
                    if guard:
                        emit_moe_gemm2_body()

                _gemm2_valid_dispatch()""", """                if const_expr(block_policy == 0):

                    @flyc.jit
                    def _gemm2_valid_dispatch():
                        if guard:
                            emit_moe_gemm2_body()

                else:
                    # a neighbour in sorted order with the same expert
                    sb = fx.Int32(sort_blk)
                    e_prev = buffer_ops.buffer_load(expert_rsrc, sort_blk - c1_p, vec_width=1, dtype=T.i32)
                    e_next = buffer_ops.buffer_load(expert_rsrc, sort_blk + c1_p, vec_width=1, dtype=T.i32)
                    has_prev = sb > fx.Int32(0)
                    has_next = (sb + fx.Int32(1)) * fx.Int32(_sort_block_m) < fx.Int32(num_valid_i32)
                    rep = (has_prev & (fx.Int32(e_prev) == fx.Int32(expert_i32))) | (
                        has_next & (fx.Int32(e_next) == fx.Int32(expert_i32))
                    )
                    single = ~rep
                    guard_rep = guard & rep
                    guard_single = guard & single

                    @flyc.jit
                    def _gemm2_valid_dispatch():
                        if guard_single:
                            emit_moe_gemm2_body()
                        if const_expr(block_policy == 1):
                            if guard_rep:
                                _emit_cached()

                _gemm2_valid_dispatch()""")
s2 = once(s2, """            def _persist_setup(mi_p, prev_expert_i32=None, prev_expert_b_base=None):""", """            def _emit_cached():
                _bnt_now[0] = 0
                emit_moe_gemm2_body()
                _bnt_now[0] = b_nt

            def _persist_setup(mi_p, prev_expert_i32=None, prev_expert_b_base=None):""")
s2 = once(s2, "def load_scale(arg_scale, rsrc, scale_info, ku, mni):",
          "def load_scale(arg_scale, rsrc, scale_info, ku, mni, cache_modifier=0):")
s2 = once(s2, "s = buffer_ops.buffer_load(rsrc, idx_pack, vec_width=1, dtype=T.i32)\n                    return fx.Vector.from_elements([s], i32_t)",
          "s = buffer_ops.buffer_load(\n                        rsrc, idx_pack, vec_width=1, dtype=T.i32, cache_modifier=cache_modifier\n                    )\n                    return fx.Vector.from_elements([s], i32_t)")
old = """                                ),
                            )
                            scale = apply_k_shift(scale, k_shift_bits)
                            b_scale_tile.append(scale)"""
s2 = once(s2, old, old.replace("                                ),\n                            )",
                               "                                ),\n                                cache_modifier=bscale_cache,\n                            )", 1))
marker = "                            scale = apply_k_shift(scale, k_shift_bits)\n                            b_scale_tile.append(scale)"
assert s2.count(marker) == 1
Path(sys.argv[2]).write_text(head + sep + s2)
