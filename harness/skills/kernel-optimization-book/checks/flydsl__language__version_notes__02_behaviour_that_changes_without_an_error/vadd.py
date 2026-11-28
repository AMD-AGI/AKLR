"""The vectorAdd of FlyDSL's examples/01-vectorAdd.py (8x16 lanes, float4 per lane, block 128), built once per
compile hint set under its own kernel name, so each variant's dumped ISA can be read back."""
import flydsl.compiler as flyc
import flydsl.expr as fx


def make(tag: str, hints: dict | None):
    @flyc.kernel(name=f"vadd_{tag}")
    def kern(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, tiled_copy: fx.TiledCopy):
        tid = fx.thread_idx.x
        bid_x, bid_y = fx.block_idx.x, fx.block_idx.y
        M, N = A.shape.unpack()
        idC = fx.make_view((0, 0), fx.make_identity_layout((M, N)))
        TileMN = tiled_copy.tile_mn
        gA = fx.flat_divide(A, TileMN)[None, None, bid_x, bid_y]
        gB = fx.flat_divide(B, TileMN)[None, None, bid_x, bid_y]
        gC = fx.flat_divide(C, TileMN)[None, None, bid_x, bid_y]
        cC = fx.flat_divide(idC, TileMN)[None, None, bid_x, bid_y]
        thr_copy = tiled_copy.get_slice(tid)
        thr_gA = thr_copy.partition_S(gA)
        thr_gB = thr_copy.partition_S(gB)
        thr_gC = thr_copy.partition_D(gC)
        thr_cC = thr_copy.partition_S(cC)[(0, None), None, None]
        thr_rA = fx.make_fragment_like(thr_gA)
        thr_rB = fx.make_fragment_like(thr_gB)
        thr_rC = fx.make_fragment_like(thr_gC)
        thr_pC = fx.make_fragment_like(thr_cC, dtype=fx.Boolean)
        for a in fx.range_constexpr(fx.size(thr_pC.shape).unpack()):
            thr_pC[a] = fx.elem_less(thr_cC[a], (M, N))
        copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        fx.copy(copy_atom, thr_gA, thr_rA, pred=thr_pC)
        fx.copy(copy_atom, thr_gB, thr_rB, pred=thr_pC)
        thr_rC.store(thr_rA.load() + thr_rB.load())
        fx.copy(copy_atom, thr_rC, thr_gC, pred=thr_pC)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        tiled_copy = fx.make_tiled_copy_tv(copy_atom, fx.make_ordered_layout((8, 16), order=(1, 0)),
                                           fx.make_ordered_layout((1, 4), order=(0, 1)))
        tile_m, tile_n = tiled_copy.tile_mn.unpack()
        M, N = A.shape.unpack()
        kern(A, B, C, tiled_copy).launch(grid=((M + tile_m - 1) // tile_m, (N + tile_n - 1) // tile_n, 1),
                                         block=(128, 1, 1), stream=stream)

    return flyc.compile[hints] if hints else flyc.compile, launch
