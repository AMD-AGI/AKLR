"""FlyDSL probe of rocdl.cvt_scalef32_pk_bf16_fp8: thread i reads int32 word i (four e4m3 codes) and writes the
lo pair (hi=False) to out[2i] and the hi pair (hi=True) to out[2i+1], each as a packed vec<2 x bf16> bitcast to
int32. `scale_of` builds the scale operand from a Python float, so callers can pass the forms the page names."""
import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import rocdl
from flydsl.expr.typing import T, Int32
from flydsl.expr.typing import Vector as Vec


def _word(w, form):
    return w.ir_value() if form == "ir_value" else w


def _scale(scale, form):
    if form == "ir_value":
        return fx.Float32(scale).ir_value()
    if form == "fx":
        return fx.Float32(scale)
    return scale


def build(scale=1.0, scale_form="ir_value", word_form="ir_value"):
    @flyc.kernel
    def probe(src, out):
        i = fx.thread_idx.x
        sb = fx.get_iter(src)
        ob = fx.get_iter(out)
        word = Vec(fx.ptr_load(fx.add_offset(sb, i), T.vec(1, T.i32)))
        w = _word(fx.Int32(word[0]), word_form)
        s = _scale(scale, scale_form)
        for k, sel in enumerate((False, True)):
            pk = Vec(rocdl.cvt_scalef32_pk_bf16_fp8(T.vec(2, T.bf16), w, s, sel))
            fx.ptr_store(Vec.from_elements([fx.Int32(pk.bitcast(Int32)[0])], Int32),
                         fx.add_offset(ob, i * 2 + k))

    @flyc.jit
    def launch(src, out, stream: fx.Stream):
        probe(src, out).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


def convert(launch, words):
    out = torch.full((128,), -1, dtype=torch.int32, device="cuda")
    launch(words, out, fx.Stream(torch.cuda.current_stream()))
    torch.cuda.synchronize()
    return out
