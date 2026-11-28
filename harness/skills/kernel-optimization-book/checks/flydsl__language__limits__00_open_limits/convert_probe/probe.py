"""Compile one convert variant, run it, save output and dumps. Usage: probe.py <variant> <outdir>"""
import sys, os
variant, out = sys.argv[1], sys.argv[2]
os.environ["FLYDSL_DUMP_IR"] = "1"; os.environ["FLYDSL_DUMP_DIR"] = os.path.join(out, "dump")
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu

F, BF, I = fx.Float32, fx.BFloat16, fx.Int32
cvt = fx.rocdl.cvt_pk_bf16_f32

def pack_to(vals):
    return fx.Vector.from_elements(vals, F).to(BF).bitcast(I)

def body(x, y, tid):
    a = F(x[tid * 8]); b = F(x[tid * 8 + 1])
    if variant == "const_asm":
        y[tid * 4] = I(cvt(F(1.5), F(-2.25)))
    elif variant == "const_to":
        y[tid * 4] = I(pack_to([F(1.5), F(-2.25)])[0])
    elif variant == "half_asm":
        lo = I(cvt(a, F(0.0))) & I(0xFFFF)
        hi = I(cvt(b, F(0.0))) << I(16)
        y[tid * 4] = lo | hi
    elif variant == "half_to":
        y[tid * 4] = I(pack_to([a, b])[0])
    elif variant == "single_asm":
        y[tid * 4] = I(cvt(a, b))
    elif variant == "dup_asm":
        y[tid * 4] = I(cvt(a, b)) + I(cvt(a, b))
    elif variant == "twice_to":
        y[tid * 4] = I(pack_to([a, b])[0]) + I(pack_to([a, b])[0])
    elif variant == "unused_asm":
        r = I(cvt(a, b)); _unused = cvt(b, a)
        y[tid * 4] = r
    elif variant in ("vec4_to", "vec8_to"):
        n = 4 if variant == "vec4_to" else 8
        v = pack_to([F(x[tid * 8 + i]) for i in range(n)])
        for i in range(n // 2):
            y[tid * 4 + i] = I(v[i])
    elif variant == "vec8_asm":
        for i in range(4):
            y[tid * 4 + i] = I(cvt(F(x[tid * 8 + 2 * i]), F(x[tid * 8 + 2 * i + 1])))
    elif variant == "i4_asm":
        y[tid * 4] = I(F(fx.rocdl.cvt_off_f32_i4(I(tid))) * F(16.0))
    else:
        raise SystemExit("unknown variant " + variant)

@flyc.kernel(known_block_size=[64, 1, 1])
def k(x: fx.Tensor, y: fx.Tensor):
    body(x, y, gpu.thread_id("x"))

@flyc.jit
def launch(x: fx.Tensor, y: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
    k(x, y).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

g = torch.Generator().manual_seed(0)
x = torch.randn(512, generator=g).cuda(); y = torch.zeros(256, dtype=torch.int32, device="cuda")
launch(x, y); torch.cuda.synchronize()
torch.save(y.cpu(), os.path.join(out, "y.pt"))
