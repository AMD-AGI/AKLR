# writes handoff/arms.inc: one extern "C" kernel per (DOSE, PLACE, DEPTH, FENCE)
import itertools, pathlib
lines = []
for dose, place, depth, fence in itertools.product((0, 1, 2, 4, 6, 8), (0, 1), (2, 4, 8), (0, 1)):
    n = f"ho_d{dose}_p{place}_r{depth}_f{fence}"
    lines.append(f'extern "C" __global__ __launch_bounds__(256) void {n}(const u32x4* in, float* out, int steps) '
                 f'{{ body<{dose}, {place}, {depth}, {fence}>(in, out, steps); }}')
pathlib.Path(__file__).with_name("arms.inc").write_text("\n".join(lines) + "\n")
