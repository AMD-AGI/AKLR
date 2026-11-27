# writes arms.inc beside it: one extern "C" kernel per (PLACE, PRESS, NL, DIST)
import itertools, pathlib
lines = []
for place, press, nl, dist in itertools.product((0, 1, 2, 3), (0, 160, 224, 256), (8,), (1, 2)):
    n = f"lw_p{place}_v{press}_l{nl}_d{dist}"
    lines.append(f'extern "C" __global__ __launch_bounds__(256) void {n}(const u32x4* in, const u32x4* gl, float* out, '
                 f'int steps) {{ body<{place}, {press}, {nl}, {dist}>(in, gl, out, steps); }}')
pathlib.Path(__file__).with_name("arms.inc").write_text("\n".join(lines) + "\n")
