"""Fixed-plan arms of the delivered a8w8 kernel (n6288 k7168, large m): each runs one candidate of its builder
over the whole of m, so a race over them can be compared with the kernel's own static plan (``_plan``)."""
import functools

from .kernel import _compile_4w, _compile_8w, _launch_4w, _launch_8w, _small_cfg, run as plan_run  # noqa: F401


@functools.cache
def _exe(kind, n, k):
    if kind == "8w_256":
        return "8w", _compile_8w(k, 1, 8)
    if kind == "8w_208":
        return "8w", _compile_8w(k, 4, 8, 208, 7)
    if kind == "4w_128":
        tm, *rest = _small_cfg(10**6)
        return "4w", _compile_4w(n, k, tm, 128, 256, *rest)
    raise KeyError(kind)


def make(kind):
    def run(*, a, b, a_scale, b_scale, trans_b, bias, out_dtype, out):
        how, exe = _exe(kind, b.shape[0], a.shape[1])
        (_launch_4w if how == "4w" else _launch_8w)(exe, a, b, a_scale, b_scale, out)
    return run
