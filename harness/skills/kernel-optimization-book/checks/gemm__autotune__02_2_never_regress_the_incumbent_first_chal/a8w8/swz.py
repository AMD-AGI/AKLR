"""The delivered a8w8 kernel's 8-wave 256x256 arm (n6288 k7168 builder) at any xcd_swizzle (group-of-M tile remap
after the XCD round-robin linearization; 0 = launch order): tile-order variants of one kernel."""
from .kernel import _compile_8w, _launch_8w


def make(xcd_swizzle, waves_per_eu=1):
    def run(*, a, b, a_scale, b_scale, trans_b, bias, out_dtype, out):
        _launch_8w(_compile_8w(a.shape[1], waves_per_eu, xcd_swizzle), a, b, a_scale, b_scale, out)
    return run
