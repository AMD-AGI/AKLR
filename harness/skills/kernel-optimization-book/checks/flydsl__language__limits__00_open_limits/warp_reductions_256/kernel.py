from .rms import run_with


def run(**kw):
    run_with("warp_reductions", 256, **kw)
