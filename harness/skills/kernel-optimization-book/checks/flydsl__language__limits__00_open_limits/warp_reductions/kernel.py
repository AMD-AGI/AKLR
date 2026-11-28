from .rms import run_with


def run(**kw):
    run_with("warp_reductions", 1024, **kw)
