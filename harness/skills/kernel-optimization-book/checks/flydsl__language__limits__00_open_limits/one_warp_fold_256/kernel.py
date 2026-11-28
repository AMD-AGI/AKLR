from .rms import run_with


def run(**kw):
    run_with("one_warp_fold", 256, **kw)
