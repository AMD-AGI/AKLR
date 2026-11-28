from .rms import run_with


def run(**kw):
    run_with("slot_warp_reduce", 1024, **kw)
