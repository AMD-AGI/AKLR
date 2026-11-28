from .rms import run_with


def run(**kw):
    run_with("raking_commutative", 1024, **kw)
