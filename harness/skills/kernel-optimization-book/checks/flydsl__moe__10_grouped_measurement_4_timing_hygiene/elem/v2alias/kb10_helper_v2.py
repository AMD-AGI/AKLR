from flydsl.expr import arith


def bump(v):
    return v + arith.constant(2)
