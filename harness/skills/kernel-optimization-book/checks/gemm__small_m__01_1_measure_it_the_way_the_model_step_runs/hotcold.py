"""Shared helper of this order's checks: a 'hot' ruler beside AKLR's cold one.

AKLR's ruler (aklr.core.utils.testing.bench_cudagraph) captures, per call, ``flush_l2_cache(); fn()`` in a CUDA
graph and sums the kernel time of fn's kernels; the flush reads 1 GiB, so every call reads B from HBM (cold).
``hot(fn)`` wraps an arm so that, while that arm is being read, the flush is skipped: the graph then replays fn
on the same B back to back, B stays in L2/MALL, exactly "a benchmark that replays one weight". The arm sets the
mode on each call; bench_cudagraph calls fn once before its first flush, so every flush of an arm's graph sees
that arm's mode. Cold and hot arms can therefore be read in the same ``kb.time_arms`` rounds, paired.
"""
import aklr.core.utils.testing as _testing

_REAL_FLUSH = _testing.flush_l2_cache
_MODE = {"hot": False}


def _flush():
    if not _MODE["hot"]:
        _REAL_FLUSH()


_testing.flush_l2_cache = _flush


def hot(fn):
    def call():
        _MODE["hot"] = True
        return fn()
    return call


def cold(fn):
    def call():
        _MODE["hot"] = False
        return fn()
    return call
