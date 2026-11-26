"""Probe 'readcompute' of the bf16 GEMM out = a @ b.T (see probe_core.py one folder up). CONFIG sets the grid (G
workgroups, or one per BM x BN tile), the waves per workgroup (W), the loads or MFMAs per loop iteration (D) and the
number of launches; probe.py passes its own through runner()."""
import importlib.util, os

_core = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "probe_core.py")
_spec = importlib.util.spec_from_file_location("gemm_large_m_probe_core", _core)
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)

CONFIG = {"G": 256, "W": 4, "D": 4, "BM": 128, "BN": 192, "even": False, "kernels": 1}


def runner(**kw):
    return core.runner("readcompute", **{**CONFIG, **kw})


def run(**call):
    return runner()(**call)
