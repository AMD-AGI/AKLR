"""Probe 'compute' of the fused MoE (see probe_core.py one folder up). CONFIG sets the spread (S workgroups of W waves
per expert, or G workgroups for launch/write), the loads in flight per wave (D), whether the work is split into
the two stages' launches, and the number of launches; probe.py sets it before each reading."""
import importlib.util, os

_core = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "probe_core.py")
_spec = importlib.util.spec_from_file_location("moe_probe_core", _core)
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)

CONFIG = {"S": 4, "W": 4, "D": 4, "split": False, "kernels": 1, "G": 256, "route": True, "aux": 0}


def runner(**kw):
    cfg = {**CONFIG, **kw}
    return core.runner("compute", **cfg)


def run(**call):
    return runner()(**call)
