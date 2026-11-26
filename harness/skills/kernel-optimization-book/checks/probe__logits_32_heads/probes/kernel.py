"""Probe 'read' of fp8 paged MQA logits, 32 heads (see probe_core.py). CONFIG sets the grid (G workgroups of W waves),
the pages in flight per wave (D), the page list ('refs': every block-table entry; 'distinct': each page once), the
references computed per loaded page (R) and the launches per call; probe.py builds its arms from probe_core.runner."""
import importlib.util, os

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("probe_core_read", os.path.join(_here, "probe_core.py"))
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)

CONFIG = {"G": 512, "W": 4, "D": 2, "source": "refs", "R": 1, "kernels": 1}


def run(**call):
    c = CONFIG
    return core.runner("read", c["G"], c["W"], c["D"], c["kernels"], c["source"], c["R"])(**call)
