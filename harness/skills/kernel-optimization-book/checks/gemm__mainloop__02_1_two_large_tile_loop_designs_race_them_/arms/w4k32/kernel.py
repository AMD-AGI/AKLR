"""4-wave arm: 256x256x32 tile, 4-stage LDS ring, 256 threads, waves 2x2 (a 128x128 block per wave, one wave per SIMD), full-tile
2-stage LDS pipeline with the K loop unrolled at compile time (the builder's full-tile kernel)."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("kb_arms_base_" + __name__.replace(".", "_"),
                                               Path(__file__).resolve().parent.parent / "base.py")
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
make_run = _base.make_run

CFG = (256, 256, 32, 4, 2, 2, 4, False, False, False, 2, 7)
run = make_run(CFG)
