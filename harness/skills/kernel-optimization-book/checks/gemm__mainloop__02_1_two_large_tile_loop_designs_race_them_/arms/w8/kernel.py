"""8-wave arm: 256x256x64 tile, 512 threads, waves 2x4, two half-tile wave groups in ping-pong (two waves per SIMD),
compiler-scheduled K loop. p3B's m=16384 configuration (aiter's half-tile interleaved kernel)."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("kb_arms_base_" + __name__.replace(".", "_"),
                                               Path(__file__).resolve().parent.parent / "base.py")
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
make_run = _base.make_run

CFG = (256, 256, 64, 2, 2, 4, 2, True, True, False, 17, 22)
run = make_run(CFG)
