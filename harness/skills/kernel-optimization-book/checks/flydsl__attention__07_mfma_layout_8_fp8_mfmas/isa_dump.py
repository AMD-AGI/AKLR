"""Run under FLYDSL_DUMP_IR=1: compile and launch cvt_probe once so its final ISA is written."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import cvt_probe

cvt_probe.convert(cvt_probe.build(), torch.zeros(64, dtype=torch.int32, device="cuda"))
