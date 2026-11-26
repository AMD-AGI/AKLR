"""Compile one DSA producer folder at one token count with FlyDSL's ISA dump on, and print how many
`s_waitcnt vmcnt(0)` and `s_waitcnt vmcnt(N>0)` its final ISA holds (JSON). Run as a separate process by check_3:
FLYDSL_DEBUG_DUMP_ASM must be set before FlyDSL compiles. Usage: isa_count.py <kernel folder> <n_tokens>"""
import json
import os
import re
import sys
import tempfile
from pathlib import Path

dump = tempfile.mkdtemp(prefix="kb_isa_")
os.environ["FLYDSL_DEBUG_DUMP_ASM"] = "1"
os.environ["FLYDSL_DUMP_DIR"] = dump
os.environ["KBCHECK_NO_TRACER"] = "1"
sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

TEMPLATE = ("/exp/aklr/aklr/plugins/sglang/layers/dsa_backend/impls/flydsl/"
            "dsa_sparse_mla_decode_n_heads16_kv_dim576_topk2048/087d92e54bd5df50.json")
task = kb.Task.of_file(TEMPLATE)
case = [c for c in task.cases if c.startswith(f"n_tokens={sys.argv[2]},")][0]
mod = kb.load_dir(sys.argv[1])
mod.run(**task.kernel_call(case))
import torch  # noqa: E402
torch.cuda.synchronize()
isa = next(Path(dump).glob("producer*/*final_isa.s")).read_text()
waits = [int(n) for n in re.findall(r"s_waitcnt vmcnt\((\d+)\)", isa)]
print(json.dumps({"vmcnt0": sum(1 for n in waits if n == 0), "vmcnt_nonzero": sum(1 for n in waits if n > 0),
                  "dma": len(re.findall(r"buffer_load_dwordx4 .*\blds\b", isa))}))
