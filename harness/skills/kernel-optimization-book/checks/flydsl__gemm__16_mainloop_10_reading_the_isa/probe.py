"""Child process of check_1: one call of a delivered FlyDSL GEMM under whatever FLYDSL_* / COMPILE_ONLY / ARCH
environment the parent gives it. Prints one JSON line: whether the kernel wrote its output (it launched), the
compile wall time of the first call, and the files under the dump and cache folders.

    python3 probe.py <impl.json> <dump_root_to_list> <cache_root_to_list>
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402


def files(root):
    root = Path(root)
    if not root.exists():
        return []
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def main():
    impl, dump_root, cache_root = sys.argv[1:4]
    import torch

    task = kb.Task(kb.schema_text(impl, axes={"n": 1024, "k": 7168}, workloads=[{"m": 16}]))
    kernel = kb.load_impl(impl)
    case = task.cases[0]
    call = task.kernel_call(case)
    outputs = [call[name] for name in task.output_names() if name in call]
    for out in outputs:
        out.fill_(float("nan"))
    torch.cuda.synchronize()
    start = time.perf_counter()
    kernel.run(**call)
    torch.cuda.synchronize()
    first_s = time.perf_counter() - start
    launched = any(not torch.isnan(out.float()).all().item() for out in outputs)
    print(json.dumps({"launched": launched, "first_call_s": first_s, "dump_files": files(dump_root),
                      "cache_files": files(cache_root)}))


if __name__ == "__main__":
    main()
