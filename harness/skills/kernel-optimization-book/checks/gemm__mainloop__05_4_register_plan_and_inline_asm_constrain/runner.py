"""Build one variant of a test kernel and run it in this process: python3 runner.py <module> <variant> <reps>.
Prints one JSON line. A memory fault or hang kills only this process; the check reads that as the outcome."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hipmicro as hm  # noqa: E402

module, name, reps = sys.argv[1], sys.argv[2], int(sys.argv[3])
src = __import__(module)
hsaco, isa, ir = hm.build(src.source(name), edit=src.edit(name), tag=name)
out = {"variant": name, "agpr_count": hm.meta(isa, "agpr_count"), "vgpr_count": hm.meta(isa, "vgpr_count"),
       **src.facts(name, isa)}
print(json.dumps({"stage": "built", **out}), flush=True)
kern = hm.Kernel(hsaco, src.kernel_name(name))
wrong, total = src.execute(kern, name, reps)
print(json.dumps({"stage": "ran", **out, "wrong": wrong, "outputs": total}), flush=True)
