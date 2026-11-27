"""Run in a fresh process: build the one-store probe with aux=IntegerAttr(17) and print the ISA's buffer_store lines."""
import glob, os, sys, tempfile
d = tempfile.mkdtemp()
os.environ.update(FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DEBUG_DUMP_DIR=d, FLYDSL_RUNTIME_ENABLE_CACHE="0")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flydsl._mlir import ir
from flydsl.expr.typing import T
import probe as p
aux = int(sys.argv[1])
print("BUILD", p.store_aux_builds(lambda: ir.IntegerAttr.get(T.i32, aux)))
for f in glob.glob(d + "/**/*", recursive=True) + glob.glob(os.path.expanduser("~/.flydsl/debug/st_0/*final_isa.s")):
    if os.path.isfile(f):
        for line in open(f, errors="ignore"):
            if "buffer_store" in line:
                print("ISA", line.strip())
