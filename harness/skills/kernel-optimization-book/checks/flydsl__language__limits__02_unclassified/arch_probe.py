"""What the arch-dispatched helpers see: prints "ARCH {json}" with get_rocm_arch(), the compile target, and the
s_waitcnt the waitcnt variant of kern.py compiled to (or the error). Run with the environment under test."""
import json, os, re, sys, glob
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
dump = sys.argv[1]
os.environ["FLYDSL_DUMP_DIR"] = dump
from flydsl.runtime.device import get_rocm_arch
from flydsl.compiler.backends.rocm import RocmBackend
out = {"get_rocm_arch": get_rocm_arch()}
try:
    out["target"] = RocmBackend.detect_target().arch
except Exception as e:  # noqa: BLE001
    out["target"] = f"{type(e).__name__}: {e}"[:200]
import kern  # noqa: E402
try:
    launch, args = kern.build("waitcnt", "cpu")
    launch(*args)
    isa = glob.glob(os.path.join(dump, "*", "*final_isa.s"))
    s = open(isa[0]).read() if isa else ""
    out["amdgcn_target"] = (re.findall(r'\.amdgcn_target\s+"([^"]+)"', s) or [None])[0]
    out["waitcnt_lines"] = [l.strip() for l in s.splitlines() if l.strip().startswith("s_waitcnt")]
except Exception as e:  # noqa: BLE001
    out["error"] = f"{type(e).__name__}: {e}"[:300]
print("ARCH " + json.dumps(out))
