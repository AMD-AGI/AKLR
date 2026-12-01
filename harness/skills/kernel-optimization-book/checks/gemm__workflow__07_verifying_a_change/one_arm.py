"""One fresh process times one arm alone at one case (kbcheck's graph timer) and prints its median us as JSON.
Args: <arm: "p3a" | "baseline"> <case, e.g. m=2048> [readings]."""
import json, statistics, sys
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = Path(__file__).resolve().parent
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
arm, case = sys.argv[1], sys.argv[2]
readings = int(sys.argv[3]) if len(sys.argv) > 3 else 16
task = kb.Task(kb.schema_text(GEMM, axes={"n": 3072, "k": 1024}, workloads=[{"m": int(case.split("=")[1])}]))
if arm == "baseline":
    t = kb.time_baseline(task, case, readings=readings)
else:
    t = kb.time_kernel(task, kb.load_dir(HERE / "p3a").run, case, readings=readings)
print(json.dumps({"median_us": statistics.median(t)}))
