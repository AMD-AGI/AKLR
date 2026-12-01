import sys; sys.path.insert(0, "/exp"); sys.path.insert(0, "/shared/checks/pitfalls__profiled_timer_floor__04_scope")
import kbcheck as kb
from spin import Spin
T = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
task = kb.Task(kb.schema_text(T, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
s = Spin()
arms = {str(n): s.arm(n) for n in (0, 1, 200, 500, 1000, 2000, 4000, 8000)}
t = kb.time_arms(task, arms, rounds=3)
import statistics
for k, v in t.items(): print(k, round(statistics.median(v), 3))
