"""gemm/small_m.md section 7, line 455 (no evidence cited):

"A process does not see a table edit after its first lookup. The lookup reads the file AITER_CONFIG_GEMM_BF16 names
or, by default, a merged copy under /tmp/aiter_configs/ built once per process (AITER_CONFIGS.get_config_file,
aiter/jit/core.py, also cached), so an edit to a source CSV shows only in a new process. Measured, with
AITER_CONFIG_GEMM_BF16 naming the edited file: the edit showed only after both get_GEMM_A16W16_config_ and
get_GEMM_A16W16_config were cleared. A captured graph never sees it: capture after the table is final."

A child process with AITER_CONFIG_GEMM_BF16 naming a one-row table of its own (N=6144, K=4096, M=96, libtype
torch) looks the row up, the file is edited (libtype -> hipblaslt), and the lookup is repeated with no cache
cleared, with each of the two caches cleared alone, with both cleared; then a fresh process looks it up. Each value
is 1 when the lookup returned the edited libtype. No GPU timing: the lookup is CPU work.
"""
import json
import os
import subprocess
import sys
import tempfile
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__small_m__07_7_aiter_s_tuned_table_at_small_m", "page": "gemm/small_m.md",
        "statements": [455]}

HEADER = "gfx,cu_num,M,N,K,bias,dtype,outdtype,scaleAB,bpreshuffle,libtype,solidx,splitK,us,kernelName,err_ratio,tflops,bw"

CHILD = r"""
import json, os, sys
import aiter.tuned_gemm as tg
path = sys.argv[1]
gfx, cu = tg.get_gfx_runtime(), tg.get_cu_num()
def row(lib):
    return f"{gfx},{cu},96,6144,4096,False,torch.bfloat16,torch.bfloat16,False,False,{lib},0,0,10.0,,0.0,0,0\n"
def look():
    return tg.get_GEMM_A16W16_config(96, 6144, 4096, False, "torch.bfloat16", "torch.bfloat16")["libtype"]
mode = sys.argv[2]
if mode == "fresh":
    print(json.dumps({"fresh": look() == "hipblaslt"})); sys.exit()
first = look()
header = open(path).read().splitlines()[0]
open(path, "w").write(header + "\n" + row("hipblaslt"))
out = {"first_is_torch": first == "torch", "no_clear": look() == "hipblaslt"}
tg.get_GEMM_A16W16_config.cache_clear()
out["outer_cleared"] = look() == "hipblaslt"
tg.get_GEMM_A16W16_config_.cache_clear()
out["inner_after_outer_cleared"] = look() == "hipblaslt"   # outer cache filled again above: inner alone
tg.get_GEMM_A16W16_config.cache_clear()
out["both_cleared"] = look() == "hipblaslt"
out["file_read"] = tg.AITER_CONFIGS.AITER_CONFIG_GEMM_BF16_FILE
print(json.dumps(out))
"""


def child(path, mode):
    env = dict(os.environ, AITER_CONFIG_GEMM_BF16=path)
    done = subprocess.run([sys.executable, "-c", CHILD, path, mode], env=env, capture_output=True, text=True,
                          timeout=600)
    lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
    if not lines:
        raise RuntimeError(done.stderr[-2000:])
    return json.loads(lines[-1])


def run():
    import aiter.tuned_gemm as tg
    gfx, cu = tg.get_gfx_runtime(), tg.get_cu_num()
    folder = tempfile.mkdtemp(prefix="kb455_")
    path = os.path.join(folder, "table.csv")
    with open(path, "w") as f:
        f.write(HEADER + "\n" + f"{gfx},{cu},96,6144,4096,False,torch.bfloat16,torch.bfloat16,False,False,"
                                "torch,0,0,10.0,,0.0,0,0\n")
    seen = child(path, "edit")
    seen["new_process"] = child(path, "fresh")["fresh"]
    claimed = {"no_clear": 0, "outer_cleared": 0, "inner_after_outer_cleared": 0, "both_cleared": 1,
               "new_process": 1}
    points = [kb.value({"op": "gemm", "n": 6144, "k": 4096, "m": 96, "table": "AITER_CONFIG_GEMM_BF16 file",
                        "after": step}, [1.0 if seen[step] else 0.0],
                       what="lookup sees the edit (1/0); statement implies", claimed=None, unit="", line=455,
                       statement_implies=want)
              for step, want in claimed.items()]
    # control: the first lookup read the unedited row
    points.append(kb.value({"op": "gemm", "n": 6144, "k": 4096, "m": 96, "after": "first lookup (control)"},
                           [1.0 if seen["first_is_torch"] else 0.0], what="first lookup read the unedited row (1/0)",
                           unit="", line=455, control=True))
    return {"points": points, "file_read": seen.get("file_read"),
            "finding": json.dumps({k: seen[k] for k in claimed})}
