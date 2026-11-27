"""Line 142 on delivered kernels: a FlyDSL split-K GEMM run on CU-masked streams and beside a second launch, each
output compared bitwise with its full-GPU output on the same inputs. Run in a child process with KBCHECK_NO_TRACER=1
(AKLR's kernel tracer drops a stream's CU mask). argv[1]: JSON {"kernel": path, "m": [...], "launches": n,
"masks": [...]}. Prints one line 'RESULT <json>'."""
import json, os, sys
os.environ["KBCHECK_NO_TRACER"] = "1"
sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import kbcheck as kb
from probe import masked_stream


def main():
    cfg = json.loads(sys.argv[1])
    kernel = kb.load_impl(cfg["kernel"])
    task = kb.Task(kb.schema_text(cfg["kernel"], workloads=[{"m": m} for m in cfg["m"]]))
    streams = {"full GPU": torch.cuda.current_stream(), **{f"{n} CUs": masked_stream(n) for n in cfg["masks"]}}
    other = torch.cuda.Stream()
    res, log = [], []
    for case in task.cases:
        m = int(kb._case_axes(case)["m"])
        call = task.kernel_call(case)
        call2 = task.kernel_call(case)
        kernel.run(**call); torch.cuda.synchronize()
        ref = call["out"].clone()
        kernel.run(**call2); torch.cuda.synchronize()
        ref2 = call2["out"].clone()
        acc = kb.accuracy(task, kernel.run, case)["out"]
        for cond in list(streams) + ["full GPU + second launch beside", "16 CUs + second launch beside"]:
            s = streams[cond.split(" +")[0]]
            bad, nan, differ = 0, 0, 0
            for i in range(cfg["launches"]):
                call["out"].fill_(0); call2["out"].fill_(0)
                torch.cuda.synchronize()
                with torch.cuda.stream(s):
                    kernel.run(**call)
                if "beside" in cond:
                    with torch.cuda.stream(other):
                        kernel.run(**call2)
                torch.cuda.synchronize()
                n = int(torch.isnan(call["out"]).sum()); d = int((call["out"] != ref).sum())
                if "beside" in cond:
                    n += int(torch.isnan(call2["out"]).sum()); d += int((call2["out"] != ref2).sum())
                bad += d > 0; nan += n; differ += d
            res.append({"m": m, "stream": cond, "launches": cfg["launches"], "bad_launches": bad, "nan_elements": nan,
                        "differing_elements": differ, "snr_db_vs_baseline": acc["snr_db"]})
            log.append(f"m={m} {cond}: {bad}/{cfg['launches']} launches differ, NaN {nan}, differing {differ} (snr {acc['snr_db']:.1f})")
    print("\n".join(log), file=sys.stderr)
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
