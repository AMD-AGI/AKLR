"""Back-to-back ruler, run in its own process (no AKLR import, so AKLR's kernel tracer is never registered):
each reading is one CUDA graph of CALLS calls of an arm captured back to back (no cache flush between them),
replayed REPLAYS times between two CUDA events; the reading is the events' time over CALLS*REPLAYS calls.
Rounds read every arm once in a shuffled order. Set GPU_FORCE_QUEUE_PROFILING=1 in the environment for the
profiled variant (E2/E3's ruler). argv: kernel folder, rounds, comma-separated arm names, m. Prints JSON."""
import importlib, json, os, random, sys, types
import torch

folder, rounds, names, m = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(","), int(sys.argv[4])
CALLS, REPLAYS = 100, 5


def load(path):
    package = types.ModuleType("b2bk")
    package.__path__ = [path]
    sys.modules["b2bk"] = package
    return importlib.import_module("b2bk.kernel")


torch.manual_seed(0)
a = torch.randn(12, m, 512, dtype=torch.bfloat16, device="cuda")
b = torch.randn(12, 128, 512, dtype=torch.bfloat16, device="cuda")
out = torch.empty(12, m, 128, dtype=torch.bfloat16, device="cuda")
arms = {}
for name in names:
    if name.startswith("zero_"):
        t = torch.empty(int(name.split("_")[1]), dtype=torch.float32, device="cuda")
        arms[name] = (lambda t=t: t.zero_())
    elif name == "bmm_flydsl":
        run = load(folder).run
        arms[name] = lambda: run(a=a, b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=out)
    elif name == "bmm_ck":
        from aiter.ops.batched_gemm_op_bf16 import batched_gemm_bf16_CK
        arms[name] = lambda: batched_gemm_bf16_CK(a, b, bias=None, dtype=torch.bfloat16)
graphs = {}
stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    for name, fn in arms.items():
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            for _ in range(CALLS):
                fn()
        graphs[name] = g
    torch.cuda.synchronize()
    result = {name: [] for name in names}
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for index in range(-1, rounds):
        for name in random.Random(f"{index}").sample(names, k=len(names)):
            graphs[name].replay()
            start.record()
            for _ in range(REPLAYS):
                graphs[name].replay()
            end.record()
            torch.cuda.synchronize()
            if index >= 0:
                result[name].append(start.elapsed_time(end) * 1000.0 / (CALLS * REPLAYS))
print("RESULT " + json.dumps({"arms": result, "force": os.environ.get("GPU_FORCE_QUEUE_PROFILING", "")}))
