"""Runtime vs static block dims. argv: mode lanes [graph]. Prints one JSON line."""
import os, sys, json, torch
import flydsl.compiler as flyc
import flydsl.expr as fx

mode, lanes = sys.argv[1], int(sys.argv[2])
graph = len(sys.argv) > 3 and sys.argv[3] == "graph"
kb_kw = {"known_block_size": [lanes, 1, 1]} if mode == "known" else {}

@flyc.kernel(**kb_kw)
def k(O: fx.Tensor):
    i = fx.block_idx.x * 0 + fx.thread_idx.x
    o = fx.logical_divide(O, fx.make_layout(1, 1))
    copy = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
    r = fx.make_rmem_tensor(1, fx.Float32)
    r.store(fx.full(1, 1.0, fx.Float32) if hasattr(fx, "full") else r.load() * 0.0 + 1.0)
    fx.copy_atom_call(copy, r, fx.slice(o, (None, i)))

if mode == "static":
    @flyc.jit
    def f(O: fx.Tensor, n: fx.Int32, stream: fx.Stream):
        k(O).launch(grid=(1, 1, 1), block=(lanes, 1, 1), stream=stream)
else:
    @flyc.jit
    def f(O: fx.Tensor, n: fx.Int32, stream: fx.Stream):
        k(O).launch(grid=(1, 1, 1), block=(n, 1, 1), stream=stream)

out = torch.full((1024,), -1.0, device="cuda")
res = {"mode": mode, "lanes": lanes, "graph": graph}
try:
    if graph:
        f(torch.full((1024,), -1.0, device="cuda"), min(lanes, 256), torch.cuda.current_stream())  # compile outside capture (a runtime block of <= 256 launches)
        torch.cuda.synchronize()
        try:
            torch.cuda.synchronize()
            res["after_warm"] = "ok"
        except Exception as e:
            res["after_warm"] = type(e).__name__
        try:
            g = torch.cuda.CUDAGraph(keep_graph=True)
        except TypeError:
            g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        with torch.cuda.graph(g, stream=s):
            f(out, lanes, s)
        try:
            import ctypes
            hip = ctypes.CDLL("libamdhip64.so")
            n = ctypes.c_size_t(0)
            rc = hip.hipGraphGetNodes(ctypes.c_void_p(g.raw_cuda_graph()), None, ctypes.byref(n))
            res["graph_nodes"] = int(n.value) if rc == 0 else f"rc={rc}"
        except Exception as e:
            res["graph_nodes"] = f"n/a: {type(e).__name__}: {e}"[:100]
        g.replay(); torch.cuda.synchronize()
        res["replay"] = "ok"
    else:
        f(out, lanes, torch.cuda.current_stream())
        torch.cuda.synchronize()
        res["sync"] = "ok"
    res["written"] = int((out[:lanes] == 1.0).sum().item())
    res["next_torch_op"] = "ok"
except Exception as e:
    res["error"] = f"{type(e).__name__}: {str(e)[:120]}"
try:
    x = torch.ones(8, device="cuda") + 1; torch.cuda.synchronize(); res["later_op"] = "ok"
except Exception as e:
    res["later_op"] = f"{type(e).__name__}: {str(e)[:80]}"
print("RESULT " + json.dumps(res))
