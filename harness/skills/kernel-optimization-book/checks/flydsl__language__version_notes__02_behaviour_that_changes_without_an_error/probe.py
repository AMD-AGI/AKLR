"""Compile one FlyDSL vectorAdd-style variant and print what reached the LLVM IR and the ISA, as JSON.

python3 probe.py <variant-json>   (run in a fresh process: FLYDSL_DUMP_IR / COMPILE_ONLY are read at import)
variant keys: attrs (dict for value_attrs or None), hints (dict for flyc.compile[...]), block ("static128",
"static512", "runtime"), body ("add", "exp2_fast", "exp2_default"), compile_only (bool),
launch_bs (int: with block "runtime", launch on the GPU with that block and report the error and C)
Nothing is launched: the tensors are CPU placeholders.
"""
import json, os, re, sys, tempfile
from pathlib import Path

V = json.loads(sys.argv[1])
dump = Path(tempfile.mkdtemp(prefix="fly_probe_"))
os.environ["FLYDSL_DUMP_IR"] = "1"
os.environ["FLYDSL_DUMP_DIR"] = str(dump)
os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"
os.environ.setdefault("ARCH", "gfx950")
os.environ.setdefault("FLYDSL_GPU_ARCH", "gfx950")
if V.get("compile_only"):
    os.environ["COMPILE_ONLY"] = "1"
os.environ["HOME"] = str(dump)   # no stale ~/.flydsl cache

import torch
import flydsl
import flydsl.compiler as flyc
import flydsl.expr as fx

BODY = V.get("body", "add")
ATTRS = V.get("attrs")
if ATTRS:   # JSON lists of pairs -> what convert_to_mlir_attr takes
    ATTRS = {k: (v if not isinstance(v, list) else [list(x) for x in v]) for k, v in ATTRS.items()}


@flyc.kernel
def probe_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, tiled_copy: fx.TiledCopy):
    tid = fx.thread_idx.x
    bid_x, bid_y = fx.block_idx.x, fx.block_idx.y
    M, N = A.shape.unpack()
    idC = fx.make_view((0, 0), fx.make_identity_layout((M, N)))
    TileMN = tiled_copy.tile_mn
    gA = fx.flat_divide(A, TileMN)[None, None, bid_x, bid_y]
    gB = fx.flat_divide(B, TileMN)[None, None, bid_x, bid_y]
    gC = fx.flat_divide(C, TileMN)[None, None, bid_x, bid_y]
    cC = fx.flat_divide(idC, TileMN)[None, None, bid_x, bid_y]
    thr_copy = tiled_copy.get_slice(tid)
    thr_gA = thr_copy.partition_S(gA)
    thr_gB = thr_copy.partition_S(gB)
    thr_gC = thr_copy.partition_D(gC)
    thr_cC = thr_copy.partition_S(cC)[(0, None), None, None]
    thr_rA = fx.make_fragment_like(thr_gA)
    thr_rB = fx.make_fragment_like(thr_gB)
    thr_rC = fx.make_fragment_like(thr_gC)
    thr_pC = fx.make_fragment_like(thr_cC, dtype=fx.Boolean)
    for a in fx.range_constexpr(fx.size(thr_pC.shape).unpack()):
        thr_pC[a] = fx.elem_less(thr_cC[a], (M, N))
    copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
    fx.copy(copy_atom, thr_gA, thr_rA, pred=thr_pC)
    fx.copy(copy_atom, thr_gB, thr_rB, pred=thr_pC)
    if BODY == "exp2_fast":
        thr_rC.store(fx.exp2(thr_rA.load(), fastmath="fast") + thr_rB.load())
    elif BODY == "exp2_default":
        thr_rC.store(fx.exp2(thr_rA.load()) + thr_rB.load())
    else:
        thr_rC.store(thr_rA.load() + thr_rB.load())
    fx.copy(copy_atom, thr_rC, thr_gC, pred=thr_pC)


def _launch(A, B, C, bs, stream):
    copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
    tiled_copy = fx.make_tiled_copy_tv(copy_atom, fx.make_ordered_layout((8, 16), order=(1, 0)),
                                       fx.make_ordered_layout((1, 4), order=(0, 1)))
    tile_m, tile_n = tiled_copy.tile_mn.unpack()
    M, N = A.shape.unpack()
    grid = ((M + tile_m - 1) // tile_m, (N + tile_n - 1) // tile_n, 1)
    k = probe_kernel(A, B, C, tiled_copy, value_attrs=ATTRS) if ATTRS else probe_kernel(A, B, C, tiled_copy)
    k.launch(grid=grid, block=(bs, 1, 1), stream=stream)


if V.get("block") == "runtime":
    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, bs: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        _launch(A, B, C, bs, stream)
    extra = (128,)
else:
    BS = 512 if V.get("block") == "static512" else 128
    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        _launch(A, B, C, BS, stream)
    extra = ()

out = {"flydsl": flydsl.__version__, "variant": V}
if V.get("launch_bs"):   # launch on the GPU with this runtime block: does it raise, and is C written?
    dev = torch.device("cuda")
    A = torch.randn(100, 1000, device=dev); B = torch.randn(100, 1000, device=dev); C = torch.zeros(100, 1000, device=dev)
    try:
        launch(A, B, C, V["launch_bs"]); torch.cuda.synchronize()
        out["launch_error"] = None
    except Exception as e:  # noqa: BLE001
        out["launch_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    try:
        out["c_written_fraction"] = float(((C - (A + B)).abs() < 1e-5).float().mean())
    except Exception as e:  # noqa: BLE001
        out["c_written_fraction"] = None; out["check_error"] = str(e)[:200]
    print("PROBE_JSON " + json.dumps(out)); sys.exit(0)
A = torch.randn(100, 1000); B = torch.randn(100, 1000); C = torch.zeros(100, 1000)
try:
    comp = flyc.compile[V["hints"]] if V.get("hints") else flyc.compile
    ret = comp(launch, A, B, C, *extra)
    out["returned"] = None if ret is None else type(ret).__name__
    out["error"] = None
except Exception as e:  # noqa: BLE001
    out["error"] = f"{type(e).__name__}: {str(e)[:400]}"
files = sorted(p for p in dump.rglob("*") if p.is_file())
out["stages"] = [p.name for p in files]
ll = [p for p in files if p.name.endswith("_llvm_ir.ll")]
isa = [p for p in files if "final_isa" in p.name]
rocdl = [p for p in files if "convert-gpu-to-rocdl" in p.name or "gpu.module" in p.name]
if ll:
    text = ll[0].read_text()
    out["llvm_attrs"] = sorted(set(re.findall(r'"(amdgpu-[a-z-]+|denormal-fp-math[a-z0-9-]*)"="([^"]*)"', text)))
    out["ll_exp2_calls"] = sorted(set(re.findall(r"@(llvm\.amdgcn\.exp2[.\w]*|llvm\.exp2[.\w]*|__ocml_exp2\w*)", text)))
if isa:
    t = isa[0].read_text()
    m = re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)", t)
    out["next_free_vgpr"] = int(m.group(1)) if m else None
    body = t.split(".amdhsa_kernel")[0]
    out["v_exp_f32"] = len(re.findall(r"^\s*v_exp_f32", body, re.M))
    out["v_cndmask"] = len(re.findall(r"^\s*v_cndmask", body, re.M))
    out["v_ldexp"] = len(re.findall(r"^\s*v_ldexp", body, re.M))
    m = re.search(r"\.amdhsa_float_denorm_mode_32\s+(\d+)", t)
    out["denorm_mode_32"] = int(m.group(1)) if m else None
# the gpu.func attributes right after convert-gpu-to-rocdl, and the final MLIR's llvm.func
for p in files:
    if p.suffix == ".mlir":
        t = p.read_text()
        out.setdefault("passthrough_in_stage", {})[p.name] = ("passthrough" in t, "llvm.passthrough" in t)
print("PROBE_JSON " + json.dumps(out))
