"""flydsl/attention.md line 206 (schedule_sync §10 Pipelining and DMA), unmarked, no evidence id:
"Cache bits: the LDS-DMA atoms (BufferCopyLDS*, cdna4.BufferLoadAsyncLDS*, GlobalLoadAsyncLDS*) always emit
aux = 0. For nt/sc bits call rocdl.raw_ptr_buffer_load_lds(rsrc, lds_ptr, size, voffset, soffset, offset,
aux=<python int>); an MLIR attribute (ir.IntegerAttr.get(T.i32, <bits>)) is passed through as is, and any other
type, such as fx.Int32, is silently dropped (expr/rocdl/__init__.py:815-819; gemm.md § epilogue §5)."

What it decides is what a compiler emits, not a time: each DMA spelling is compiled in a fresh process
(isa_probe.py, FlyDSL's final-ISA dump), run once on the GPU to confirm the bytes land in LDS, and the cache
modifiers on its LDS-DMA instruction are read back as the aux encoding (gfx950: sc0=1, nt=2, sc1=16). Each place
gives 1 when the ISA carries exactly the bits the statement predicts and the data landed, else 0 (claimed 1).
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

META = {"order": "flydsl__attention__16_schedule_sync_10_pipelining_and_dma", "page": "flydsl/attention.md",
        "statements": [206]}
HERE = os.path.dirname(os.path.abspath(__file__))
BITS = {"sc0": 1, "nt": 2, "sc1": 16}

# spelling -> (aux handed over, aux the statement predicts in the ISA)
MODES = {
    "atom128": ("BufferCopyLDS128b atom", 0),
    "atom32": ("BufferCopyLDS32b atom", 0),
    "async128": ("cdna4.BufferLoadAsyncLDS128b atom", 0),
    "gasync128": ("cdna4.GlobalLoadAsyncLDS128b atom", 0),
    "raw_none": ("raw_ptr_buffer_load_lds, aux omitted", 0),
    "raw_int_1": ("raw_ptr_buffer_load_lds, aux=1 (python int)", 1),
    "raw_int_2": ("raw_ptr_buffer_load_lds, aux=2 (python int)", 2),
    "raw_int_17": ("raw_ptr_buffer_load_lds, aux=17 (python int)", 17),
    "raw_int_19": ("raw_ptr_buffer_load_lds, aux=19 (python int)", 19),
    "raw_attr_2": ("raw_ptr_buffer_load_lds, aux=ir.IntegerAttr 2", 2),
    "raw_attr_19": ("raw_ptr_buffer_load_lds, aux=ir.IntegerAttr 19", 19),
    "raw_fx_2": ("raw_ptr_buffer_load_lds, aux=fx.Int32(2)", 0),
    "raw_arith_2": ("raw_ptr_buffer_load_lds, aux=arith.constant(2) (MLIR Value)", 0),
}


def probe(mode):
    out = subprocess.run([sys.executable, os.path.join(HERE, "isa_probe.py"), mode], capture_output=True,
                         text=True, timeout=600, env={**os.environ, "KBCHECK_NO_TRACER": "1"})
    for line in out.stdout.splitlines():
        if line.startswith("ISA "):
            return json.loads(line[4:])
    raise RuntimeError(f"isa_probe {mode} failed: {out.stderr[-2000:]}")


def run():
    points, seen = [], []
    for mode, (spelling, want) in MODES.items():
        got = probe(mode)
        aux = sum(BITS[m] for m in got["mods"][0]) if got["dma"] else -1
        ok = 1.0 if (len(got["dma"]) == 1 and aux == want and got["landed"]) else 0.0
        seen.append(f"{mode}: aux {aux} (predicted {want}), landed {got['landed']}")
        points.append(kb.value({"op": "lds_dma", "arch": "gfx950", "spelling": spelling}, [ok],
                               what="ISA cache bits as predicted and data landed (1=yes)", claimed=1.0,
                               unit="flag", original=(mode in ("atom128", "raw_int_2", "raw_attr_2", "raw_fx_2")),
                               line=206, isa=got["dma"], isa_aux=aux, predicted_aux=want))
    # control: the same spelling compiled again in another process reads the same bits
    again = probe("raw_int_2")
    aux2 = sum(BITS[m] for m in again["mods"][0]) if again["dma"] else -1
    points.append(kb.value({"op": "lds_dma", "arch": "gfx950", "spelling": "raw_ptr_buffer_load_lds, aux=2, recompiled"},
                           [1.0 if aux2 == 2 and again["landed"] else 0.0], what="ISA cache bits as predicted and data landed (1=yes)",
                           claimed=1.0, unit="flag", control=True, line=206, isa=again["dma"], isa_aux=aux2))
    return {"points": points, "finding": "; ".join(seen)}
