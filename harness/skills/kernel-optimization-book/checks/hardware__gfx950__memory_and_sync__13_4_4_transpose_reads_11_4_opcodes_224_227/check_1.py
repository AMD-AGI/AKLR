"""hardware/gfx950/memory_and_sync.md, §4.4 Transpose reads (§11.4; opcodes 224-227), line 220 (no evidence cited):

  220: "Prior to executing these instructions the EXEC mask must be set to all 1's. It is required that the LDS
        address be aligned to the data size." "DS_READ_B96_TR_B6 does not require even-VGPR alignment." "The
        operation takes two instructions with different LDS addresses and VGPR destinations." Each is "Used for
        either column major matrix A or row major matrix B data load".

Functional probes, not timings. tr.hip (built here with hipcc --genco, launched through ctypes HIP module calls, card
held with kb.card()) runs one wave that issues one hand-written DS_READ_B64_TR_B16/B8/B4 or DS_READ_B96_TR_B6 (or
plain DS_READ_B64 as the foil) at a per-lane LDS byte address, under a chosen EXEC. LDS byte i holds (i >> s) & 0xff
for s = 0 and 8, so two launches name the address of every byte read. trprobe.model() is the transpose read off the
hardware: in each group of 16 lanes, with E = 64 (96) bits / element width elements per lane, lane j's element k is
element j % E of lane 16*(j//16) + (j%16)//E + (16//E)*k. Every point is a kb.value whose reading is a count of
result dwords that differ from what the place names (0 = it behaves so). Also the assembler (llvm-mc, gfx950) is asked
which first-VGPR parities it accepts.
"""
import random
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb
import trprobe as t

META = {"order": "hardware__gfx950__memory_and_sync__13_4_4_transpose_reads_11_4_opcodes_224_227",
        "page": "hardware/gfx950/memory_and_sync.md", "statements": [220]}
OP = "lds_transpose_read"
WIDTH = {"tr_b16": 16, "tr_b8": 8, "tr_b4": 4, "tr_b6_even": 6, "rd_b64": "b64 (not transpose)"}


def P(**kw):
    return {"op": OP, "line": 220, **kw}


def assembler_rejects():
    """1 if llvm-mc rejects the line, 0 if it assembles."""
    out = {}
    for line in ("ds_read_b96_tr_b6 v[1:3], v0", "ds_read_b96_tr_b6 v[2:4], v0", "ds_read_b64_tr_b16 v[1:2], v0",
                 "ds_read_b64_tr_b16 v[2:3], v0", "ds_read_b64_tr_b8 v[1:2], v0", "ds_read_b64_tr_b4 v[1:2], v0",
                 "ds_read_b64 v[1:2], v0"):
        src = Path(tempfile.mkdtemp()) / "a.s"
        src.write_text(line + "\n")
        r = subprocess.run(["/opt/rocm/llvm/bin/llvm-mc", "-arch=amdgcn", "-mcpu=gfx950", "-show-encoding", str(src)],
                           capture_output=True, text=True)
        out[line] = int("error" in r.stderr)
    return out


def run():
    rng = random.Random(220)
    points = []
    # control: the plain b64 read against the byte model, and the same TR launch twice
    lin = [8 * l for l in range(64)]
    points.append(kb.value(P(kernel="rd_b64", what="control: plain ds_read_b64 vs byte model"),
                           [t.mismatches("rd_b64", lin)], what="dwords off", unit="dwords", control=True))
    first = {s: t.launch("tr_b16", lin, shift=s) for s in (0, 8)}
    points.append(kb.value(P(kernel="tr_b16", what="control: same launch twice"),
                           [t.mismatches("tr_b16", lin, against=first)], what="dwords off", unit="dwords",
                           control=True))

    # layout model at linear and random aligned addresses (what "column-major A / row-major B" rests on)
    for k, al in (("tr_b16", 8), ("tr_b8", 8), ("tr_b4", 8), ("tr_b6_even", 16)):
        for name, ad in (("linear", [al * l for l in range(64)]),
                         ("random", [al * rng.randrange(0, 7000 // al) for _ in range(64)])):
            points.append(kb.value(P(kernel=k, element_bits=WIDTH[k], probe="layout", addresses=name),
                                   [t.mismatches(k, ad)], what="dwords off the transpose model", unit="dwords"))

    # odd first VGPR for B96_TR_B6 at run time: against the model and against the even-VGPR launch
    ad = [16 * rng.randrange(0, 480) for _ in range(64)]
    even = {s: t.launch("tr_b6_even", ad, shift=s) for s in (0, 8)}
    points.append(kb.value(P(kernel="tr_b6_odd", probe="odd VGPR v[33:35]", against="model"),
                           [t.mismatches("tr_b6_odd", ad)], what="dwords off", unit="dwords"))
    points.append(kb.value(P(kernel="tr_b6_odd", probe="odd VGPR v[33:35]", against="even v[32:34] launch"),
                           [t.mismatches("tr_b6_odd", ad, against=even)], what="dwords off", unit="dwords"))
    for line, rej in assembler_rejects().items():
        points.append(kb.value(P(probe="llvm-mc gfx950", asm=line), [rej], what="rejected (1) / assembles (0)",
                               unit="flag"))

    # address alignment: misaligned by o bytes; compare with the address as given and rounded down to 8 / 16 bytes.
    # b64 bases are odd multiples of 8 so that rounding to 8 and to 16 differ.
    for k in ("rd_b64", "tr_b16", "tr_b8", "tr_b4", "tr_b6_even"):
        offs = (0, 1, 2, 4, 8, 12) if k == "tr_b6_even" else (0, 1, 2, 4)
        for o in offs:
            base = 16 if k == "tr_b6_even" else 8
            ad = [(16 * rng.randrange(0, 480) + (0 if k == "tr_b6_even" else 8)) + o for _ in range(64)]
            for rnd in (0, 8, 16):
                points.append(kb.value(P(kernel=k, element_bits=WIDTH[k], probe="misaligned", offset_bytes=o,
                                         base_align=base, model_address=["as given", "rounded down to 8 B",
                                                                         "rounded down to 16 B"][rnd // 8]),
                                       [t.mismatches(k, ad, rounding=rnd)], what="dwords off", unit="dwords"))
    # B96 at addresses aligned to its 12-byte data size only
    ad = [12 * rng.randrange(0, 600) for _ in range(64)]
    for rnd in (0, 16):
        points.append(kb.value(P(kernel="tr_b6_even", probe="12-byte aligned addresses",
                                 model_address="as given" if not rnd else "rounded down to 16 B"),
                               [t.mismatches("tr_b6_even", ad, rounding=rnd)], what="dwords off", unit="dwords"))

    # EXEC not all ones: active lanes against the full-EXEC model (inactive lanes' address VGPRs still hold addresses),
    # and inactive lanes written
    for k in ("tr_b16", "tr_b8", "tr_b4", "tr_b6_even", "rd_b64"):
        ad = [16 * l for l in range(64)]
        for m in (0xFFFFFFFFFFFFFFFE, 0x00000000FFFFFFFF, 0x5555555555555555, 0x000000000000FFFF):
            off = t.mismatches(k, ad, execmask=m)
            got, want = t.launch(k, ad, execmask=m), t.model(k, ad, 0)
            n = t.SPEC[k][1] // 32
            ina = [(l, d) for l in range(64) if not m >> l & 1 for d in range(n)]
            written = sum(got[l][d] != 0xdeadbeef for l, d in ina)
            as_full = sum(got[l][d] == want[l][d] for l, d in ina)
            points.append(kb.value(P(kernel=k, element_bits=WIDTH[k], probe="partial EXEC", exec=hex(m)), [off],
                                   what="active-lane dwords off the full-EXEC model", unit="dwords"))
            points.append(kb.value(P(kernel=k, element_bits=WIDTH[k], probe="partial EXEC inactive", exec=hex(m),
                                     inactive_dwords=len(ina)), [written],
                                   what="inactive-lane dwords written", unit="dwords"))
            points.append(kb.value(P(kernel=k, element_bits=WIDTH[k], probe="partial EXEC inactive = full-EXEC result",
                                     exec=hex(m), inactive_dwords=len(ina)), [as_full],
                                   what="inactive-lane dwords equal to the full-EXEC result", unit="dwords"))
    return {"points": points, "finding": "All four TR opcodes follow one 16-lane transpose model bit-exactly; a "
            "misaligned address silently drops its low bits (to 8 B for B64_TR, to 16 B for B96_TR_B6, so 12 B is not "
            "enough) with no fault, unlike plain ds_read_b64 which reads unaligned; B96_TR_B6 at an odd VGPR assembles "
            "and reads the same as at an even one while odd B64_TR forms are rejected; TR reads ignore EXEC: "
            "under a partial mask active lanes are still correct and every inactive lane's destination VGPRs are "
            "overwritten with its full-EXEC result (plain ds_read_b64 leaves them untouched)."}
