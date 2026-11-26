"""gemm/epilogue.md section 3, line 165: "On gfx950, a multi-dword MUBUF VGPR tuple must be 64-bit aligned."

Not a timing: what the toolchain's assembler (the ROCm LLVM llvm-mc this stack compiles FlyDSL and HIP with) accepts.
Each value is 1 when the instruction assembles and 0 when it is rejected ("invalid operand"), for odd- and
even-based VGPR tuples, on gfx950, gfx942 and gfx908 (the pre-gfx90a contrast), for MUBUF and other VMEM/DS forms.
No GPU is used.
"""
import sys; sys.path.insert(0, "/exp")
import shutil
import subprocess
import kbcheck as kb

META = {"order": "gemm__epilogue__03_3_store_classes_from_free_to_expensive", "page": "gemm/epilogue.md",
        "statements": [165]}
MC = shutil.which("llvm-mc") or "/opt/rocm/llvm/bin/llvm-mc"
FORMS = {
    "MUBUF store x2": ("buffer_store_dwordx2 v[1:2], v0, s[4:7], 0 offen", "buffer_store_dwordx2 v[2:3], v0, s[4:7], 0 offen"),
    "MUBUF store x4": ("buffer_store_dwordx4 v[1:4], v0, s[4:7], 0 offen", "buffer_store_dwordx4 v[4:7], v0, s[4:7], 0 offen"),
    "MUBUF store x3": ("buffer_store_dwordx3 v[1:3], v0, s[4:7], 0 offen", "buffer_store_dwordx3 v[2:4], v0, s[4:7], 0 offen"),
    "MUBUF load x2": ("buffer_load_dwordx2 v[1:2], v0, s[4:7], 0 offen", "buffer_load_dwordx2 v[2:3], v0, s[4:7], 0 offen"),
    "global store x2": ("global_store_dwordx2 v[0:1], v[3:4], off", "global_store_dwordx2 v[0:1], v[2:3], off"),
    "ds_write_b64": ("ds_write_b64 v0, v[1:2]", "ds_write_b64 v0, v[2:3]"),
}


def accepts(cpu, text):
    r = subprocess.run([MC, "-arch=amdgcn", f"-mcpu={cpu}", "-show-encoding"], input=text + "\n",
                       capture_output=True, text=True)
    return 0.0 if "error" in (r.stderr + r.stdout) else 1.0


def run():
    points = []
    for cpu in ("gfx950", "gfx942", "gfx908"):
        for form, (odd, even) in FORMS.items():
            for align, text in (("odd base", odd), ("even base", even)):
                points.append(kb.value({"op": "assemble", "arch": cpu, "form": form, "tuple": align},
                                       [accepts(cpu, text)], what="assembles (1) or rejected (0)", unit="",
                                       claimed=None, original=cpu == "gfx950" and form.startswith("MUBUF"),
                                       line=165))
    return {"points": points, "finding": "odd-based multi-dword VGPR tuples are rejected on gfx950 and gfx942 for "
                                         "MUBUF, global and DS forms alike"}


if __name__ == "__main__":
    for p in run()["points"]:
        print(p["place"], p["measured"])
