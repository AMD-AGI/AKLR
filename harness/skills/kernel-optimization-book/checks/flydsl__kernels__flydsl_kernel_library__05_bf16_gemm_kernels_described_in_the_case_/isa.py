"""The atomic instructions in the code objects FlyDSL compiled into a cache folder: each artifact's gpu.binary is
unescaped from its MLIR text, written as an ELF, disassembled with llvm-objdump, and its *_atomic_* and LDS
atomic (ds_add/ds_min/ds_max/ds_cmpst/ds_wrxchg...) instructions counted, by kernel name."""
import glob
import pickle
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ATOMIC = re.compile(r"^\s*((?:global|buffer|flat|scratch)_atomic_\w+|ds_(?:add|sub|rsub|inc|dec|min|max|and|or|xor|"
                    r"mskor|wrxchg|cmpst|cmpswap|pk_add)\w*)", re.M)


def _unescape(s: str) -> bytes:
    out, i = bytearray(), 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            if s[i + 1] == "\\":
                out.append(0x5C)
                i += 2
            else:
                out.append(int(s[i + 1:i + 3], 16))
                i += 3
        else:
            out += c.encode("latin-1")
            i += 1
    return bytes(out)


def objdump() -> str:
    for p in [shutil.which("llvm-objdump"), "/opt/rocm/llvm/bin/llvm-objdump",
              *glob.glob("/opt/venv/lib/python3.12/site-packages/_rocm_sdk_*/lib/llvm/bin/llvm-objdump")]:
        if p and Path(p).exists():
            return p
    raise FileNotFoundError("llvm-objdump")


def scan(cache_dir) -> dict:
    """{kernel name: {"instructions": n, "atomics": {mnemonic: count}}} over every artifact in cache_dir."""
    tool, out = objdump(), {}
    for f in glob.glob(str(Path(cache_dir) / "*" / "*.pkl")):
        text = pickle.load(open(f, "rb"))._ir_text
        names = re.findall(r'gpu\.kernel_metadata<"([^"]+)"', text)
        for blob in re.findall(r'bin = "((?:[^"\\]|\\.)*)"', text):
            with tempfile.NamedTemporaryFile(suffix=".hsaco") as h:
                h.write(_unescape(blob))
                h.flush()
                asm = subprocess.run([tool, "-d", "--mcpu=gfx950", h.name], capture_output=True, text=True).stdout
            counts = {}
            for mnemonic in ATOMIC.findall(asm):
                counts[mnemonic] = counts.get(mnemonic, 0) + 1
            n = len(re.findall(r"^\s+\w+.*//", asm, re.M))
            key = ",".join(names) or Path(f).stem
            out[key] = {"instructions": n, "atomics": counts}
    return out
