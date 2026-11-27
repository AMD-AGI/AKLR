"""Launcher for tr.hip: builds it once per process, runs one wave, returns the per-lane bytes it read."""
import ctypes
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = Path(__file__).resolve().parent
_H = {}
FULL = (1 << 64) - 1


def _mod():
    if not _H:
        import torch
        torch.zeros(1, device="cuda")
        hsaco = Path(tempfile.mkdtemp()) / "tr.hsaco"
        subprocess.run(["hipcc", "--genco", "--offload-arch=gfx950", "-O2", str(HERE / "tr.hip"), "-o", str(hsaco)],
                       check=True, capture_output=True)
        hip = ctypes.CDLL("/opt/rocm/lib/libamdhip64.so")
        mod = ctypes.c_void_p()
        assert hip.hipModuleLoad(ctypes.byref(mod), str(hsaco).encode()) == 0
        _H.update(hip=hip, mod=mod, f={})
    return _H


def launch(kernel, addrs, execmask=FULL, shift=0):
    """Returns 64 lists of 4 dwords (0xdeadbeef where nothing was written)."""
    import torch
    h = _mod()
    hip = h["hip"]
    if kernel not in h["f"]:
        f = ctypes.c_void_p()
        assert hip.hipModuleGetFunction(ctypes.byref(f), h["mod"], kernel.encode()) == 0
        h["f"][kernel] = f
    out = torch.full((256,), 0xdeadbeef - (1 << 32), dtype=torch.int32, device="cuda")
    ad = torch.tensor(addrs, dtype=torch.int32, device="cuda")
    vals = [ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(ad.data_ptr()), ctypes.c_uint64(execmask),
            ctypes.c_int32(shift)]
    args = (ctypes.c_void_p * 4)(*[ctypes.cast(ctypes.byref(x), ctypes.c_void_p) for x in vals])
    with kb.card():
        torch.cuda.synchronize()
        assert hip.hipModuleLaunchKernel(h["f"][kernel], 1, 1, 1, 64, 1, 1, 0, None, args, None) == 0
        err = hip.hipDeviceSynchronize()
    assert err == 0, f"launch error {err}"
    o = [x & 0xffffffff for x in out.cpu().tolist()]
    return [o[4 * l:4 * l + 4] for l in range(64)]


def addresses(kernel, addrs, execmask=FULL, ndw=2):
    """Per lane, per byte of the result: the LDS byte address it came from (two launches, low and high byte)."""
    lo, hi = launch(kernel, addrs, execmask, 0), launch(kernel, addrs, execmask, 8)
    res = []
    for l in range(64):
        bs = []
        for d in range(ndw):
            for b in range(4):
                bs.append(None if lo[l][d] == 0xdeadbeef else ((lo[l][d] >> 8 * b) & 0xff) | (((hi[l][d] >> 8 * b) & 0xff) << 8))
        res.append(bs)
    return res


SPEC = {"tr_b16": (16, 64), "tr_b8": (8, 64), "tr_b4": (4, 64), "tr_b6_even": (6, 96), "tr_b6_odd": (6, 96),
        "rd_b64": (None, 64)}


def lds_byte(i, shift):
    return (i >> shift) & 0xff


def model(kernel, addrs, shift, rounding=0):
    """Expected dwords per lane. Transpose model read off the hardware: in each group of 16 lanes, with E elements
    per lane (64 or 96 bits / element width), lane j's element k is element j % E of lane 16*(j//16) + j%16//E +
    (16//E)*k. rounding: addresses are first rounded down to this many bytes (0 = used as given)."""
    w, bits = SPEC[kernel]
    nb = bits // 8
    chunk = []
    for a in addrs:
        if rounding:
            a -= a % rounding
        chunk.append(int.from_bytes(bytes(lds_byte(a + i, shift) for i in range(nb)), "little"))
    if w is None:
        outs = chunk
    else:
        E = bits // w
        mask = (1 << w) - 1
        outs = []
        for l in range(64):
            g, j = l // 16 * 16, l % 16
            v = 0
            for k in range(E):
                src = g + j // E + (16 // E) * k
                v |= ((chunk[src] >> (w * (j % E))) & mask) << (w * k)
            outs.append(v)
    return [[(o >> 32 * d) & 0xffffffff for d in range(bits // 32)] for o in outs]


def mismatches(kernel, addrs, execmask=FULL, rounding=0, against=None):
    """Dwords of active lanes that differ from the model (or from `against`, a launch's output), both shifts."""
    bad = 0
    for shift in (0, 8):
        got = launch(kernel, addrs, execmask, shift)
        want = against[shift] if against is not None else model(kernel, addrs, shift, rounding)
        n = SPEC[kernel][1] // 32
        for l in range(64):
            if execmask >> l & 1:
                bad += sum(got[l][d] != want[l][d] for d in range(n))
    return bad
