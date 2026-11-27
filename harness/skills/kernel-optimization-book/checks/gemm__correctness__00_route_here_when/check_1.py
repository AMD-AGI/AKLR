"""gemm/correctness.md line 41 (no evidence cited):
"Static checks first; they cost nothing. LDS stays within 160 KiB per workgroup on gfx950; tile packing and vector
widths match the operand layout; ..."

The measurable part is the limit: the largest LDS a single workgroup can be given on gfx950. Read three ways:
  1. the runtime's hipDeviceAttributeMaxSharedMemoryPerBlock;
  2. dynamic LDS: a kernel that writes every 32-bit word of its LDS and reads it back in reverse order, launched with
     hipModuleLaunchKernel at sharedMemBytes = limit-4, limit, limit+4 bytes, for 64, 256 and 1024 threads; a launch
     counts only if it returns success and the checksum is right;
  3. static LDS: the same kernel with a __shared__ array of 160 KiB and of 160 KiB + 4 bytes, compiled with hiprtc
     for the device's arch (does the compiler refuse the bigger one, or does the launch fail?).
No timing: these are limits, not times (kb.value with unit 'KiB' / 'ok').
"""
import ctypes
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__correctness__00_route_here_when", "page": "gemm/correctness.md", "statements": [41]}

KIB = 1024
CLAIMED = 160 * KIB

SRC = r"""
extern "C" __global__ void lds_rw(unsigned* out, unsigned nwords) {
%(decl)s
  for (unsigned i = threadIdx.x; i < nwords; i += blockDim.x) s[i] = i * 2654435761u + 7u;
  __syncthreads();
  unsigned acc = 0;
  for (unsigned i = threadIdx.x; i < nwords; i += blockDim.x) acc += s[nwords - 1 - i];
  atomicAdd(out, acc);
}
"""


def _expected(nwords):
    return sum((i * 2654435761 + 7) & 0xFFFFFFFF for i in range(nwords)) & 0xFFFFFFFF


class Hip:
    def __init__(self):
        self.hip = ctypes.CDLL("libamdhip64.so")
        self.rtc = ctypes.CDLL("libhiprtc.so")
        self.hip.hipInit(0)
        self.hip.hipSetDevice(0)

    def attr(self, code):
        v = ctypes.c_int()
        assert self.hip.hipDeviceGetAttribute(ctypes.byref(v), code, 0) == 0
        return v.value

    def arch(self):
        import torch
        return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]

    def compile(self, src, arch):
        prog = ctypes.c_void_p()
        assert self.rtc.hiprtcCreateProgram(ctypes.byref(prog), src.encode(), b"lds.cu", 0, None, None) == 0
        opts = (ctypes.c_char_p * 2)(f"--offload-arch={arch}".encode(), b"-O2")
        rc = self.rtc.hiprtcCompileProgram(prog, 2, opts)
        size = ctypes.c_size_t()
        self.rtc.hiprtcGetProgramLogSize(prog, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value + 1)
        self.rtc.hiprtcGetProgramLog(prog, log)
        if rc != 0:
            return None, log.value.decode(errors="replace")
        self.rtc.hiprtcGetCodeSize(prog, ctypes.byref(size))
        code = ctypes.create_string_buffer(size.value)
        self.rtc.hiprtcGetCode(prog, code)
        return code, log.value.decode(errors="replace")

    def function(self, code):
        mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
        rc = self.hip.hipModuleLoadData(ctypes.byref(mod), code)
        if rc != 0:
            return None, f"hipModuleLoadData rc={rc}"
        rc = self.hip.hipModuleGetFunction(ctypes.byref(fn), mod, b"lds_rw")
        if rc != 0:
            return None, f"hipModuleGetFunction rc={rc}"
        return fn, ""

    def launch(self, fn, threads, shared, nwords):
        """True when the launch succeeds and the checksum of the LDS readback is right."""
        hip = self.hip
        hip.hipGetLastError()
        dptr = ctypes.c_void_p()
        assert hip.hipMalloc(ctypes.byref(dptr), 4) == 0
        hip.hipMemset(dptr, 0, 4)
        arg_ptr = ctypes.c_void_p(dptr.value)
        arg_n = ctypes.c_uint(nwords)
        args = (ctypes.c_void_p * 2)(ctypes.cast(ctypes.byref(arg_ptr), ctypes.c_void_p),
                                     ctypes.cast(ctypes.byref(arg_n), ctypes.c_void_p))
        rc = hip.hipModuleLaunchKernel(fn, 1, 1, 1, threads, 1, 1, shared, None, args, None)
        sync = hip.hipDeviceSynchronize()
        got = ctypes.c_uint()
        hip.hipMemcpy(ctypes.byref(got), dptr, 4, 2)  # device to host
        hip.hipFree(dptr)
        hip.hipGetLastError()
        ok = rc == 0 and sync == 0 and got.value == _expected(nwords)
        return ok, f"launch rc={rc} sync rc={sync} sum={'ok' if got.value == _expected(nwords) else 'wrong'}"


def run():
    kb.take_gpu()
    h = Hip()
    arch = h.arch()
    points, notes = [], []
    # hipDeviceAttributeMaxSharedMemoryPerBlock = 74, hipDeviceAttributeMaxSharedMemoryPerMultiprocessor = 75
    # (hip_runtime_api.h enum order of ROCm 7); read both and report
    per_block = h.attr(74)
    per_cu = h.attr(75)
    import torch
    props = torch.cuda.get_device_properties(0)
    torch_block = getattr(props, "shared_memory_per_block", None) or per_block
    notes.append(f"arch={arch} attr74={per_block} attr75={per_cu} torch.shared_memory_per_block={torch_block}")
    points.append(kb.value({"op": "gemm", "arch": arch, "source": "hipDeviceAttributeMaxSharedMemoryPerBlock"},
                           [per_block / KIB], what="LDS per workgroup, runtime attribute", unit="KiB",
                           claimed=160, tolerance_pct=0.0, original=True, line=41))
    points.append(kb.value({"op": "gemm", "arch": arch, "source": "torch shared_memory_per_block"},
                           [torch_block / KIB], what="LDS per workgroup, torch property", unit="KiB",
                           claimed=160, tolerance_pct=0.0, line=41))

    # dynamic LDS, at the claimed limit and 4 bytes either side
    code, log = h.compile(SRC % {"decl": "  extern __shared__ unsigned s[];"}, arch)
    assert code is not None, log
    fn, err = h.function(code)
    assert fn is not None, err
    largest = {}
    for threads in (64, 256, 1024):
        for shared in (CLAIMED - 4, CLAIMED, CLAIMED + 4):
            ok, why = h.launch(fn, threads, shared, min(shared, CLAIMED) // 4)
            notes.append(f"dynamic threads={threads} bytes={shared}: {'ok' if ok else 'FAIL'} ({why})")
            if ok:
                largest[threads] = max(largest.get(threads, 0), shared)
        points.append(kb.value({"op": "gemm", "arch": arch, "lds": "dynamic", "threads": threads},
                               [largest.get(threads, 0) / KIB], what="largest dynamic LDS that launched and read back",
                               unit="KiB", claimed=160, tolerance_pct=0.0, line=41))

    # static LDS of 160 KiB and of 160 KiB + 4 bytes
    for nbytes in (CLAIMED, CLAIMED + 4):
        code, log = h.compile(SRC % {"decl": f"  __shared__ unsigned s[{nbytes // 4}];"}, arch)
        if code is None:
            ok, why = False, "compile refused: " + " ".join(log.split())[-300:]
        else:
            fn, err = h.function(code)
            ok, why = (False, err) if fn is None else h.launch(fn, 256, 0, nbytes // 4)
        notes.append(f"static bytes={nbytes}: {'ok' if ok else 'FAIL'} ({why})")
        points.append(kb.value({"op": "gemm", "arch": arch, "lds": "static", "bytes": nbytes},
                               [1.0 if ok else 0.0], what="static LDS kernel compiled, launched, read back",
                               unit="ok", claimed=1.0 if nbytes <= CLAIMED else None, line=41))

    # the control: the same dynamic launch at the limit, twice
    a, _ = h.launch(h.function(h.compile(SRC % {"decl": "  extern __shared__ unsigned s[];"}, arch)[0])[0],
                    256, CLAIMED, CLAIMED // 4)
    points.append(kb.value({"op": "gemm", "arch": arch, "lds": "dynamic", "threads": 256, "repeat": 2},
                           [1.0 if a else 0.0], what="dynamic 160 KiB launch repeated (control)", unit="ok",
                           claimed=1.0, control=True, line=41))
    for n in notes:
        print(n)
    return {"points": points, "notes": notes,
            "finding": f"{arch}: runtime reports {per_block} B per workgroup; dynamic LDS up to "
                       f"{largest} bytes launched and read back; see notes for static LDS"}
