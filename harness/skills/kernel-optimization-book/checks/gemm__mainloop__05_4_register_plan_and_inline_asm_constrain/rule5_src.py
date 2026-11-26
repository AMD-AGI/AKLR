"""Device sources for the DMA wait test (rule 5): 4 waves each DMA one dword per lane from global memory into LDS
(llvm.amdgcn.global.load.lds), then an inline asm `s_waitcnt vmcnt(0); s_barrier`, then every lane reads, with a
compiler-visible LDS load, the dword the next wave fetched and writes it out. 2048 workgroups. The asm call's two
flags are edited in the LLVM IR (as E42 did): sideeffect and the ~{memory} clobber, each on or off."""
import re

BODY = r'''
#include <hip/hip_runtime.h>
extern "C" __global__ void __launch_bounds__(256) k_wait(const int* __restrict__ in, int* __restrict__ out) {
  __shared__ int lds[256];
  int t = threadIdx.x, w = t / 64, base = blockIdx.x * 256;
  __builtin_amdgcn_global_load_lds((void*)(in + base + t), (__shared__ void*)(lds + w * 64), 4, 0, 0);
  asm volatile("s_waitcnt vmcnt(0)\n s_barrier" ::: "memory");
  out[base + t] = lds[((w + 1) % 4) * 64 + t % 64];
}
'''
VARIANTS = {"sideeffect_and_memory": (True, True), "sideeffect_only": (True, False),
            "memory_only": (False, True), "neither": (False, False)}


def source(name):
    return BODY


def kernel_name(name):
    return "k_wait"


def edit(name):
    side, memory = VARIANTS[name]

    def apply(ir):
        pattern = re.compile(r'call void asm sideeffect "s_waitcnt vmcnt\(0\)\\0A s_barrier", "~\{memory\}"\(\)')
        assert len(pattern.findall(ir)) == 1, "the wait's asm call was not found once in the IR"
        flags = "asm sideeffect" if side else "asm"
        clobber = "~{memory}" if memory else ""
        return pattern.sub(f'call void {flags} "s_waitcnt vmcnt(0)\\\\0A s_barrier", "{clobber}"()', ir)
    return apply


def execute(kern, name, reps):
    import torch
    groups = 2048
    wrong = []
    for r in range(reps):
        inp = torch.arange(groups * 256, dtype=torch.int32, device="cuda") * 7 + r
        out = torch.full_like(inp, -1)
        kern(groups, 256, inp, out)
        t = torch.arange(256, device="cuda")
        src = ((t // 64 + 1) % 4) * 64 + t % 64
        ref = inp.view(groups, 256)[:, src].reshape(-1)
        wrong.append(int((out != ref).sum()))
    return wrong, groups * 256


def facts(name, isa):
    """The order of the DMA, the asm's wait/barrier and the LDS read in the compiled kernel."""
    body = isa[isa.index("k_wait:"):isa.index("s_endpgm")]
    lines = [l.split(";")[0].strip() for l in body.splitlines()]
    keep = [l for l in lines if re.match(r"(global_load_lds|s_waitcnt|s_barrier|ds_read|global_store|buffer_load)", l)]
    order = [("dma" if "load_lds" in l else "barrier" if "s_barrier" in l else "ds_read" if "ds_read" in l
              else None) for l in keep]
    order = [o for o in order if o]
    read_before_barrier = ("barrier" not in order) or (order.index("ds_read") < order.index("barrier"))
    return {"order": order, "ds_read_before_barrier": read_before_barrier, "isa": keep}
