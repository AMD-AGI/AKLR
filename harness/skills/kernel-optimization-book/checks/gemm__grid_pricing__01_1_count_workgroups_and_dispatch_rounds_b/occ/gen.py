"""Writes probe.hip: one kernel per (W waves, arch VGPRs, AGPRs, LDS bytes) configuration. Each workgroup reads
where it runs (XCC_ID, HW_ID's SE, SH, CU), counts itself into its CU's live counter, records the CU's peak, spins
`spin` ticks of the 100 MHz wall clock and leaves. The register count is forced with an inline-asm clobber of the
highest register (the compiler allocates up to it); LDS is the launch's dynamic shared memory."""


def source(configs):
    out = ['#include <hip/hip_runtime.h>', '#include <cstdio>', '#include <cstdlib>', '',
           '__device__ inline int cu_key() {', '  unsigned xcc, hw;',
           '  asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID, 0, 4)" : "=s"(xcc));',
           '  asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)" : "=s"(hw));',
           '  return (int)((xcc << 8) | (((hw >> 13) & 7) << 5) | (((hw >> 12) & 1) << 4) | ((hw >> 8) & 0xf));', '}', '']
    for i, (w, v, a, lds) in enumerate(configs):
        clob = [f'"v_mov_b32 v{v - 1}, 0\\n"']
        regs = [f'"v{v - 1}"']
        if a:
            clob.append(f'"v_accvgpr_write_b32 a{a - 1}, 0\\n"')
            regs.append(f'"a{a - 1}"')
        out += [f'extern "C" __global__ void __launch_bounds__({64 * w}) occ_{i}(int* cur, int* peak, long spin) {{',
                '  extern __shared__ int lds[];',
                f'  asm volatile({" ".join(clob)} ::: {", ".join(regs)});',
                '  __shared__ int s_key;',
                '  if (threadIdx.x == 0) { int k = cu_key(); s_key = k; int c = atomicAdd(&cur[k], 1) + 1; atomicMax(&peak[k], c); }',
                '  __syncthreads();',
                '  long t0 = wall_clock64(); while (wall_clock64() - t0 < spin) {}',
                '  __syncthreads();',
                '  if (threadIdx.x == 0) atomicSub(&cur[s_key], 1);', '}', '']
    # host: occ <config index> <W> <lds bytes> <grid> <reps>; prints the per-CU peaks of each rep, one line a rep
    out += ['int main(int argc, char** argv) {',
            '  int idx = atoi(argv[1]), w = atoi(argv[2]), lds = atoi(argv[3]), grid = atoi(argv[4]), reps = atoi(argv[5]);',
            '  void* fns[] = {' + ', '.join(f'(void*)occ_{i}' for i in range(len(configs))) + '};',
            '  int *cur, *peak; hipMalloc(&cur, 4096 * 4); hipMalloc(&peak, 4096 * 4);',
            '  hipFuncSetAttribute(fns[idx], hipFuncAttributeMaxDynamicSharedMemorySize, lds);',
            '  int* host = (int*)malloc(4096 * 4);',
            '  for (int r = 0; r < reps; ++r) {',
            '    hipMemset(cur, 0, 4096 * 4); hipMemset(peak, 0, 4096 * 4);',
            '    long spin = 3000; void* args[] = {&cur, &peak, &spin};',
            '    if (hipLaunchKernel(fns[idx], dim3(grid), dim3(64 * w), args, lds, 0) != hipSuccess) { printf("LAUNCH_FAIL\\n"); return 1; }',
            '    if (hipDeviceSynchronize() != hipSuccess) { printf("SYNC_FAIL\\n"); return 1; }',
            '    hipMemcpy(host, peak, 4096 * 4, hipMemcpyDeviceToHost);',
            '    for (int k = 0; k < 4096; ++k) if (host[k]) printf("%d:%d ", k, host[k]);',
            '    printf("\\n");', '  }', '  return 0;', '}']
    return "\n".join(out) + "\n"
