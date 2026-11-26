// Read probe for line 82 (E37). A stream's CU mask is dropped under rocprofv3's queue interception, so placement is
// chosen inside the launch: a grid of NWG one-wave workgroups, each reads where it runs (XCC_ID, HW_ID's SE, SH and
// CU fields) and takes a slot on its CU with an atomic. Arm "one": the first 8 workgroups that land on CU K read;
// arm "eight": the first workgroup on each of 8 CUs S[0..7] of the same XCD reads. Reader k (its slot, or its CU's
// index in S) starts k * stagger late (s_memrealtime, 100 MHz); every reader reads the same `bytes` of one buffer
// with 16-byte loads. All other workgroups exit. K and S come from a discovery launch of the same grid (kernel
// `where_probe`, not profiled). Prints the readers' places.
// usage: probe <one|eight> <bytes> <stagger_us> <dispatches> <read: 1|0>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

#define NWG 8192
#define NKEY 4096

__device__ inline int where_key() {
  unsigned xcc, hw;
  asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID, 0, 4)" : "=s"(xcc));
  asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)" : "=s"(hw));
  // key = xcc:se:sh:cu
  return (int)((xcc << 8) | (((hw >> 13) & 7) << 5) | (((hw >> 12) & 1) << 4) | ((hw >> 8) & 0xf));
}

extern "C" __global__ void __launch_bounds__(64) where_probe(int* keys) {
  if (threadIdx.x == 0) keys[blockIdx.x] = where_key();
}

extern "C" __global__ void __launch_bounds__(64) sharers(const float4* __restrict__ buf, int n4, int stagger_ticks,
                                                         int do_read, int mode, const int* __restrict__ targets,
                                                         int* slots, float* out, int* readers) {
  __shared__ int s_role;
  if (threadIdx.x == 0) {
    int key = where_key();
    int role = -1;
    if (mode == 0) {
      if (key == targets[0]) { int s = atomicAdd(&slots[key], 1); if (s < 8) role = s; }
    } else {
      for (int i = 0; i < 8; ++i)
        if (key == targets[i]) { int s = atomicAdd(&slots[key], 1); if (s == 0) role = i; }
    }
    if (role >= 0) readers[role] = key;
    s_role = role;
  }
  __syncthreads();
  int k = s_role;
  if (k < 0) return;
  if (stagger_ticks) {
    unsigned long long t0 = __builtin_amdgcn_s_memrealtime();
    while (__builtin_amdgcn_s_memrealtime() - t0 < (unsigned long long)(k * stagger_ticks)) {}
  }
  float acc = 0.f;
  if (do_read)
    for (int i = threadIdx.x; i < n4; i += 64) { float4 v = buf[i]; acc += v.x + v.y + v.z + v.w; }
  out[k * 64 + threadIdx.x] = acc;
}

int main(int argc, char** argv) {
  int mode = strcmp(argv[1], "one") == 0 ? 0 : 1;
  int bytes = atoi(argv[2]);
  double stagger_us = atof(argv[3]);
  int dispatches = atoi(argv[4]);
  int do_read = atoi(argv[5]);
  int *keys, *targets, *slots, *readers; float4* buf; float* out;
  (void)hipMalloc(&keys, NWG * 4); (void)hipMalloc(&targets, 8 * 4); (void)hipMalloc(&slots, NKEY * 4);
  (void)hipMalloc(&readers, 8 * 4); (void)hipMalloc(&buf, 1 << 20); (void)hipMalloc(&out, 8 * 64 * 4);
  (void)hipMemset(buf, 0, 1 << 20);
  hipLaunchKernelGGL(where_probe, dim3(NWG), dim3(64), 0, 0, keys);
  std::vector<int> h(NWG); (void)hipMemcpy(h.data(), keys, NWG * 4, hipMemcpyDeviceToHost);
  std::map<int, int> count;
  for (int k : h) if ((k >> 8) == 0) count[k]++;
  std::vector<std::pair<int, int>> by; for (auto& kv : count) by.push_back({kv.second, kv.first});
  std::sort(by.rbegin(), by.rend());
  int t[8];
  if (mode == 0) { for (int i = 0; i < 8; ++i) t[i] = by[0].second; }
  else { for (int i = 0; i < 8; ++i) t[i] = by[i].second; }
  (void)hipMemcpy(targets, t, sizeof(t), hipMemcpyHostToDevice);
  int ticks = (int)(stagger_us * 100.0);
  for (int d = 0; d < dispatches; ++d) {
    (void)hipMemset(slots, 0, NKEY * 4); (void)hipMemset(readers, 0xff, 8 * 4);
    hipLaunchKernelGGL(sharers, dim3(NWG), dim3(64), 0, 0, buf, bytes / 16, ticks, do_read, mode, targets, slots, out,
                       readers);
    (void)hipDeviceSynchronize();
    int r[8]; (void)hipMemcpy(r, readers, sizeof(r), hipMemcpyDeviceToHost);
    printf("WHERE");
    for (int k = 0; k < 8; ++k) printf(" %d:%d:%d:%d", r[k] >> 8, (r[k] >> 5) & 7, (r[k] >> 4) & 1, r[k] & 15);
    printf("\n");
  }
  return 0;
}
