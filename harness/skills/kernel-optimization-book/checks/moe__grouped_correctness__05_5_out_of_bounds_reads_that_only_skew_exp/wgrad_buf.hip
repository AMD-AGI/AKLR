#include <torch/extension.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#define KB 32
typedef __amdgpu_buffer_rsrc_t rsrc_t;
__device__ inline rsrc_t mk(const void* p, int nbytes) {
  return __builtin_amdgcn_make_buffer_rsrc((void*)p, (short)0, nbytes, 0x00020000);
}
__device__ inline float ld(rsrc_t r, int elem) {
  unsigned short v = __builtin_amdgcn_raw_buffer_load_b16(r, elem * 2, 0, 0);
  return __uint_as_float(((unsigned)v) << 16);
}
// mode 0: token-inner [R, M_total], one descriptor over the whole operand, no K guard
// mode 1: token-inner, run-time K guard (k_abs < M_g)
// mode 2: token-outer [M_total, R], descriptor rebased at m_start*R, records = max(M_g*R, 0)
// mode 3: token-inner, K guard, record count read per lane from memory (not provably wave-uniform)
__global__ void wgrad(const __hip_bfloat16* A, const __hip_bfloat16* B, const int* offs, const int* nrec_lane,
                      float* C, int OUT, int IN, int Mt, int mode) {
  int g = blockIdx.x;
  int m0 = offs[g], Mg = offs[g + 1] - offs[g];
  int steps = (Mg + KB - 1) / KB;
  rsrc_t ra, rb;
  if (mode == 2) {
    ra = mk(A + (size_t)m0 * OUT, max(Mg * OUT, 0) * 2);
    rb = mk(B + (size_t)m0 * IN, max(Mg * IN, 0) * 2);
  } else if (mode == 3) {
    int n = nrec_lane[threadIdx.x];
    ra = mk(A, n * OUT * 2); rb = mk(B, n * IN * 2);
  } else {
    ra = mk(A, OUT * Mt * 2); rb = mk(B, IN * Mt * 2);
  }
  for (int idx = threadIdx.x; idx < OUT * IN; idx += blockDim.x) {
    int o = idx / IN, i = idx % IN;
    float acc = 0.f;
    for (int s = 0; s < steps; ++s)
      for (int t = 0; t < KB; ++t) {
        int k = s * KB + t;
        if ((mode == 1 || mode == 3) && k >= Mg) continue;
        float a, b;
        if (mode == 2) { a = ld(ra, k * OUT + o); b = ld(rb, k * IN + i); }
        else { a = ld(ra, o * Mt + m0 + k); b = ld(rb, i * Mt + m0 + k); }
        acc += a * b;
      }
    C[((size_t)g * OUT + o) * IN + i] = acc;
  }
}
torch::Tensor run(torch::Tensor A, torch::Tensor B, torch::Tensor offs, torch::Tensor nrec, int64_t OUT, int64_t IN,
                  int64_t Mt, int64_t mode) {
  int G = offs.numel() - 1;
  auto C = torch::full({G, OUT, IN}, NAN, A.options().dtype(torch::kFloat32));
  hipLaunchKernelGGL(wgrad, dim3(G), dim3(256), 0, 0, (const __hip_bfloat16*)A.data_ptr(),
                     (const __hip_bfloat16*)B.data_ptr(), offs.data_ptr<int>(), nrec.data_ptr<int>(),
                     C.data_ptr<float>(), (int)OUT, (int)IN, (int)Mt, (int)mode);
  return C;
}
