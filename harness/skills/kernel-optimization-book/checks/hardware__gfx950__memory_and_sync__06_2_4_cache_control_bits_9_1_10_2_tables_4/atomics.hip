// Returning float atomics with sc0 on gfx950: do they return the pre-op value, and are final values exact?
// One JSON line per cell: op, segment, modifiers, memory, pattern, threads, ok, errors.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <string>
#include <set>
#include <map>

#define WAIT_G "\ns_waitcnt vmcnt(0)"
#define WAIT_F "\ns_waitcnt vmcnt(0) lgkmcnt(0)"

// returning kernels: T = uint32_t or uint64_t, carrying the bits
#define KRET(NAME, T, INSN, SEG_OFF, WAIT, MODS)                                                    \
  __global__ void NAME(T* base, const T* in, T* out, int distinct) {                                \
    int g = blockIdx.x * blockDim.x + threadIdx.x;                                                   \
    T* p = distinct ? base + g : base;                                                               \
    T x = in[g], r;                                                                                  \
    asm volatile(INSN " %0, %1, %2" SEG_OFF " " MODS WAIT : "=v"(r) : "v"(p), "v"(x) : "memory");    \
    out[g] = r;                                                                                      \
  }
// non-returning kernels
#define KNR(NAME, T, INSN, SEG_OFF, WAIT, MODS)                                                     \
  __global__ void NAME(T* base, const T* in, T* out, int distinct) {                                \
    int g = blockIdx.x * blockDim.x + threadIdx.x;                                                   \
    T* p = distinct ? base + g : base;                                                               \
    T x = in[g];                                                                                     \
    asm volatile(INSN " %0, %1" SEG_OFF " " MODS WAIT : : "v"(p), "v"(x) : "memory");                \
  }

#define OPS(X, M, TAG)                                                                                  \
  X(g_add_f32_##TAG, uint32_t, "global_atomic_add_f32", ", off", WAIT_G, M)                            \
  X(g_add_f64_##TAG, uint64_t, "global_atomic_add_f64", ", off", WAIT_G, M)                            \
  X(g_pk_add_f16_##TAG, uint32_t, "global_atomic_pk_add_f16", ", off", WAIT_G, M)                      \
  X(g_pk_add_bf16_##TAG, uint32_t, "global_atomic_pk_add_bf16", ", off", WAIT_G, M)                    \
  X(g_min_f64_##TAG, uint64_t, "global_atomic_min_f64", ", off", WAIT_G, M)                            \
  X(g_max_f64_##TAG, uint64_t, "global_atomic_max_f64", ", off", WAIT_G, M)                            \
  X(f_add_f32_##TAG, uint32_t, "flat_atomic_add_f32", "", WAIT_F, M)                                   \
  X(f_add_f64_##TAG, uint64_t, "flat_atomic_add_f64", "", WAIT_F, M)                                   \
  X(f_pk_add_f16_##TAG, uint32_t, "flat_atomic_pk_add_f16", "", WAIT_F, M)                             \
  X(f_pk_add_bf16_##TAG, uint32_t, "flat_atomic_pk_add_bf16", "", WAIT_F, M)                           \
  X(f_min_f64_##TAG, uint64_t, "flat_atomic_min_f64", "", WAIT_F, M)                                   \
  X(f_max_f64_##TAG, uint64_t, "flat_atomic_max_f64", "", WAIT_F, M)

OPS(KRET, "sc0", sc0)
OPS(KRET, "sc0 sc1", sc0sc1)
OPS(KRET, "sc0 nt", sc0nt)
OPS(KRET, "sc0 sc1 nt", sc0sc1nt)
OPS(KNR, "", nr)
OPS(KNR, "sc1", nrsc1)
OPS(KNR, "nt", nrnt)

// negative control of the validator: the add is done without a return and the "returned" value is a constant 0
__global__ void ctrl_add_f32(uint32_t* base, const uint32_t* in, uint32_t* out, int distinct) {
  int g = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t* p = distinct ? base + g : base;
  uint32_t x = in[g];
  asm volatile("global_atomic_add_f32 %0, %1, off" WAIT_G : : "v"(p), "v"(x) : "memory");
  out[g] = 0;
}

typedef void (*K32)(uint32_t*, const uint32_t*, uint32_t*, int);
typedef void (*K64)(uint64_t*, const uint64_t*, uint64_t*, int);

struct Entry { std::string op, seg, mods; bool ret; void* fn; int width; };
static std::vector<Entry> entries;

#define REG1(seg, s, name, T, TAG, MODS, RET) \
  entries.push_back({name, seg, MODS, RET, (void*)s##_##TAG, (int)sizeof(T)});
#define REGT(TAG, MODS, RET)                                                   \
  REG1("global", g_add_f32, "add_f32", uint32_t, TAG, MODS, RET)               \
  REG1("global", g_add_f64, "add_f64", uint64_t, TAG, MODS, RET)               \
  REG1("global", g_pk_add_f16, "pk_add_f16", uint32_t, TAG, MODS, RET)         \
  REG1("global", g_pk_add_bf16, "pk_add_bf16", uint32_t, TAG, MODS, RET)       \
  REG1("global", g_min_f64, "min_f64", uint64_t, TAG, MODS, RET)               \
  REG1("global", g_max_f64, "max_f64", uint64_t, TAG, MODS, RET)               \
  REG1("flat", f_add_f32, "add_f32", uint32_t, TAG, MODS, RET)                 \
  REG1("flat", f_add_f64, "add_f64", uint64_t, TAG, MODS, RET)                 \
  REG1("flat", f_pk_add_f16, "pk_add_f16", uint32_t, TAG, MODS, RET)           \
  REG1("flat", f_pk_add_bf16, "pk_add_bf16", uint32_t, TAG, MODS, RET)         \
  REG1("flat", f_min_f64, "min_f64", uint64_t, TAG, MODS, RET)                 \
  REG1("flat", f_max_f64, "max_f64", uint64_t, TAG, MODS, RET)

// ---- host-side value codecs (all test values are small integers or k+0.25, exact in every format) ----
static uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t b; memcpy(&b, &h, 2); return b; }
static float h2f(uint16_t b) { _Float16 h; memcpy(&h, &b, 2); return (float)h; }
static uint16_t f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)(u >> 16); }
static float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float bitsf(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint64_t dbits(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
static double bitsd(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }

// decode a word into one or two lanes of value
static void dec(const std::string& op, uint64_t w, double* v) {
  if (op == "add_f32") { v[0] = bitsf((uint32_t)w); v[1] = 0; }
  else if (op == "pk_add_f16") { v[0] = h2f(w & 0xffff); v[1] = h2f((w >> 16) & 0xffff); }
  else if (op == "pk_add_bf16") { v[0] = bf2f(w & 0xffff); v[1] = bf2f((w >> 16) & 0xffff); }
  else { v[0] = bitsd(w); v[1] = 0; }
}
static uint64_t enc(const std::string& op, double a, double b) {
  if (op == "add_f32") return fbits((float)a);
  if (op == "pk_add_f16") return (uint64_t)f2h((float)a) | ((uint64_t)f2h((float)b) << 16);
  if (op == "pk_add_bf16") return (uint64_t)f2bf((float)a) | ((uint64_t)f2bf((float)b) << 16);
  return dbits(a);
}

static void* alloc(const std::string& mem, size_t bytes) {
  void* p = nullptr;
  hipError_t e;
  if (mem == "coarse") e = hipMalloc(&p, bytes);
  else if (mem == "fine") e = hipExtMallocWithFlags(&p, bytes, hipDeviceMallocFinegrained);
  else e = hipHostMalloc(&p, bytes, hipHostMallocCoherent | hipHostMallocMapped);
  return e == hipSuccess ? p : nullptr;
}
static void release(const std::string& mem, void* p) { if (mem == "host") (void)hipHostFree(p); else (void)hipFree(p); }

// one cell; returns the number of wrong values (returned and final), -1 when it could not run
static int cell(const Entry& E, const std::string& mem, int blocks, int threads, bool distinct, std::string& why) {
  int n = blocks * threads, W = E.width;
  bool isadd = E.op.find("add") != std::string::npos, ismin = E.op == "min_f64";
  bool pk = E.op.rfind("pk_", 0) == 0;
  int cells = distinct ? n : 1;
  std::vector<uint64_t> init(cells), in(n);
  for (int i = 0; i < cells; i++) {
    double a = distinct ? (i % 200) + 0.25 : 0.0;     // distinct: an init per address; pk lanes 2a, a
    if (!isadd) a = distinct ? (double)(i % 1000) + 0.25 : (ismin ? 1.0e9 : -1.0e9);
    if (pk) a = distinct ? (double)(i % 100) : 0.0;
    init[i] = enc(E.op, a, pk ? 2 * a : 0);
  }
  for (int i = 0; i < n; i++) {
    if (isadd) in[i] = enc(E.op, 1.0, 1.0);
    else in[i] = enc(E.op, (double)((i * 7919LL) % 1048573) + 0.25 - 500000, 0);  // distinct operands
  }
  void* base = alloc(mem, (size_t)cells * W);
  void *din, *dout;
  if (!base) { why = "alloc failed"; return -1; }
  (void)hipMalloc(&din, (size_t)n * W); (void)hipMalloc(&dout, (size_t)n * W);
  std::vector<uint8_t> tmp((size_t)std::max(n, cells) * W);
  auto pack = [&](const std::vector<uint64_t>& v, int cnt) {
    for (int i = 0; i < cnt; i++) memcpy(&tmp[(size_t)i * W], &v[i], W);
  };
  pack(init, cells); (void)hipMemcpy(base, tmp.data(), (size_t)cells * W, hipMemcpyHostToDevice);
  pack(in, n); (void)hipMemcpy(din, tmp.data(), (size_t)n * W, hipMemcpyHostToDevice);
  (void)hipMemset(dout, 0xAB, (size_t)n * W);
  if (W == 4) hipLaunchKernelGGL((K32)E.fn, dim3(blocks), dim3(threads), 0, 0, (uint32_t*)base, (const uint32_t*)din, (uint32_t*)dout, distinct ? 1 : 0);
  else hipLaunchKernelGGL((K64)E.fn, dim3(blocks), dim3(threads), 0, 0, (uint64_t*)base, (const uint64_t*)din, (uint64_t*)dout, distinct ? 1 : 0);
  hipError_t e = hipDeviceSynchronize();
  if (e != hipSuccess) { why = hipGetErrorString(e); return -1; }
  std::vector<uint64_t> fin(cells, 0), ret(n, 0);
  (void)hipMemcpy(tmp.data(), base, (size_t)cells * W, hipMemcpyDeviceToHost);
  for (int i = 0; i < cells; i++) memcpy(&fin[i], &tmp[(size_t)i * W], W);
  (void)hipMemcpy(tmp.data(), dout, (size_t)n * W, hipMemcpyDeviceToHost);
  for (int i = 0; i < n; i++) memcpy(&ret[i], &tmp[(size_t)i * W], W);
  release(mem, base); (void)hipFree(din); (void)hipFree(dout);

  int bad = 0;
  double v[2], w[2], x[2];
  if (distinct) {
    for (int i = 0; i < n; i++) {
      dec(E.op, init[i], v); dec(E.op, in[i], x); dec(E.op, fin[i], w);
      double want0 = isadd ? v[0] + x[0] : (ismin ? std::min(v[0], x[0]) : std::max(v[0], x[0]));
      double want1 = isadd ? v[1] + x[1] : 0;
      if (w[0] != want0 || w[1] != want1) bad++;
      if (E.ret && ret[i] != init[i]) bad++;
    }
  } else {
    dec(E.op, fin[0], w);
    if (isadd) {
      if (w[0] != n || (pk && w[1] != n)) bad++;
      if (E.ret) {  // the returned values must be exactly 0..n-1 in some order (both halves the same)
        std::vector<double> r0;
        for (int i = 0; i < n; i++) { dec(E.op, ret[i], v); r0.push_back(v[0]); if (pk && v[1] != v[0]) bad++; }
        std::sort(r0.begin(), r0.end());
        for (int i = 0; i < n; i++) if (r0[i] != i) bad++;
      }
    } else {
      double extreme; dec(E.op, init[0], v); extreme = v[0];
      std::map<double, int> who;  // operand -> thread
      for (int i = 0; i < n; i++) { dec(E.op, in[i], x); who[x[0]] = i; extreme = ismin ? std::min(extreme, x[0]) : std::max(extreme, x[0]); }
      if (w[0] != extreme) bad++;
      if (E.ret) {  // each returned value is the init or an operand that was applied before, i.e. its own return is "worse"
        double i0; dec(E.op, init[0], v); i0 = v[0];
        for (int i = 0; i < n; i++) {
          dec(E.op, ret[i], v);
          if (v[0] == i0) continue;
          auto it = who.find(v[0]);
          if (it == who.end() || it->second == i) { bad++; continue; }
          dec(E.op, ret[it->second], x);
          if (ismin ? !(x[0] > v[0]) : !(x[0] < v[0])) bad++;
        }
      }
    }
  }
  return bad;
}

int main() {
  REGT(sc0, "sc0", true) REGT(sc0sc1, "sc0 sc1", true) REGT(sc0nt, "sc0 nt", true) REGT(sc0sc1nt, "sc0 sc1 nt", true)
  entries.push_back({"add_f32", "global", "control: no return, 0 stored", true, (void*)ctrl_add_f32, 4});
  REGT(nr, "", false) REGT(nrsc1, "sc1", false) REGT(nrnt, "nt", false)
  struct Pat { const char* name; int blocks, threads; bool distinct; };
  Pat pats[] = {{"wave_one_addr", 1, 64, false}, {"4wg_one_addr", 4, 64, false},
                {"distinct_addr", 4, 256, true}, {"1024wg_one_addr", 1024, 256, false}};
  const char* mems[] = {"coarse", "fine", "host"};
  for (auto& E : entries)
    for (auto mem : mems)
      for (auto& P : pats) {
        bool pk = E.op.rfind("pk_", 0) == 0;
        if (pk && !P.distinct && P.blocks * P.threads > 256) continue;  // past 256 the integers stop being exact in bf16
        if (std::string(mem) == "host" && P.blocks > 4) continue;
        std::string why;
        int bad = cell(E, mem, P.blocks, P.threads, P.distinct, why);
        printf("{\"op\":\"%s\",\"seg\":\"%s\",\"mods\":\"%s\",\"ret\":%s,\"mem\":\"%s\",\"pattern\":\"%s\",\"n\":%d,\"bad\":%d,\"why\":\"%s\"}\n",
               E.op.c_str(), E.seg.c_str(), E.mods.c_str(), E.ret ? "true" : "false", mem, P.name,
               P.blocks * P.threads, bad, why.c_str());
        fflush(stdout);
      }
  return 0;
}
