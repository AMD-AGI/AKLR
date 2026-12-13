// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// The small copies and fills SGLang runs between two decode graph replays, in one launch (step_boundary.py):
// a segment either copies n integers (or raw words of a same-type copy) from src to dst, converting between
// 1, 2, 4 and 8 byte integers as torch's copy_ does, or fills n of them with a value. A copy may gather rows:
// with an index tensor, element i of dst is element idx[i / row] * row + i % row of src (src[idx] of a
// [*, row] src). A dst may be pinned host memory through its device address, so a device-to-host copy of
// several tensors is one kernel.
#include <algorithm>
#include <cstdint>

#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/hip/HIPException.h>
#include <hip/hip_runtime.h>
#include <torch/library.h>

#ifndef C10_HIP_KERNEL_LAUNCH_CHECK
#define C10_HIP_KERNEL_LAUNCH_CHECK() C10_CUDA_KERNEL_LAUNCH_CHECK()
#endif

namespace {

constexpr int THREADS    = 256;
constexpr int MAX_SEGS   = 16;
constexpr int MAX_BLOCKS = 64;
// src, dst, n, value, src bytes (0: fill), dst bytes, idx (0: none), idx bytes | row << 8
constexpr int DESC = 8;

struct Seg {
    const void *src;
    void *dst;
    int64_t n;
    int64_t value;
    const void *idx;
    int64_t row;
    int32_t src_bytes;
    int32_t dst_bytes;
    int32_t idx_bytes;
};

struct Params {
    Seg seg[MAX_SEGS];
};

__device__ __forceinline__ int64_t load(const void *p, int bytes, int64_t i) {
    switch (bytes) {
    case 8: return static_cast<const int64_t *>(p)[i];
    case 4: return static_cast<const int32_t *>(p)[i];
    case 2: return static_cast<const int16_t *>(p)[i];
    default: return static_cast<const int8_t *>(p)[i];
    }
}

__device__ __forceinline__ void store(void *p, int bytes, int64_t i, int64_t v) {
    switch (bytes) {
    case 8: static_cast<int64_t *>(p)[i] = v; break;
    case 4: static_cast<int32_t *>(p)[i] = static_cast<int32_t>(v); break;
    case 2: static_cast<int16_t *>(p)[i] = static_cast<int16_t>(v); break;
    default: static_cast<int8_t *>(p)[i] = static_cast<int8_t>(v); break;
    }
}

__global__ __launch_bounds__(THREADS) void multi_copy_kernel(const Params p) {
    const Seg s = p.seg[blockIdx.y];
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * THREADS + threadIdx.x; i < s.n;
         i += static_cast<int64_t>(gridDim.x) * THREADS) {
        int64_t v = s.value;
        if (s.src_bytes) {
            int64_t j = i;
            if (s.idx != nullptr) {
                const int64_t r = i / s.row;
                j               = load(s.idx, s.idx_bytes, r) * s.row + (i - r * s.row);
            }
            v = load(s.src, s.src_bytes, j);
        }
        store(s.dst, s.dst_bytes, i, v);
    }
}

void multi_copy(const at::Tensor &like, at::IntArrayRef desc) {
    TORCH_CHECK(like.is_cuda(), "like: a tensor on the launch device");
    TORCH_CHECK(desc.size() % DESC == 0, "desc: ", DESC, " ints a segment");
    const int64_t nseg = static_cast<int64_t>(desc.size()) / DESC;
    TORCH_CHECK(nseg >= 1 && nseg <= MAX_SEGS, "1 .. ", MAX_SEGS, " segments");
    Params p{};
    int64_t most = 0;
    for (int64_t k = 0; k < nseg; ++k) {
        const int64_t *d = desc.data() + k * DESC;
        Seg &s           = p.seg[k];
        s.src            = reinterpret_cast<const void *>(d[0]);
        s.dst            = reinterpret_cast<void *>(d[1]);
        s.n              = d[2];
        s.value          = d[3];
        s.src_bytes      = static_cast<int32_t>(d[4]);
        s.dst_bytes      = static_cast<int32_t>(d[5]);
        s.idx            = reinterpret_cast<const void *>(d[6]);
        s.idx_bytes      = static_cast<int32_t>(d[7] & 0xff);
        s.row            = d[7] >> 8;
        TORCH_CHECK(s.idx == nullptr || (s.src_bytes != 0 && s.row >= 1), "segment ", k, ": gather");
        TORCH_CHECK(s.dst != nullptr && s.n >= 0, "segment ", k, ": dst and n");
        TORCH_CHECK(s.src_bytes == 0 || s.src != nullptr, "segment ", k, ": src");
        for (int b : {s.src_bytes, s.dst_bytes, s.idx_bytes}) {
            TORCH_CHECK(b == 0 || b == 1 || b == 2 || b == 4 || b == 8, "segment ", k, ": element bytes");
        }
        TORCH_CHECK(s.dst_bytes != 0, "segment ", k, ": dst element bytes");
        most = std::max(most, s.n);
    }
    if (most == 0) {
        return;
    }
    const int blocks = static_cast<int>(std::min<int64_t>((most + THREADS - 1) / THREADS, MAX_BLOCKS));
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(like.device());
    const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(like.device().index()).stream();
    multi_copy_kernel<<<dim3(blocks, static_cast<unsigned>(nseg)), THREADS, 0, stream>>>(p);
    C10_HIP_KERNEL_LAUNCH_CHECK();
}

int64_t host_device_ptr(const at::Tensor &host) {
    TORCH_CHECK(host.device().is_cpu() && host.is_pinned(), "host: a pinned host tensor");
    void *dev = nullptr;
    C10_HIP_CHECK(hipHostGetDevicePointer(&dev, host.data_ptr(), 0));
    return reinterpret_cast<int64_t>(dev);
}

} // namespace

#ifndef TORCH_LIBRARY_EXPAND
#define TORCH_LIBRARY_EXPAND(NAME, MODULE) TORCH_LIBRARY(NAME, MODULE)
#endif

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
    m.def("multi_copy(Tensor like, int[] desc) -> ()");
    m.impl("multi_copy", at::kCUDA, &multi_copy);
    m.def("host_device_ptr(Tensor host) -> int");
    m.impl("host_device_ptr", at::kCPU, &host_device_ptr);
}
