# Vendored kernels

`common/` (the HIP device runtime) and `deepseek_v41/` (the DeepSeek-V4.1-Flash spec, its SGLang glue,
and the gfx950 K1 / K2 / K2i launches with their host runner) are sgl-amd-mono's
(https://github.com/sgl-project/sgl-amd-mono) at `05e0bb02e1519b95d6337808d6f7645261f554d8`, the commit
SGLang's `v0.5.23-rocm10-mi35x` image ships, Apache-2.0: `LICENSE`, `NOTICE`. Portions of it are adapted
from ROCm/ATOM (MIT); each file names its origin in its header. Its tests and its other models
(`glm53`, `glm53_flash`, `minimax_m3`) are not copied.

The files are kept as upstream formats them (ruff skips both directories, `pyproject.toml`), so
`diff -r <sgl-amd-mono>/sgl_amd_mono/{common,deepseek_v41} .` shows AKLR's changes:

| file | change |
|---|---|
| every file | the package path in the imports (`sgl_amd_mono.` -> `aklr.plugins.sglang.monokernels.`), and in `common/plan.py`'s `_TRACED`, which names the packages hashed into a kernel's JIT cache key |
