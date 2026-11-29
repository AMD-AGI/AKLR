# Vendored kernels

`common/` (the HIP device runtime) and `deepseek_v41/` (the DeepSeek-V4.1-Flash spec, its SGLang glue,
and the gfx950 K1 / K2 / K2i launches with their host runner) are sgl-amd-mono's
(https://github.com/sgl-project/sgl-amd-mono) at `05e0bb02e1519b95d6337808d6f7645261f554d8`, the commit
SGLang's `v0.5.23-rocm10-mi35x` image ships, Apache-2.0: `LICENSE`, `NOTICE`. Portions of it are adapted
from ROCm/ATOM (MIT); each file names its origin in its header. Its tests and its other models
(`glm53`, `glm53_flash`, `minimax_m3`) are not copied.

The files are kept as upstream formats them (ruff skips both directories, `pyproject.toml`), so
`diff -r <sgl-amd-mono>/sgl_amd_mono/{common,deepseek_v41} .` shows AKLR's changes, each marked `aklr:`:

| file | change |
|---|---|
| every file | the package path in the imports (`sgl_amd_mono.` -> `aklr.plugins.sglang.monokernels.`), and in `common/plan.py`'s `_TRACED`, which names the packages hashed into a kernel's JIT cache key |
| `deepseek_v41/spec.py`, `draft.py` | the specs' names (`aklr_deepseek_v41_hip`, `aklr_deepseek_v41_dspark_draft_hip`) |
| `deepseek_v41/spec.py` `_backbone`, `engram_write` | an Engram write is given the step's `input_ids`: SGLang 0.5.23 made them a required keyword of `Engram.forward`, and the image's own `--enable-amd-monokernel` fails on the call at the first graph capture |
| `deepseek_v41/spec.py` `SPEC.requires`, `_index_plane`, `_build`; `gfx950/indexer/{score_fp4,k2i,runner}.py`; `gfx950/runner.py` `precompile` | `SGLANG_HIP_DSV41_INDEX_K_PAGE8` is no longer required off. With it SGLang keeps the ratio-1 index-K pool as aiter's row-group 8-slot pages; K2i's key loads (`score_fp4._keys`) are built for the pool's layout, a compile-time choice (`build_k2i(tokens, page8)`), and both variants are compiled at build |
| `deepseek_v41/spec.py` `_config_disable_reasons` | a setup on FlyDSL 0.5 or later is refused: it traces a launch again at every call, so each graph capture takes minutes (0.4, the image's, keeps a compiled launch) |
| `deepseek_v41/spec.py` `SERVED_ROWS`, `served_rows`, `SPEC.devices` | the rows a target step is routed at are AKLR's to choose (`AKLR_DSV41_MONO_ROWS`, 6 to the launches' 48): the launches' edge over the standard path narrows with the rows |
