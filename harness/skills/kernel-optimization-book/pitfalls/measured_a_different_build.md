---
title: "The code you timed is not the code you edited"
kind: pitfall
scope: [remote or synced bench harnesses, servers and benches that import another checkout, FlyDSL's compile cache, several venvs or FlyDSL versions, layers that run a stored copy of a kernel or fall back to another implementation]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 (graph timer, cache flushed, second GPU) for E1 and E2; the harness and server cases are single observations, the rest read from source"
sources:
  - "ROCm/aiter@e7d2453f2:requirements.txt:24"
  - cases/a8w8_n4096_k_sweep.md
  - cases/a8w8_row_major_a_scale.md
  - cases/a8w8_small_n_large_k.md
  - cases/bf16_glm52_narrow_n.md
  - cases/bf16_glm52_wide_n.md
  - cases/bf16_k4096_splitk_hgemm.md
  - cases/dsa_sparse_mla_16_heads.md
  - cases/dsa_sparse_mla_8_heads.md
  - cases/fp8_paged_mqa_logits.md
  - cases/fused_moe_shuffled_16x16.md
  - cases/k3_bf16_band_stream.md
  - cases/k3_bf16_short_k_large_m.md
  - cases/k3_bf16_splitk_narrow_n.md
  - cases/k3_bf16_splitk_wide_n.md
  - cases/mhc_fused_post_pre.md
  - cases/mla_sparse_fp8_kv_pool.md
---

# Measured a different build

## Symptom

Arms that should differ read the same, a fix has no effect, or a variant that cannot work is reported correct;
every number looks normal. On FlyDSL 0.5.0 a bf16 GEMV (m=1, k=7168) edited to read half of B kept its time
(1.000×) and its SNR wherever the edit did not reach the binary, with no error *(field, E1)*.

**Compare outputs, not times, at a shape that fills less than one dispatch round.** At n=896 (224 workgroups on
256 CUs) the build that really did half the work read 0.992× (no difference) while its SNR fell to 2.7 dB; at
n=8192 it read 0.541× *(field, E1)*. Before reading a tie as "the change does nothing", check that the outputs
differ where the change should make them.

## Root cause

1. **The harness overwrites the tree.** A remote-run wrapper rsynced the local repository over the remote one
   before every call, `*.py` not excluded (S1): remote edits were replaced by the local HEAD.
2. **The process imports another tree.** An editable install pointing at another checkout, or the `PYTHONPATH`
   order, decides what loads (`import aiter` loads the first `flydsl` on the path, S2); a GLM-5.2 server imported
   sglang from a checkout the edits never reached (S5).
3. **A cache returns an earlier binary** (FlyDSL's before 0.5; on 0.5 a launch cache in front of it): `../flydsl/debug-flydsl-kernel.md` § What the cache key sees.
4. **Another venv or FlyDSL version** (`../flydsl/language/version_notes.md` § Behaviour that changes without an
   error). The FlyDSL that runs is the one the last install left: installing aiter brings its pin, 0.3.2 at
   `dbd8bf5` (S10); an image carries its aiter commit's pin, 0.3.4.1 or 0.3.1 in two sglang images (S7, S8).
   `--no-deps` does not stop aiter's editable `setup.py` from installing its pin over another version (S12). Record
   the FlyDSL version with every number; the image name does not give it.
5. **A layer runs something else**: a runtime's stored copy of the kernel source, or a silent fallback to another
   implementation.
6. **A launch cache in the process returns the first binary.** A cache (the harness's own, not FlyDSL's) keyed on
   argument signatures that does not re-read the globals read at trace time kept running the full-K GEMV after an edit through a module global or a
   mutated closure dict (1.000×, SNR unchanged); a launcher built anew compiled the edit *(field, E1)*.

## How to detect

- **Ask the process that ran**: print at startup `sys.executable`, `flydsl.__version__`, `flydsl.__file__` and the
  `__file__` of the kernel's module.
- **On a remote machine, hash the source there right after the run.**
- **Read back the binary**: compare kernel names from a trace of the timed run (register counts are wrong above
  128 VGPRs, `../gemm/attribution.md` §9) with an ISA dump of the intended source (`FLYDSL_DUMP_IR=1`,
  `../flydsl/gemm.md` § mainloop §10). The dump recompiles even with the build cached and does not change the
  kernel's time *(field, E2)*; dump one config per process (the folder is named by symbol), and keep it out of
  runs whose timer includes the first call (`../flydsl/gemm.md` § measurement §6).
- **Put the switches that separate the arms in the kernel name**: FlyDSL 0.5.0 names a kernel `<function>_<n>`,
  so three configs of one builder gave one name in a trace, aiter's hgemm (tile in the name) three *(field, E2)*
  (`../gemm/attribution.md` §3).
- **Break the kernel on purpose once** (output ×2): an in-place edit did reach the binary with the old build in the
  disk cache, SNR −0.0003 dB *(field, E2)*; do it in a fresh process or new launcher (item 6). If the old result
  comes back, you are not timing what you edited.

## Fix or workaround

- Edit only the side a syncing wrapper syncs from; point the editable install or `PYTHONPATH` at the edited tree.
- Clear the compile cache before believing a result (`../flydsl/SKILL.md` § Rules that hold everywhere).
- Pin one FlyDSL per venv and print it with every result.
- After changing a value read at trace time, rebuild the launcher or start a new process *(field, E1)*.
- Update a layer's stored copy before measuring, diff it against your file, and confirm from the trace's kernel
  names that your kernel ran.

## Scope

Any harness, server or bench that loads code from a path other than the one edited, any FlyDSL version (the cache
rules cited cover 0.5.0 and 0.3.2). Measured on FlyDSL 0.5.0, MI355X: a bf16 GEMV (E1) and a bf16 GEMM, N=1024, K=7168 (E2).

## Evidence

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] K steps edited from 14 to 7 (half of B read, cannot be correct) after the launcher's first call, through a module global or a closure dict mutated in place, under a launch cache keyed by argument signatures: edited over unedited 0.9996 / 0.9999 (n=896) and 1.0002 / 1.0005 (n=8192), SNR 47.4–47.6 dB (n=896) and 131.8 dB (n=8192) as before the edit; the same edit with the launcher rebuilt, a new closure dict or a new closure int: SNR 2.7 dB (n=896), 3.0 dB (n=8192), time 0.992 (n=896, 4.324 against 4.356 µs, no difference) and 0.541 (n=8192, 11.01 against 20.34 µs); full-K SNR 47.9 / 131.8 dB; control 1.0000 / 1.0005 (bf16 dot2 GEMV, m=1, k=7168, n=896 and 8192: 224 and 2048 workgroups) check: checks/pitfalls__measured_a_different_build__00_symptom/check_1.py
- E2 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, cache and dump files counted in child processes with their own folders, run again on a second GPU] with the build in the disk cache, a `FLYDSL_DUMP_IR=1` run wrote 1 final ISA and added 0 cache entries (m=64); three configs of one builder (m=4, 64, 128) gave 1 kernel name, aiter's FlyDSL hgemm 3; an in-place ×2 edit of the output with the earlier build cached read SNR −0.0003 dB (m=64); plain-built over dump-built: 1.0001 (m=1), 0.9993 (m=4), 1.0000 (m=64), 1.0004 (m=128), no difference; control 1.0004 (FlyDSL bf16 GEMM N=1024 K=7168: dot GEMV at m=1, split-K-over-waves MFMA tile at m=4–128) check: checks/pitfalls__measured_a_different_build__02_how_to_detect/check_1.py
- S1 `sync()` rsyncs `REPO_LOCAL` over the remote tree and runs before every command; the exclude list keeps `*.py`
- S2 `import aiter` imports whatever flydsl is first on `PYTHONPATH`; aiter's FlyDSL a8w8 kernel then failed under 0.2.4 and 0.4.0
- S5 the server imports `sglang` from a separate checkout, not from the tree the edits are rsynced to (2026-09)
- S7 ROCm/aiter@e7d2453f2:requirements.txt:24 `flydsl==0.3.4.1`; `lmsysorg/sglang:v0.5.22-rocm10-mi35x` is built with `AITER_COMMIT=e7d2453f2` and installs that file (history step 94); nothing later installs FlyDSL
- S8 ROCm/aiter@c16d44b93:requirements.txt:24 `flydsl==0.3.1`; `lmsysorg/sglang:v0.5.19-rocm724-mi35x` is built with `AITER_COMMIT=c16d44b93` and installs that file (history step 92)
- S10 ROCm/aiter@dbd8bf5:setup.py:17 `FLYDSL_VERSION = "flydsl==0.3.2"`, in `install_requires` at :478
- S12 ROCm/aiter@dbd8bf5:setup.py:57 an editable install without `AITER_TRITON_ONLY` runs `pip install flydsl==0.3.2` (:66-72) whenever another FlyDSL version is installed (:63)
