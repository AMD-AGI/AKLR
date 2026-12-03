---
title: "The code you timed is not the code you edited"
kind: pitfall
scope: [remote or synced bench harnesses, servers and benches that import another checkout, FlyDSL's compile cache, several venvs or FlyDSL versions, layers that run a stored copy of a kernel or fall back to another implementation]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 (graph timer with the cache flushed, every check run again on a second GPU, FlyDSL 0.5.0) for the reproduction in § Symptom, the launch-cache item of § Root cause and the read-back of § How to detect; the harness and server cases and the other root causes rest on single observations and on the source read at the S lines"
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

Arms that should differ read the same, a fix seems to take with no effect, or a variant that cannot work is
reported correct. Nothing fails: every number looks like a normal reading. On FlyDSL 0.5.0, a bf16 GEMV (m=1,
k=7168, n 896 and 8192) whose K-step count was edited from 14 to 7, a build that reads half of B and cannot be
correct, kept its time (1.000× of the unedited arm) and its SNR (47.5 dB at n=896, 131.8 dB at n=8192) wherever the
edit did not reach the binary, with no error or warning *(field, E1)*.

**Compare outputs, not times, at a shape that fills less than one dispatch round.** At n=896 the GEMV runs 224
workgroups against 256 CUs, so latency, not the bytes of B, sets its time: the build that really did half the work
read 4.324 against 4.356 µs (0.992×, no difference) while its SNR fell to 2.7 dB. At n=8192 (2048 workgroups, 8 a
CU, B streamed from HBM) the same half-K build read 0.541× (11.01 against 20.34 µs) and 3.0 dB *(field, E1)*. Before
reading a tie as "the change does nothing", check that the arms' outputs differ where the change should make them.

- While an MXFP4 dense GEMM was being optimized, a harness synced the local tree over the remote one before each run (S1), so
  edits made on the remote side did not reach the bench.
- A GLM-5.2 server imported its sglang from another checkout than the one the edits were synced to, so
  sglang-side edits did not load (S5).

## Root cause

Each channel puts a different build under the ruler.

1. **The harness overwrites the tree.** A remote-run wrapper rsynced the local repository over the remote one on
   every call, with an exclude list that does not exclude `*.py` (S1): edits made on the remote machine were replaced by the
   local HEAD before each bench.
2. **The process imports another tree.** An editable install whose finder maps the package to another checkout,
   or a `PYTHONPATH` order, decides what loads; `import aiter` loads the first `flydsl` on the path (S2). The
   absence of a message your new code would print shows nothing: code that did not load prints nothing either.
3. **The compile cache returns an earlier binary.** What FlyDSL's cache key does and does not see is in
   `../flydsl/debug-flydsl-kernel.md` § What the cache key sees.
4. **Another venv or FlyDSL version.** Several changes between versions alter the result without an error
   (`../flydsl/language/version_notes.md` § Behaviour that changes without an error). The FlyDSL under the
   ruler is the one the last install step left, not necessarily the one a project file asks for. Installing aiter
   brings the FlyDSL that aiter pins, 0.3.2 at aiter `dbd8bf5` (S10); an image built from an aiter commit carries
   that commit's pin, 0.3.4.1 in one sglang image and 0.3.1 in the one before it (S7, S8). `--no-deps` does not
   stop a `setup.py` that installs a package itself: aiter's, in an editable install, runs `pip install` of its
   FlyDSL pin whenever it finds another version (S12), so `pip install --no-build-isolation --no-deps -e .` on an aiter checkout at
   `dbd8bf5` in the 0.3.4.1 image leaves 0.3.2 (read from `setup.py` and the image's build steps, not checked in a
   run's log). Record the FlyDSL version with every number: the image's name does not give it.
5. **A layer between the caller and the kernel runs something else.** A runtime that keeps its own copy of a
   kernel's source runs that copy, not the file you edited. A dispatch layer that can fall back to another
   implementation (a library call, the caller's own path) does so without an error. Either way the reading is a
   normal number for code you did not mean to time.
6. **A launch cache in the process returns the first binary.** Under a launch cache that keeps the first compiled
   function per argument signature and does not re-read the globals the kernel read when it was traced (the
   harness's own cache, not FlyDSL's), the K-step edit made after the first call, through a module global or a
   closure dict mutated in place, never reached the GEMV: it ran the full-K binary for the rest of the process
   (1.000×, SNR unchanged). A launcher built anew, from a new closure dict or int or with the cached builder
   cleared, compiled the edit on FlyDSL 0.5.0 (2.7–3.0 dB; 0.541× at n=8192) *(field, E1)*.

## How to detect

- **Ask the process that ran.** In the same interpreter and environment as the measurement, print at startup,
  unconditionally: `sys.executable`, `flydsl.__version__`, `flydsl.__file__`, and the `__file__` of the module
  that defines your kernel.
- **On a remote machine, hash the source there right after the run** and compare it with the file you meant to
  time.
- **Read back the binary.** Take the kernel names from a kernel trace of the timed run (its register counts are
  wrong above 128 architectural VGPRs, `../gemm/attribution.md` §9) and compare them with an ISA dump of the source
  you meant (`FLYDSL_DUMP_IR=1`, `../flydsl/gemm.md` § mainloop §10). On FlyDSL 0.5.0 a dump run compiled again with
  the build already in the disk cache and added no entry to it (bf16 GEMM N=1024 K=7168, m=64) *(field, E2)*. The
  dump folder is named after the kernel symbol, so builds that share a name overwrite one another's dump in one
  process: dump one config per process. The dump changes compile time, not the kernel: a kernel built and timed
  under `FLYDSL_DUMP_IR=1` read the same as the plain build at m=1, 4, 64 and 128 (0.9993–1.0004, no difference)
  *(field, E2)*; keep it out of runs whose timer includes the first call (`../flydsl/gemm.md` § measurement §6).
- **Put the switches that separate the arms in the kernel name.** FlyDSL 0.5.0 names a kernel `<function>_<n>`
  and puts no compile-time switch in it: three configs of one GEMM builder (m=4, 64 and 128, with different wave
  counts, tiles and rotations; N=1024, K=7168) compiled to one kernel name, so a trace cannot tell them apart,
  while aiter's FlyDSL hgemm, which writes its tile into the name (`hgemm_bf16_t16x32x64x8_kst5_w1x2x1…`), gave
  three *(field, E2)*. With the switch in the name, the arms tell apart in a trace (`../gemm/attribution.md` §3).
- **Break the kernel on purpose once.** On FlyDSL 0.5.0 an in-place edit of the kernel body (output ×2) was
  compiled with the earlier build still in the disk cache: SNR −0.0003 dB, the 0 dB a doubled output gives
  *(field, E2)*. A launch cache in the process can still hold the old binary (Root cause, item 6): break the kernel
  in a fresh process or through a new launcher. If the old result comes back, the build you are timing is not the
  one you edited (`../flydsl/debug-flydsl-kernel.md` § What the cache key sees).
- **Where a layer picks the implementation, check which one ran.** Compare any stored copy of the source with
  your file, and take the kernel names from a trace of the timed run (above): a fallback shows other names.

## Fix or workaround

- With a wrapper that syncs a tree, edit only the side it syncs from, or call the bench without the wrapper.
- Point the editable install or the front of `PYTHONPATH` at the edited tree.
- Clear the compile cache before believing a result (`../flydsl/SKILL.md` § Rules that hold everywhere).
- Pin one FlyDSL per venv and print it with every result.
- After changing a value the kernel reads when it is traced (a module global, a closure dict), build the launcher
  anew or start a new process: changing it under a launcher already called left the old binary running
  *(field, E1)*.
- Where a layer runs a stored copy, update the copy before measuring; where it can fall back, confirm from a
  trace that the kernel ran before reading the time.

## Scope

- Any harness, server or bench that loads code from a path other than the one edited; any FlyDSL version (the
  cache rules cited are 0.3.2's).
- The harness case is from the optimization of one MXFP4 dense GEMM on MI355X; the server case is a GLM-5.2 sglang run.
- The measured reproductions are FlyDSL 0.5.0 kernels on MI355X: a bf16 GEMV at m=1, K=7168, N 896 and 8192 (E1),
  and a bf16 GEMM at N=1024, K=7168, m 1–128 (E2).

## Evidence

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] K steps edited from 14 to 7 (half of B read, cannot be correct) after the launcher's first call, through a module global or a closure dict mutated in place, under a launch cache keyed by argument signatures: edited over unedited 0.9996 / 0.9999 (n=896) and 1.0002 / 1.0005 (n=8192), SNR 47.4–47.6 dB (n=896) and 131.8 dB (n=8192) as before the edit; the same edit with the launcher rebuilt, a new closure dict or a new closure int: SNR 2.7 dB (n=896), 3.0 dB (n=8192), time 0.992 (n=896, 4.324 against 4.356 µs, no difference) and 0.541 (n=8192, 11.01 against 20.34 µs); full-K SNR 47.9 / 131.8 dB; control 1.0000 / 1.0005 (bf16 dot2 GEMV, m=1, k=7168, n=896 and 8192: 224 and 2048 workgroups) check: checks/pitfalls__measured_a_different_build__00_symptom/check_1.py
- E2 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, cache and dump files counted in child processes with their own folders, run again on a second GPU] with the build in the disk cache, a `FLYDSL_DUMP_IR=1` run wrote 1 final ISA and added 0 cache entries (m=64); three configs of one builder (m=4, 64, 128) gave 1 kernel name, aiter's FlyDSL hgemm 3; an in-place ×2 edit of the output with the earlier build cached read SNR −0.0003 dB (m=64); plain-built over dump-built: 1.0001 (m=1), 0.9993 (m=4), 1.0000 (m=64), 1.0004 (m=128), no difference; control 1.0004 (FlyDSL bf16 GEMM N=1024 K=7168: dot GEMV at m=1, split-K-over-waves MFMA tile at m=4–128) check: checks/pitfalls__measured_a_different_build__02_how_to_detect/check_1.py
- S1 `sync()` rsyncs `REPO_LOCAL` over the remote tree and runs before every command; the exclude list keeps `*.py`
- S2 `import aiter` imports whatever flydsl is first on `PYTHONPATH`; aiter's FlyDSL a8w8 kernel then failed under 0.2.4 and 0.4.0
- S5 the server imports `sglang` from a separate checkout, not from the tree the edits are rsynced to (2026-09)
- S7 ROCm/aiter@e7d2453f2:requirements.txt:24 `flydsl==0.3.4.1`; the image `lmsysorg/sglang:v0.5.22-rocm10-mi35x` is built with `AITER_COMMIT=e7d2453f2`, and that build step runs `pip install -r requirements.txt` in the aiter checkout (image config, history step 94); no later step installs FlyDSL, and sglang v0.5.22 does not depend on it
- S8 ROCm/aiter@c16d44b93:requirements.txt:24 `flydsl==0.3.1`; the image before it, `lmsysorg/sglang:v0.5.19-rocm724-mi35x`, is built with `AITER_COMMIT=c16d44b93`, whose build step installs that file (image config, history step 92)
- S10 ROCm/aiter@dbd8bf5:setup.py:17 `FLYDSL_VERSION = "flydsl==0.3.2"`, in `install_requires` at :478
- S12 ROCm/aiter@dbd8bf5:setup.py:57 an editable install (`is_develop_mode`) without `AITER_TRITON_ONLY` runs `pip install flydsl==0.3.2` (`FLYDSL_VERSION`, :66-72) whenever another FlyDSL version is installed (:63)
