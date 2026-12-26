<h1 align="center">AKLR</h1>

<p align="center"><b>Agentic Kernel Library for ROCm</b></p>

<div align="center">

[![CI](https://github.com/AMD-AGI/AKLR/actions/workflows/ci.yaml/badge.svg)](https://github.com/AMD-AGI/AKLR/actions/workflows/ci.yaml)
[![License](https://img.shields.io/badge/license-MIT%20%2B%20Apache--2.0-blue)](../LICENSE)

[Repository map](#repository-map) | [Rosetta Stone](#the-kernel-rosetta-stone) | [Install](#install) | [Usage](#usage) | [Development](#development) | [Testing](#testing) | [Contributing](#contributing)

</div>

**AKLR** is a kernel library for LLM inference on ROCm, where agents write the kernels and every kernel is validated automatically before it serves. It is a step toward AI improving the systems that run AI.

We believe kernel performance will no longer come from rare, hand-tuned efforts but from continuous, automatic improvement, with AI driving each speedup on ROCm.

<p align="center"><img src="../docs/images/aklr_architecture.svg" alt="AKLR architecture" width="820"></p>

## Repository map

AKLR has two main parts: `aklr/` runs kernels, while `harness/` helps agents build and deliver them.

| Path | What is here |
|---|---|
| [`aklr/plugins/aiter/`](../aklr/plugins/aiter/README.md) | Each operator's API, correctness check, speed-test baseline, and kernel files. |
| [`aklr/core/`](../aklr/core/) | Shared code that checks inputs, loads kernels, picks one for each workload, and validates results. |
| [`aklr/plugins/`](../aklr/plugins/README.md) | Plugins for other projects. SGLang works today; vLLM and AITER are planned. |
| [`harness/`](../harness/README.md) | Guides and tools for agents to write, test, review, and submit kernels. [`forge_task`](../docs/forge_task.md) sends an AKLR problem to KernelForge. |
| [`tests/`](../tests/) and [`.github/workflows/`](workflows/) | Local tests and CI checks. |

An engine calls an AKLR operator. AKLR checks the inputs and picks a kernel that passed validation. If no kernel fits, the engine uses its original code. AKLR uses AITER as a speed-test baseline for library kernels; it does not ship AITER as a runtime fallback.

## The Kernel Rosetta Stone

The **Kernel Rosetta Stone** is a guide for agents writing AMD kernels. It brings together tips from handwritten kernels, AMD architecture and CDNA3/CDNA4 ISA documents, and real examples. Start at [`SKILL.md`](../harness/skills/kernel-optimization-book/SKILL.md).

It aims to help agents reach the same speed sooner, use fewer tokens, and find faster kernels. Below is our first measurement on one GEMM ([details](../docs/kernel_rosetta_stone.md)):

<p align="center"><img src="../docs/images/kernel_rosetta_stone_speedup.svg" alt="Kernel Rosetta Stone: GEMM comparison" width="820"></p>

- **Same 1.28x speedup: 5h20m and ~$52 with the AKLR knowledge base, against 14h46m and ~$205 without**, about a third of the time and a quarter of the spend.
- **After 8 hours: 1.286x against 1.177x.**
- **At the end: 1.300x for ~$133 with the AKLR knowledge base; without, the best was 1.289x for ~$230.**

## Install

| Framework | Development image |
|---|---|
| SGLang | `lmsysorg/sglang:v0.5.23-rocm10-mi35x` ([stack.json](../stack.json)) |
| vLLM | `vllm/vllm-openai-rocm:v0.34.0-rocm100` ([stack.json](../stack.json)) |

Inside the image, install AKLR, one pure-Python package `aklr` (Python 3.11 or later), versioned `0.1.devN+g<commit>` before the first tag. It uses the image's torch, Triton and SGLang and replaces none of them:

```bash
git clone https://github.com/AMD-AGI/AKLR.git && cd AKLR
pip install -e .
```

A kernel compiles at its first call. To compile them ahead of time instead, on a machine that needs no GPU, make a wheel in the same image and install it beside AKLR:

```bash
python -m aklr aot --under aklr/plugins/aiter --root /tmp/aklr-aot --wheel dist   # gfx950/MI355X; --target for another
pip install --no-index --no-compile dist/aklr_prebuilt-*.whl
```

The SGLang and vLLM plugins and `aklr validate` then use the wheel's directory as the kernel cache, unless `AKLR_KERNEL_CACHE_DIR`, `TRITON_CACHE_DIR` or `FLYDSL_RUNTIME_CACHE_DIR` names another. It must be writable: a kernel the wheel lacks compiles into it. The wheel installs only beside the AKLR, torch, Triton and FlyDSL that compiled it, and has no kernel that runs on several ranks or plans on the GPU.

## Usage

SGLang loads AKLR at startup and, with `AKLR_SGLANG_PLUGIN=1`, runs AKLR's kernels through the SGLang plugin. vLLM also loads AKLR, but no vLLM code calls AKLR's ops yet. Other code calls aiter's functions: with `AKLR_AITER_PLUGIN=1` aiter asks AKLR's provider (`aklr/plugins/aiter/provider`) about each call it routes, and runs its own kernel for a call AKLR declines.

| Variable | Effect |
|---|---|
| `AKLR_DISABLE=1` | Turn AKLR off |
| `AKLR_DISABLE=<contract id>,...` | Turn off the listed ops, e.g. `gemm@1.0` |
| `AKLR_SGLANG_PLUGIN=1` | Hook SGLang's functions to the plugin's ops and register its monokernel specs ([aklr/plugins/README.md](../aklr/plugins/README.md)) |
| `AKLR_MIN_SPEEDUP=<x>` | Serve only kernels with a measured speedup of at least x (default 1.05) |

## Development

Read in this order:

1. [Ops tutorial](../docs/ops_tutorial.md) ([中文](../docs/ops_tutorial.zh.md)): add a kernel to an op in `aklr/plugins/aiter/`. The example is a bf16 gemm (`gemm@1.0` at n=1024, k=4096).
2. [SGLang plugin tutorial](../docs/sglang_plugin_tutorial.md) ([中文](../docs/sglang_plugin_tutorial.zh.md)): when an optimization crosses one op's boundary, replace a whole SGLang function. The example, `deepseek_v2_mxfp4_moe`, takes GLM-5's whole MoE layer. The [vLLM plugin tutorial](../docs/vllm_plugin_tutorial.md) ([中文](../docs/vllm_plugin_tutorial.zh.md)) does the same for vLLM.
3. [forge_task](../docs/forge_task.md): let agents write and tune a kernel.

For reference: [aklr/plugins/aiter/README.md](../aklr/plugins/aiter/README.md) (schema fields, the kernel interface, names, commands), [aklr/plugins/README.md](../aklr/plugins/README.md) (the plugin layout, rules for routes, upgrading SGLang), [harness/README.md](../harness/README.md) (agent skills and the kernel lifecycle).

## Testing

```bash
pytest tests                                                # unit tests
bash .github/scripts/install_validation_deps.sh ~/.aklr-tools  # pinned Volta, rocJITsu, rj_waitcheck
export PATH=~/.aklr-tools/bin:$PATH
python -m aklr validate --devices 0-7                           # full validation: audit, bench, sanitize, verify
```

Validation runs four validators: `audit` checks the kernel code against the rules; `bench` checks results against the reference and times the kernel against the baseline; `sanitize` runs each launch under rocJITsu and checks its waits with `rj_waitcheck` (`clean`, `rejected` or `unchecked`); `verify` has Volta run workgroup 0 of each launch symbolically on the compiled ISA (`proved`, `rejected` or `unchecked`). Verify's VR1 leaves write-after-write LDS conflicts unchecked, since Volta judges them when written and blind to their values; sanitize decides them when the word is read, by its values. Details: [aklr/plugins/README.md](../aklr/plugins/README.md#validation-and-tests).

## Contributing

- Commit hooks and the baseline: [CONTRIBUTING.md](../CONTRIBUTING.md)
- PR descriptions: follow the [template](pull_request_template.md)
- What a kernel or a plugin PR must show: the [acceptance criteria](../docs/acceptance_criteria.md) ([中文](../docs/acceptance_criteria.zh.md))
