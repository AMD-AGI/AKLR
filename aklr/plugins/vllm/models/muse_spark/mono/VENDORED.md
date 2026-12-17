# Vendored kernels

`kernels/` is the FlyDSL kernels of vLLM's Muse Spark monokernel (`--monokernel`, MI355X):
`vllm/models/muse_spark/amd/mono/kernels/` of vLLM (https://github.com/vllm-project/vllm) at tag `v0.35.0`
(`4cc0dd4cb95e7cbe783e2532778520cfda95b914`), Apache-2.0 (`LICENSE-APACHE` at the repository root). vLLM
vendored them from AMD's Muse Spark FlyDSL monokernel kernels (MIT), whose `dev.py` is adapted from ATOM's device
primitives (MIT, AMD); each file names its origin in its header and carries the notices.

| file | what it is |
|---|---|
| `k3.py` | K3: a layer of a verify step of 8 or 16 rows as one launch, from one layer's attention output to the next layer's q and KV insert |
| `k5.py` | HA and HB: the launches before and after the experts of a layer at 24 to 128 rows |
| `k5m.py` | HM: the local experts between HA and HB |
| `attn_frag.py` | the layer's verify attention, which K3 and HA run at their head at 8, 16 and 24 to 32 rows |
| `dev.py` | the device primitives the four import |
| `__init__.py` | the package's docstring |

Not copied:

- vLLM's host side (`__init__.py`, `decoder.py`, `peer.py`): it stays vLLM's and launches these kernels (`api.py`).
- The DSpark drafter (`drafter.py`, `kernels/draft.py`): vLLM imports its kernel itself, and its launch stays vLLM's.
- vLLM's `README.md` of the package, which the files' docstrings refer to: the launches, the deployments and steps
  they take, and their numerics (the MoE activations stay bf16, so outputs differ from vLLM's stock path).

The files are kept byte for byte, as upstream formats them (ruff skips the directory, `pyproject.toml`).
`api.UPSTREAM` holds the sha256 of each file in vLLM 0.35.0; `tests/plugins/vllm/test_muse_spark_mono.py` compares
the copy with them, and `diff -r <vllm>/vllm/models/muse_spark/amd/mono/kernels kernels` shows AKLR's changes
(besides `draft.py`). There are none yet. A change is marked `aklr:` in its file, listed below, and taken out of the
test's comparison:

| file | change |
|---|---|
| (none) | |

On a new vLLM release: copy its files again and carry AKLR's changes over, update `api.UPSTREAM` and the route's
`versions`, and run the model with `--monokernel`, AKLR off and on.
