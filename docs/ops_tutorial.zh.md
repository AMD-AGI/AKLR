# Ops 教程：为 AKLR 算子编写 Kernel

本教程介绍如何为 `aklr/plugins/aiter/` 中已有的算子添加 kernel，涵盖生成 schema、编写 kernel、本地验证、提交 PR 以及推理生效的完整流程。示例采用 bf16 矩阵乘（`gemm@1.0`，`n=1024`、`k=4096`）。如果尚无对应算子，参见第 6 节的新建步骤。

完整规范参见 [`aklr/plugins/aiter/README.md`](../aklr/plugins/aiter/README.md)。

## 0. 基本概念

每个算子由五个部分组成：

| 组成部分 | 位置 | 说明 |
|---|---|---|
| contract | `aklr/plugins/aiter/provider/<op>/contract.py`（`OpContract`） | 算子契约：定义输入、输出、形状、dtype、各输出的误差界，以及对应的 reference 和 baseline |
| reference | `reference.py`（`OpReference` 类） | 基于 PyTorch 按数学定义实现的参考结果 |
| baseline | `baseline.py`（`OpBaseline` 类） | 推理引擎（AITER、SGLang、vLLM）当前对该算子的实际实现 |
| api | `api.py`（`@api` 函数） | 推理引擎调用 AKLR 的统一入口 |
| schema | `impls/<语言>/<场景名>/<uuid>.json` | 单个 kernel 的描述文件，包含源码及其覆盖的形状列表 |

每个 kernel 必须通过两项校验：

- **正确性**：输出与 reference 的偏差不超过 contract 规定的范围（误差界）。
- **性能**：相对 baseline 有足够加速。验证阶段默认要求加速比 ≥ 1.05；推理阶段的阈值由环境变量 `AKLR_MIN_SPEEDUP` 控制，默认同样为 1.05。

核心术语：

- **轴（axis）**：描述张量形状的整数维度，例如 gemm 的 `m`、`n`、`k`。每次调用都可能变化的轴称为 **var 轴**（例如 gemm 中代表 token 数的 `m`）。
- **场景（scenario）**：除 var 轴外其余维度与属性均固定的配置（如 `n`、`k`、dtype、是否包含 bias 等）。一个 schema 文件对应一个场景。
- **workload**：var 轴的具体取值，例如 `m=256`。schema 中列出该 kernel 负责的所有 workload。

推理阶段，api 收到调用后会先确定其所属的场景与 workload：若存在通过正确性校验且满足加速阈值的 kernel，则直接调度执行；否则返回 `FallbackReason`，由推理引擎回退至原有实现。

## 1. 确定算子与场景

在 `aklr/plugins/aiter/provider/<op>/contract.py` 中查找目标算子的 contract。以 gemm 为例，其定义位于 `aklr/plugins/aiter/provider/gemm/contract.py`：

```python
GEMM = OpContract(
    contract_id="gemm@1.0",
    description="16-bit gemm: out = a @ b.T + bias (b is (k, n) unless trans_b).",
    axes={"m": ..., "n": ..., "k": ...},  # m 为 var 轴
    attrs={"trans_b": ..., "has_bias": ...},  # b 是否为 (n, k)；是否包含 bias
    inputs={"a": ..., "b": ..., "bias": ...},
    outputs=...,  # out；bf16 输出的误差界为信噪比（SQNR）不低于 45 dB
    ...
)
```

随后确定具体场景。本教程使用的配置为：`n=1024`、`k=4096`；`a`、`b`、`out` 均为 bf16；`b` 的形状为 `(n, k)`（`trans_b=True`）；无 bias；`m` 取值范围为 1、2、4 …… 4096。

实际开发中，场景与 `m` 的取值应取自真实模型：设置 `AKLR_EXPORT=1` 运行一次模型后，执行 `python -m aklr export --language <语言>` 即可导出模型实际触发的全部场景（详见 `aklr/plugins/aiter/README.md` 的 Workflow 一节）。本教程为简化演示直接硬编码。

若仓库中尚无对应的算子，请先阅读第 6 节。

## 2. 生成 schema 文件

schema 文件无需手写，应通过脚本基于 contract 自动生成。将以下脚本保存至仓库外的 `~/make_gemm_schema.py`：

```python
import sys
from pathlib import Path

from aklr.core.contract.locate import op_dir
from aklr.core.contract.registry import ContractRegistry
from aklr.core.contract.spec import PointSpec, SourceFile

contract = ContractRegistry.default().get("gemm@1.0")

# 场景：除 m 外其余维度与属性全部固定
point = PointSpec(
    contract_id="gemm@1.0",
    axes={"m": 1, "n": 1024, "k": 4096},  # m 为 var 轴，此处的 1 仅作占位
    dtypes={"a": "bfloat16", "b": "bfloat16", "bias": None, "out": "bfloat16"},  # None 表示无此输入
    attrs={"trans_b": True, "has_bias": False},
    layout_variant_name="row_major",  # 数据布局：行主序
)

# 目标 m 值列表：每个取值对应一个 workload
workloads = [
    contract.workload_for(point.model_copy(update={"axes": {**point.axes, "m": m}}), {})
    for m in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
]

# kernel：传入目录参数时读取其中的 .py 文件；否则 sources 为空
sources = []
if len(sys.argv) > 1:
    sources = [SourceFile(path=f.name, content=f.read_text(encoding="utf-8")) for f in sorted(Path(sys.argv[1]).glob("*.py"))]
kernel = {
    "language": "triton",
    "targets": [{"arch": "gfx950", "hardware": "MI355X"}],
    "entry_point": "kernel.py::run",
    "requires": {"triton": ">=3.8"} if sources else {},  # 无 kernel 源码时不填
    "author": "<你的名字>",
    "sources": sources,
}
schema = contract.narrow(point, workloads=workloads, kernel=kernel)  # 基于 contract 生成该场景的 schema
print("run 的参数：", ", ".join(schema.kernel_call_keys))
if not sources:
    sys.exit()  # 尚未提供 kernel：仅打印参数列表，不写文件

path = op_dir(contract.op_package) / schema.relative_path()
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(schema.schema_text(), encoding="utf-8")
print(path)
```

在仓库根目录执行时**必须指定 `PYTHONPATH=.`**，否则 Python 可能加载其他路径下安装的 `aklr`，导致文件写入错误位置。

```bash
PYTHONPATH=. python ~/make_gemm_schema.py
# run 的参数： a, b, trans_b, bias, out_dtype, out
```

`kernel` 字段说明：

- `language`：实现语言，支持 `triton`、`flydsl`、`hip` 或 `hsaco`。
- `targets`：kernel 适用的目标 GPU 列表；在其他型号 GPU 上不会加载。
- `entry_point`：入口函数，格式为 `<文件>::<函数>`，通常为 `kernel.py::run`。
- `requires`：必填，声明 kernel 所依赖语言（如 `triton`、`flydsl`）的最低版本（填写开发时的版本）；若引入了 PyTorch 之外的第三方库，也须在此列出。运行环境版本不满足时不会加载该 kernel。
- `author`：作者信息，选填。

## 3. 编写 kernel

在 `~/gemm_kernel/` 目录下创建 `kernel.py`。以下是一个可运行的 Triton kernel 示例：将 `out` 划分为 64×64 的分块，每个分块由一个 program 负责计算，沿 `k` 维度每次步进累加 64 列。

```python
"""bf16 gemm out = a @ b.T, b as (n, k): one program per 64 x 64 tile of out, k in steps of 64."""

import triton
import triton.language as tl


@triton.jit
def _gemm(a, b, out, m, n, k, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for start in range(0, k, BLOCK_K):
        ks = start + tl.arange(0, BLOCK_K)
        x = tl.load(a + rows[:, None] * k + ks[None, :], mask=rows[:, None] < m, other=0.0)
        y = tl.load(b + cols[:, None] * k + ks[None, :], mask=cols[:, None] < n, other=0.0)
        acc += tl.dot(x, tl.trans(y))
    mask = (rows[:, None] < m) & (cols[None, :] < n)
    tl.store(out + rows[:, None] * n + cols[None, :], acc.to(out.dtype.element_ty), mask=mask)


def run(*, a, b, trans_b, bias, out_dtype, out):
    m, k = a.shape
    n = b.shape[0]
    grid = (triton.cdiv(m, 64), triton.cdiv(n, 64))
    _gemm[grid](a, b, out, m, n, k, BLOCK_M=64, BLOCK_N=64, BLOCK_K=64)
```

`run` 函数须遵守以下规范（验证时会自动检查，完整说明见 `aklr/plugins/aiter/README.md` 的 "The kernel section and ABI"）：

1. **参数签名**：与第 2 步打印的参数名完全一致，且全部以关键字参数传入。当前场景未使用的可选输入（如本例的 `bias`）传入 `None`。
2. **原地写入 `out`**：`out` 由调用方预先分配，`run` 将结果写入 `out`，无需返回值。
3. **仅写输出**：输入张量只读不可修改，除非 contract 中显式标记为 `mutable`（可写输入，如 KV cache）。
4. **无跨调用状态**：不得缓存依赖输入参数计算的中间结果（如重排后的权重），不得使用 `global` 或 `nonlocal`。编译产物可按形状缓存（例如通过 `@functools.cache` 修饰辅助函数）。
5. **禁止主机同步**：仅向当前 torch stream 提交异步计算，禁止调用触发 GPU 同步的操作（如 `.item()`、`.cpu()`、`torch.cuda.synchronize()` 等）。推理引擎会将调用录制为 CUDA graph 反复重放，同步操作会导致录制失败。
6. **无副作用**：禁止 `print`、文件读写、读取环境变量或修改 PyTorch 全局状态。
7. **临时显存**：在 `run` 内部按需分配（如 `torch.empty`）。
8. **禁止导入 `aklr`**：唯一例外是 `aklr.core.jit`。
9. **文件头 docstring**：入口文件开头须包含说明该 kernel 计算方式的 docstring。

kernel 编写完成后，携带 kernel 目录参数重新运行脚本以生成 schema 文件：

```bash
PYTHONPATH=. python ~/make_gemm_schema.py ~/gemm_kernel
# run 的参数： a, b, trans_b, bias, out_dtype, out
# aklr/plugins/aiter/provider/gemm/impls/triton/gemm_n1024_k4096/<uuid>.json
```

文件名 `<uuid>` 根据文件内容计算生成：修改 kernel 源码、workload 列表或作者信息后重新运行会产生新文件，旧文件需手动删除。仓库中该场景下已有一个 FlyDSL kernel（`aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k4096/`）可供对照：除 `kernel` 字段及 CI 写入的测量结果（`accuracy`、`speedup`、`microseconds`）外，两者的结构完全一致。

## 4. 本地验证

验证包含三个相互独立的 validator：`audit` 负责检查文件格式、与 contract 的一致性以及第 3 节的各项编码规范，无需 GPU；`bench` 在 GPU 上检验正确性与性能；`verify` 编译每个 FlyDSL、Triton/Gluon、HIP 和 hsaco kernel，用 Volta 在编译出的 ISA 中查找 LDS 竞争、barrier 误用、读取未完成的 load 以及越界访问。建议先运行 `audit`：

```bash
python -m aklr validate --validators audit aklr/plugins/aiter/provider/gemm/impls/triton/gemm_n1024_k4096/<uuid>.json
```

随后在 MI355X 上同时运行 `audit` 和 `bench`。`bench` 会为每个 workload 生成输入，校验 kernel 与 reference 的数值一致性，再将 kernel 与 baseline（本例为 AITER 的 `gemm_a16w16`）交替运行并计时：

```bash
python -m aklr validate --base origin/main --validators audit,bench aklr/plugins/aiter/provider/gemm/impls/triton/gemm_n1024_k4096/<uuid>.json
```

`--base origin/main` 表示按新合入 kernel 的标准校验：除满足相对 baseline 的加速阈值（默认 1.05）外，还不得慢于 `main` 分支同目录下已有的 kernel。若省略该参数，本地校验标准会放宽，可能导致本地通过但 CI 失败。

验证报告输出在 `aklr_validation/report.md`。上述示例 kernel 在 MI355X 上的结果节选如下：

```text
## AKLR validation: failed (bench)
| schema | axes | verdict | graph/baseline |
| triton/gemm_n1024_k4096/<uuid> | m=1    | not_faster (demoted) | 0.5000 |
| ...                              | ...    | ...                  | ...    |
| triton/gemm_n1024_k4096/<uuid> | m=4096 | not_faster (demoted) | 0.6375 |
- `no_qualifying_workload` triton/gemm_n1024_k4096/<uuid>: no workload both passes correctness and has a graph/baseline speedup >= 1.05
```

`graph/baseline` 表示相对 AITER 的加速比，取多轮计时的保守估计值；单轮比值截断在 `[0.5, 2.0]` 区间内，因此 `0.5` 代表速度仅为 AITER 的一半或更慢。该示例 kernel 的 13 个 workload 均通过了正确性检查，但无一达到 1.05 倍加速门槛，因此全部降级，整个文件验证不通过。

验证结果分为三种情况：

| 结果 | 含义 | 处理方式 |
|---|---|---|
| 通过 | 所有 workload 均满足正确性与加速比要求 | 提交 PR |
| 部分 workload 标记为 `(demoted)`（降级） | 对应 workload 精度不达标（如 `numeric_mismatch`）或加速不足（`not_faster`）。推理时不会对其启用该 kernel；验证整体仍视为通过 | 优化 kernel，或从脚本中移除这些 `m` 值后重新生成 |
| `no_qualifying_workload` | 没有任何 workload 同时满足正确性与加速比要求，验证失败 | 优化 kernel |

精度误差排查与性能波动分析详见 `harness/skills/read-validation/SKILL.md`；kernel 性能优化指南详见 `harness/skills/kernel-optimization-book/SKILL.md`。

## 5. 提交 PR 与生效流程

- PR 描述须按 `.github/pull_request_template.md` 填写，附上第 4 节的验证结果，并说明场景与 `m` 值的来源。
- 添加 `ci:gpu` 标签以触发 GPU CI 验证。
- 禁止手动填写 `accuracy`、`speedup`、`microseconds` 字段：这些字段仅允许由 CI 写入，手动修改会触发 `perf_edited` 验证错误。

PR 合入后，CI 会在 `main` 上重新测量，并由机器人在 `aklr-perf/main` 分支创建（或更新）PR，将测量结果写入 schema 文件。**该结果 PR 合入后**，推理时才会实际启用对应 kernel。

推理阶段，单次调用须同时满足以下全部条件才会调度该 kernel：推理引擎已启用 AKLR 插件（详见 `aklr/plugins/README.md`）；当前设备满足 `targets` 与 `requires` 约束；调用在 contract 范围内命中某个 workload key；该 schema 与 key 至少有一个 workload 精度通过且 `speedup` 不低于 `AKLR_MIN_SPEEDUP`（默认 1.05）；共享 key 内没有精度失败的 workload。精确 key 按单个 workload 判定；仅在 `any_size` 轴上不同的 workload 共用一个 key，因此一个达标 workload 即可覆盖该 key 的所有合法轴值，即使另一个已测兄弟 workload 低于速度门槛。不满足任一条件时，api 返回对应的 `FallbackReason`，由推理引擎执行原有实现：

| `FallbackReason` | 说明 |
|---|---|
| `no_schema` | 未加载任何 schema |
| `disabled` | 已被 `AKLR_DISABLE` 禁用 |
| `out_of_contract` | 当前调用超出 contract 定义范围 |
| `no_workload` | 当前形状未命中任何 schema 的 workload |
| `not_measured` | 尚未写入 CI 测量结果 |
| `inaccurate` | 匹配 key 中有 workload 被标记为精度失败 |
| `not_qualified` | 匹配 key 中没有 workload 达到 `AKLR_MIN_SPEEDUP` |
| `not_warmed` | 正在录制 CUDA graph，且该形状此前未在录制外运行过 |

## 6. 新建算子

当目标算子尚未存在时，需先在 `aklr/plugins/aiter/provider/<op>/` 下新建包含五个文件的算子包。以下以 gemm 为例（完整实现见 `aklr/plugins/aiter/provider/gemm/`）：

1. **`contract.py`**：定义 `OpContract` 实例并将其加入模块级 `CONTRACTS` 列表（AKLR 会自动发现，无需额外注册）。
   - `op_type` 与目录名 `<op>` 保持一致。
   - 轴、输入、输出按数学语义命名，不照搬 baseline 的参数名。单输出算子的输出通常命名为 `out`；多输出算子均不使用 `out`。
   - 每个输出及可写输入均须指定误差界 `error_bounds`，优先复用 `aklr/core/contract/semantics/_error_bounds.py` 中的预定义常量（如 `tolerance(...)`、`GEMM_BF16_SNR` 等）。
   - `compare=CompareSpec(determinism=...)` 指定相同输入多次运行是否须逐位一致。默认为 `bitwise`（逐位一致）；若 kernel 使用原子加导致结果随执行顺序略有差异，可设为 `bounded`（每次结果在误差界内即可）。
   - 绑定 `reference=` 与 `baseline=`，即下方两个类的实例。

2. **`reference.py`**：为每个 contract 定义一个 `OpReference` 子类。

   ```python
   class GemmReference(OpReference):
       def reference(self, *, a, b, trans_b, out_dtype, bias=None, **_):
           """``a @ b.T + bias``."""
           return {"out": _out(a.float() @ _weight(b, trans_b).mT, bias).to(out_dtype)}
   ```

   - 参数签名与 kernel 保持一致，以关键字参数传入；未使用的参数由 `**_` 接收。
   - 返回字典，包含每个输出（及被修改的可写输入），**并显式转换为 contract 规定的 dtype**。
   - 严格按数学定义实现，避免照搬 kernel 或 baseline。中间计算统一使用 float32，不做多余舍入。
   - 若存在误差界无法描述的校验逻辑（例如 top-k 结果允许顺序不同），可重写 `check` 方法。

3. **`baseline.py`**：为每个 contract 定义一个 `OpBaseline` 子类，直接封装推理引擎对该算子的原始调用。

   ```python
   class GemmBaseline(OpBaseline):
       def baseline(self, *, a, b, trans_b=True, bias=None, out_dtype=None, out=None):
           """aiter's tuned 16-bit gemm, b as (n, k) only."""
           from aiter.tuned_gemm import gemm_a16w16

           if not trans_b:
               raise NotImplementedError("aiter's gemm_a16w16 takes b as (n, k) only")
           return {"out": gemm_a16w16(a, b, bias=bias, otype=out_dtype)}
   ```

   - 原样调用推理引擎的目标函数与参数，不重新实现，也不引入额外逻辑。
   - 在方法内部延迟导入引擎模块，确保未安装推理引擎的环境也能正常导入该文件。
   - 引擎不支持的配置统一抛出 `NotImplementedError`。

4. **`api.py`**：为每个 contract 定义 `@api` 修饰的入口函数，函数体写 `...`：

   ```python
   @api(GEMM)
   def gemm(a, b, trans_b=True, bias=None, out_dtype=None, out=None): ...
   ```

5. **`__init__.py`**：导出 api 函数。

6. **测试**：在 `tests/plugins/aiter/provider/cases.py` 的 `SMALL_POINTS` 里，按 contract 的顺序加一个小形状的 `PointSpec`（写法同第 2 步脚本里的 `point`）。kernel、reference 和 baseline 不写单元测试（`tests/AGENTS.md`），由 validation 检查。

多卡协同算子（如专家并行）须在 contract 中声明 `ranks`，且 reference 与 baseline 改用 `DistOpReference` 和 `DistOpBaseline`，详见 `aklr/plugins/aiter/README.md`。

新算子代码须单独提交 PR，并在对应 kernel 之前合入。

## 下一步

单个 kernel 仅替换单个算子。如需将推理引擎中的多步计算融合为一个算子（例如整个 MoE 层），参见 [SGLang 插件教程](sglang_plugin_tutorial.zh.md) 和 [vLLM 插件教程](vllm_plugin_tutorial.zh.md)。
