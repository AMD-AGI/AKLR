# 插件教程：替换 vLLM 函数

vLLM 中存在部分 AITER 未覆盖的函数，可能是模型专属实现，也可能是需要融合为单个算子的整段计算。插件机制用于将这类函数替换为 AKLR 算子。本教程以 `kimi_k3_attn_res` 为例，接管 Kimi-K3 的 attention residual 计算：vLLM 为该模型自带了 Triton kernel `attn_res`，在每层的 attention 和 MLP 之前各执行一次，在最终 norm 之前再执行一次。

开始之前，请先阅读 [Ops 教程](ops_tutorial.zh.md)（插件内的算子写法与之完全一致）。SGLang 插件参见 [SGLang 插件教程](sglang_plugin_tutorial.zh.md)，插件目录结构与规范详见 [aklr/plugins/README.md](../aklr/plugins/README.md)。

## 插件的适用场景

Kimi-K3 的 attention residual 在 vLLM 中实现为 Triton kernel `attn_res`（`models/kimi_k3/amd/ops/attn_res.py`），由 `_apply_attn_res`（`models/kimi_k3/amd/linear.py`）传入该层权重调用。每个 token 维护一个 bank：第 0 行为 embedding，之后每 12 层划分为一块，每块各层输出之和占一行；当前块已累加的中间和单独保存在 `prefix` 中。对每个 token，该 kernel 执行以下步骤：

| 步骤 | 计算内容 | vLLM 的 `attn_res` | `kimi_k3_attn_res` |
|---|---|---|---|
| 1 | 将尚未并入的上一层输出 `delta` 累加至 `prefix`，舍入为 bf16 后写回 `prefix` | ✓ | ✓ |
| 2 | 在每块首层将 `prefix` 写入 bank 的下一行 | ✓ | ✓ |
| 3 | 对各来源（bank 中已写入的行与 `prefix`）打分：先执行 RMS 归一化，再投影为标量分数 | ✓ | ✓ |
| 4 | 对分数执行 softmax，按权重对各来源加权求和得到 `mix` | ✓ | ✓ |
| 5 | 对 `mix` 执行该层 RMSNorm：attention 前使用 `input_layernorm`，MLP 前使用 `post_attention_layernorm`，最终 norm 之前跳过 | ✓ | ✓ |
| 6 | 若下游 linear 接收 fp8 输入，则将输出按 token 量化为 fp8 | ✓ | — |

尽管这些步骤在 vLLM 中本身已是单个 kernel，但它属于 Kimi-K3 模型目录内的专属实现，并不在 AITER 中。由于 AITER 没有对应算子，AKLR 的 aiter provider 无法拦截该调用，`aklr/plugins/aiter` 中也不存在对应算子。要替换为更快的 kernel，只能通过插件直接替换模型调用的 `attn_res` 函数。本算子接管第 1–5 步；需要第 6 步 fp8 输出的调用则由另一算子 `kimi_k3_attn_res_fp8` 负责（其 contract 包含按 token 量化）。

插件的替换边界：route 不替换 AITER 函数，也不替换仅对单次 AITER 调用做薄封装的框架函数（例如 vLLM `_aiter_ops.py` 中的 `_rocm_aiter_fused_moe_impl`，它仅转发调用 AITER 的 `fused_moe`）。AITER 算子的调用应经由 AITER 自身的插件接口进入 AKLR，由 `aklr/plugins/aiter/provider` 接管（详见 [AITER 的 kernel 插件接口](../aklr/plugins/README.md#aiters-kernel-plugin-interface)）。route 仅用于两类场景：替换模型专属函数（如本例），或将框架中连同 AITER 调用在内的多步计算融合为单个算子。

选型原则：

- 仅需优化单个算子时，在 `aklr/plugins/aiter` 中实现算子；若 AITER 对该算子开启了路由，调用会自动经由 aiter provider 分发至 AKLR。
- 需要替换模型专属函数，或将框架中跨多个算子的一段计算融合优化时，通过插件实现。

## 运行机制

设置 `AKLR_VLLM_PLUGIN=1` 后，每个 worker 在绑定设备后会挂载对应的 route。此后每次调用目标函数都会先进入 route：由 route 将调用分发给 AKLR 算子，或返回 `FallbackReason` 回退至 vLLM 原有实现（详见[调用流程](../aklr/plugins/README.md#call-flow)）。

## 实现步骤

### 1. 确定目标替换函数

目标调用为：

- `_apply_attn_res` 中调用的 `attn_res`（`models/kimi_k3/amd/linear.py`）：完成上表第 1–6 步，返回输出并原地更新 `prefix` 和 `bank`。每个 decoder 层中，`_apply_attn_res` 在 attention 前和 MLP 前各调用一次（`KimiDecoderLayer.forward_attn_residual`），在最终 norm 之前再调用一次（`KimiLinearModel.forward`）。Kimi-K3 共 93 层，单次 forward 合计调用 187 次。

`_apply_attn_res` 仅负责从模块中提取张量并在输出为 fp8 时封装返回结构，而 `attn_res` 的参数本身即对应算子所需参数，因此 route 直接替换 `attn_res`。其在 vLLM 0.34.0 中的签名如下，route 须保持完全一致：

```python
def attn_res(prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight, num_blocks, block_write_idx,
             eps, output_norm_eps, *, quant_dtype=None): ...
```

### 2. 创建算子包

新建 `aklr/plugins/vllm/models/kimi_k3/attn_res/`：其中 `kimi_k3/` 对应 vLLM 源目录 `models/kimi_k3/`，`attn_res/` 对应 kernel 所在文件 `ops/attn_res.py`。包内文件与 `aklr/plugins/aiter` 中的算子一致：`__init__.py`、`contract.py`、`reference.py`、`baseline.py`、`api.py` 和 `impls/`；另附 `_triton.py`，保存 vLLM 该 Triton kernel 及其启动函数的副本，使 baseline 无需依赖 vLLM 环境即可运行。包名即算子的 `op_type`（`attn_res`），在 `aklr/plugins/aiter` 和 `aklr/plugins` 范围内必须全局唯一。

### 3. 编写算子

写法同 [Ops 教程](ops_tutorial.zh.md)第 6 节。针对本例算子：

- `contract.py`：定义 `KIMI_K3_ATTN_RES`（`kimi_k3_attn_res@1.0`）：
  - 输入：当前 `prefix`；尚未并入 `prefix` 的上一层输出 `addend`（仅 `has_addend` 为真时传入）；每个 token 的 `bank`；打分权重 `score_norm_weight` 与 `score_proj_weight`；该层 norm 权重 `norm_weight`（仅 `has_norm` 为真时传入）；以及标量 `score_eps` 和 `norm_eps`；
  - attr：`n_valid_rows` 表示 bank 中已写入的行数（0 到 8），计算 `mix` 时需读取全部已写行；`write_bank` 表示是否同时将 `prefix` 写入 bank 的第 `n_valid_rows` 行；另有 `has_addend` 和 `has_norm`。vLLM 实际触发的每种属性组合各对应一个场景；
  - 布局：仅支持 `row_major`；
  - 输出：`out`，形状为 `[n_tokens, hidden_size]`。提供 `norm_weight` 时为归一化后乘以 `norm_weight` 的 `mix`，否则直接为 `mix`。`prefix` 和 `bank` 声明为可变输入，算子与 vLLM 原 kernel 一样原地更新二者，误差界为零（要求逐位一致）。
- `reference.py`：`KimiK3AttnResReference`，按 contract 定义在 float32 下计算。与 vLLM kernel 的写回行为一致，`prefix + addend` 舍入为 `prefix` 的 dtype，输出同样舍入为该 dtype，最终返回更新后的 `out`、`prefix` 和 `bank`。
- `baseline.py`：`KimiK3AttnResBaseline`，复现 vLLM 当前实现：基于 `_triton.py` 中的副本，沿用 vLLM `attn_res` 的启动配置执行该 Triton kernel。
- `api.py`：算子入口函数 `@api(KIMI_K3_ATTN_RES)`，函数体写 `...`。

### 4. 编写 route

route 定义在 `api.py` 中，紧邻算子入口函数 `kimi_k3_attn_res`，负责将 vLLM 参数映射为算子参数并转发调用：

- `blocks`、`norm_weight`、`qk_weight` 分别对应算子的 `bank`、`score_norm_weight`、`score_proj_weight`；`delta` 和 `output_norm_weight` 对应可选输入 `addend` 和 `norm_weight`；`eps` 和 `output_norm_eps` 对应 `score_eps` 和 `norm_eps`。
- `num_blocks` 对应 `n_valid_rows`；`block_write_idx >= 0` 对应 `write_bank`。vLLM 写 bank 时始终写入第 `num_blocks` 行，与 contract 约定一致。
- 对于 contract 未覆盖的情形——要求 fp8 输出（`quant_dtype is not None`）或写入位置并非第 `num_blocks` 行——不调用算子，直接返回 `FallbackReason.OUT_OF_CONTRACT` 回退至 vLLM。

`@vllm_route` 的第一个参数为调用方，第二个参数为被替换函数，须使用调用方在运行时实际查找的名称：由于 `linear.py` 从 `ops/attn_res.py` 导入了 `attn_res`，因此目标应写为 `vllm.models.kimi_k3.amd.linear.attn_res`。`versions` 列出已验证该 route 的 vLLM 版本：

```python
@vllm_route(
    "vllm.models.kimi_k3.amd.linear._apply_attn_res",
    "vllm.models.kimi_k3.amd.linear.attn_res",
    versions=("0.32.1rc1.dev276", "0.33.0rc1.dev910", "0.33.0", "0.34.0"),
)
def _attn_res(
    prefix,
    delta,
    blocks,
    norm_weight,
    qk_weight,
    output_norm_weight,
    num_blocks,
    block_write_idx,
    eps,
    output_norm_eps,
    *,
    quant_dtype=None,
):
    """Every attention residual of Kimi-K3's decoder layers and the one before its final norm.
    vLLM writes the bank only at row num_blocks."""
    # the fp8 output for a linear that takes per-token fp8 input, which no contract states
    if quant_dtype is not None or block_write_idx not in (-1, num_blocks):
        return FallbackReason.OUT_OF_CONTRACT
    return kimi_k3_attn_res(
        prefix,
        blocks,
        norm_weight,
        qk_weight,
        n_valid_rows=num_blocks,
        write_bank=block_write_idx >= 0,
        addend=delta,
        norm_weight=output_norm_weight,
        score_eps=eps,
        norm_eps=output_norm_eps,
    )
```

算子接管调用时会返回 `out` 并原地更新 `prefix` 和 `bank`，route 将其直接返回给 `_apply_attn_res`（与 vLLM `attn_res` 的返回契约一致）；若算子未接管，则返回 `FallbackReason`，由 vLLM 原 `attn_res` 继续执行。token 数、行数和 GPU 型号均由算子负责判定，route 无需过滤：例如第一层 attention 前尚无有效 bank 行的调用仍会转发给算子，因无对应 kernel 而自动回退。

### 5. 添加测试输入

在 `tests/plugins/vllm/cases.py` 的 `SMALL_POINTS` 中为算子添加小规模 `PointSpec`，并将 contract 的基准 Point 置于首位。本算子共需四个用例，分别覆盖四类调用：仅并入上一层输出；写 bank（带 `addend` 与不带 `addend` 各一）；最终 norm 前不执行该层 norm 的调用。首个用例如下：

```python
PointSpec(
    contract_id="kimi_k3_attn_res@1.0",
    axes={"n_tokens": 4, "hidden_size": 256, "n_bank_rows": 4},
    dtypes={
        "prefix": "bfloat16",
        "addend": "bfloat16",
        "bank": "bfloat16",
        "score_norm_weight": "bfloat16",
        "score_proj_weight": "bfloat16",
        "norm_weight": "bfloat16",
        "out": "bfloat16",
    },
    attrs={"n_valid_rows": 2, "write_bank": False, "has_addend": True, "has_norm": True},
    layout_variant_name="row_major",
),
```

同一文件中的 `GFX950_CONTRACT_IDS` 用于声明 baseline 仅支持 gfx950 的 contract；本例的 Triton kernel 无此限制，无需添加。随后更新 `tests/plugins/vllm/names.txt`：

```bash
AKLR_UPDATE_NAMES=1 pytest tests/plugins/aiter/provider/test_contracts.py
```

`tests/plugins/vllm/test_hook.py` 会自动校验每个 route 的目标函数是否存在、参数签名是否一致以及是否存在重复替换。由于 `test_hook.py` 无法校验参数映射逻辑，还需在 `tests/plugins/vllm/test_kimi_k3_attn_res.py` 中补充单元测试：验证要求 fp8 输出或在非末尾行写 bank 的调用直接回退至 vLLM；验证受支持的调用将各操作数正确映射至算子；验证 baseline 所用 Triton kernel 副本的输出以及更新后的 `prefix`、`bank` 与 vLLM 逐位一致。

### 6. 编写 kernel 并验证

参照 [Ops 教程](ops_tutorial.zh.md)第 2 至第 5 节执行，将场景替换为 Kimi-K3 的 attention residual（`hidden_size=7168`，93 层每 12 层分一块，bank 共 8 行）。单次 forward 的 187 次调用分布如下：170 次带 `addend` 且执行该层 norm（有效 bank 行数 1–8），其中 7 次同时写 bank；8 次不带 `addend`（每块首层 MLP 前）；1 次在最终 norm 前不执行该层 norm；1 次在首层 attention 前尚无有效 bank 行。每种 attr 组合对应一个独立场景。脚本中 `score_eps` 与 `norm_eps` 作为标量随每个 workload 传入（不执行该层 norm 时 `_apply_attn_res` 传入 `norm_eps=0.0`）；token 数覆盖 1–4 个请求的 decode step（每请求 3 个 token）。该算子已提交的 kernel 使用 FlyDSL 编写（脚本中 `language` 设为 `flydsl`，`requires` 设为 `{"flydsl": ">=0.3.2"}`）：

```python
contract = ContractRegistry.default().get("kimi_k3_attn_res@1.0")
point = PointSpec(
    contract_id="kimi_k3_attn_res@1.0",
    axes={"n_tokens": 1, "hidden_size": 7168, "n_bank_rows": 8},
    dtypes={"prefix": "bfloat16", "addend": "bfloat16", "bank": "bfloat16", "score_norm_weight": "bfloat16",
            "score_proj_weight": "bfloat16", "norm_weight": "bfloat16", "out": "bfloat16"},
    attrs={"n_valid_rows": 8, "write_bank": False, "has_addend": True, "has_norm": True},
    layout_variant_name="row_major")
workloads = [contract.workload_for(point.model_copy(update={"axes": {**point.axes, "n_tokens": t}}),
                                   {"score_eps": 1e-5, "norm_eps": 1e-5}) for t in (3, 6, 9, 12)]
```

生成的 schema 会写入该场景已有 kernel 所在的目录：`aklr/plugins/vllm/models/kimi_k3/attn_res/impls/flydsl/kimi_k3_attn_res_hidden_size7168_n_bank_rows8/`；其他场景的目录名会携带各自属性后缀（如 `kimi_k3_attn_res_rows3_write_hidden_size7168_n_bank_rows8`）。尚无有效 bank 行的调用不建 schema，由 vLLM 原 kernel 执行。验证与提交 PR 的流程同 Ops 教程。

### 7. 在 vLLM 中端到端验证

`validate` 仅验证 kernel 与 reference 的一致性，不覆盖 route 逻辑；route 须通过运行完整模型验证。以 TP8 配置启动 Kimi-K3（MXFP4）的 vLLM 服务并启用插件（该 checkpoint 的 attention 与 dense MLP 均为 BF16，不会触发 fp8 输出分支）：

```bash
AKLR_VLLM_PLUGIN=1 vllm serve <Kimi-K3 MXFP4 checkpoint> --tensor-parallel-size 8
```

启动日志会打印已挂载的调用数量（`aklr hooks N calls of vLLM 0.34.0`），模型输出须保持正确。设置 `AKLR_TRACE=plugin` 后，route 会对每种不同调用各记录一次日志，标明是否接管以及未接管的原因（详见 [aklr/plugins/README.md](../aklr/plugins/README.md#enabling-the-plugin-and-upgrading-sglang)）。

## 多卡协同算子

Kimi-K3 的 latent-MoE 尾段（`aklr/plugins/vllm/models/kimi_k3/latent_moe/`）将两次 all-reduce、一次 norm 和一次 addmm 融合为单个 kernel，各 rank 在 kernel 内部直接跨卡读写显存。该算子的 contract 声明了 `ranks`（`tp_size`），reference 与 baseline 使用 `DistOpReference` 和 `DistOpBaseline`（详见 [aklr/plugins/aiter/README.md](../aklr/plugins/aiter/README.md)）。其 route 与 kernel 须遵守以下三条约束：

- **各 rank 决策一致**：route 只能依据所有 rank 完全相同的信息做路由判断，dispatcher 的选择结果须先在 vLLM 的 TP 通信组内同步一致，再由各 rank 同时 launch。若仅有部分 rank 执行 launch，会在 kernel 内部发生永久等待。
- **跨调用状态隔离管理**：kernel 跨调用保留的状态（peer 显存句柄、launch 计数器、健康状态字）须放在 kernel 源码目录下的 `runtime.py`（与 `kernel.py` 同级）。route 在首次调用前通过 dispatcher 选中的 kernel 模块（可从 `api.serving` 返回的元数据获取模块名），在 vLLM 的 TP 组上初始化状态；若调用方未显式初始化（例如 validation 场景），则由 kernel 首次调用时在 `torch.distributed` 默认通信组上自行初始化。
- **超时与快速失败（fail-stop）**：kernel 内部等待超过 10 s 即主动中止，导致整个通信组失败；若某 rank 在主机侧卡顿超过该时长，结果相同。此时 vLLM 插件会及时中止当前 step：每次 launch 后，插件会依次执行 `AFTER_STEP` 中的 step watch（`aklr/plugins/vllm/__init__.py`），其中尾段监控器（`latent_moe/failstop.py`）会在输出离开 worker 前抛出异常。设置 `AKLR_DISABLE=kimi_k3_latent_moe_tail@1.0` 可将全部调用回退至 vLLM 原有实现。

## 下一步

- 插件目录结构与 route 规范：[aklr/plugins/README.md](../aklr/plugins/README.md)。
- 使用 agent 自动编写与调优 kernel：[forge_task](forge_task.md)。
