# 插件教程：替换 SGLang 函数

当优化需要跨越单个算子边界时，可通过插件将 SGLang 中的整个函数替换为单个 AKLR 算子。本教程以 `deepseek_v2_mxfp4_moe` 为例，该算子接管 GLM-5 的整个 MoE 层；相比之下，`aklr/plugins/aiter` 中的 `fused_moe` 仅覆盖其中的专家计算部分。

开始之前，请先阅读 [Ops 教程](ops_tutorial.zh.md)（插件内的算子写法与之完全一致）。插件的目录结构与规范详见 [aklr/plugins/README.md](../aklr/plugins/README.md)。

## 插件的适用场景

SGLang 在 `DeepseekV2MoE.forward_normal`（`srt/models/deepseek_v2.py`）中分多次调用完成 GLM-5 的 MoE 层计算，而 `fused_moe` 仅覆盖其中部分步骤：

| 步骤 | 计算内容 | `fused_moe` | `deepseek_v2_mxfp4_moe` |
|---|---|---|---|
| 1 | 路由 GEMM：计算每个 token 对 256 个路由专家的打分 | — | ✓ |
| 2 | 专家选择：sigmoid 加 correction bias，选取 top-8 专家，权重归一化后乘以 2.5 | — | ✓ |
| 3 | 将共享专家作为第 9 个专家追加，权重为 1 | — | ✓ |
| 4 | 按专家对 token 分组 | ✓ | ✓ |
| 5 | 输入量化为 MXFP4 | ✓ | ✓ |
| 6 | GEMM：gate 与 up | ✓ | ✓ |
| 7 | 激活 SiLU(gate) × up 并量化为 MXFP4 | ✓ | ✓ |
| 8 | GEMM：down | ✓ | ✓ |
| 9 | 对每个 token 选中的专家输出加权求和 | ✓ | ✓ |
| 10 | 多卡归约（all-reduce） | — | — |

SGLang 在调用 `fused_moe` 之前，会将第 1–3 步作为独立算子依次执行。decode 阶段单次调用的 token 数很少，多次调用的 kernel 启动开销以及中间张量的读写占用了该层相当大比例的耗时。若要一并优化这些步骤，就需要用单个算子接管整个 MoE 层；由于 SGLang 中不存在覆盖整层的单一底层调用，因此需要通过插件直接替换该函数。

选型原则：

- 仅需优化单个算子时，在 `aklr/plugins/aiter` 中实现算子。
- 优化需要跨越单个算子边界时，通过插件实现。

## 运行机制

设置 `AKLR_SGLANG_PLUGIN=1` 后，每次调用 `DeepseekV2MoE.forward_normal` 都会先进入 route：由 route 决定将调用分发给 AKLR 算子，或回退至 SGLang 原有实现（详见[调用流程](../aklr/plugins/README.md#call-flow)）。

## 实现步骤

### 1. 确定目标替换函数

目标函数为 SGLang `srt/models/deepseek_v2.py` 中的 `DeepseekV2MoE.forward_normal`。它完成上表第 1–10 步并返回该层输出；当 `self.reduce_results` 为真时，输出已完成跨卡求和。其在 SGLang 0.5.23 中的函数签名如下，route 须保持完全一致：

```python
def forward_normal(self, hidden_states, gemm_output_zero_allocator=None, input_ids=None, input_ids_global=None,
                   skip_shared_experts=False, use_vision_topk=False, return_moe_output=False,
                   leave_output_sum=False):
```

### 2. 创建算子包

新建 `aklr/plugins/sglang/models/deepseek_v2/`（目录名对应 SGLang 源文件名）。包内文件结构与 `aklr/plugins/aiter` 中的算子一致：`__init__.py`、`contract.py`、`reference.py`、`baseline.py`、`api.py` 和 `impls/`。包名即算子的 `op_type`，在 `aklr/plugins/aiter` 和 `aklr/plugins` 范围内必须全局唯一。

### 3. 编写算子

写法同 [Ops 教程](ops_tutorial.zh.md)第 6 节。针对本例算子：

- `contract.py`：定义 `DEEPSEEK_V2_MXFP4_MOE`（`deepseek_v2_mxfp4_moe@1.0`）：
  - 输入：`forward_normal` 所需的全部张量，包括 `hidden_states`、路由权重 `router_weight` 与 `correction_bias`、专家权重 `w1`/`w1_scale`/`w2`/`w2_scale`（共享专家置于末尾，即 `n_experts = n_routed + 1`），以及标量 `routed_scaling_factor`；
  - attr：路由参数 `topk`、`num_expert_group`、`topk_group`、`renormalize` 和 `scoring_func`；
  - 输出：`out`，即该层在当前卡上的局部输出（多卡归约之前的结果）。
- `reference.py`：`DeepseekV2Mxfp4MoeReference`，按 contract 定义在 float32 下计算，最终将 `out` 转为 contract 声明的 dtype 返回。
- `baseline.py`：`DeepseekV2Mxfp4MoeBaseline`，复现 SGLang 当前执行第 1–9 步的路径：路由 GEMM、AITER 分组 top-k、SGLang 追加共享专家以及 AITER `fused_moe`。kernel 的性能基线是这整条路径，而非单独的 `fused_moe`。
- `api.py`：算子入口函数 `@api(DEEPSEEK_V2_MXFP4_MOE)`，函数体写 `...`。

### 4. 编写 route

route 定义在 `api.py` 中，紧邻算子入口函数（下文省略部分参数）：

```python
@sglang_route("sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_normal", versions=("0.5.23",))
def _moe_forward_normal(self, hidden_states, ...):  # 参数签名与目标函数完全一致
    # AKLR 不支持的 SGLang 配置
    if _forward_normal_falls_back(self, ...):
        return FallbackReason.OUT_OF_CONTRACT
    # 按专家权重格式选择算子，并将模块权重与输入整理为算子参数
    op, arguments = _moe_call(self, hidden_states)
    out = op(**arguments)
    # 算子未接管，或原函数当前无需多卡归约
    if isinstance(out, FallbackReason) or not self.reduce_results:
        return out
    # 原函数的最后一步（第 10 步），由 route 自行执行
    from sglang.srt.layers.moe import post_experts_all_reduce

    return post_experts_all_reduce(out)
```

上述实现依赖两个辅助函数：

- `_forward_normal_falls_back`：遇到算子不支持的 SGLang 配置时返回 `True`，包括特定调用参数（`skip_shared_experts`、`return_moe_output` 等）、图模式与专家并行配置（多个 MoE route 共用的校验逻辑位于 `models/moe_blocks.py`），以及其他格式的专家权重。
- `_moe_call`：根据专家权重格式选择对应算子（Quark MXFP4 使用 `deepseek_v2_mxfp4_moe`，128×128 分块缩放 fp8 使用 `deepseek_v2_fp8_moe`），并从模块中提取参数：`hidden_states`、作为 `router_weight` 的 `mlp.gate.weight`、专家权重与 scale，以及路由参数。

形状、dtype、token 数和 GPU 型号交由算子自身判断。route 的完整规范参见 [aklr/plugins/README.md](../aklr/plugins/README.md#rules-for-routes)。

### 5. 添加测试输入

在 `tests/plugins/sglang/cases.py` 的 `SMALL_POINTS` 中为算子添加一个小规模 `PointSpec`：

```python
PointSpec(
    contract_id="deepseek_v2_mxfp4_moe@1.0",
    axes={"n_tokens": 4, "model_dim": 256, "n_routed": 8, "inter_dim": 256},
    dtypes={"hidden_states": "bfloat16", "router_weight": "bfloat16", "correction_bias": "float32",
            "w1": "float4_e2m1", "w1_scale": "float8_e8m0", "w2": "float4_e2m1", "w2_scale": "float8_e8m0",
            "out": "bfloat16"},
    attrs={"topk": 8, "num_expert_group": 1, "topk_group": 1, "renormalize": True, "scoring_func": "sigmoid"},
    layout_variant_name="shuffled_16x16",
),
```

由于该算子的 baseline 仅支持在 gfx950 上运行，还需将其 contract ID 加入同一文件的 `GFX950_CONTRACT_IDS`。随后更新 `tests/plugins/sglang/names.txt`：

```bash
AKLR_UPDATE_NAMES=1 pytest tests/plugins/aiter/provider/test_contracts.py
```

route 无需单独编写挂载测试：`tests/plugins/sglang/test_hook.py` 会自动校验每个 route，确认其目标函数在当前安装的 SGLang 中存在、参数签名一致，且未被其他 route 重复替换。

### 6. 编写 kernel 并验证

参照 [Ops 教程](ops_tutorial.zh.md)第 2 至第 5 节执行，将场景替换为 GLM-5 MXFP4 MoE 层在 TP8 下的形状。脚本中的 contract、`PointSpec` 与 workload 如下所示，其中标量 `routed_scaling_factor` 随每个 workload 传入；该算子已提交的 kernel 使用 Triton 编写（脚本中 `language` 设为 `triton`）：

```python
contract = ContractRegistry.default().get("deepseek_v2_mxfp4_moe@1.0")
point = PointSpec(
    contract_id="deepseek_v2_mxfp4_moe@1.0",
    axes={"n_tokens": 1, "model_dim": 6144, "n_routed": 256, "inter_dim": 256},
    dtypes={"hidden_states": "bfloat16", "router_weight": "bfloat16", "correction_bias": "float32",
            "w1": "float4_e2m1", "w1_scale": "float8_e8m0", "w2": "float4_e2m1", "w2_scale": "float8_e8m0",
            "out": "bfloat16"},
    attrs={"topk": 8, "num_expert_group": 1, "topk_group": 1, "renormalize": True, "scoring_func": "sigmoid"},
    layout_variant_name="shuffled_16x16")
workloads = [contract.workload_for(point.model_copy(update={"axes": {**point.axes, "n_tokens": t}}),
                                   {"routed_scaling_factor": 2.5}) for t in (32, 128, 256)]
```

生成的 schema 会写入该场景已有 kernel 所在的目录：`aklr/plugins/sglang/models/deepseek_v2/impls/triton/deepseek_v2_mxfp4_moe_shuffled_16x16_model_dim6144_n_routed256_inter_dim256/`。验证与提交 PR 的流程同 Ops 教程。

### 7. 在 SGLang 中端到端验证

`validate` 仅验证 kernel 与 reference 的一致性，不覆盖 route 逻辑；route 须通过运行完整模型验证。以 TP8 配置启动 GLM-5（MXFP4）的 SGLang 服务：

```bash
SGLANG_USE_AITER=1 AKLR_SGLANG_PLUGIN=1 python -m sglang.launch_server \
    --model-path <GLM-5 MXFP4 checkpoint> --tensor-parallel-size 8 --trust-remote-code
```

启动日志会打印已挂载的函数数量（`aklr hooks N sglang functions on sglang 0.5.23`），模型输出须保持正确。

新增 route 还须提供端到端性能数据：在同一服务配置下，分别关闭该算子（`AKLR_DISABLE=deepseek_v2_mxfp4_moe@1.0`）与开启算子运行 benchmark，将对比结果写入 PR 的 `End to end` 小节。合入标准为在声明的 workload 下端到端性能提升 ≥ 2%（详见[合入标准](acceptance_criteria.zh.md)）。

## 下一步

- 插件目录结构、route 规范与 SGLang 升级流程：[aklr/plugins/README.md](../aklr/plugins/README.md)。
- 使用 agent 自动编写与调优 kernel：[forge_task](forge_task.md)。
