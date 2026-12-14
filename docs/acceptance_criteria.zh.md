# Kernel 与插件的合入标准

[English](acceptance_criteria.md)

提交 kernel PR 或插件 PR 须满足以下合入标准：

| 标准 | 适用范围 | 要求 | 检查方式 |
|---|---|---|---|
| Kernel | 每个 kernel 文件 | 至少一个 workload 相对 baseline 加速 ≥ 5% | CI 自动检查 |
| 端到端 | 新增或扩展的插件 route | 在声明的 workload 下，端到端性能提升 ≥ 2% | 在 PR 描述中报告 |

## Kernel 标准：5%

- CI 会测量每个 workload，并将相对 baseline 的加速比写入 kernel 文件。
- 每个 kernel 文件至少须有一个 workload 同时满足结果正确且加速 ≥ 5%，方可合入；否则 validation 会报 `no_qualifying_workload` 并失败。
- base 分支上已有的 kernel 文件，只要至少一个 base 上已有的 workload（kernel、轴和 scalars 都相同）结果正确且加速 ≥ 3%（Soft Entry，默认 1.03，可用 `AKLR_SOFT_MIN_SPEEDUP` 设置）即可保留；文件里新增的 workload 仍须达到 5%。实测加速比在 5% 附近时会随每次运行上下波动，软阈值避免这类 kernel 让未改动它的 PR 的 CI 失败。
  validation 没有 base 可比时（不带 `--base`，例如 main 上的全量运行），文件自身存储为结果正确且加速达到 Soft Entry 的 workload 视为已有。报告会把这样通过的文件列在 `Admitted at Soft Entry only` 下。运行时看的是文件里存储的加速比（见下面两条）：main 只在实测值与存储值相差超过 2% 时回写，存储值低于 `AKLR_MIN_SPEEDUP` 的 workload 自身不会被启用。
- 运行时，精确 workload key 须达到 `AKLR_MIN_SPEEDUP`（默认 1.05）方可启用该 kernel。
- 仅在 `any_size` 轴上不同的 workload 共用一个 key：只要其中至少一个达到门槛，且没有记录为精度失败的 workload，该 schema 即可服务此 key 覆盖的所有合法轴值，包括已测但低于速度门槛的兄弟 workload。其他兄弟 workload 没有独立的速度底线。
- baseline 定义在算子的 `baseline.py` 中：`aklr/plugins/aiter/` 下的算子通常以 AITER 算子为 baseline，插件算子则以 SGLang 或 vLLM 的原有实现为 baseline。

## 端到端标准：2%

插件 route 会替换 SGLang 或 vLLM 中的函数。CI 仅验证单个 kernel，不会运行完整模型，因此需要实测端到端性能提升，并在 PR 描述中报告。

### 需要报告的场景

| PR 类型 | 端到端数据要求 |
|---|---|
| 新增 route（`@sglang_route`、`@vllm_route` 或 `@sglang_call_route`） | 必须提供 |
| 扩展已有 route 的覆盖范围（例如新增分支，或支持新的 serving 配置） | 必须提供 |
| 为已有算子或 route 新增、修改 kernel 或 workload | 建议提供，非必须 |
| 在 `aklr/plugins/aiter/` 中新增算子 | 建议提供，非必须 |

### 报告内容

在 PR 描述的 `End to end` 小节中提供以下信息：

- **测试配置**：模型名称、GPU 型号与数量、workload 参数（输入/输出长度、并发数）。
- **测试结果**：在保持其他条件一致的前提下，分别关闭本 PR 的算子（`AKLR_DISABLE=<contract id>,...`）与开启算子运行测试，给出两种配置的吞吐或延迟数据及提升幅度。
- **复现命令**：启动服务和执行 benchmark 的完整命令。
