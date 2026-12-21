# Mono Kernel CI

[English](README.md)

比较 AKLR 的 mono kernel 与推理框架自带的 mono kernel：同一模型、同一配置，两侧各起一个服务器，
以并发 1 运行 30 分钟 AgentX，比较吞吐与交互速度。结果见看板的 "Mono kernel" 页面。

## 对比对象

| 框架 | 框架一侧 | AKLR 一侧 |
| --- | --- | --- |
| SGLang | sgl-amd-mono 的 mono kernel（`--enable-amd-monokernel`） | AKLR 的 mono kernel（同一开关） |
| vLLM | vLLM 的 specialized decode（`--monokernel`） | vLLM 原生 decode 加 AKLR 的层 kernel |

vLLM 没有面向外部插件的 mono kernel 接口，因此 vLLM 上的 AKLR 一侧不是 mono kernel，而是在原生路径上替换部分层。

两侧配置取自 InferenceX 的 AgentX 配置，投机解码按 InferenceX 的 golden 接受长度模拟。

## 结果说明

- **吞吐**：AKLR ÷ 框架，每卡每秒 token 数（输入加输出）。
- **交互速度**：AKLR ÷ 框架，P90 单用户每秒 token 数。
- **状态**：
  - 成功：两侧均已测得；
  - 部分成功：仅测得一侧，页面注明另一侧失败的原因；
  - 已知失败：`mono.yaml` 中标注暂时无法运行的一侧（例如框架镜像中的 mono kernel 版本过旧），修复后自动恢复测量。
- 模型详情页列出两侧数据，以及两侧启动命令的差异。

## 运行方式

| 方式 | 操作 | 发布到看板 |
| --- | --- | --- |
| PR | 添加 `ci:mono-mi355x` 标签，由 [`allowlist.yaml`](../allowlist.yaml) 中的 reviewer 评论 `/mono-mi355x <模型 id 或 all>`，并由 member、collaborator 或 owner 批准当前 head 提交，再重新运行 workflow | 否 |
| 手动 | 在任意分支上运行 workflow `AKLR-mono-ci`，可指定模型 | 在 `main` 上且勾选 `publish` 时 |
| 定时 | 每天运行全部模型，无变化的模型跳过 | 是 |

两侧使用本次检出的 `stack.json` 中同一个框架镜像，与其他 SaFE CI 任务共用两个 GPU 节点。

## 添加或修改模型

1. 在 [`mono.yaml`](mono.yaml) 中添加条目：权重、配置来源，必要时注明已知失败的一侧及原因。
2. 每侧一份配置：`recipes/<family>/<target>/<framework>/serving.<model>.<baseline|aklr>.json`，两份仅在 mono kernel
   相关部分不同。
3. 本地检查：`cd benchmarks && python3 -m mono plan --commit $(git rev-parse HEAD) --out /tmp/mono-plan`。

## 仓库设置

| 名称 | 作用 |
| --- | --- |
| `AKLR_MONO_SCHEDULE_ENABLED` | 设为 `true` 时开启定时运行 |
| `AKLR_MONO_SCHEDULE_CRON` | 定时运行的 cron（UTC），默认每天 14:41 |
| `AKLR_MONO_DISPLAY_ENABLED` | 设为 `false` 时看板隐藏 mono 页面 |
