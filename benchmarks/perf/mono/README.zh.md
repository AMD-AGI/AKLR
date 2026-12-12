# Mono Kernel CI 指南

[English](README.md)

Mono kernel CI 对每个模型/target/框架组，比较 AKLR 的 mono kernel 与服务框架自己的 mono kernel：一个并发 1 的 AgentX 点，
每侧 30 分钟，各起一个服务器。

| 侧 | AKLR | 执行 decode 的是 |
| --- | --- | --- |
| `baseline` | 关闭 | 框架自己的 mono kernel：SGLang 的 `--enable-amd-monokernel` 加 sgl-amd-mono，或 vLLM 的（`--monokernel`、`latency_specialized`） |
| `aklr` | 开启 | AKLR 的：SGLang 上它的 mono kernel spec，vLLM 上它的层路由 |

两侧是二选一，不是叠加：SGLang 对一个架构只接受一个插件的 spec（由 `SGLANG_PLUGINS` 选择）；vLLM 没有 mono kernel 的插件接口，
AKLR 通过路由把层 kernel 接到 vLLM 自己的路径上，而框架的 mono kernel 会绕过这条路径。框架镜像里没有该模型 mono kernel 的组
只测 AKLR 一侧。每组页面以 diff 显示两侧的服务器启动命令。

## 1. GitHub 流水线

[mono-ci.yaml](../../../.github/workflows/mono-ci.yaml)（workflow `AKLR-mono-ci`）的 job 与触发方式同
[e2e-perf-ci.yaml](../../../.github/workflows/e2e-perf-ci.yaml)：plan（选组，跳过未变化的组）、sweep（每组一个 SaFE workload）、
report 与 publish（写入 site-data 的 `mono/`，由 `site.yaml` 部署）。

| 触发 | 测哪些组 | 跳过未变化的组 | 发布 |
| --- | --- | --- | --- |
| 手动（在 `main` 上 **Run workflow**，限 [`allowlist.yaml`](../allowlist.yaml) 中的 reviewer） | `models` / `frameworks` 输入 | 仅当取消勾选 `force` | 勾选 `publish` 时 |
| PR 标签 `ci:mono-mi355x` | 白名单 reviewer 的 `/mono-mi355x <模型 id 或 all>` 评论所列模型 | 否 | 否 |
| 定时（`AKLR_MONO_SCHEDULE_ENABLED=true`） | `mono.yaml` 中所有组 | 是 | 是 |

组的 run key 包含 AKLR 提交与每侧的 serving plan（镜像、权重、recipe、客户端、trace）。PR 评论、`ci:priority-high` 与重跑规则同
e2e（[e2e_perf/README.zh.md](../e2e_perf/README.zh.md) 1.2 节）。

发布规则同 e2e（1.4 节），只有一处不同：某次运行缺了一侧时，只有它测到了已发布数据里的每一侧，才会替换该组的数据。因此在镜像升级前
框架一侧一直失败的组，仍会显示每次运行的 AKLR 数据；而缺了某一侧的运行会保留之前的数据，置灰，并显示这次运行的状态。

## 2. 命令行

在 `benchmarks/perf` 下运行（`python3 -m pip install pyyaml==6.0.3`）。

| 命令 | 用途 |
| --- | --- |
| `plan` | 选组；按 AgentX 的方式由每侧 recipe 生成 serving plan；计算 run key，跳过未变化的组；每组写 `plan.json`，并写 `manifest.json` |
| `inspect-images` | 为 SaFE 写出每个计划组的 `execution.json`（镜像在 registry 中的信息） |
| `sweep` | 在此处（装好 AKLR 的框架镜像中）测一个组：先 baseline 一侧（AKLR 关闭），再 AKLR 一侧（AKLR 开启）；`--summarize` 把保存的测量写入 job summary |
| `report` | 配对两侧，生成首页、每个已测组的页面和 `manifest.json` |
| `publish` / `rerender` | 把报告合并进 site-data 的 `mono/`；用其中已有的结果重新生成页面 |

`sweep` 复用 AgentX 的执行：客户端代码与 trace、一个点的服务器与客户端运行。服务器与客户端的 tokenizer 都从 `HF_HUB_CACHE`
中钉住的快照加载。

## 3. 配置

[`mono.yaml`](mono.yaml) 与 [`agentx.yaml`](../agentx/agentx.yaml) 结构相同（`recipe_source`、`aiter`、`advisory_env` 含义一致；
`runner_label` 为 `aklr-safe`，即运行 sweep 的 SaFE runner），另有 `duration_s`。

每侧的 recipe 为 `recipes/<family>/<target>/<framework>/serving.<model>.<side>.json`，是一个 AgentX recipe
（[serving.schema.json](../agentx/recipes/serving.schema.json)），只有一个并发 1 的点，`client_env.DURATION` 等于 `duration_s`。
每组都有 `aklr` recipe；没有 `baseline` recipe 的组只测 AKLR 一侧。同一组两侧的 recipe 只在两者 mono kernel 不同之处有差别。

投机解码按 InferenceX 的 golden 接受长度模拟接受，与 InferenceX 的 AgentX 运行注入的一致；每份 recipe 都写明了这个值。
InferenceX 没有某份 recipe 所用 draft 的曲线时，`mono.yaml` 注明借用了哪个值。

## 4. 仓库设置

| 名称 | 用途 |
| --- | --- |
| `AKLR_SHARED_HF_HUB_DIR` | SaFE pod 读取权重的 HF hub 缓存（与 e2e 共用） |
| `AKLR_MONO_SCHEDULE_ENABLED` | 设为 `true` 开启定时运行 |
| `AKLR_MONO_SCHEDULE_CRON` | 五段 cron，UTC；未设置时为每天 14:41 UTC |
| `AKLR_MONO_DISPLAY_ENABLED` | 设为 `false`（不区分大小写）时，部署的站点隐藏该 section |

publish job 在 `e2e-perf-bot` environment 中运行，以 e2e perf bot 的身份推送（使用其 secrets 与 `AKLR_E2E_PERF_BOT_LOGIN`）。
