# 每日端到端性能 CI 使用说明

[English](README.md)

本文介绍 AKLR 的每日端到端性能测试流程、GitHub 触发方式、本地 CLI、模型配置和 runner 设置。

## 1. Github Runner Pipeline 介绍

[e2e-perf-ci.yaml](../../.github/workflows/e2e-perf-ci.yaml)（workflow 名称 `AKLR-e2e-perf-ci`）对每个模型 × target × 框架组， 对多个并发点做 AKLR on/off 的消融性能测试。它调用 e2e、mono 和 accuracy 共用的 [benchmark.yaml](../../.github/workflows/benchmark.yaml)，其中包含五个 job：`schedule-gate` 只在定时触发时运行，判断 cron 是否到期（见 1.3 节）；其余四个如下：

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart TD
    T["手动、PR 标签<br>或定时触发"] --> P["plan<br>选择测试组<br>跳过未变的组"]
    L["site-data e2e/latest.json"] -.->|"已发布的 run key"| P
    P --> S["sweep<br>每组一个<br>matrix job"]
    S --> R["report<br>配对测试点<br>生成页面"]
    R -->|"main，定时<br>或勾选 publish"| D["publish<br>替换 e2e/ 中<br>本次运行的组"]
    D -.->|"workflow_run"| W["site.yaml<br>部署 site-data<br>到 Pages"]
    P -.->|"上传"| A["e2e-plan artifact"]
    A -.->|"读取 plan.json"| S
    A -.->|"读取 manifest.json"| R
    S -.->|"上传"| E["e2e-results artifact"] -.-> R
    R -.->|"上传"| F["e2e-site artifact"] -.-> D
```

### 1.1 手动触发

打开 [AKLR-e2e-perf-ci workflow](https://github.com/AMD-AGI/AKLR/actions/workflows/e2e-perf-ci.yaml)，点击 **Run workflow**。只有 `main` 上 [`allowlist.yaml`](../allowlist.yaml) 中的 reviewer 可以手动运行或 re-run，且只能选择 `main` 或 `refactor/main`（`refactor/main` 合入 `main` 之前，GPU runner 只接 `refactor/main` 的 job）；只有 `main` 的运行会发布。重跑请用 **Re-run all jobs**：沿用旧 plan 的重跑会跳过 sweep 和 report。

| 页面设置 / 输入名 | 默认值 | 含义 |
| --- | --- | --- |
| Branch / Use workflow from | 默认分支 `main` | `main` 或 `refactor/main`；选择其他分支时 plan 报错 |
| `models` | `all` | `e2e.yaml` 中的模型 ID，多个用英文逗号分隔，例如 `glm53-fp4`；`all` 选择全部模型 |
| `frameworks` | `all` | `sglang`、`vllm`，多个用英文逗号分隔，或 `all` |
| `targets` | `all` | [`../targets.yaml`](../targets.yaml) 中的机器，多个用英文逗号分隔，例如 `mi355x`，或 `all` |
| `force` | `true`，勾选 | 测量所有选中的组，即使与已发布结果相比没有变化 |
| `publish` | `false`，不勾选 | 勾选后用本次结果替换站点上对应的组（见 1.4 节） |

### 1.2 通过 PR 标签触发

对于本仓库内分支发起、目标分支为 `main` 或 `refactor/main` 的 PR，在 PR 页面的 **Labels** 中添加 **`ci:e2e-perf`**，以及一个或多个机器标签 **`ci:mi355x`**、**`ci:mi300x`**（即 [`../targets.yaml`](../targets.yaml) 中 target 的 `ci:<target>`）。

| 触发方式 | 测试组 | 跳过未变化的组 | 发布 Pages |
| --- | --- | --- | --- |
| PR 标签 `ci:e2e-perf` 和 `ci:<target>` | 白名单 reviewer 的 `/e2e-perf` 评论所列模型的全部框架，只测 PR 上机器标签对应的 target | 否 | 否 |

注意：
- PR 创建、更新提交、重新打开时，如果保留该标签，就会触发运行。添加标签时，只有新增的是 `ci:e2e-perf` 或机器标签，并且 PR 上已有 `ci:e2e-perf`，才会启动运行。
- 保留标签后推送新提交，会取消该 PR 正在运行或排队的 e2e run，并启动新的 run。
- 由 `allowlist.yaml` 中的 reviewer 在 PR 下发评论授权并指定模型：评论第一行以 `/e2e-perf` 开头，后面跟 `e2e.yaml` 中的模型 ID（不区分大小写），以逗号或空格分隔，例如 `/e2e-perf glm53-fp4, kimik3-fp4`；只写 `/e2e-perf all`（`all` 是唯一的名字）则选择全部模型。以最新一条此类评论为准；不是模型 ID 的名字会被跳过，未选中任何模型的评论会跳过本次运行。
- 机器标签决定在哪些机器上运行：PR 上每个 `ci:<target>` 加入对应的机器。没有机器标签时跳过本次运行；所选机器上没有任何所选模型的 recipe 时，plan 报错。
- 评论本身不会触发运行。reviewer 评论后，需要 Re-run all jobs 或推送新提交。授权以 `main` 上的 `allowlist.yaml` 为准，PR 中对名单的修改合入后才生效。

### 1.3 定时运行

将仓库变量 `AKLR_E2E_PERF_SCHEDULE_ENABLED` 设为 `true` 即可启用定时。时刻由 `AKLR_E2E_PERF_SCHEDULE_CRON` 指定，语法与 GitHub Actions 的 5 段 cron 相同（分 时 日 月 周，UTC）；未设置时为 `23 2 * * *`（每天 UTC 02:23）。

| 触发方式 | 测试组 | 跳过未变化的组 | 发布 Pages |
| --- | --- | --- | --- |
| 定时 | `e2e.yaml` 中的全部组 | 是 | 是 |

### 1.4 发布到站点

站点上的所有结果都来自 `main`；PR 运行只上传 `e2e-site` artifact。publish job 在定时运行和勾选 `publish` 的手动运行中执行，publish 会：

- 替换本次运行的组，保留本次跳过或未选中的组；
- 保留已由更新的 `main` commit 发布的组；
- 只有完整的一次运行（每个点都匹配）才会替换某组的结果。未完成的运行保留已有匹配点的组的数据，并记录在该行的 `last_attempt` 中：首页显示这次运行的状态和错误，把保留的数据置灰并注明其来源（"运行 N（日期）；数据仍来自某日的运行 M"），`section.json` 按这次运行的状态计数。保留的行沿用旧的 run key，下一次定时运行会重新测量该组；之后完整的一次运行会替换该行；
- 删除 `e2e.yaml` 中已不存在的组，并把每组的 `results.json` 归档到 `e2e/runs/<run-id>/`；
- 重写 `e2e/latest.json`、`e2e/index.html` 和 `e2e/section.json`。

[site.yaml](../../.github/workflows/site.yaml) 在 `main` 上的每次定时或手动 `AKLR-e2e-perf-ci` 运行结束后触发，把最新的 `site-data` 部署到 GitHub Pages。

## 2. CLI 命令介绍

### 2.1 准备环境与命令入口

本节命令在仓库的 `benchmarks` 执行。

```bash
# 从仓库根目录开始
cd benchmarks
python3 -m pip install pyyaml==6.0.3
python3 -m e2e_perf pipeline --help
```

| 子命令 | 用途 |
| --- | --- |
| `pipeline` | 单个模型/target/框架一键 plan → sweep → report → 清理 |
| `plan` | 选择测试组、计算 run key、跳过未变化的组，为每组写出 `plan.json`，并生成 `manifest.json` |
| `sweep` | 在固定版本的 Docker 镜像中测量一组：用 `scripts/install_aklr.sh` 安装当前 checkout，把权重快照读进页缓存（32 个文件并行，并保持映射到第一种模式的服务就绪，服务不必冷读），然后依次测 AKLR off 和 on。每种模式启动服务前，等到 `amd-smi` 显示所有 GPU 的显存利用率都为 0%；超过 300 秒则中止 |
| `report` | 配对 AKLR off/on 测点，生成总览、每个已测组的页面和 `manifest.json` |
| `publish` | 把 `report` 生成的站点合并进 `site-data` checkout 的 `e2e/`（见 1.4 节） |
| `rerender` | 用本 checkout 的代码，根据 `site-data` checkout 中 `e2e/` 已有的结果重新生成页面 |

### 2.2 使用 pipeline 一键测试

`pipeline` 每次只测试一个模型/target/框架，必须使用 `--model <id>`, `--commit` 是要测量的 AKLR commit。以下示例假定固定版本权重 snapshot 已经放在 `/data/hf/hub`。

```bash
python3 -m e2e_perf pipeline \
  --model glm53-fp4 \
  --framework sglang \
  --commit "$(git rev-parse HEAD)" \
  --hub /data/hf/hub \
  --out /data/e2e/local-001
```

| 参数 | 说明 |
| --- | --- |
| `--config` | 自定义 YAML 路径；默认使用本目录的 `e2e.yaml` |
| `--model` | 必填，模型 ID |
| `--target` | target ID；仅当模型只有一个 target 时可省略 |
| `--framework` | `sglang` 或 `vllm`；仅当该 target 只有一个框架时可省略 |
| `--commit` | 必填，要测量的 AKLR commit；计入 run key |
| `--hub` | 必填，主机上的 HF hub 缓存，只读挂载并离线使用 |
| `--out` | 必填，新的运行目录，内含 `plan/`、`results/` 和 `site/` |

### 2.3 分阶段测试

以下示例假定固定版本权重 snapshot 已经放在 `/data/hf/hub`。运行、work 和 cache 目录必须位于源码 checkout 之外；plan 与 sweep 必须使用同一 `--run-id`。

```bash
python3 -m e2e_perf plan \
  --models glm53-fp4 \
  --frameworks sglang \
  --commit "$(git rev-parse HEAD)" \
  --run-id local-001 \
  --out /data/e2e/local-001/plan

python3 -m e2e_perf sweep \
  --plan /data/e2e/local-001/plan/models/glm53-fp4/targets/mi355x/frameworks/sglang/plan.json \
  --hub /data/hf/hub \
  --run-id local-001 \
  --out /data/e2e/local-001/results/models/glm53-fp4/targets/mi355x/frameworks/sglang

python3 -m e2e_perf report \
  --plan /data/e2e/local-001/plan/manifest.json \
  --results /data/e2e/local-001/results \
  --out /data/e2e/local-001/site
```

| 子命令 | 参数 | 说明 |
| --- | --- | --- |
| `plan` | `--config` | 自定义 YAML 路径；默认使用本目录的 `e2e.yaml` |
| `plan` | `--models` / `--frameworks` / `--targets` | 逗号分隔的 ID，或 `all`（默认） |
| `plan` | `--commit` | 必填，要测量的 AKLR commit；计入 run key |
| `plan` | `--latest` | `site-data` 的 `e2e/latest.json`；文件不存在或为空视为尚无已发布结果 |
| `plan` | `--force` | 测量所有选中的组，不跳过任何组 |
| `plan` | `--run-id` | 默认取 `$GITHUB_RUN_ID`，否则为 `local` |
| `plan` | `--pr-comments` / `--pr-labels` / `--allowlist` / `--manual-actor` / `--manual-ref` | CI 授权用（见 1.1、1.2 节）；`--allowlist` 默认 `benchmarks/allowlist.yaml` |
| `sweep` | `--plan` / `--out` | 必填，单个组的 `plan.json` 及其结果目录 |
| `sweep` | `--hub` | 主机上的 HF hub 缓存，只读挂载并离线使用 |
| `sweep` | `--cache` / `--work` | 主机上的 kernel 缓存与工作目录；默认 `<out>/cache` 与 `<out>/work` |
| `sweep` | `--run-id` | 默认取 `$GITHUB_RUN_ID`，否则为 `local`；须与 plan 一致，report 才接受结果 |
| `report` | `--run-url` | 页面中显示的 CI 运行链接 |

### 2.4 输出目录

```text
<run>/
├── plan/
│   ├── manifest.json
│   └── models/<model-id>/targets/<target-id>/frameworks/<framework>/plan.json
├── results/models/<model-id>/targets/<target-id>/frameworks/<framework>/
│   ├── launcher.log
│   ├── install.log
│   ├── results.json
│   ├── cache/                 # 默认 --cache
│   ├── work/                  # 默认 --work；存放固定版本的 InferenceX 客户端
│   └── attempts/<attempt-id>/<mode>/
│       ├── server.log
│       └── <workload>/c<conc>/
│           ├── result.json
│           ├── client.log
│           └── dry-run/           # 该点不计分的空跑：result.json、client.log
└── site/
    ├── index.html
    ├── manifest.json
    └── models/<model-id>/targets/<target-id>/frameworks/<framework>/
        ├── index.html
        └── results.json
```

`<mode>` 为 `disabled`（AKLR off）或 `enabled`（AKLR on）。每个点记录 total tok/s/GPU（`total_token_throughput` / `gpus`）和 P90 tok/s/user（1000 / P90 TPOT）；只有全部请求都完成时该点才计入。

## 3. 配置介绍

### 3.1 e2e.yaml 字段说明

客户端是 [`benchmarks/inferencex.yaml`](../inferencex.yaml) 为所有基准测试固定的 InferenceX commit 中的 `infx.bench_serving`。当前配置（节选）：

```yaml
workloads:
  - id: 8k1k
    isl: 8192
    osl: 1024
    random_range_ratio: 1.0
    num_prompts_per_conc: 10
    min_num_prompts: 100
    warmups_per_conc: 2
    dry_run_prompts_per_conc: 10
    seed: 0
models:
  glm53-fp4:
    display_name: GLM-5.3 MXFP4
    family: GLM
    weights:
      repo: amd/GLM-5.3-Quark-MXFP4-AttnFP8
    concurrency: [1, 2, 8, 16, 48]
    targets:
      mi355x:
        frameworks: [sglang]
  # 其余模型结构相同
```

| 字段 | 说明 |
| --- | --- |
| `workloads[].id` | workload ID，互不相同，规则与模型 ID 相同 |
| `workloads[].isl` / `osl` | 随机输入、输出长度（token），正整数 |
| `workloads[].random_range_ratio` | 传给客户端的 `--random-range-ratio` |
| `workloads[].num_prompts_per_conc` | 每点请求数 = max(该值 × 并发数, `min_num_prompts`)，正整数 |
| `workloads[].min_num_prompts` | 每点请求数下界，正整数；避免低并发点请求太少、误差偏大 |
| `workloads[].warmups_per_conc` | 每点预热请求数 = 该值 × 并发数 |
| `workloads[].dry_run_prompts_per_conc` | 每点正式测量前，在同一个服务里先空跑一轮（不计分）：发该值 × 并发数个 prompt，种子为 `(seed + 并发数 + 1000000) mod 2³²`，且须全部完成，让该点各种 batch 形状的 kernel 在计分前编译好。客户端自带的预热只有一两波同起同落的请求，碰不到多波请求错开后 prefill 与 decode 混合出的 batch 形状；单独的种子避免空跑的 prompt 进入前缀缓存。整数且 ≥ 0，0 表示不空跑；空跑耗时记在该点的 `dry_run_s` |
| `workloads[].seed` | 客户端随机种子，整数；每点实际用 `seed + 并发数`，AKLR 两个模式下相同，使请求数相同的点不会重复同一批 prompt 而命中前缀缓存 |
| `models.<id>` | 模型标识，用于 CLI 选择、目录与结果；1–64 位小写字母、数字、`_`、`-`，首位须为字母或数字 |
| `display_name` | 必填，报告展示名 |
| `family` | 必填，模型系列，其 recipe 存放在 `recipes/<family>/` 下 |
| `weights.repo` / `weights.revision` | Hugging Face 仓库，以及可选的 commit SHA。不填时，服务加载 hub 的 `refs/main` 指向的快照，没有则加载仓库唯一的快照，结果中记录实际加载的 revision；此时 run key 不跟随 hub 上的副本，新副本要等该组下次变更时才会被测量 |
| `concurrency` | 非空、互不相同的正整数列表；每个 workload 在每个并发数上各跑一次 |
| `targets.<target-id>` | [`../targets.yaml`](../targets.yaml) 中的一台机器，例如 `mi355x`。它的 GPU（每块可见 GPU 须匹配名称正则与架构，GPU 数量须等于 `gpu_count`）和 runner 都取自那里 |
| `frameworks`（target 内） | `sglang`、`vllm` 列表；每个框架是一个独立的组，使用独立的 recipe |

所有已配置的组都会测量，没有 `enabled` 开关。服务镜像由 plan 从 [`stack.json`](../../stack.json) 读取对应框架、对应 target GPU 架构的 CI 镜像。

### 3.2 新增模型

按上面的结构在 `e2e.yaml` 的 `models:` 下加入一个节点，再为每个框架添加 recipe：`recipes/<family>/<target-id>/<framework>/serving.<model-id>.json`。recipe 没有 schema 文件，参考已有文件即可，例如 [serving.glm53-fp4.json](recipes/GLM/mi355x/sglang/serving.glm53-fp4.json)：

| 字段 | 说明 |
| --- | --- |
| `schema` | `1` |
| `gpus` | 服务使用的 GPU 数；须等于命令中唯一的张量并行大小（`--tp`、`--tp-size`、`--tensor-parallel-size` 或 `-tp`），且不超过 `gpu_count` |
| `served_model_name` | 客户端请求的模型名 |
| `aiter` | 可选：`image`（默认）使用镜像自带的 AITER；`stack` 在其上安装 `stack.json` 中的 AITER |
| `launch.command` | 服务启动参数；`${E2E_MODEL_PATH}`、`${E2E_PORT}` 会被替换为 snapshot 路径和空闲端口 |
| `launch.env` | 服务环境变量。`AKLR_PLUGIN`、`AKLR_PLUGIN_SGLANG` / `AKLR_PLUGIN_VLLM` 和 `AKLR_PLUGIN_AITER` 由 sweep 按模式设置 |
| `runtime` | `ready_timeout_s`、`poll_s`、`point_timeout_s` |
| `notes` | 命令来源及所做的修改 |

recipe、权重、workload、客户端或 target 的 runner 的任何改动都会改变该组的 run key，下一次定时运行会重新测量它。

每组的 sweep job 在其 target 的 runner（`targets.yaml`）上、以计划的镜像起容器运行，从机器的 HF hub 缓存读取权重和 recipe 用到的草稿模型；缓存只读挂载到容器的 `/mnt/hf_cache`：MI355X 上是宿主机的 `/mnt/hf_cache`，MI300X 上是仓库变量 `AKLR_HF_CACHE_MI300X` 给出的宿主机路径。仓库或草稿模型的 snapshot 缺失时 sweep 失败。该缓存每个仓库只存一份，所以 `e2e.yaml` 不固定 revision：sweep 加载缓存中的那一份。

该缓存不写 `refs/`，而离线时 huggingface_hub 只能通过 `refs/main` 解析不带 revision 的仓库名：框架正是这样引用草稿模型的，即使 recipe 固定了草稿模型的 revision，SGLang 也按 `main` 读取它的 config。因此 e2e、mono 和 accuracy 的服务进程通过工作目录中的视图 `hf-hub/` 读取 hub：视图链接 hub 中的各项，并为没有 `refs/main`、只有一个 snapshot 的仓库补一个指向该 snapshot 的 `refs/main`。hub 本身保持只读。

## 4. 仓库设置

1. 在 **Settings → Secrets and variables → Actions → Variables** 设置：

| 仓库变量 | 是否需要 | 值与用途 |
| --- | --- | --- |
| `AKLR_E2E_PERF_SCHEDULE_ENABLED` | 启用定时时填写 | 字符串 `true`；只控制定时触发，不影响手动或 PR 标签触发 |
| `AKLR_E2E_PERF_SCHEDULE_CRON` | 可选 | 5 段 cron，UTC，例如 `23 2 */2 * *`。未设置时每天 UTC 02:23 |
| `AKLR_HF_CACHE_MI300X` | 测量 MI300X target 时填写 | MI300X runner 的 HF hub 缓存，宿主机路径；未设置时 MI300X 组的 sweep job 报错 |
| `AKLR_E2E_PERF_DISPLAY_ENABLED` | 隐藏 e2e 栏目时填写 | 设为 `false`（不区分大小写）时，部署的站点不包含 e2e 栏目。未设置或取其他值时照常显示。结果仍保留在 `site-data` 中。|

2. 需要发布报告时，在 **Settings → Pages** 将构建与部署来源设为 **GitHub Actions**。publish job 在 `e2e-perf-bot` environment（部署分支只允许 `main`）中运行，以 GitHub App `aklr-e2e-perf-ci` 的身份推送：

| 名称 | 类型 | 用途 |
| --- | --- | --- |
| `AKLR_E2E_PERF_BOT_APP_ID` | `e2e-perf-bot` environment secret | `actions/create-github-app-token` 使用的 App ID（token 带 `contents: write`） |
| `AKLR_E2E_PERF_BOT_PRIVATE_KEY` | `e2e-perf-bot` environment secret | 该 App 的私钥 |
| `AKLR_E2E_PERF_BOT_LOGIN` | `e2e-perf-bot` environment 变量 | 作为 commit 作者的 bot 登录名（`aklr-e2e-perf-ci[bot]`） |
