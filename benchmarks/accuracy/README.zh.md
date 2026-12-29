# 每日精度 CI 使用说明

[English](README.md)

本文介绍 AKLR 的每日精度测试流程：评测内容与判定方式、GitHub 触发方式、站点页面、本地 CLI、配置和 runner 设置。

## 1. Github Runner Pipeline 介绍

[accuracy-ci.yaml](../../.github/workflows/accuracy-ci.yaml)（workflow 名称 `AKLR-accuracy-ci`）在其 target 的 runner 上评测每个选中的组（[`../targets.yaml`](../targets.yaml) 中的机器，以计划的镜像起容器运行，与 e2e 的 sweep 一样从机器的 HF hub 缓存读取权重），并与其参考运行比较。它调用 e2e、mono 和 accuracy 共用的 [benchmark.yaml](../../.github/workflows/benchmark.yaml)，其中包含五个 job：`schedule-gate` 只在定时触发时运行，判断 cron 是否到期（见 1.3 节）；其余四个如下：

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart TD
    T["手动、PR 标签<br>或定时触发"] --> P["plan<br>选择测试组<br>决定是否建参考运行"]
    L["site-data accuracy/latest.json"] -.->|"已发布的 run key<br>与参考运行"| P
    P --> S["sweep<br>每组一个<br>matrix job"]
    S --> R["report<br>判定分数<br>生成页面"]
    R -->|"main，定时<br>或勾选 publish"| D["publish<br>替换 accuracy/ 中<br>本次运行的组"]
    D -.->|"workflow_run"| W["site.yaml<br>部署 site-data<br>到 Pages"]
    P -.->|"上传"| A["accuracy-plan artifact"]
    A -.->|"读取 plan.json"| S
    A -.->|"读取 manifest.json"| R
    S -.->|"上传"| E["accuracy-results artifact"] -.-> R
    R -.->|"上传"| F["accuracy-site artifact"] -.-> D
```

### 1.1 手动触发

打开 [AKLR-accuracy-ci workflow](https://github.com/AMD-AGI/AKLR/actions/workflows/accuracy-ci.yaml)，点击 **Run workflow**。只有 `main` 上 [`allowlist.yaml`](../allowlist.yaml) 中的 reviewer 可以手动运行或 re-run，且只能选择 `main` 或 `refactor/main`（`refactor/main` 合入 `main` 之前，GPU runner 只接 `refactor/main` 的 job）；只有 `main` 的运行会发布。重跑请用 **Re-run all jobs**：沿用旧 plan 的重跑会跳过 sweep 和 report。

| 页面设置 / 输入名 | 默认值 | 含义 |
| --- | --- | --- |
| Branch / Use workflow from | 默认分支 `main` | `main` 或 `refactor/main`；选择其他分支时 plan 报错 |
| `models` | `all` | `accuracy.yaml` 中的模型 ID，多个用英文逗号分隔，例如 `glm53-fp4`；`all` 选择全部模型 |
| `frameworks` | `all` | `sglang`、`vllm`，多个用英文逗号分隔，或 `all` |
| `targets` | `all` | [`../targets.yaml`](../targets.yaml) 中的机器，多个用英文逗号分隔，例如 `mi355x`，或 `all` |
| `mode` | `auto` | `auto` 只在该组的参考 key 没有可用参考运行时建参考运行；`reference` 总是重建；`daily` 从不建（见 2.2 节） |
| `force` | `true`，勾选 | 评测所有选中的组，即使与已发布结果相比没有变化 |
| `publish` | `false`，不勾选 | 勾选后用本次结果替换站点上对应的组（见 1.4 节） |

### 1.2 通过 PR 标签触发

对于本仓库内分支发起、目标分支为 `main` 或 `refactor/main` 的 PR，在 PR 页面的 **Labels** 中添加 **`ci:accuracy`**，以及一个或多个机器标签 **`ci:mi355x`**、**`ci:mi300x`**（即 [`../targets.yaml`](../targets.yaml) 中 target 的 `ci:<target>`）。

| 触发方式 | 测试组 | 跳过未变化的组 | 发布 Pages |
| --- | --- | --- | --- |
| PR 标签 `ci:accuracy` 和 `ci:<target>` | 白名单 reviewer 的 `/accuracy` 评论所列模型的全部框架，只测 PR 上机器标签对应的 target | 否 | 否 |

注意：
- PR 创建、更新提交、重新打开时，如果保留该标签，就会触发运行。添加标签时，只有新增的是 `ci:accuracy` 或机器标签，并且 PR 上已有 `ci:accuracy`，才会启动运行。
- 保留标签后推送新提交，会取消该 PR 正在运行或排队的 accuracy run，并启动新的 run。
- 由 `allowlist.yaml` 中的 reviewer 在 PR 下发评论授权并指定模型：评论第一行以 `/accuracy` 开头，后面跟 `accuracy.yaml` 中的模型 ID（不区分大小写），以逗号或空格分隔，例如 `/accuracy glm53-fp4, glm53-fp8`；`/accuracy all` 选择全部模型。以最新一条此类评论为准；不是模型 ID 的名字会被跳过，未选中任何模型的评论会跳过本次运行。
- 机器标签决定在哪些机器上运行：PR 上每个 `ci:<target>` 加入对应的机器。没有机器标签时跳过本次运行；所选机器上没有任何所选模型的 recipe 时，plan 报错。
- 评论本身不会触发运行。reviewer 评论后，需要 Re-run all jobs 或推送新提交。授权以 `main` 上的 `allowlist.yaml` 为准。

### 1.3 定时运行

将仓库变量 `AKLR_ACCURACY_SCHEDULE_ENABLED` 设为 `true`，即可启用定时运行。运行时间由 `AKLR_ACCURACY_SCHEDULE_CRON` 设置，格式为 GitHub Actions 的五段 cron（分 时 日 月 星期，UTC）；未设置时为 `47 4 * * *`（每天 UTC 04:47）。定时运行的模式为 `auto`。

| 触发方式 | 测试组 | 跳过未变化的组 | 发布 Pages |
| --- | --- | --- | --- |
| 定时 | `accuracy.yaml` 中的全部组 | 是（需要建参考运行的组除外） | 是 |

### 1.4 发布到站点

站点上的所有结果都来自 `main`；PR 运行只上传 `accuracy-site` artifact，且不接受导入：report 把运行的触发事件和 ref 写进站点的 `manifest.json`，publish 只接受事件不是 `pull_request*`、ref 为 `refs/heads/main` 的运行（命令行传入的 `--event`/`--ref` 也须满足），且 `--run-id` 须与站点自身的 run id 一致；触发方式未知的站点同样拒绝。publish job 在定时运行和勾选 `publish` 的手动运行中执行，publish 会：

- 先把本栏目当前的状态（不含 `runs/`）复制到 `accuracy/history/<其上次 run id>/`，用当前代码重新生成这份副本，供看板的历史菜单切换，最多保留最近 30 份；
- 替换本次运行的组，保留本次跳过或未选中的组；
- 保留已由更新的 `main` commit 发布的组；
- 在 `latest.json` 中保留每组的参考运行：本次新建且完整的优先，其次是本次判定所用的，再次是之前已发布的；
- 把本次运行追加到该组的 `history.json`（每个日期一个点，同一日期以较晚的运行为准，保留最近 30 个日期）；
- 删除 `accuracy.yaml` 中已不存在的组，并把每组的 `results.json` 归档到 `accuracy/runs/<run-id>/`；
- 重写 `accuracy/latest.json`、`accuracy/index.html` 和 `accuracy/section.json`。

```text
site-data/accuracy/
├── latest.json            # 每组的状态、run key、分数，以及下次 plan 复用的参考运行
├── index.html
├── section.json           # 首页条目：状态计数和最近一次运行
├── history/<run-id>/      # 本栏目的一份历史状态（不含 runs/），用当前代码重新生成
├── models/<model-id>/targets/<target-id>/frameworks/<framework>/
│   ├── index.html         # 仅有结果的组才有
│   ├── results.json
│   └── history.json
└── runs/<run-id>/models/<model-id>/targets/<target-id>/frameworks/<framework>/results.json
```

[site.yaml](../../.github/workflows/site.yaml) 在 `main` 上的每次定时或手动 `AKLR-accuracy-ci` 运行结束后触发，把最新的 `site-data` 部署到 GitHub Pages。[site-render.yaml](../../.github/workflows/site-render.yaml) 选择 `accuracy`（或 `all`）时，用 `main` 的代码根据 `site-data` 中已有的结果重新生成页面。

## 2. 评测内容

### 2.1 套件

| 套件 | 运行内容 | 接口 | 分数 |
| --- | --- | --- | --- |
| GSM8K | 与 InferenceX 相同的方式运行其 lm-eval 任务 [`infx/evals/gsm8k.yaml`](https://github.com/SemiAnalysisAI/InferenceX) | `/v1/chat/completions` | `strict-match` 精确匹配，单位为分（百分制）；同时记录 `flexible-extract` |
| NIAH | lm-eval RULER 的 `niah_single_2`、`niah_multikey_2`、`niah_multivalue`，长度 8K、32K、128K，每个任务每个长度 100 条样本，greedy，输出最多 128 token | `/v1/completions` | 每个长度取三个任务分数的均值，单位为分 |

### 2.2 参考阶段与 daily 阶段

| 阶段 | AKLR | 重复次数 | 何时运行 |
| --- | --- | --- | --- |
| `reference` | 关 | 3（`reference.repeats`） | `reference` 模式；或 `auto` 模式下 site-data 中没有该组参考 key 的完整参考运行，或参考运行所用的权重 revision 与 hub 缓存当前的不同时 |
| `daily` | 开 | 1 | 每个被评测的组，若有参考阶段则在其之后 |

参考运行完整，指运行结束且每个指标（GSM8K 和每个可运行的 NIAH 长度）在每次重复中都有分数。对每个指标：

```text
阈值 = 均值 − max(3 × σ, 最小容差)
```

均值和 σ（样本标准差）取自参考运行的各次重复；最小容差 GSM8K 为 1.0 分，NIAH 每个长度 2.0 分。daily 分数不低于阈值即达标。

### 2.3 状态

| 状态 | 含义 |
| --- | --- |
| `pass`（达标） | daily 分数不低于阈值 |
| `fail`（未达标） | daily 分数低于阈值 |
| `error`（运行失败） | 该指标未评测或评测失败：准备阶段、服务、lm-eval、样本数不符或结果不可用 |
| `pending`（待建参考运行） | 已评测，但该组的参考 key 没有完整的参考运行（例如 `daily` 模式下没有参考运行，或参考阶段失败） |

## 3. CLI 命令介绍

### 3.1 环境与入口

本节命令都在仓库的 `benchmarks` 目录下运行。

```bash
# 从仓库根目录开始
cd benchmarks
python3 -m pip install pyyaml==6.0.3
python3 -m accuracy pipeline --help
```

| 命令 | 作用 |
| --- | --- |
| `pipeline` | 对单个模型/target/框架依次执行 plan → sweep → report → 清理 |
| `plan` | 选择测试组，计算参考 key 和 run key，决定运行哪些阶段，跳过未变化的组，为每组写 `plan.json` 并写 `manifest.json` |
| `inspect-images` | 从镜像仓库读取每个已计划组的镜像，写出 `execution.json`，供在该镜像容器中运行、没有 Docker 的 sweep 使用 |
| `sweep` | 在固定的 Docker 镜像中评测一个组：用 `scripts/install_aklr.sh` 安装当前代码，当前 checkout 不是计划中的 commit 时拒绝运行，准备客户端，然后运行计划的阶段 |
| `report` | 依据参考运行判定 daily 分数，生成首页、每个被评测组的页面和 `manifest.json` |
| `publish` | 把 `report` 生成的站点合并进 `site-data` checkout 的 `accuracy/`（见 1.4 节） |
| `rerender` | 用当前代码，根据 `site-data` checkout 中 `accuracy/` 及其 `history/` 下历史状态已有的结果重新生成页面 |

### 3.2 用 pipeline 运行单个组

`pipeline` 一次评测一个模型/target/框架，必须指定 `--model <id>`。示例假设固定版本的权重已缓存在 `/data/hf/hub`；首次运行需要网络来准备客户端。

```bash
python3 -m accuracy pipeline \
  --model glm53-fp4 \
  --framework sglang \
  --commit "$(git rev-parse HEAD)" \
  --hub /data/hf/hub \
  --work /data/accuracy/work \
  --out /data/accuracy/local-001
```

不传 `--latest` 时没有已发布的参考运行，`auto` 模式会先建参考运行（关闭 AKLR ×3）再跑 daily。传入 `site-data` 中 `accuracy/latest.json` 的副本可复用其参考运行；或用 `--mode daily` 跳过参考运行（此时分数为 `pending`）。

| 选项 | 说明 |
| --- | --- |
| `--config` | 自定义 YAML 路径；默认是本目录的 `accuracy.yaml` |
| `--model` | 必填，模型 ID |
| `--target` | target ID；仅当模型只有一个 target 时可省略 |
| `--framework` | `sglang` 或 `vllm`；仅当该 target 只有一个框架时可省略 |
| `--commit` | 必填：要评测的 AKLR commit，属于 run key 的一部分 |
| `--mode` | `auto`（默认）、`daily` 或 `reference`，与 plan 相同 |
| `--hub` | 必填：主机上的 HF hub 缓存，只读挂载、离线使用 |
| `--out` | 必填：一个新的运行目录，包含 `plan/`、`results/` 和 `site/` |
| `--work` / `--cache` | 持久的 work 目录（lm-eval venv、数据集）和 kernel 缓存；不指定时，`<out>/work` 和 `<out>/cache` 会在运行后删除 |
| `--latest` | `site-data` 的 `accuracy/latest.json`，复用其中的参考运行；文件不存在表示没有 |
| `--force` | 即使与已发布结果一致也评测该组 |
| `--run-id` / `--run-url` | 共用的运行 ID（省略时自动生成）和报告中显示的运行链接 |

### 3.3 分阶段运行

运行、work 和 cache 目录必须在源码 checkout 之外，plan 和 sweep 必须使用相同的 `--run-id`。

```bash
python3 -m accuracy plan \
  --models glm53-fp4 \
  --frameworks sglang \
  --mode auto \
  --commit "$(git rev-parse HEAD)" \
  --run-id local-001 \
  --out /data/accuracy/local-001/plan

python3 -m accuracy sweep \
  --plan /data/accuracy/local-001/plan/models/glm53-fp4/targets/mi355x/frameworks/sglang/plan.json \
  --hub /data/hf/hub \
  --work /data/accuracy/work \
  --run-id local-001 \
  --out /data/accuracy/local-001/results/models/glm53-fp4/targets/mi355x/frameworks/sglang

python3 -m accuracy report \
  --plan /data/accuracy/local-001/plan/manifest.json \
  --results /data/accuracy/local-001/results \
  --out /data/accuracy/local-001/site
```

| 命令 | 选项 | 说明 |
| --- | --- | --- |
| `plan` | `--config` | 自定义 YAML 路径；默认是本目录的 `accuracy.yaml` |
| `plan` | `--models` / `--frameworks` | 英文逗号分隔的 ID，或 `all`（默认） |
| `plan` | `--commit` | 必填：要评测的 AKLR commit，属于 run key 的一部分 |
| `plan` | `--mode` | `auto`（默认）、`daily` 或 `reference`（见 2.2 节） |
| `plan` | `--latest` | `site-data` 的 `accuracy/latest.json`；文件不存在或为空表示尚未发布 |
| `plan` | `--force` | 评测所有选中的组，不跳过 |
| `plan` | `--run-id` | 默认取 `$GITHUB_RUN_ID`，否则为 `local` |
| `plan` | `--pr-comments` / `--pr-labels` / `--allowlist` / `--manual-actor` / `--manual-ref` | CI 授权（见 1.1、1.2 节）；`--allowlist` 默认是 `benchmarks/allowlist.yaml` |
| `sweep` | `--plan` / `--out` | 必填：一个组的 `plan.json` 及其结果目录 |
| `sweep` | `--hub` | 主机上的 HF hub 缓存，只读挂载、离线使用 |
| `sweep` | `--cache` / `--work` | 主机上的 kernel 缓存和 work 目录；默认是 `<out>/cache` 和 `<out>/work`。多次运行复用同一 `--work` 可保留 lm-eval venv 和数据集 |
| `sweep` | `--run-id` | 默认取 `$GITHUB_RUN_ID`，否则为 `local`；须与 plan 一致，report 才会接受结果 |
| `report` | `--run-url` | 页面中显示的 CI 运行链接 |

### 3.4 输出目录

```text
<run>/
├── plan/
│   ├── manifest.json
│   └── models/<model-id>/targets/<target-id>/frameworks/<framework>/plan.json
├── results/models/<model-id>/targets/<target-id>/frameworks/<framework>/
│   ├── launcher.log
│   ├── install.log
│   ├── prefetch.log
│   ├── results.json
│   └── attempts/<attempt-id>/<phase>/       # reference 或 daily
│       ├── server.log
│       └── r<repeat>/
│           ├── gsm8k/{tasks/,client.log,lm-eval/}  # lm-eval/ 只存 results_*.json
│           └── niah-<length>/{tasks/,client.log,lm-eval/}
├── work/ cache/                             # pipeline 的默认目录，运行后删除；
│                                            # work/lm-eval/ 存 lm-eval 的逐条样本日志；
│                                            # work/data/<pins>/ 存数据集和 punkt_tab
└── site/
    ├── index.html
    ├── manifest.json
    └── models/<model-id>/targets/<target-id>/frameworks/<framework>/
        ├── index.html
        ├── results.json
        └── history.json
```

## 4. 配置说明

### 4.1 accuracy.yaml 字段

GSM8K 的任务和 chat-completions 补丁（`infx/evals`）来自 [`benchmarks/inferencex.yaml`](../inferencex.yaml) 为所有基准测试固定的 InferenceX commit。

| 字段 | 说明 |
| --- | --- |
| `client.lm_eval.repo` / `sha` | lm-evaluation-harness 及 InferenceX 固定的 commit；RULER 的 NIAH 任务也来自它 |
| `client.packages` | 与 lm-eval 一起安装的 `name==version` 固定版本：NIAH 生成器用到、lm-eval 未固定的 `wonderwords` 和 `nltk` |
| `client.nltk_data.repo` / `sha` / `punkt_tab_sha256` | nltk_data 的 commit 和 `punkt_tab` 的校验和；NIAH 的 essay haystack 用它分句 |
| `reference.repeats` | 参考运行的重复次数，至少为 2 |
| `reference.sigmas` | 阈值中 σ 的倍数 |
| `suites.gsm8k.num_fewshot` / `samples` | few-shot 数和 lm-eval 必须评完的题数 |
| `suites.gsm8k.metric` | 用于判定的 filter，`strict-match` 或 `flexible-extract`；另一个也会记录 |
| `suites.niah.tasks` / `lengths` / `samples` | RULER `niah_*` 任务、升序的长度（token）、每个任务每个长度的样本数 |
| `suites.niah.max_gen_toks` / `max_conc` / `kv_fraction` | NIAH 输出上限，以及并发公式的上限和 KV 比例 |
| `suites.<suite>.min_tolerance` | 最小容差，单位为分（NIAH 按每个长度） |
| `suites.<suite>.dataset.repo` / `revision` | 数据集及其固定的 40 位十六进制 revision，评测前预先下载；GSM8K 的任务和 NIAH 的 essay haystack 离线按该 revision 读取，缓存目录只存这组固定版本的数据 |
| `models.<id>` | 模型标识：1–64 个小写字母、数字、`_` 或 `-`，以字母或数字开头 |
| `display_name` / `family` | 报告中显示的名称；模型系列，其 recipe 放在 `recipes/<family>/` |
| `weights.repo` | Hugging Face 仓库 |
| `concurrency` | GSM8K 并发，正整数 |
| `targets.<target-id>` | [`../targets.yaml`](../targets.yaml) 中的一台机器，例如 `mi355x`。它的 GPU（所有可见 GPU 都须匹配 `gpu_name_pattern` 和 `arch`，数量须等于 `gpu_count`）和 runner（属于参考 key 的一部分）都取自那里 |
| `targets.<target-id>.frameworks` | `sglang` 和/或 `vllm` 的列表；每个框架是一个组，各有 recipe |

### 4.2 Recipe

每个组使用 `recipes/<family>/<target-id>/<framework>/accuracy.<model-id>.json` 启动服务，例如 [accuracy.glm53-fp4.json](recipes/GLM/mi355x/sglang/accuracy.glm53-fp4.json)：

| 字段 | 说明 |
| --- | --- |
| `schema` | `1` |
| `gpus` | 服务使用的 GPU 数；须等于命令中唯一的张量并行大小（`--tp`、`--tp-size`、`--tensor-parallel-size` 或 `-tp`），且不超过 `gpu_count` |
| `served_model_name` | 客户端请求的模型名 |
| `aiter` | 可选：`image`（默认）或 `stack`；为 `stack` 时，`stack.json` 中的 AITER commit 计入参考 key |
| `launch.command` | 服务启动参数；`${ACC_MODEL_PATH}` 和 `${ACC_PORT}` 各出现一次且独占一个参数，不允许其他 `${...}`；须设置 `--context-length`（SGLang）或 `--max-model-len`（vLLM），它决定可运行的 NIAH 长度 |
| `launch.env` | 服务环境变量。`AKLR_PLUGIN`、`AKLR_PLUGIN_SGLANG` / `AKLR_PLUGIN_VLLM`、`AKLR_PLUGIN_AITER` 由 sweep 按阶段设置 |
| `runtime` | `ready_timeout_s`、`poll_s`、`suite_timeout_s` |
| `notes` | 命令来源及所做的修改 |

## 5. 仓库设置

1. 在 **Settings → Secrets and variables → Actions → Variables** 设置：

| 仓库变量 | 是否需要 | 值与用途 |
| --- | --- | --- |
| `AKLR_ACCURACY_SCHEDULE_ENABLED` | 启用定时时填写 | 字符串 `true`；只控制定时触发 |
| `AKLR_ACCURACY_SCHEDULE_CRON` | 可选 | 五段 cron，UTC，例如 `47 4 * * *`。未设置时为每天 UTC 04:47 |
| `AKLR_HF_CACHE_MI300X` | 评测 MI300X target 时填写 | MI300X runner 的 HF hub 缓存，宿主机路径；未设置时 MI300X 组的 sweep job 报错 |
| `AKLR_ACCURACY_DISPLAY_ENABLED` | 隐藏精度栏目时填写 | 设为 `false`（不区分大小写）时，部署的站点不包含精度栏目。未设置或取其他值时照常显示。结果仍保留在 `site-data` 中。 |

sweep 容器需要网络：每次运行都在临时 work 目录中安装 lm-eval、下载数据集。

2. 需要发布报告时，在 **Settings → Pages** 将构建与部署来源设为 **GitHub Actions**。publish job（以及 site-render 的 `accuracy` job）在 `accuracy-bot` environment（部署分支只允许 `main`）中运行，以精度 bot 的 GitHub App 身份推送：

| 名称 | 类型 | 用途 |
| --- | --- | --- |
| `AKLR_ACCURACY_BOT_APP_ID` | `accuracy-bot` environment secret | `actions/create-github-app-token` 使用的 App ID（token 带 `contents: write`） |
| `AKLR_ACCURACY_BOT_PRIVATE_KEY` | `accuracy-bot` environment secret | 该 App 的私钥 |
| `AKLR_ACCURACY_BOT_LOGIN` | `accuracy-bot` environment 变量 | 作为 commit 作者的 bot 登录名（`<app-slug>[bot]`） |
