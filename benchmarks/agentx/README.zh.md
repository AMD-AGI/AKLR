# AgentX CI 使用说明

[English](README.md)

本文介绍 AKLR 的 AgentX 性能测试流程、GitHub 触发方式、本地 CLI、模型配置和 GitHub runner 注册。

## 1. GitHub Runner Pipeline 介绍

[agentx-ci.yaml](../../.github/workflows/agentx-ci.yaml) 包含 job 如下：

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart TD
    T["手动、PR 标签<br>或定时触发"] --> P["plan<br>校验 recipe<br>补运行层字段"]
    X["InferenceX / cookbook"] -.->|"PR 审核"| L["serving.#lt;model#gt;.json"] --> P
    P --> S["sweep<br>准备环境<br>逐模型逐点<br>测试并保存"]
    S --> R["report<br>校验结果<br>汇总测量结果"]
    R -->|"main 且<br>满足发布条件"| D["publish<br>替换 agentx/ 中<br>本次运行的<br>target"]
    D -.->|"workflow_run"| W["site.yaml<br>部署 site-data<br>到 Pages"]
    P -.->|"上传"| A["agentx-plan artifact"]
    A -.->|"读取 serving.json"| S
    A -.->|"读取 manifest.json"| R
```

实线表示 job 的执行顺序；虚线表示 artifact 的上传或读取。`agentx-plan` 只上传一次，分别供 sweep 和 report 读取。report 等待 plan 和 sweep 结束后运行；sweep 失败时仍可依据计划生成失败报告。sweep 遍历完所选数据点后，只要至少一次测量成功，job 就正常结束。有其他点失败时，摘要显示**部分成功**，全部测量失败时 sweep 才因测点结果报失败。

### 1.1 通过 GitHub Runner 手动触发

打开 [AKLR-agentx-ci workflow](https://github.com/AMD-AGI/AKLR/actions/workflows/agentx-ci.yaml)，点击 **Run workflow**，填写以下参数后再点击表单中的 **Run workflow** 即可启动。仅 `main` 分支 `allowlist.yaml` 中的 reviewer 有权手动触发或重跑，且必须选择 `main` 分支；重跑时请使用 **Re-run all jobs**（沿用旧 plan 的重跑会跳过 sweep）。runner 的注册与准备参见第 4 节。

表单包含 **6 个 workflow 输入项**，加上 GitHub 自带的 **Branch / Use workflow from** 选择器，共 7 项设置；6 个输入项均可保留默认值。

| 页面设置 / 输入名 | 默认值 | 含义 |
| --- | --- | --- |
| Branch / Use workflow from | 默认分支 `main` | 必须为 `main`；选择其他分支时 plan 报错 |
| `models` | `all` | 选择已启用的模型 ID；多个以英文逗号分隔，例如 `glm52-fp4`；`all` 表示全部已启用模型 |
| `targets` | `all` | 在所选模型中选择已启用的 target ID，例如 `mi355x`；多个以英文逗号分隔，所选运行按计划顺序串行执行 |
| `frameworks` | `all` | 在所选 target 中选择已启用的服务框架：`sglang`、`vllm`，多个以英文逗号分隔 |
| `points` | 留空 | 单点冒烟：从 recipe 中选择 `ARM:CONC` 测点，例如 `tp8-ep1-none-spec-mtp:1`；多个以英文逗号分隔；要求仅选中单个模型/target/框架运行；留空则运行 recipe 中的全部 Pareto 点 |
| `duration_s` | 留空 | 覆盖每个点的测量时长（单位：秒，须为正整数，例如 `60`）；留空则继承 recipe 中的时长（当前 AgentX 默认为 `3600` 秒） |
| `publish` | `false`（不勾选） | 勾选后用本次测量的 target 替换站点上的对应内容（见 1.4 节） |

### 1.2 通过 PR 标签触发

对于本仓库内分支发起、目标分支为 `main` 的 PR，在 PR 页面的 **Labels** 中添加 **`ci:agentx-mi355x`** 即可触发 AgentX CI。

| 触发方式 | 模型 / target 范围 | 测量点 | AKLR off/on 每次测量时长 | 发布 Pages |
| --- | --- | --- | --- | --- |
| PR 标签 `ci:agentx-mi355x` | 白名单 reviewer 的 `/agentx-mi355x` 评论所列模型中，绑定 `conductor-mi355x` 的 target 下已启用的框架 | recipe 中的 Pareto 点 | 600 秒 | 否 |

注意：
- PR 创建、更新提交、重新打开时，如果保留该标签，就会触发运行。添加标签时，只有新增的标签正是 `ci:agentx-mi355x` 才会启动 AgentX 测试。
- 保留标签后推送新提交会触发新的 run，该 PR 正在运行或排队的 AgentX run 会被自动取消。
- 由 `allowlist.yaml` 中的 reviewer 在 PR 下发表评论授权并指定模型：评论首行以 `/agentx-mi355x` 开头，后接 `agentx.yaml` 中的模型 ID（不区分大小写），以逗号或空格分隔，例如 `/agentx-mi355x glm52-fp4, glm52-fp8`；仅写 `/agentx-mi355x all`（`all` 为唯一参数）则运行全部已启用模型。
- 评论本身不会触发运行。reviewer 评论后，需要 Re-run all jobs 或推送新提交。授权以 `main` 上的 `allowlist.yaml` 为准，PR 中对名单的修改合入后才生效。授权跟随 PR，之后的提交沿用同一请求，直到 reviewer 再次评论。

### 1.3 定时运行

将仓库变量 `AKLR_AGENTX_SCHEDULE_ENABLED` 设为 `true` 即可启用定时。时刻由 `AKLR_AGENTX_SCHEDULE_CRON` 指定，语法与 GitHub Actions 的 5 段 cron 相同（分 时 日 月 周，UTC）；未设置时为 `17 10 * * 5`（每周五 UTC 10:17）。

| 触发方式 | 模型 / target 范围 | 测量点 | AKLR off/on 每次测量时长 | 发布 Pages |
| --- | --- | --- | --- | --- |
| 定时 | 全部绑定 `conductor-mi355x` 的 target 下已启用的框架 | recipe 中的 Pareto 点 | 3600 秒 | 是 |

### 1.4 发布到站点

站点上的所有结果都来自 `main`。各个 CI 只写 `site-data` 分支中属于自己的目录。整个仓库只有 [site.yaml](../../.github/workflows/site.yaml) 有 `pages: write` 权限，由它把这个分支部署到 GitHub Pages。**site.yaml** 在 `main` 上的每次 `AKLR-agentx-ci` 运行结束后触发，也可以手动运行。它部署最新的 `site-data`：所有带 `section.json` 的目录，以及根据这些文件生成的首页。

## 2. CLI 命令介绍

### 2.1 准备环境与命令入口

本节命令在仓库的 `benchmarks` 执行。

```bash
# 从仓库根目录开始
cd benchmarks
python3 -m pip install pyyaml==6.0.3
python3 -m agentx pipeline --help
```

| 子命令 | 用途 |
| --- | --- |
| `pipeline` | 单个模型/target/框架一键 plan → sweep → report → 清理 |
| `plan` | 读取一个或多个模型/target/框架运行的 recipe 文件，生成可供 report 校验的 manifest |
| `sweep` | 在 Docker 中安装当前 checkout，尝试预热一次 SGLang 的 Rust TreeCore（镜像没有 TreeCore registry 时跳过，失败只打印警告），然后执行 serving 计划。每个点启动服务前，等到 `amd-smi` 显示所有 GPU 的显存利用率都为 0%；超过 300 秒则中止 sweep |
| `report` | 渲染单个结果；加 `--plan` 时校验计划、生成站点并管理基线 |
| `publish` | 把 `report --plan` 生成的站点按模型/target/框架运行合并进 `site-data` checkout 的 `agentx/`（见 1.4 节） |
| `rerender` | 用当前 checkout 的代码，按 `site-data` checkout 中 `agentx/` 已有的结果重新渲染页面 |
| `check-recipes` | 不依赖 Docker 和 registry，按 `serving.schema.json` 和 `agentx.yaml` 检查 `recipes/` 下的全部 recipe |

### 2.2 使用 pipeline 一键测试

`pipeline` 每次只测试一个模型/target/框架运行，必须使用 `--model <id>`；模型只有一个已启用 target 时可省略 `--target`，target 只有一个已启用框架时可省略 `--framework`。以下示例假定固定版本权重已经放在 `/data/hf/hub`；准备方式见第 4 节。

```bash
python3 -m agentx pipeline \
  --model glm52-fp4 \
  --target mi355x \
  --framework sglang \
  --hub /data/hf/hub \
  --out /data/agentx/run-001
```

`--out` 必须是尚不存在的新目录。完成后打开 `/data/agentx/run-001/site/index.html`。

`pipeline` 输出目录结构如下。

```text
<out>/
├── plan/
│   ├── manifest.json
│   └── models/<model-id>/targets/<target-id>/frameworks/<framework>/serving.json
├── results/models/<model-id>/targets/<target-id>/frameworks/<framework>/
│   ├── install.log
│   ├── prepare_traces.log
│   ├── results.json
│   └── attempts/<attempt-id>/<mode>/points/<exp-name>/
│       ├── server.log
│       ├── client.log
│       └── ...
├── site/
│   ├── index.html
│   ├── manifest.json
│   └── models/<model-id>/targets/<target-id>/frameworks/<framework>/
│       ├── index.html
│       ├── results.json
│       ├── report.json
│       └── baseline-pareto.json
├── work/                  # 默认临时运行时与 trace 缓存
└── cache/                 # 默认临时编译等缓存
```

`<mode>` 为 `disabled`（AKLR off）或 `enabled`（AKLR on）。AKLR on 即打开框架的 plugin（`AKLR_SGLANG_PLUGIN=1` 或 `AKLR_VLLM_PLUGIN=1`）和 aiter plugin（`AKLR_AITER_PLUGIN=1`），并设 `AKLR_DISABLE=0`；AKLR off 把两个 plugin 开关都设为 `0`，并设 `AKLR_DISABLE=1`。日志只在执行到相应阶段后出现。默认 `work/`、`cache/` 在本地 pipeline 结束后清理；显式传入 `--work`、`--cache` 的目录保留。

常用参数：

| 参数 | 说明 |
| --- | --- |
| `--config` | 自定义 YAML 路径；默认使用本目录的 `agentx.yaml` |
| `--model` | 必填，恰好一个已启用模型 ID；不接受 `all` 或逗号分隔列表 |
| `--target` | 恰好一个已启用 target ID；仅当模型只有一个已启用 target 时可省略 |
| `--framework` | `sglang` 或 `vllm`；仅当 target 只有一个已启用框架时可省略 |
| `--points` | 在 recipe 的点中做 smoke 过滤，格式为 `ARM:CONC,ARM:CONC`；设定后不晋升正式基线 |
| `--duration` | 每点 DURATION 覆盖，单位秒；设定后不晋升正式基线 |
| `--model-path` | 使用容器内可见的本地模型目录；不会自动新增挂载，且不晋升正式基线 |
| `--git-dir` | 生成 `report.json` 中 AKLR 提交历史所用的 checkout（报告中的对应板块暂时隐藏）；默认本仓库 |

### 2.3 分阶段测试

先根据 recipe 文件生成计划：

```bash
python3 -m agentx plan \
  --models glm52-fp4 \
  --targets mi355x \
  --frameworks sglang \
  --run-id staged-001 \
  --out /data/agentx/staged-001/plan

python3 -m json.tool /data/agentx/staged-001/plan/manifest.json
```

确认 manifest 中该运行的状态为 `resolved` 后，在 Docker 中运行它：

```bash
python3 -m agentx sweep \
  --serving /data/agentx/staged-001/plan/models/glm52-fp4/targets/mi355x/frameworks/sglang/serving.json \
  --hub /data/hf/hub \
  --run-id staged-001 \
  --work /data/agentx/staged-work/sweep-glm52 \
  --cache /data/agentx/staged-cache \
  --out /data/agentx/staged-001/results/models/glm52-fp4/targets/mi355x/frameworks/sglang
```

最后生成总览与模型报告：

```bash
python3 -m agentx report \
  --plan /data/agentx/staged-001/plan/manifest.json \
  --results /data/agentx/staged-001/results \
  --baseline-dir /data/agentx/run-001/site \
  --out /data/agentx/staged-001/site
```

首次没有基线时省略 `--baseline-dir`。`plan` 可通过 `--models`、`--targets` 和 `--frameworks` 生成 CI 所需的多运行计划；本地分阶段示例只运行一个。`--results` 指向包含 `models/` 的根目录，sweep 的 `--out` 则指向具体框架目录。plan 与执行必须使用同一 `--run-id`。报告中 AKLR commit 链接指向 `${GITHUB_SERVER_URL}/${GITHUB_REPOSITORY}`（由 GitHub Actions 设置）；在 Actions 之外默认为 `https://github.com/AMD-AGI/AKLR`。

## 3. 配置介绍

### 3.1 agentx.yaml 字段说明

当前配置如下：

```yaml
models:
  glm52-fp4:
    enabled: true
    display_name: GLM-5.2 MXFP4
    family: GLM
    precision: mxfp4
    weights:
      repo: amd/GLM-5.2-MXFP4
      revision: 386bd0e4ec821f7b07975701cec3c3b953a5576a
    targets:
      mi355x:
        hardware:
          gpu_name_pattern: '\bMI355X\b'
          gpu_arch: gfx950
          gpu_count: 8
        runner_label: conductor-mi355x
        frameworks:
          sglang:
            recipe_source:
              kind: inferencex
              repo: SemiAnalysisAI/InferenceX
              ref: main
              config_key: glm5.2-fp4-mi355x-sglang-agentic-mtp
              expect:
                config_file: inferencex-e2e/configs/amd-master.yaml
                recipe: inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/glm5.2/sglang/mi355x-fp4-mtp/agentic.yaml
                model: amd/GLM-5.2-MXFP4
                model-prefix: glm5.2
                framework: sglang
                runner_pattern: mi355x
  # 其余模型结构相同
```

| 字段 | 说明 |
| --- | --- |
| `models.<id>` | 模型独立标识，用于 CLI、目录与基线隔离；1–64 位小写字母、数字、`_`、`-`，首位须为字母或数字，`all` 保留 |
| `enabled` | 模型、target 或框架是否启用，布尔值，省略时为 `true`；禁用项不能通过显式 ID 选择 |
| `display_name` | 报告展示名，省略时使用模型 ID |
| `family` | 必填，模型系列，其 recipe 存放在 `recipes/<family>/` 下，例如 `GLM`、`MiniMax` |
| `precision` | 必填，模型权重精度，例如 `mxfp4` |
| `models.<id>.targets.<target-id>` | 模型下的硬件目标，ID 规则与模型相同，例如 `mi355x` |
| `models.<id>.targets.<target-id>.frameworks.<framework>` | target 下的服务框架：`sglang` 或 `vllm`。每个模型/target/框架是一次独立运行，使用独立的 recipe 文件、目录与基线 |
| `hardware.gpu_name_pattern`（target 内） | 匹配 GPU 名称的正则表达式，例如 `\bMI355X\b` |
| `hardware.gpu_arch`（target 内） | 要求的 GPU 架构，例如 `gfx950` |
| `hardware.gpu_count`（target 内） | 目标主机的 GPU 数量；当前配置为 `8` |
| `runner_label`（target 内） | GitHub 调度该 target 使用的 runner 标签，需与注册时的 `--label` 一致 |
| `recipe_source.kind`（框架内） | recipe 模块获取该框架 recipe 的来源：`inferencex` 或 `cookbook`。须显式填写，切换来源须经审核。`plan` 要求 recipe 的 `source` 与之一致：`kind` 相同；`inferencex` 还要求 `config_key` 相同，`cookbook` 要求 `url` 相同 |
| `recipe_source.*`（框架内其余键） | 供 recipe 模块读取的来源定位信息。`inferencex`：`repo`、`ref`、`config_key`（上游 master 配置中的条目键）、`expect`（`config_file`、`recipe`、`model`、`model-prefix`、`framework`、`runner_pattern`，须与上游一致）；`cookbook`：例如 `framework`、`url` |
| `weights.repo` | Hugging Face 模型仓库，每个模型独立设置 |
| `weights.revision` | 固定的权重 commit SHA；服务从该 snapshot 路径加载；与 srtctl 一致，不传 `--revision` |
| `advisory_env` | 可选，全局服务器补充环境变量，值建议写成字符串 |
| `models.<id>.advisory_env` | 模型级补充环境，覆盖同名全局值。若与 recipe 文件 `launch.env` 中已设置的变量同名，会报冲突；设备变量由 `plan` 生成 |
| `models.<id>.targets.<target-id>.advisory_env` | target 级补充环境，覆盖同名模型级和全局值；同样不允许与 recipe 文件 `launch.env` 冲突 |
| `...frameworks.<framework>.advisory_env` | 框架级补充环境，覆盖以上各级同名值。不要在这里设置 AKLR 的开关（`AKLR_DISABLE`、框架的 plugin 开关和 `AKLR_AITER_PLUGIN`），执行器会按模式设置。冲突规则相同 |
| `...frameworks.<framework>.aiter` | 两种模式所用的 AITER：`image`（默认）为服务镜像自带的版本；`stack` 为 `stack.json` 固定的 commit，安装时覆盖镜像自带的版本。`stack` 带有 `aiter.plugin` 接口，enabled 模式下 AITER 的算子经它由 AKLR 的 kernel 提供 |

`weights` 和 `precision` 由同一模型的各个 target 和框架共享。服务镜像由 plan 从 [`stack.json`](../../stack.json) 读取对应框架的 CI 镜像，见 3.2 节。

### 3.2 新增模型

新增模型分两步：先在 `agentx.yaml` 中描述模型，再生成 recipe 文件。

在已有 `models:` 下加入一个独立节点。下面是模板，尖括号内容必须替换为真实值，不能直接执行：

```yaml
  new-model:
    enabled: true
    display_name: New Model
    family: NewFamily
    precision: <权重精度，例如 bf16 或 mxfp4>
    weights:
      repo: <Hugging Face 模型仓库 owner/model>
      revision: <固定的 40 位权重 commit SHA>
    targets:
      mi355x:
        hardware:
          gpu_name_pattern: '\bMI355X\b'
          gpu_arch: gfx950
          gpu_count: 8
        runner_label: conductor-mi355x
        frameworks:
          sglang:
            recipe_source:
              # InferenceX 来源
              kind: inferencex
              repo: SemiAnalysisAI/InferenceX
              ref: main
              config_key: <上游配置条目键>
              expect:
                config_file: inferencex-e2e/configs/amd-master.yaml
                recipe: <相对上游仓库根目录的 recipe 路径>
                model: <上游模型名称>
                model-prefix: <上游模型前缀>
                framework: sglang
                runner_pattern: mi355x
          # 同一模型与 target 的其他框架并列添加，例如 cookbook 来源：
          # vllm:
          #   recipe_source:
          #     kind: cookbook
          #     framework: vllm
          #     url: https://recipes.vllm.ai/<Hugging Face owner/model>.json
```

然后将 InferenceX 或 SGLang/vLLM cookbook 的 recipe 转成 target 下每个已启用框架一份的 `recipes/<family>/<target-id>/<framework>/serving.<model-id>.json`，其中 `<family>` 是模型在 `agentx.yaml` 中的 `family`（`GLM`、`MiniMax` 等），`<framework>` 为 `sglang` 或 `vllm`，每个点的 `client_env.FRAMEWORK` 必须与之一致。文件通过 PR 更新，经审核后入库。约定见 [recipes/serving.schema.json](recipes/serving.schema.json)：

recipe 需要手动填写的字段如下：

| 字段 | 填写说明 |
| --- | --- |
| `source` | 填写 `kind`（`inferencex` 或 `cookbook`），优先复用 InferenceX 已有配置；若 InferenceX 无对应配置，再参考 cookbook 添加测点。除 `kind` 外，仅填写一个与 `agentx.yaml` 中 `recipe_source` 一致的定位键：`inferencex` 填 `config_key`，`cookbook` 填 `url`，不得包含其他键 |
| `points[]` | 待测试的配置点列表，`plan` 会全部纳入运行：包含 `arm`（测点标识，仅允许字母、数字、`.`、`_`、`-`，`plan` 据此生成结果目录名 `exp_name` = `<model>-<arm>-c<conc>`）、`conc`（并发数）、`served_model_name`、`gpus`（不超过 `hardware.gpu_count`）、`launch.command` / `launch.env`（与 InferenceX 或 cookbook 保持一致；vLLM `--speculative-config` 中单独的草稿模型必须写固定的 40 位 `revision`，服务离线运行，执行器启动前会检查 hub 中有该 snapshot）、`client_env`（必须包含与 `conc` 一致的 `CONC` 以及取值为 `none` 或 `dram` 的 `KV_OFFLOADING`；为 `dram` 时须设置 `KV_OFFLOAD_DRAM_SIZE` 为各 rank 合计的主机 DRAM 内存池大小并带单位，如 `766GB`；`GPU_COUNT` 由 `plan` 根据 `gpus` 自动设置）、`runtime`（参考其他 recipe 文件填写） |
| `notes` | 可选：说明 recipe 与上游来源的差异原因，或推导参数的取值依据 |


## 4. 注册 runner

### 4.1 执行注册脚本

在目标 GitHub 仓库进入 **Settings → Actions → Runners → New self-hosted runner**，获取临时 registration token。它通过 `RUNNER_TOKEN` 环境变量传入。

```bash
# 从仓库根目录执行；交互输入不会显示 token
read -r -s -p 'Runner registration token: ' RUNNER_TOKEN
echo
export RUNNER_TOKEN

bash scripts/agentx/register_runner.sh \
  --repo AMD-AGI/AKLR \
  --label conductor-mi355x \
  --dir /opt/agentx-runner \
  --name "$(hostname -s)-agentx" \
  --hf-hub-dir /data/hf/hub

unset RUNNER_TOKEN
```

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--repo` | `AMD-AGI/AKLR` | 目标注册仓库；token 必须来自该仓库 |
| `--label` | `conductor-mi355x` | workflow 调度所用的自定义标签 |
| `--version` | `2.338.2` | 下载的 GitHub Actions runner 版本，可显式覆盖 |
| `--dir` | `/opt/agentx-runner` | runner 安装目录 |
| `--name` | `<hostname>-agentx` | GitHub 上显示的 runner 名称 |
| `--hf-hub-dir` | 无 | 可选：检查目录是否存在并打印后续变量配置提示 |

脚本会下载 Linux x64 runner、调用 `config.sh --unattended --replace` 完成注册，再通过 `svc.sh install/start` 安装并启动服务。`--replace` 会覆盖目标仓库中同名 runner 的注册，请为新主机指定独立名称。

### 4.2 设置仓库变量并验证

1. 在 **Settings → Secrets and variables → Actions → Variables** 设置：

| 仓库变量 | 是否需要 | 值与用途 |
| --- | --- | --- |
| `AKLR_AGENTX_HF_HUB_DIR` | 必填 | runner 上权重 hub 的绝对路径，例如 `/data/hf/hub` |
| `AKLR_AGENTX_SCHEDULE_ENABLED` | 启用定时时填写 | 字符串 `true`；只控制定时触发，不影响手动或 PR 标签触发 |
| `AKLR_AGENTX_SCHEDULE_CRON` | 可选 | 5 段 cron，UTC，例如 `17 10 * * 5`。未设置时每周五 UTC 10:17 |
| `AKLR_AGENTX_DISPLAY_ENABLED` | 隐藏 AgentX 栏目时填写 | 设为 `false`（不区分大小写）时，部署的站点不包含 AgentX 栏目。未设置或取其他值时照常显示。|

所选 target 在 `agentx.yaml` 中的 `runner_label` 必须与注册时的 `--label` 一致；本例均为 `conductor-mi355x`。

2. 需要发布报告时，在 **Settings → Pages** 将构建与部署来源设为 **GitHub Actions**。publish job 在 `agentx-bot` environment（部署分支只允许 `main`）中运行，以 GitHub App `aklr-agentx-ci` 的身份推送：

| 名称 | 类型 | 用途 |
| --- | --- | --- |
| `AKLR_AGENTX_BOT_APP_ID` | `agentx-bot` environment secret | `actions/create-github-app-token` 使用的 App ID（token 带 `contents: write`） |
| `AKLR_AGENTX_BOT_PRIVATE_KEY` | `agentx-bot` environment secret | 该 App 的私钥 |
| `AKLR_AGENTX_BOT_LOGIN` | `agentx-bot` environment 变量 | 作为 commit 作者的 bot 登录名（`aklr-agentx-ci[bot]`） |
