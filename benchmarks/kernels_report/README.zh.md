# Kernels 报告使用说明

[English](README.md)

本文介绍 AKLR 看板的 Kernels 栏目：负责渲染的 `kernels_report` CLI、它读取的数据，以及发布它所需的仓库设置。

## 1. GitHub Pipeline 介绍

报告本身不做任何测量。它读取仓库里各算子目录下的 kernel 文件和结果文件，按运行时选 kernel 的规则（`aklr/core/README.md` 第 4、5 节）算出每条 workload 用的是哪个 kernel。结果文件由 `AKLR-CI` 的 `publish-aiter` 通过 bot PR 写回。整体流程如下：

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart TD
    T["推送到 refactor/main<br>或手动触发"] --> G["aiter-plugin-test<br>在各型号 GPU 上<br>评测 kernel"]
    G --> M["publish-aiter<br>bot PR<br>perf(plugins/aiter): results of run N<br>squash 合入"]
    M -.->|"手动触发<br>AKLR-site-render<br>sections=kernels"| K["kernels job<br>push 数据到<br>site-data 分支"]
    K -.->|"workflow_run"| S["site.yaml<br>部署 site-data<br>到 Pages"]
```

## 2. CLI 命令介绍

### 2.1 准备环境与命令入口

在仓库根目录执行：

```bash
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -e .
PYTHONPATH=benchmarks python3 -m kernels_report --help
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `SECTION` | 必填 | 输出目录，即 `site-data` 检出中的 `kernels/`；其中内容会被替换 |
| `--machine` | `MI355X` | 报告哪种型号的 GPU：读取 `impls/<它的架构>/` 下的 kernel 和 `results/<它的架构>/<型号>/` 下的结果 |
| `--run-id` | `$GITHUB_RUN_ID`，否则为 `local` | 写入 `section.json` 的 `last_run.run_id` |
| `--run-url` | 留空 | 写入 `last_run.run_url`；只有 `https://` 链接才会在首页显示为运行链接 |
| `--repo-url` | `$GITHUB_SERVER_URL/$GITHUB_REPOSITORY`，否则为 `https://github.com/AMD-AGI/AKLR` | commit、运行和 kernel 源码链接的前缀 |
| `--ref` | `$GITHUB_REF` | 写入 `last_run.ref` |
| `--event` | `$GITHUB_EVENT_NAME` | 写入 `last_run.event` |

生效门槛固定为 `aklr/core/kernel/result.py` 的 `MIN_SPEEDUP`（1.05），与运行时一致。

### 2.2 本地运行

```bash
# 在仓库根目录、完整克隆中执行，历史中才有 publish-aiter 的结果 commit
PYTHONPATH=benchmarks python3 -m kernels_report /tmp/site-data/kernels
```

命令输出 `<N> operators, <served>/<workloads> workloads served on <machine> at <commit>: <status_counts>`。若有 kernel 文件或结果文件无法加载，则列出错误并以 1 退出。完成后打开 `/tmp/site-data/kernels/index.html`。

```text
<SECTION>/
├── index.html                      # 算子总表，中英文
├── section.json                    # build_site.py 读取的首页条目
├── data.json                       # 全部算子与 workload 的 JSON
└── contracts/<operator>.html       # 每个算子一页；名字中的 "@" 替换为 "-"
```

页面沿用旧的叫法：contract 即算子，点（point）即 workload。

## 3. 数据来源

| 来源 | 报告读取的内容 |
| --- | --- |
| `aklr/plugins/**/operator.py` | 其中定义的算子，与 `aklr check` 找到的相同。baseline 摘要取 Baseline 类 docstring 的第一句，没有时取其 `run` 的，再没有时取类名 |
| 算子目录下的 kernel 文件 `impls/<架构>/<编号>.json` | 该算子在该架构上的全部 kernel 及其 workload、`language`、`requires` |
| 算子目录下的结果文件 `results/<架构>/<型号>/<编号>.results.json` | 每条 workload 上各 task 的结果和耗时。结果的 `hashes.kernel` 与 kernel 当前代码不符时视为没有结果 |
| `HEAD` 的 `git log` | 每个结果文件最近一次被哪个 commit 写入。标题含 `results of run <id>`（`publish-aiter` 的 commit）时，记下运行 ID、commit 时间（UTC）和 commit；手工写入的结果没有运行记录，“测量时间”显示为 “—”。一个算子显示其各结果文件中最新的一次 |

每条 workload 的状态：

| 状态 | 条件 |
| --- | --- |
| `served` | 有 kernel 在这条 workload 上合格（`aklr.core.kernel.qualified`）。用哪个 kernel 与运行时相同：优先固定大小的 workload，其中加速比最高的；固定大小的 workload 没有合格的 kernel 时，看包含它的范围 workload |
| `not_qualified` | 各项 task 都通过，但不到 1.05 倍 |
| `inaccurate` | 有必须通过的 task（`static_check`、`correctness`、`cudagraph`、`torch_compile`）没有通过 |
| `not_measured` | 没有这种型号上的结果、结果不是当前代码的，或缺少 task、没有测出耗时 |

一条 workload 有多个 kernel 都不生效时，取最接近生效的原因（`not_qualified` 优先于 `inaccurate`，再优先于 `not_measured`）。

| 算子状态 | 条件 |
| --- | --- |
| `ok` | 全部 workload 生效 |
| `partial` | 部分 workload 生效 |
| `not-measured` | 没有 workload 生效，且全部为 `not_measured` |
| `not-served` | 其他没有 workload 生效的情况 |

## 4. 仓库设置

`AKLR-site-render` 的 `kernels` job 在 `kernel-perf-bot` environment（部署分支只允许 `main`）中运行，以 GitHub App 身份推送：

| 名称 | 类型 | 用途 |
| --- | --- | --- |
| `AKLR_BOT_APP_ID` | `kernel-perf-bot` environment secret | `actions/create-github-app-token` 使用的 App ID（token 带 `contents: write`） |
| `AKLR_BOT_PRIVATE_KEY` | `kernel-perf-bot` environment secret | 该 App 的私钥 |
| `AKLR_BOT_LOGIN` | 仓库变量 | 作为 commit 作者的 bot 登录名（`aklr-perf[bot]`）；job 级 `if:` 会读取它，所以放在仓库级；为空时跳过 `kernels` job |
