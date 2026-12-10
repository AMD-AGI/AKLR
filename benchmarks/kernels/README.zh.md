# Kernels 报告使用说明

[English](README.md)

本文介绍 AKLR 看板的 Kernels 栏目：负责发布的 `publish-kernels` job、负责渲染的 `kernels_report` CLI、报告读取的数据，以及所需的仓库设置。

## 1. GitHub Pipeline 介绍

报告本身不做任何测量。它读取 `main` 上已提交的 kernel schema 中的测量值。整体流程如下：

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart TD
    T["推送到 main"] --> G["aiter-test<br>sglang-test<br>vllm-test<br>GPU 节点上<br>测试与验证"]
    G -.->|"validation-report<br>artifact"| M["publish-measurement<br>bot PR<br>aklr-perf/main<br>squash<br>合入 main"]
    M --> K["publish-kernels<br>push 数据到<br>site-data 分支"]
    K -.->|"workflow_run<br>AKLR-CI push"| S["site.yaml<br>部署 site-data<br>到 Pages"]
```

## 2. CLI 命令介绍

### 2.1 准备环境与命令入口

在仓库根目录执行：

```bash
python3 -m pip install -r requirements.txt
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
PYTHONPATH=benchmarks/kernels python3 -m kernels_report --help
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `SECTION` | 必填 | 输出目录，即 `site-data` 检出中的 `kernels/`；除 `history/` 外，其中内容会被替换 |
| `--run-id` | `$GITHUB_RUN_ID`，否则为 `local` | 写入 `section.json` 的 `last_run.run_id` |
| `--run-url` | 留空 | 写入 `last_run.run_url`；只有 `https://` 链接才会在首页显示为运行链接 |
| `--repo-url` | `$GITHUB_SERVER_URL/$GITHUB_REPOSITORY`，否则为 `https://github.com/AMD-AGI/AKLR` | commit、运行和 kernel 源码链接的前缀 |
| `--ref` | `$GITHUB_REF` | 写入 `last_run.ref` |
| `--event` | `$GITHUB_EVENT_NAME` | 写入 `last_run.event` |
| `--min-speedup` | `AKLR_MIN_SPEEDUP`，否则为 `1.05` | 相对 baseline 的生效门槛，与 dispatch 一致；没有 baseline 的 contract 使用 `0` |

### 2.2 本地运行

```bash
# 在仓库根目录、完整克隆中执行，历史中才有 bot 的测量 commit
PYTHONPATH=benchmarks/kernels python3 -m kernels_report /tmp/site-data/kernels
```

命令输出 `<N> contracts, <served>/<points> points served at <commit>: <status_counts>`。若有已提交的 schema 无法加载，则列出错误并以 1 退出。完成后打开 `/tmp/site-data/kernels/index.html`。

```text
<SECTION>/
├── index.html                      # contract 总表，中英文
├── section.json                    # build_site.py 读取的首页条目
├── data.json                       # 全部 contract 与点的 JSON
├── contracts/<contract-id>.html    # 每个 contract 一页；ID 中的 "@" 替换为 "-"
└── history/<YYYY-MM-DD>/           # 此前最近 7 天各自的最后状态，结构相同
```

如果本次运行已是新的 UTC 日期，替换栏目之前，会先把当前的 `data.json` 和 `section.json` 作为其所属日期的最后状态存入 `history/<day>/`。之后每次运行都用自己的代码，根据 `data.json` 重新渲染保留的各天，只保留最近 7 天。某天的 `data.json` 若已无法被当前代码读取，则保留其原有页面。看板的历史菜单可在这些日期与最新状态之间切换。

## 3. 数据来源

| 来源 | 报告读取的内容 |
| --- | --- |
| `ContractRegistry.default()` | 所有已注册的 contract 及其 op 包；baseline 摘要取该 contract baseline 的 `baseline` docstring 的第一句，没有时取类名 |
| 各 op 包已提交的 schema `impls/<language>/<name>/*.json`（`language`：`flydsl`、`hip`、`hsaco`、`triton`），例如 `aklr/plugins/aiter/` 下 | 只取带 `kernel.sources` 且 `kernel.targets` 匹配 `gfx950` / `MI355X` 的 schema。读取 `contract_id`、`name`、`kernel.language`、`kernel.requires`，以及每个 workload 的 `axes`、`accuracy`、`speedup` 和 `microseconds` |
| `HEAD` 的 `git log` | 标题以 `perf: measurements on <hardware> (run <id>)` 开头的 commit。正文中每行 `<sha> <path>.json` 给出该 schema 文件最近一次测量：运行 ID、commit 时间、被测的 `main` commit 和硬件。一个 contract 显示其各 schema 文件中最新的一次 |

| Contract 状态 | 条件 |
| --- | --- |
| `ok` | 全部点生效 |
| `partial` | 部分点生效 |
| `not-measured` | 没有点生效，且全部为 `not_measured` |
| `not-served` | 其他没有点生效的情况 |

## 4. 仓库设置

`publish-kernels` 在 `bot` environment（部署分支只允许 `main`）中运行，以 GitHub App 身份推送， ：

| 名称 | 类型 | 用途 |
| --- | --- | --- |
| `AKLR_BOT_APP_ID` | `bot` environment secret | `actions/create-github-app-token` 使用的 App ID（token 带 `contents: write`） |
| `AKLR_BOT_PRIVATE_KEY` | `bot` environment secret | 该 App 的私钥 |
| `AKLR_BOT_LOGIN` | 仓库变量 | 作为 commit 作者的 bot 登录名（`aklr-perf[bot]`）；job 级 `if:` 会读取它，所以放在仓库级；为空时跳过 `publish-kernels` 和 `publish-measurement` |
