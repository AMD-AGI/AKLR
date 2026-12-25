# AKLR 的 CI

CI 检查每个 PR，并在合入之后评测 kernel、写回结果文件。

现在实现了 lint、改动检查和静态检查。其余部分是已经定下来的方案，还没有实现，每一节的标题里都标明了。

## 1 总览

下图是一个 PR 要经过的检查。前一步通过了，才运行后一步：

```mermaid
flowchart TB
    lint["lint"]
    static["静态检查"]
    tests["tests"]
    subgraph eval["打标签 ci:eval"]
        aiter["aiter 评测"]
        sglang["SGLang 评测"]
        vllm["vLLM 评测"]
    end
    subgraph e2e["打标签 ci:e2e"]
        sglang_e2e["SGLang 端到端"]
        vllm_e2e["vLLM 端到端"]
    end
    guard["改动检查：单独运行，只提醒 reviewer"]
    lint --> static --> tests
    tests --> aiter
    tests --> sglang
    tests --> vllm
    sglang --> sglang_e2e
    vllm --> vllm_e2e
```

| 什么时候 | 运行什么 | 现在有没有 |
|---|---|---|
| 每个 PR | lint、改动检查、静态检查 | 有 |
| 每个 PR | tests | 没有 |
| PR 打了标签 `ci:eval` | 评测 | 没有 |
| PR 打了标签 `ci:e2e` | 端到端 | 没有 |
| 合入之后 | 评测，机器人写回结果文件 | 没有 |
| 定时 | 端到端、巡检 | 没有 |

评测和端到端要使用 GPU，耗时也长，所以不是每个 PR 都运行，给 PR 打上对应的标签之后才运行。

急着合入的 PR 可以再打标签 `highest-priority`：它的评测和端到端优先使用 GPU，批量取消 CI 运行时也会跳过它。它不启动任何检查，要与 `ci:eval` 或 `ci:e2e` 一起使用。PR 有新提交时，旧的运行仍然会取消。

来自 fork 的 PR 与 main 上的做法一样：外部贡献者的 PR 要先由有写权限的人在 GitHub 上批准，CI 才会运行；要评测，同样要打 `ci:eval`。

使用 GPU 的 job 用 runner 标签（workflow 里的 `runs-on`）指定机器。标签的格式是 `aklr-gpu-<型号>[-<卡数>]`，不写卡数表示整机。标签只写机器，不写用途和优先级。现在有两个：

| runner 标签 | 机器 |
|---|---|
| `aklr-gpu-mi355x` | MI355X 整机，8 张卡 |
| `aklr-gpu-mi355x-1` | MI355X，1 张卡 |

巡检是指定时检查仓库里已有的 kernel 和结果文件，找出有问题的，清理不再有用的。

## 2 lint（已实现）

每个 PR 和每次推送到 main 时运行。它是 `.github/workflows/ci.yaml` 里的 `lint`，运行 `pre-commit run --all-files`。

本地怎么运行同样的检查，见 [code_style.md](code_style.md) 第 1 节。检查哪些内容，见它的第 2 节。

## 3 改动检查（已实现）

改动检查是单独的一项，不在上面的流程里。每个 PR 都运行，它的结果不影响其他检查。它定义在 `.github/workflows/change-check.yaml`，检查的逻辑在 `.github/scripts/check_changes.py`。只由 workflow 调用的脚本都放在 `.github/scripts/` 下。

它只是提醒 reviewer：这个 PR 动了一般不该动的文件，需要留意。现阶段它不拦合入，改动该不该有，由 reviewer 判断。以后可能改成拦合入。

它检查 PR 改了哪些文件，也就是 PR 页面上 “Files changed” 里的文件。PR 改了下面三类文件时，它报错，并列出改了哪些文件：

- 框架。脚本开头的 `ALLOWED` 列出了 PR 可以改的位置：各个模块里的算子目录和模型目录，以及各个 `PLUGIN_LIST.md`。不在这个列表里的文件都算框架。在 `aklr/plugins/` 下新建的模块目录不在列表里，所以也会被列出来。
- 结果文件：算子目录或模型目录里 `results/` 下的文件。
- symlink（指向另一个文件或目录的链接）和 submodule，不管在哪个目录。一个名叫 `results` 的 symlink 可以指向别的目录，运行时就会把那个目录里的文件当成结果文件读取。

workflow 和脚本用的都是目标分支上的那一份，不用 PR 自己带的。这样 PR 不能通过修改它们来关掉提醒。

在本地运行同样的检查：

```bash
git diff --raw --no-renames main...HEAD | python3 .github/scripts/check_changes.py
```

## 4 静态检查和 tests

### 4.1 静态检查（已实现）

静态检查运行评测的 `static_check`：只检查 kernel 的源码，不运行 kernel，不需要 GPU。规则见 [../aklr/evaluation/TASK_LIST.md](../aklr/evaluation/TASK_LIST.md)。

它是 `.github/workflows/ci.yaml` 里的 `static-check`，lint 通过之后运行。每次都检查仓库里的全部 kernel。它在 GitHub 提供的机器上运行，环境里只安装了 CPU 版的 torch 和 AKLR，没有安装 aiter、SGLang 和 vLLM。

评测的命令只给出每个 kernel 的结果，不判断 CI 是否通过。所以分两步运行：

```bash
python3 -m aklr evaluate --tasks static_check --out <目录>
python3 .github/scripts/failed_tasks.py <目录>
```

第二步读取第一步写在 `<目录>` 里的结果。有 kernel 没有通过时，它报错，并列出是哪些 kernel，以及没有通过的原因。

### 4.2 tests（未实现）

tests 测框架，见 [../tests/README.md](../tests/README.md)。每个 PR 都运行，在有 GPU 的机器上运行，镜像是 `stack.json` 的 `aiter_image`。tests 要在 GPU 上运行，是因为框架选择 kernel 和评测 kernel 都要用到真实的 GPU。在没有 GPU 的机器上，这部分测试会被跳过，就测不到了。

## 5 评测（未实现）

评测怎么运行、报告怎么读，见 [../aklr/evaluation/README.md](../aklr/evaluation/README.md)。

### 5.1 评测哪些 kernel

只评测没有结果的 kernel，和结果已经过期的 kernel。例如 PR 只改了一个 kernel，就只评测这一个。

结果过期是指：结果是在某项改动之前测出来的，不能再代表现在的情况，需要重新评测。下面的改动会让结果过期：

| 什么变了 | 哪些 kernel 的结果过期 |
|---|---|
| kernel 的源码 | 这个 kernel |
| trace 文件 | 用到这个 trace 的 kernel |
| 算子的定义：`operator.py`、`reference.py`、`baseline.py`、`initializer.py` | 这个算子的全部 kernel |
| `aklr/core/`、`aklr/evaluation/`、`stack.json` | 全部 kernel |

### 5.2 三个任务

评测分成三个任务，aiter、SGLang、vLLM 各一个，同时运行。镜像和 aiter 的版本取自 `stack.json`：

| 任务 | 镜像 | aiter | 评测哪些 kernel |
|---|---|---|---|
| aiter | `aiter_image` | `stack.json` 里 `aiter` 指定的版本 | `aklr/plugins/aiter` 下的 |
| SGLang | `sglang_image` | 镜像自带的 | `aklr/plugins/sglang` 和 `aklr/plugins/aiter` 下的 |
| vLLM | `vllm_image` | 镜像自带的 | `aklr/plugins/vllm` 和 `aklr/plugins/aiter` 下的 |

三个任务都检查正确性，也都测速。`aklr/plugins/aiter` 下的 kernel 在三个任务里都要评测，因为三个镜像里的 aiter 版本可能不同，同一个 kernel 的加速比也可能不同。镜像里的库不满足 kernel 或算子的 `requires` 时，评测会跳过这个 kernel。例如 SGLang 1.0.0 的镜像自带的 aiter 是 0.1.29，所以 SGLang 任务现在会跳过 `aklr/plugins/aiter` 下的 kernel。

每个任务都用整机，单卡和多卡的 kernel 在同一次评测里运行。没有要评测的 kernel 时，不启动这个任务。

### 5.3 结果只由 CI 写

- PR 上的评测只给出结论，不写结果文件。
- PR 合入之后再评测一次，由机器人把结果文件写回仓库。
- 结果文件按 GPU 型号存放，在 `results/<架构>/<型号>/` 下，运行时只读本机这种型号的结果。一种型号要用上 kernel，CI 就要在这种型号上评测。

## 6 端到端（未实现）

端到端把 AKLR 接进 SGLang 和 vLLM，运行真实的模型。打开和关闭 AKLR 各运行一次，比较速度和精度。

- 定时运行：运行全部重点模型，跟踪整体的性能。
- PR 打了 `ci:e2e` 时运行什么，还没有定。

重点模型：

| 模型 | HF 名字 |
|---|---|
| GLM-5.2 | `zai-org/GLM-5.2` |
| GLM-5.3 | `zai-org/GLM-5.3` |
| DeepSeek-V4 Flash | `deepseek-ai/DeepSeek-V4-Flash` |
| DeepSeek-V4.1 Flash | `deepseek-ai/DeepSeek-V4.1-Flash` |
| Kimi-K3 | `moonshotai/Kimi-K3` |
| Kimi-K3.1 | `moonshotai/Kimi-K3.1-Pro` |
| Muse | `meta-models/Muse-Spark-Open-816B-A42B` |
| MiniMax-M3 | `MiniMaxAI/MiniMax-M3` |

## 7 合入的规则

1. 所有 PR 和 release 都需要人 approve 才能合入。唯一的例外是机器人写回结果文件的 PR。
2. 只改 kernel 的 PR，reviewer 不需要逐行读 kernel 的源码，根据评测的结论决定是否批准：kernel 的结果是否正确，比 aiter、SGLang 或 vLLM 自己的实现快多少。
3. 改动检查报错的 PR，reviewer 要确认这些改动是有意的。

## 8 还没有定的

- 标签 `ci:e2e` 的名字。
- PR 打了 `ci:e2e` 时运行什么。
- 怎么判断结果过期：按结果文件里记录的哈希，还是按 PR 改了哪些文件。现在结果文件里只记录了 kernel 源码和 trace 的哈希。
- `aklr/plugins/aiter` 下的 kernel 在三个镜像里各评测一次，会有三份结果。这三份怎么存，运行时用哪一份。
- tests 只在一个镜像里运行时，vLLM plugin 的测试会因为没有安装 vLLM 而被跳过。这部分测试在哪里运行，还没有定。
- 哪些检查必须通过才能合入。
- 巡检检查什么、清理什么。
