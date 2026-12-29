# AKLR 的 CI

CI 检查每个 PR，并在合入之后评测 kernel、写回结果文件。

现在实现了 lint、改动检查、tests、静态检查、benchmarks 的单测和 aiter 的评测。其余部分是已经定下来的方案，还没有实现，每一节的标题里都标明了。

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
    lint --> tests --> static
    static --> aiter
    static --> sglang
    static --> vllm
    sglang --> sglang_e2e
    vllm --> vllm_e2e
```

| 什么时候 | 运行什么 | 现在有没有 |
|---|---|---|
| 每个 PR | lint、改动检查、tests、静态检查、benchmarks 的单测 | 有 |
| PR 打了标签 `ci:eval` | 评测 | 只有 aiter 的 |
| PR 打了标签 `ci:e2e` | 端到端 | 没有 |
| 合入之后 | 评测，机器人写回结果文件 | 只有 aiter 的 |
| 定时 | 端到端、巡检 | 没有 |

评测和端到端要使用 GPU，耗时也长，所以不是每个 PR 都运行，给 PR 打上对应的标签之后才运行。

巡检是指定时检查仓库里已有的 kernel 和结果文件，找出有问题的，清理不再有用的。

## 2 lint（已实现）

每个 PR 和每次推送到 main、refactor/main 时运行。它是 `.github/workflows/ci.yaml` 里的 `lint`，运行 `pre-commit run --all-files`。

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

静态检查运行评测的 `static_check`：检查算子的定义和 kernel 的源码有没有写错。它不运行 kernel，不需要 GPU。规则见 [../aklr/evaluation/TASK_LIST.md](../aklr/evaluation/TASK_LIST.md)。

它是 `.github/workflows/ci.yaml` 里的 `static-check`，tests 通过之后运行。每次都检查仓库里的全部算子和 kernel。它在 GitHub 提供的机器上运行，环境里只安装了 CPU 版的 torch 和 AKLR，没有安装 aiter、SGLang 和 vLLM。

评测的命令发现算子有错，会返回失败，CI 变红。发现 kernel 有错，它只把结果写进文件，不返回失败。所以要分两步运行：

```bash
python3 -m aklr evaluate --tasks static_check --out <目录>
python3 .github/scripts/failed_tasks.py <目录>
```

第二步读取第一步写在 `<目录>` 里的结果。有 kernel 没有通过时，它报错，并列出是哪些 kernel，以及没有通过的原因。

### 4.2 tests（已实现）

tests 测框架，见 [../tests/README.md](../tests/README.md)。每个 PR 都运行，在有 GPU 的机器上运行，镜像是 `stack.json` 的 `aiter_image`。tests 要在 GPU 上运行，是因为框架选择 kernel 和评测 kernel 都要用到真实的 GPU。在没有 GPU 的机器上，这部分测试会被跳过，就测不到了。tests 固定在 MI300X 上进行测试。

### 4.3 benchmarks 的单测（已实现）

`benchmarks/tests/` 测 `benchmarks/` 下的配置、recipe、计划和报告。它是 `.github/workflows/ci.yaml` 里的 `benchmarks-test`，lint 通过之后运行，在 GitHub 提供的机器上运行，不需要 GPU。它安装 CPU 版的 torch 和 AKLR，供 `kernels_report` 的单测使用。

recipe 的布局由 lint 里的 `recipe-layout` 检查（`benchmarks/utils/recipes.py`）：每个 recipe 都在 `recipes/<family>/<target>/<framework>/` 下，target 是 `benchmarks/targets.yaml` 里的机器；配置里写到的 recipe 都要有，没有被任何配置写到的 recipe 文件报错。

在本地运行：

```bash
python3 -m pytest benchmarks/tests
```

## 5 评测（只实现了 aiter 的）

评测怎么运行、报告怎么读，见 [../aklr/evaluation/README.md](../aklr/evaluation/README.md)。

aiter 任务是 `.github/workflows/ci.yaml` 里静态检查之后的四个 job，逻辑在 `.github/scripts/aiter_plugin_ci.py`：

- `plan-aiter`：按 5.1 节选出要评测的 kernel，按架构选出机器（MI300X、MI355X）。PR 没有标签 `ci:eval` 时不评测；来自 fork 的 PR 不运行。
- `aiter-plugin-test`：在每台机器上，用 `aiter_image` 的容器安装 `stack.json` 指定的 aiter 和 AKLR，评测选出的 kernel（`.github/scripts/evaluate_aiter_plugin.sh`）。有 kernel 不正确时失败。
- `aiter-plugin-speed`：所有机器评测完之后，有 kernel 在哪台机器上都不够快时失败。
- `publish-aiter`：在 refactor/main 上推送或手动运行时，机器人把结果文件写回仓库：开一个 PR 并合入。

SGLang、vLLM 两个任务和 5.3 节的提前编译还没有实现。

### 5.1 评测哪些 kernel

只评测没有结果的 kernel，和结果已经过期的 kernel。例如 PR 只改了一个 kernel，就只评测这一个。

结果过期是指：结果是在某项改动之前测出来的，不能再代表现在的情况，需要重新评测。下面的改动会让结果过期：

| 什么变了 | 哪些 kernel 的结果过期 |
|---|---|
| kernel 的源码 | 这个 kernel |
| trace 文件 | 用到这个 trace 的 kernel |
| 算子的定义：`operator.py`、`reference.py`、`baseline.py`、`initializer.py` | 这个算子的全部 kernel |
| `aklr/core/`、`aklr/evaluation/`、`stack.json` | 全部 kernel |

只改注释、docstring 和排版不算改动：Python 文件比较的是代码的哈希，kernel 文件比较的是源码的哈希和 workload。

- PR 和合入之后：比较改动前后的两个版本，评测这次改动让哪些结果过期的 kernel。不看仓库里的结果文件，因为里面可能有以前的改动留下的、还没有重新评测的结果。
- 手动运行：没有改动可以比较，用结果文件里记录的哈希和现在的代码比较，评测没有结果的和哈希不一致的 kernel。结果文件里没有 `aklr/core/`、`aklr/evaluation/` 和 `stack.json` 的哈希，它们的改动这时发现不了。直接指定 kernel 文件时，不管有没有过期都评测。

### 5.2 三个任务

评测分成三个任务，aiter、SGLang、vLLM 各一个，同时运行。镜像和 aiter 的版本取自 `stack.json`：

| 任务 | 镜像 | aiter | 评测哪些 kernel |
|---|---|---|---|
| aiter | `aiter_image` | `stack.json` 里 `aiter` 指定的版本 | `aklr/plugins/aiter` 下的 |
| SGLang | `sglang_image` | 镜像自带的 | `aklr/plugins/sglang` 和 `aklr/plugins/aiter` 下的 |
| vLLM | `vllm_image` | 镜像自带的 | `aklr/plugins/vllm` 和 `aklr/plugins/aiter` 下的 |

`aiter_image` 和 `sglang_image` 按 GPU 架构各给一个镜像（`gfx942`、`gfx950`），`vllm_image` 只有一个，各架构共用。benchmarks 也用 `sglang_image` 和 `vllm_image`，按 target 在 `benchmarks/targets.yaml` 里的架构取。

三个任务都检查正确性，也都测速。`aklr/plugins/aiter` 下的 kernel 在三个任务里都要评测，因为三个镜像里的 aiter 版本可能不同，同一个 kernel 的加速比也可能不同。镜像里的库不满足 kernel 或算子的 `requires` 时，评测会跳过这个 kernel。例如 SGLang 1.0.0 的镜像自带的 aiter 是 0.1.29，所以 SGLang 任务现在会跳过 `aklr/plugins/aiter` 下的 kernel。

镜像里没有 `waitcheck` 用的工具。每个任务在评测之前，先用 `scripts/install_rocjitsu.sh` 安装它，要几分钟。漏了这一步，`waitcheck` 会被跳过，CI 不会报错，所以不能省。

CI 暂时不运行 `race`：它在 CPU 上模拟 GPU，慢的 kernel 要几分钟，这段时间 GPU 空等着。需要时在本地运行。

### 5.3 先提前编译，再评测（未实现）

每个任务先在自己的镜像里提前编译要评测的 kernel，再用编译好的产物评测，这样测到的就是发布之后用户运行的代码。要编译的 kernel 用 `--kernels` 给出：

```bash
python3 -m aklr build --arch <架构> --kernels <要评测的 kernel>
python3 -m aklr evaluate --kernels <要评测的 kernel> --out <目录>
```

没有写 `precompile` 的 `triton` 和 `flydsl` kernel 不会提前编译，评测时当场编译。提前编译见 [../aklr/core/README.md](../aklr/core/README.md) 第 3.6 节。

### 5.4 结果只由 CI 写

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

- 两个标签的名字：`ci:eval`、`ci:e2e`。
- PR 打了 `ci:e2e` 时运行什么。
- `aklr/plugins/aiter` 下的 kernel 在三个镜像里各评测一次，会有三份结果。这三份怎么存，运行时用哪一份。
- tests 只在一个镜像里运行时，vLLM plugin 的测试会因为没有安装 vLLM 而被跳过。这部分测试在哪里运行，还没有定。
- 哪些检查必须通过才能合入。
- 来自 fork 的 PR 怎样才能使用 CI 的 GPU 机器。不能让外部的 PR 不经批准就在这些机器上运行代码。
- 巡检检查什么、清理什么。
