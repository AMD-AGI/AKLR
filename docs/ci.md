# AKLR 的 CI

CI 检查每个 PR，并在合入之后评测 kernel、写回结果文件。

现在实现了 lint、改动检查、tests、静态检查，以及 aiter、SGLang 和 vLLM 的评测。其余部分是已经定下来的方案，还没有实现，每一节的标题里都标明了。

## 1 总览

下图是一个 PR 要经过的检查。前一步通过了，才运行后一步：

```mermaid
flowchart TB
    lint["lint"]
    static["静态检查"]
    plan["plan：选出要评测的 kernel"]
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
    lint --> aiter
    lint --> sglang
    lint --> vllm
    static --> aiter
    static --> sglang
    static --> vllm
    plan --> aiter
    plan --> sglang
    plan --> vllm
    tests --> aiter
    tests --> sglang
    tests --> vllm
    sglang --> sglang_e2e
    vllm --> vllm_e2e
```

| 什么时候 | 运行什么 | 现在有没有 |
|---|---|---|
| 每个 PR | lint、改动检查、tests、静态检查 | 有 |
| PR 打了标签 `ci:eval` | 评测 | 有 |
| PR 打了标签 `ci:e2e` | 端到端 | 没有 |
| 合入之后 | 评测，机器人写回结果文件 | 有 |
| 定时 | 端到端、巡检 | 没有 |

评测和端到端要使用 GPU，耗时也长，所以不是每个 PR 都运行，给 PR 打上对应的标签之后才运行。

巡检是指定时检查仓库里已有的 kernel 和结果文件，找出有问题的，清理不再有用的。

## 2 lint（已实现）

每个 PR 和每次推送到 main 时运行。它是 `.github/workflows/ci.yaml` 里的 `lint`，运行 `pre-commit run --all-files`。

本地怎么运行同样的检查，见 [code_style.md](code_style.md) 第 1 节。检查哪些内容，见它的第 2 节。

## 3 改动检查（已实现）

改动检查是单独的一项，不在上面的流程里。每个 PR 都运行，它的结果不影响其他检查。它定义在 `.github/workflows/change-check.yaml`，检查的逻辑在 `.github/scripts/check_changes.py`。

它只是提醒 reviewer：这个 PR 动了一般不该动的文件，需要留意。现阶段它不拦合入，改动该不该有，由 reviewer 判断。以后可能改成拦合入。

它检查 PR 改了哪些文件，也就是 PR 页面上 “Files changed” 里的文件。PR 改了下面三类文件时，它报错，并列出改了哪些文件：

- 框架。脚本开头的 `ALLOWED` 列出了 PR 可以改的位置：各个模块里的算子目录和模型目录，以及各个 `PLUGIN_LIST.md`。不在这个列表里的文件都算框架。在 `aklr/plugins/` 下新建的模块目录不在列表里，所以也会被列出来。
- 结果文件：算子目录或模型目录里 `results/` 下的文件。
- symlink（指向另一个文件或目录的链接）和 submodule，不管在哪个目录。一个名叫 `results` 的 symlink 可以指向别的目录，运行时就会把那个目录里的文件当成结果文件读取。

workflow 和脚本用的是 PR 自己带的那一份，所以 PR 可以改掉这项检查。它只提醒、不拦合入，而且 reviewer 能看到这样的改动。不用 `pull_request_target`，是因为 GitHub 只从默认分支读取用它触发的 workflow，在公开仓库里还默认禁用它。

在本地运行同样的检查：

```bash
git diff --raw --no-renames main...HEAD | python3 .github/scripts/check_changes.py
```

## 4 静态检查和 tests

### 4.1 静态检查（已实现）

静态检查运行评测的 `static_check`：检查算子的定义和 kernel 的源码有没有写错。它不运行 kernel，不需要 GPU。规则见 [../aklr/evaluation/TASK_LIST.md](../aklr/evaluation/TASK_LIST.md)。

它是 `.github/workflows/ci.yaml` 里的 `static-check`，和 lint 同时运行。每次都检查仓库里的全部算子和 kernel。它在 GitHub 提供的机器上运行，环境里只安装了 CPU 版的 torch 和 AKLR，没有安装 aiter、SGLang 和 vLLM。

评测的命令发现算子有错，会返回失败，CI 变红。发现 kernel 有错，它只把结果写进文件，不返回失败。所以 CI 接着读取这些结果文件，有 kernel 没有通过时报错，并列出是哪些 kernel 和原因。

在本地运行：

```bash
python3 -m aklr evaluate --tasks static_check --out <目录>
```

每个 kernel 的结果在 `<目录>/<编号>.report.txt` 里。

### 4.2 tests（已实现）

tests 测框架，见 [../tests/README.md](../tests/README.md)。每个 PR 都运行，在没有 GPU 的 `aklr-cpu` 上运行，镜像是 `stack.json` 的 `aiter_image`。

下面的测试在 CI 里会被跳过。改到它们测的代码时，要在有 GPU 的机器上自己运行 tests：

- 需要 GPU 的测试，其中有框架怎么选择 kernel 的全部测试（`tests/core/test_runtime.py`）。在 GPU 上运行一次 tests 约 13 分钟，还要排队，所以 CI 不运行它们。
- aiter plugin 的测试。镜像自带的 aiter 版本不够新，`stack.json` 指定的 aiter 要有 GPU 才能 import。

tests 和 lint、静态检查并行，不等它们。它只等 `plan`，因为镜像的名字由 `plan` 给出。

## 5 评测（已实现）

评测怎么运行、报告怎么读，见 [../aklr/evaluation/README.md](../aklr/evaluation/README.md)。

评测在 `.github/workflows/ci.yaml` 里，它有六步：

```text
lint ─────────┐
static-check ─┤    ┌─ aiter： wheel → cpu → gpu → speed ─┐
plan ─────────┼────┼─ sglang：wheel → cpu → gpu → speed ─┼→ publish
tests ────────┘    └─ vllm：  wheel → cpu → gpu → speed ─┘
```

lint、静态检查、`plan` 和 tests 并行，其中 tests 要等 `plan` 给出镜像的名字。四个都通过之后才开始后面的步骤。

中间四步每个 plugin 各自往下走，不等其他 plugin。它们定义在 `.github/workflows/reusable-plugin.yaml`，`ci.yaml` 对每个 plugin 调用一次。单独放一个文件，是因为 GitHub Actions 的 `needs` 只能等一个 matrix 的全部 job，不能只等其中一个。`publish` 等所有 plugin 都结束后，再对每个 plugin 分开运行。

有一个 job 失败时：

- PR 上，这个 plugin 其他还在运行和排队的 job 先停下，然后其他 plugin 也停下，后面的步骤不再运行。所以一次不一定列出全部有问题的 kernel。
- 合入之后和手动运行时，都运行完：一个 plugin 失败，不影响其他 plugin 的结论和结果。

| 步骤 | 做什么 | 在哪里运行 |
|---|---|---|
| `plan` | 选出要评测的 kernel 和机器 | GitHub 提供的机器 |
| `wheel` | 提前编译全部 kernel，每个 plugin 打成一个 wheel | `aklr-cpu` |
| `cpu` | 安装 wheel，用不需要 GPU 的 task 评测，每个 task 一个 job | `aklr-cpu`，见 5.4 节 |
| `gpu` | `cpu` 都完成之后，安装 wheel，用需要 GPU 的 task 评测，每种型号一个 job | GPU 机器，见 5.4 节 |
| `speed` | 所有机器都评测完之后，判断 kernel 够不够快 | GitHub 提供的机器 |
| `publish` | 写回结果文件 | GitHub 提供的机器：它用到机器人的私钥，而 `aklr-cpu` 也运行 PR 的代码 |

| 什么时候 | 运行到哪一步 |
|---|---|
| PR 没有标签 `ci:eval` | `wheel`，不评测，只列出要评测的 kernel |
| PR 有标签 `ci:eval` | `speed` |
| 推送到 `refactor/main`，或在这个分支上手动运行 | `publish` |

`wheel` 不需要 GPU，所以没有标签也运行，编译不过的 kernel 在评测之前就能发现。改动不影响 wheel 时不构建，例如只改了文档、结果文件，或者别的 plugin。

`race` 和 `waitcheck` 用到镜像里没有的工具 rocjitsu，运行它们的 job 先用 `.github/actions/setup-rocjitsu` 安装它。漏了这一步，这两个 task 会被跳过，CI 不会报错，所以不能省。编译好的 rocjitsu 存在 Actions cache 里，每个镜像一份，编译它的脚本或镜像变了才重新编译，要十几分钟。

`wheel` 单独定义在 `.github/workflows/reusable-build-wheel.yaml`，这样不评测的流程也能调用它，例如以后的端到端和发布。

`aklr-cpu` 是 SaFE 上 `global-cpu` 里的 30 个 runner，每个 8 核、32 GB 内存、70 GB 磁盘。它们上面的 job 都在容器里运行：容器里是 root，留下的文件只有 root 能删除，不在容器里的 job 清理不掉。

最后的 `result` 汇总前面各步：有一步失败或被取消，它就失败。其他检查的名字随评测的内容变化，要把 CI 设成合入的必过检查时，用这一个。给 PR 打上 `ci:eval` 以外的标签，也会触发一次运行，其中的检查都跳过。它的汇总叫 `result (label)`，不会盖掉之前的 `result`。

workflow 用到的 action 都写明 commit，不写 `v4` 这样的 tag：tag 可以被改到别的代码上。有新版本时，Dependabot 每月提一个 PR 来升级，配置是 `.github/dependabot.yml`。GitHub 只读默认分支上的这个文件。

GitHub 更推荐用 lockfile 锁定 action，并用 `$/` 引用本仓库的 action。现在没有用：actionlint 还不认识 `$/`，CI 自己的 runner 支不支持也没有验证过。

来自 fork 的 PR 不构建 wheel，也不评测。但这个条件写在 workflow 里，fork 的 PR 可以改掉它，让自己的代码在 CI 的机器上运行。真正拦住它的是仓库设置：外部贡献者的 PR 要有人批准才运行 CI。批准之前，先看它有没有改 `.github/`，以及 CI 会运行的代码。

只由 workflow 调用的脚本放在 `.github/scripts/` 下。评测的是 `plugin_ci.py`。

每个 job 自己用 `pip` 安装 AKLR。在镜像里运行的 job 加上 `--no-deps`，不改动镜像里的库；aiter 的 job 先用 `.github/actions/setup-aiter` 装上 `stack.json` 指定的 aiter。在 GitHub 提供的机器上运行的 job 先用 `.github/actions/setup-torch-cpu` 装上 Python 和 CPU 版的 torch。

升级 `stack.json` 里的 aiter 时，要在安装日志里确认镜像的 Triton 没有被换掉：保留它靠的是 aiter 的 `AITER_USE_SYSTEM_TRITON`，CI 不检查。

`cpu` 和 `gpu` 的页面上只有结论：通过和失败的数量，失败的 kernel 和第一条原因。每个 workload 的结果在 artifact 里，页面上有链接：每个 kernel 有一份 `<编号>.report.txt` 和 `<编号>.results.json`，还有评测的日志。

### 5.1 评测哪些 kernel

只评测没有结果的 kernel，和结果已经过期的 kernel。例如 PR 只改了一个 kernel，就只评测这一个。

结果过期是指：结果是在某项改动之前测出来的，不能再代表现在的情况，需要重新评测。下面的改动会让结果过期：

| 什么变了 | 哪些 kernel 的结果过期 |
|---|---|
| kernel 的源码 | 这个 kernel |
| trace 文件 | 用到这个 trace 的 kernel |
| 算子的定义：`operator.py`、`reference.py`、`baseline.py`、`initializer.py` | 这个算子的全部 kernel |
| 模型目录里的文件，被上面四个文件直接或间接 import | 引用它的算子的全部 kernel |
| `aklr/core/`、`aklr/evaluation/` | 全部 kernel |
| `stack.json` 里这个任务用到的镜像和 aiter 版本 | 这个任务的全部 kernel |

只改注释、docstring 和排版不算改动：Python 文件比较的是代码的哈希，kernel 文件比较的是源码的哈希、`precompile` 和 workload。

- PR 和合入之后：比较改动前后的两个版本，评测这次改动让哪些结果过期的 kernel。不看仓库里的结果文件，因为里面可能有以前的改动留下的、还没有重新评测的结果。
- 手动运行：没有改动可以比较，用结果文件里记录的哈希和现在的代码比较，评测没有结果的和哈希不一致的 kernel。结果文件里没有 `aklr/core/`、`aklr/evaluation/`、`stack.json` 和模型目录里被 import 的文件的哈希，它们的改动这时发现不了。直接指定 kernel 文件时，不管有没有过期都评测。

### 5.2 三个任务

评测分成三个任务，aiter、SGLang、vLLM 各一个。镜像和 aiter 的版本取自 `stack.json`：

| 任务 | 镜像 | aiter | 评测哪些 kernel |
|---|---|---|---|
| aiter | `aiter_image` | `stack.json` 里 `aiter` 指定的版本 | `aklr/plugins/aiter` 下的 |
| SGLang | `sglang_image` | 镜像自带的 | `aklr/plugins/sglang` 下的 |
| vLLM | `vllm_image` | 镜像自带的 | `aklr/plugins/vllm` 下的 |

三个任务都检查正确性，也都测速。镜像里的库不满足 kernel 或算子的 `requires` 时，评测会跳过这个 kernel。

`aklr/plugins/aiter` 下的 kernel 现在只在 aiter 任务里评测。SGLang 和 vLLM 的镜像里 aiter 版本可能不同，同一个 kernel 的加速比也可能不同，这部分现在测不到，见第 8 节。

### 5.3 先提前编译成 wheel，再评测

`wheel` 提前编译 kernel，打成一个 wheel。`cpu` 和 `gpu` 安装这个 wheel，再评测，这样测到的就是用户安装之后运行的代码：

```bash
python3 -m aklr build --arch <架构> --kernels <目录>    # 每种架构一次
python3 -m pip wheel . --no-deps --wheel-dir <目录>
```

| wheel | 在哪个镜像里编译 | 包含哪些 kernel |
|---|---|---|
| aiter | `aiter_image` 的第一个，装上 `stack.json` 里 `aiter` 指定的版本 | `aklr/plugins/aiter` 下的 |
| SGLang | `sglang_image` 的第一个 | `aklr/plugins/sglang` 和 `aklr/plugins/aiter` 下的：SGLang 也会用到 aiter 的 kernel |
| vLLM | `vllm_image` | `aklr/plugins/vllm` 和 `aklr/plugins/aiter` 下的：vLLM 也会用到 aiter 的 kernel |

- 提前编译的产物只能在库的版本相同的环境里使用。`aiter_image` 和 `sglang_image` 每种架构有一个镜像，它们的库版本要相同，才能共用一个 wheel。不同时，产物不会被加载，评测算没有通过。
- wheel 包含所有架构的全部 kernel，不只是这次要评测的。评测哪些仍然由 `plan` 决定。
- 没有写 `precompile` 的 `triton` 和 `flydsl` kernel 不会提前编译，评测时当场编译。镜像不满足 kernel 的 `requires` 时，这个 kernel 也不会提前编译。页面上写明有几个 kernel 是提前编译的，具体是哪些在 artifact 的 `evaluate.log` 里。
- 有一个 kernel 提前编译失败时，`wheel` 就失败，这个 plugin 在所有型号上都不评测。PR 上其他 plugin 也不评测，合入之后和手动运行时照常。
- 提前编译了，评测时却没有从 wheel 里加载的 kernel，算没有通过。
- `triton` 或 `flydsl` 的产物缺少某个版本时，运行时会当场编译这个版本，不报错。CI 发现不了这种情况。
- 只编译没有编译过的。编译的结果存在 GitHub 的 Actions cache 里：推送到 `refactor/main` 时写入，PR 只读取。wheel 里也会有缓存中这份代码以前编译、现在不再使用的版本，它们不会被加载。
- `stack.json` 或 `aklr/core/kernel/build.py` 改动后，缓存从空的开始，全部重新编译一次，不再使用的版本也随之清掉。
- `cpu` 和 `gpu` 不使用这份缓存，所以 wheel 里缺少的 kernel 不会因为缓存里有而发现不了。
- 这个 wheel 没有这次的结果，只用来评测，不能发布。它作为 artifact 保存在这次运行里。

提前编译见 [../aklr/core/README.md](../aklr/core/README.md) 第 3.6 节。

### 5.4 哪个 task 在哪里运行

不需要 GPU 的 task 先运行，全部完成之后才开始需要 GPU 的，这样在 CPU 上就能发现的错误不会占用 GPU 机器：

| task | 在哪里运行 | 几个 job |
|---|---|---|
| `static_check`、`race` | `aklr-cpu`，没有 GPU | 每个 task 一个，互不等待，结果不分型号 |
| `correctness`、`cudagraph`、`torch_compile`、`performance`、`waitcheck` | GPU 机器 | 每种型号一个，依次运行这几个 task |

- 它们是 `.github/workflows/reusable-plugin.yaml` 里的两个 matrix。`cpu` 有哪些 task 直接写在里面，`gpu` 用到哪些型号由 `plan` 决定。job 在页面上的名字例如 `vllm / static_check`、`vllm / GPU tasks (MI355X)`。
- PR 上，`cpu` 有一个 job 失败，`gpu` 就不运行。合入之后和手动运行时，`cpu` 有失败也照常运行 `gpu`。
- 一个 GPU job 占用一整台机器，机器不够时排队。
- 一个 kernel 没有通过某个 task，不影响其他 task 评测它，例如结果错误的 kernel 也会测速。PR 上例外：一个 job 失败，其他 job 都停下。
- `race` 和 `waitcheck` 不用 wheel，它们从源码运行：它们要用运行时编译出的代码。从 wheel 里加载的 kernel，`race` 会当成库的代码而放过，`waitcheck` 取不到指令。`waitcheck` 在 `gpu` 里因此单独占一步，页面上也单独有一份结论。
- `speed` 和 `publish` 把一个 kernel 在各处的结果合并起来，再判断。缺少某个 task 的结果时，不判断它，也不写回。

| 要做什么 | 改哪里 |
|---|---|
| 增加一个 task | 加到 `aklr/evaluation/tasks/`，再写进 `.github/workflows/reusable-plugin.yaml`：不需要 GPU 的在 `cpu` 的 matrix 里加一行，需要的加到 `gpu` 的 `--tasks` 里。漏了写，kernel 缺少它的结果，`speed` 会失败 |
| 给一个 task 安装工具 | 加一个 `.github/actions/setup-<工具>`，并在 `reusable-plugin.yaml` 的步骤里加一步调用它 |

`race` 或 `waitcheck` 没能检查某个 kernel 时，例如 `race` 5 分钟没有跑完，这个 kernel 不算失败，页面上会列出来。

### 5.5 结果只由 CI 写

- PR 上的评测只给出结论，不写结果文件。
- PR 合入之后再评测一次，由机器人把结果文件写回仓库。每个 plugin 各提一个 PR，自动合入。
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
- `aklr/plugins/aiter` 下的 kernel 要不要在 SGLang 和 vLLM 的镜像里也评测。要评测的话，会有三份结果，怎么存，运行时用哪一份。
- tests 只在一个镜像里运行时，vLLM plugin 的测试会因为没有安装 vLLM 而被跳过。这部分测试在哪里运行，还没有定。
- 哪些检查必须通过才能合入。
- 来自 fork 的 PR 怎样才能使用 CI 的 GPU 机器。现在不评测它们。不能让外部的 PR 不经批准就在这些机器上运行代码。
- 发布用的 wheel 怎么构建：每种镜像的库版本不同，提前编译的产物不能共用。
- 巡检检查什么、清理什么。
