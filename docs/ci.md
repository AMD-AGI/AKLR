# AKLR 的 CI

CI 检查每个 PR，并在合入之后评测 kernel、写回结果文件。

已经实现的有 lint、改动检查、静态检查、tests、benchmarks 的单测，以及 aiter、SGLang 和 vLLM 的评测。端到端和巡检还没有实现。

## 1 总览

下图是 `.github/workflows/ci.yaml` 的全部 job，名字与 Actions 页面上的相同。箭头表示后一个要等前一个：

```mermaid
flowchart LR
    lint["lint"]
    static["static-check"]
    plan["plan"]
    tests["tests"]
    passed(["四项都通过"])
    plan --> tests
    lint & static & plan & tests --> passed
    subgraph aiter["aiter"]
        aiter_wheel["build wheel"]
        aiter_static["static_check"]
        aiter_mi300x["GPU tasks (MI300X)"]
        aiter_mi355x["GPU tasks (MI355X)"]
        aiter_speed["speed"]
        aiter_wheel --> aiter_static
        aiter_static --> aiter_mi300x & aiter_mi355x
        aiter_mi300x & aiter_mi355x --> aiter_speed
    end
    subgraph sglang["sglang"]
        sglang_wheel["build wheel"]
        sglang_static["static_check"]
        sglang_mi300x["GPU tasks (MI300X)"]
        sglang_mi355x["GPU tasks (MI355X)"]
        sglang_speed["speed"]
        sglang_wheel --> sglang_static
        sglang_static --> sglang_mi300x & sglang_mi355x
        sglang_mi300x & sglang_mi355x --> sglang_speed
    end
    subgraph vllm["vllm"]
        vllm_wheel["build wheel"]
        vllm_static["static_check"]
        vllm_mi300x["GPU tasks (MI300X)"]
        vllm_mi355x["GPU tasks (MI355X)"]
        vllm_speed["speed"]
        vllm_wheel --> vllm_static
        vllm_static --> vllm_mi300x & vllm_mi355x
        vllm_mi300x & vllm_mi355x --> vllm_speed
    end
    publish["publish：每个 plugin 一个"]
    passed --> aiter_wheel & sglang_wheel & vllm_wheel
    aiter_speed & sglang_speed & vllm_speed --> publish
```

图里没有画出两个 job：

- `result`：汇总 `publish` 以外的全部 job，有一个失败或被取消，它就失败。
- 改动检查：在另一个 workflow 里，单独运行，只提醒 reviewer，见第 3 节。

什么时候运行到哪一步：

| 什么时候 | 运行什么 |
|---|---|
| PR | lint、`static-check`、`plan`、tests、改动检查，以及 `build wheel` |
| PR 有标签 `ci:eval` | 再加上评测，到 `speed` 为止 |
| 推送到 `refactor/main`，或在这个分支上手动运行 | 全部，到 `publish` 为止 |

评测要占用 GPU 机器，耗时也长，所以 PR 打上标签 `ci:eval` 之后才评测。

还没有实现的：

- 端到端：PR 打上标签 `ci:e2e` 之后运行，也定时运行，见第 6 节。
- 巡检：定时检查仓库里已有的 kernel 和结果文件，找出有问题的，清理不再有用的。

## 2 lint（已实现）

每个 PR 和每次推送到 main、refactor/main 时运行。它是 `.github/workflows/ci.yaml` 里的 `lint`，运行 `pre-commit run --all-files`。

本地怎么运行同样的检查，见 [code_style.md](code_style.md) 第 1 节。检查哪些内容，见它的第 2 节。

## 3 改动检查（已实现）

改动检查是单独的一项，不在上面的流程里。每个 PR 都运行，它的结果不影响其他检查。它定义在 `.github/workflows/change-check.yaml`，检查的逻辑在 `.github/scripts/check_changes.py`。

它只是提醒 reviewer：这个 PR 动了一般不该动的文件，需要留意。现阶段它不拦合入，改动该不该有，由 reviewer 判断。以后可能改成拦合入。

它检查 PR 改了哪些文件，也就是 PR 页面上 “Files changed” 里的文件。PR 改了下面三类文件时，它报错，并列出改了哪些文件：

- 框架。脚本开头的 `ALLOWED` 列出了 PR 可以改的位置：各个模块里的算子目录和模型目录，以及各个 `PLUGIN_LIST.md`。不在这个列表里的文件都算框架。在 `aklr/plugins/` 下新建的模块目录不在列表里，所以也会被列出来。
- 结果文件：算子目录或模型目录里 `results/` 下的文件。
- symlink（指向另一个文件或目录的链接）和 submodule，不管在哪个目录。一个名叫 `results` 的 symlink 可以指向别的目录，运行时就会把那个目录里的文件当成结果文件读取。

workflow 和脚本用的都是目标分支上的那一份，不用 PR 自己带的，所以 PR 不能通过修改它们来关掉提醒。它由 `pull_request_target` 触发，GitHub 只从默认分支 `main` 读取这种 workflow，所以 `refactor/main` 的内容进入 `main` 之后，它才开始运行。

在本地运行同样的检查：

```bash
git diff --raw --no-renames main...HEAD | python3 .github/scripts/check_changes.py
```

## 4 静态检查和 tests

### 4.1 静态检查（已实现）

`static-check` 运行评测的 `static_check`，检查算子的定义和 kernel 的源码有没有写错。它不运行 kernel，不需要 GPU。规则见 [../aklr/evaluation/TASK_LIST.md](../aklr/evaluation/TASK_LIST.md) 第 1.1 节。

- 每次都检查仓库里的全部算子和 kernel。
- 环境里只有 CPU 版的 torch 和 AKLR，没有 aiter、SGLang 和 vLLM。
- 算子有错时，评测的命令返回失败。kernel 有错时，命令只把结果写进文件，由 CI 读取这些文件后报错，并列出是哪些 kernel 和原因。

在本地运行：

```bash
python3 -m aklr evaluate --tasks static_check --out <目录>
```

每个 kernel 的结果在 `<目录>/<编号>.report.txt` 里。

### 4.2 tests（已实现）

tests 测框架，见 [../tests/README.md](../tests/README.md)。它在没有 GPU 的 `aklr-cpu` 上运行，镜像是 `stack.json` 的 `aiter_image`。镜像的名字由 `plan` 给出，所以它要等 `plan`。

下面的测试在 CI 里会跳过。改到它们测的代码时，要在有 GPU 的机器上自己运行：

- 需要 GPU 的测试，其中有框架怎么选择 kernel 的全部测试（`tests/core/test_runtime.py`）。
- aiter plugin 的测试。镜像自带的 aiter 不够新，而 `stack.json` 指定的 aiter 要有 GPU 才能 import。

### 4.3 benchmarks 的单测（已实现）

`benchmarks/tests/` 测 `benchmarks/` 下的配置、recipe、计划和报告。它是 `.github/workflows/ci.yaml` 里的 `benchmarks-test`，每个 PR 都运行，在 GitHub 提供的机器上运行，不需要 GPU。它安装 CPU 版的 torch 和 AKLR，供 `kernels_report` 的单测使用。

recipe 的布局由 lint 里的 `recipe-layout` 检查（`benchmarks/utils/recipes.py`）：每个 recipe 都在 `recipes/<family>/<target>/<framework>/` 下，target 是 `benchmarks/targets.yaml` 里的机器；配置里写到的 recipe 都要有，没有被任何配置写到的 recipe 文件报错。

在本地运行：

```bash
python3 -m pytest benchmarks/tests
```

## 5 评测（已实现）

评测怎么运行、报告怎么读，见 [../aklr/evaluation/README.md](../aklr/evaluation/README.md)。

### 5.1 流程

lint、`static-check`、`plan` 和 tests 都通过之后，每个 plugin 各自依次运行下面的步骤，不等其他 plugin：

```mermaid
flowchart TB
    plan["plan<br/>选出要评测的 kernel 和机器"]
    wheel["build wheel<br/>提前编译 kernel，打成 wheel"]
    subgraph cpu["cpu：没有 GPU，每个 task 一个 job"]
        static["static_check<br/>从 wheel 运行"]
    end
    subgraph gpu["gpu：每种型号一个 job，占用一整台机器"]
        direction TB
        tasks["correctness、cudagraph、torch_compile、performance<br/>从 wheel 运行"]
        waitcheck["waitcheck<br/>从源码运行"]
        tasks --> waitcheck
    end
    speed["speed<br/>合并结果，判断够不够快"]
    publish["publish<br/>写回结果文件"]
    plan --> wheel --> cpu
    cpu -->|"全部完成"| gpu
    gpu -->|"所有型号都完成"| speed
    speed -->|"所有 plugin 都结束，只在 refactor/main 上"| publish
```

| 步骤 | 页面上的名字，以 vLLM 为例 | 在哪里运行 |
|---|---|---|
| `plan` | `plan` | GitHub 的机器 |
| `build wheel` | `vllm / wheel / build wheel` | `aklr-cpu` |
| `cpu` | `vllm / static_check` | `aklr-cpu` |
| `gpu` | `vllm / GPU tasks (MI300X)`、`vllm / GPU tasks (MI355X)` | `aklr-gpu-mi300x`、`aklr-gpu-mi355x` |
| `speed` | `vllm / speed` | GitHub 的机器 |
| `publish` | `publish (vllm)` | GitHub 的机器 |

- 一种型号上没有要评测的 kernel，就没有它的 job。一个 plugin 没有要评测的 kernel，就只运行 `build wheel`；改动也不影响它的 wheel 时，例如只改了文档，`build wheel` 也不运行。
- 不需要 GPU 的 task 先运行，在 CPU 上就能发现的错误不会占用 GPU 机器。

有 job 失败时：

| | PR | 合入之后和手动运行 |
|---|---|---|
| 同一个 plugin | 其他 job 停下，后面的步骤不运行 | `build wheel` 失败时后面的不运行，其他步骤失败时后面的照常运行 |
| 其他 plugin | 也停下 | 照常运行 |

所以 PR 上的一次运行，不一定列出全部有问题的 kernel。

### 5.2 评测哪些 kernel

`plan` 只选没有结果的 kernel，和结果已经过期的 kernel。例如 PR 只改了一个 kernel，就只评测这一个。

结果过期是指：结果是在某项改动之前测出来的，不能再代表现在的情况。下面的改动会让结果过期：

| 什么变了 | 哪些 kernel 的结果过期 |
|---|---|
| kernel 的源码、`precompile` 或 workload | 这个 kernel |
| trace 文件 | 用到这个 trace 的 kernel |
| 算子的定义：`operator.py`、`reference.py`、`baseline.py`、`initializer.py` | 这个算子的全部 kernel |
| 模型目录里的文件，被上面四个文件直接或间接 import | 引用它的算子的全部 kernel |
| `aklr/core/`、`aklr/evaluation/` | 全部 kernel |
| `stack.json` 里这个 plugin 用到的镜像和 aiter 版本 | 这个 plugin 的全部 kernel |

只改注释、docstring、排版和 `.md` 文件不算。

- **PR 和合入之后**：比较改动前后的两个版本，选出这次改动让结果过期的 kernel。不看仓库里的结果文件，因为里面可能有以前就过期、还没有重新评测的结果。
- **手动运行**：没有改动可以比较，所以用结果文件里记录的哈希和现在的代码比较。结果文件里没有 `aklr/core/`、`aklr/evaluation/`、`stack.json` 和模型目录里被 import 的文件的哈希，它们的改动这时发现不了。直接指定 kernel 文件时，不管有没有过期都评测。

### 5.3 每个 plugin 的环境

| plugin | 镜像，取自 `stack.json` | aiter | 评测哪些 kernel | wheel 里有哪些 kernel |
|---|---|---|---|---|
| aiter | `aiter_image` | `stack.json` 里 `aiter` 指定的版本 | `aklr/plugins/aiter` 下的 | 同左 |
| sglang | `sglang_image` | 镜像自带的 | `aklr/plugins/sglang` 下的 | 再加上 `aklr/plugins/aiter` 下的 |
| vllm | `vllm_image` | 镜像自带的 | `aklr/plugins/vllm` 下的 | 再加上 `aklr/plugins/aiter` 下的 |

- SGLang 和 vLLM 也会用到 aiter 的 kernel，所以它们的 wheel 里有。但这些 kernel 只在 aiter 的环境里评测，在另外两个镜像里快多少，现在测不到，见第 9 节。
- 镜像里的库不满足 kernel 或算子的 `requires` 时，跳过这个 kernel，页面上会列出来。全部都跳过时，不算失败。

benchmarks 也用 `sglang_image` 和 `vllm_image`，按 target 在 `benchmarks/targets.yaml` 里的架构取。

### 5.4 build wheel

`build wheel` 提前编译 kernel，打成一个 wheel，后面的 job 安装它再评测，这样测到的就是用户安装之后运行的代码。它做的事相当于：

```bash
python3 -m aklr build --arch <架构> --kernels <目录>    # 每种架构一次
python3 -m pip wheel . --no-deps --wheel-dir <目录>
```

**编译哪些**

- wheel 包含所有架构的 kernel，不只是这次要评测的。
- 没有写 `precompile` 的 `triton` 和 `flydsl` kernel，以及镜像不满足 `requires` 的 kernel，不会提前编译。前一种在评测时当场编译。
- 有一个 kernel 编译失败，`build wheel` 就失败。所以 PR 没有标签时也运行它，编译不过的 kernel 在评测之前就能发现。

**能不能用上**

- 产物只能在库的版本相同的环境里使用。`aiter_image` 和 `sglang_image` 每种架构有一个镜像，wheel 只在第一个里编译，所以它们的库版本要相同。
- 打包之后，检查 wheel 里有没有漏掉提前编译的 kernel，漏了就失败。
- 提前编译了、评测时却没有从 wheel 里加载的 kernel，算没有通过，也不写回。
- `triton` 或 `flydsl` 的产物缺少某个版本时，运行时会当场编译这个版本，不报错。CI 发现不了这种情况。

**缓存**

- 编译的结果存在 Actions cache 里，编译过的不再编译。只有 `refactor/main` 上的运行会写入，PR 只读取。
- `stack.json` 或 `aklr/core/kernel/build.py` 改动后，缓存从空的开始。
- 评测的 job 不使用这份缓存，所以 wheel 里缺少的 kernel 不会因为缓存里有而发现不了。

这个 wheel 里没有这次评测的结果，只用来评测，不能发布。提前编译见 [../aklr/core/README.md](../aklr/core/README.md) 第 3.6 节。

### 5.5 每个 task 在哪里运行

| task | job | 运行哪里的代码 |
|---|---|---|
| `static_check` | `cpu`，单独一个 | wheel |
| `race` | 暂时不运行 | |
| `correctness`、`cudagraph`、`torch_compile`、`performance` | `gpu`，同一步里依次运行 | wheel |
| `waitcheck` | `gpu`，单独一步，结论也单独列出 | 源码 |

- `race` 暂时不在 CI 运行，写完 kernel 后在本地运行：它在 CPU 上模拟 GPU，评测 SGLang 的 71 个 kernel 用了近两个半小时，GPU 评测要等它。不运行的 task 写在 `.github/scripts/plugin_ci.py` 的 `LEFT_OUT` 里。恢复时把它从那里去掉，再加回 `cpu` 的 matrix。
- `waitcheck` 要用运行时编译出的代码，所以从源码运行：从 wheel 里加载的 kernel，它取不到指令。
- `waitcheck` 用到镜像里没有的工具 rocjitsu，先用 `.github/actions/setup-rocjitsu` 安装。漏了这一步，它会被跳过，CI 不会报错，所以不能省。编译 rocjitsu 要十几分钟，结果存在 Actions cache 里，每个镜像一份。
- `waitcheck` 没能检查某个 kernel 时，例如取不到编译出的指令，这个 kernel 不算失败，页面上会列出来。
- 一个 kernel 没有通过某个 task，同一步里后面的 task 就不再运行，但不影响其他 kernel。

### 5.6 判断和写回

`speed` 和 `publish` 先把一个 kernel 在各个 job 里的结果合并起来。缺少某个 task 的结果时，不判断它，也不写回。

- **`speed`**：kernel 在每种型号上都要正确，但只要在一种型号上够快就算通过。所以要等所有型号都评测完才判断。
- **`publish`**：由机器人把结果文件写回仓库，每个 plugin 各提一个 PR，自动合入。在某种型号上不正确或不够快的，不写回这种型号的结果，已有的也删掉。评测期间又被改动的 kernel，也不写回。

结果文件只由 `publish` 写，PR 上的评测只给出结论。它们按 GPU 型号存放，在 `results/<架构>/<型号>/` 下，运行时只读本机这种型号的结果。一种型号要用上 kernel，CI 就要在这种型号上评测。

### 5.7 怎么看结果

- `plan` 的页面：每个 plugin 在每种型号上要评测几个 kernel。具体是哪些，在 artifact `plan` 里。
- `cpu` 和 `gpu` 的页面：通过、失败和跳过的数量，失败的 kernel 和第一条原因，以及 artifact 的链接。
- artifact `<plugin>-results-<job>`：每个 kernel 的 `<编号>.report.txt` 和 `<编号>.results.json`，以及日志 `evaluate.log`。`waitcheck` 的在它的 `waitcheck/` 目录下。
- `speed` 的页面：哪些 kernel 在所有型号上都不够快，差多少。

### 5.8 怎么改

| 要做什么 | 改哪里 |
|---|---|
| 增加一个 task | 加到 `aklr/evaluation/tasks/`，再写进 `.github/workflows/reusable-plugin.yaml`：不需要 GPU 的加到 `cpu` 的 matrix，需要的加到 `gpu` 的 `--tasks`。漏了写，kernel 缺少它的结果，`speed` 会失败 |
| 给一个 task 安装工具 | 加一个 `.github/actions/setup-<工具>`，并在 `reusable-plugin.yaml` 里加一步调用它 |
| 增加一个 plugin 或一种型号 | `.github/scripts/plugin_ci.py` 的 `PLUGINS` 或 `RUNNERS` |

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

## 8 维护

### 8.1 文件

| 文件 | 内容 |
|---|---|
| `workflows/ci.yaml` | 第 1 节图里的流程 |
| `workflows/reusable-plugin.yaml` | 一个 plugin 从 `build wheel` 到 `speed` 的步骤，`ci.yaml` 对每个 plugin 调用一次。单独一个文件，是因为 `needs` 只能等一个 matrix 的全部 job，写在一起，plugin 之间就要互相等 |
| `workflows/reusable-build-wheel.yaml` | 构建 wheel。单独一个文件，是为了以后的端到端和发布也能调用 |
| `workflows/change-check.yaml` | 改动检查 |
| `actions/setup-torch-cpu` | 在 GitHub 的机器上安装 Python 和 CPU 版的 torch |
| `actions/setup-aiter` | 安装 `stack.json` 指定的 aiter |
| `actions/setup-rocjitsu` | 安装 `race` 和 `waitcheck` 用的工具 |
| `scripts/plugin_ci.py` | 评测前后的逻辑：选 kernel、汇总、判断快慢、写回 |
| `scripts/check_changes.py` | 改动检查的逻辑 |

它们都在 `.github/` 下。

### 8.2 机器

- `aklr-cpu` 是 SaFE 上 `global-cpu` 里的 30 个 runner，每个 8 核、32 GB 内存、70 GB 磁盘。它们上面的 job 都要在容器里运行：容器里是 root，留下的文件只有 root 能删除，不在容器里的 job 清理不掉。
- 一个 GPU job 占用一整台机器，机器不够时排队。开始时发现有人在用 GPU，job 就失败，之后重新运行即可。
- `publish` 用到机器人的私钥，不能放到 `aklr-cpu` 上，因为那里也运行 PR 的代码。

### 8.3 依赖

- 在镜像里安装 AKLR 时加上 `--no-deps`，不改动镜像里的库。tests 例外，它要装上 pytest 等依赖。
- flydsl 也例外：镜像自带的不满足 `pyproject.toml` 的要求时（SGLang 1.0.0 的是 0.4.2），评测之前用 `scripts/install_flydsl.sh` 装上 0.5.1，即 `stack.json` 的 aiter 固定的版本；满足时保留镜像的（vLLM 0.35.0 的是 0.5.3）。不换掉，评测会跳过要新版本的 kernel。benchmarks 的 `scripts/install_aklr.sh` 也这样装。
- 升级 `stack.json` 里的 aiter 时，要在安装日志里确认镜像的 Triton 没有被换掉。保留它靠的是 aiter 的 `AITER_USE_SYSTEM_TRITON`，CI 不检查。
- 用到的 action 都写明 commit，不写 `v4` 这样的 tag，因为 tag 可以被改到别的代码上。Dependabot 每月提一个 PR 来升级，配置是 `.github/dependabot.yml`，GitHub 只读默认分支上的这个文件。
- GitHub 更推荐用 lockfile 锁定 action，并用 `$/` 引用本仓库的 action。现在没有用：actionlint 还不认识 `$/`，CI 自己的 runner 支不支持也没有验证过。

### 8.4 必过检查和标签

要设置合入的必过检查时，用 `result`，其他检查的名字随评测的内容变化。

给 PR 打上 `ci:eval` 以外的标签，也会触发一次运行，其中的检查都跳过。它的汇总叫 `result (label)`，不会盖掉之前的 `result`。

### 8.5 来自 fork 的 PR

它们只运行 lint、静态检查和改动检查，不在 CI 自己的机器上运行。但这个条件写在 workflow 里，fork 的 PR 可以改掉它。真正拦住它的是仓库设置：外部贡献者的 PR 要有人批准才运行 CI。批准之前，先看它有没有改 `.github/`，以及 CI 会运行的代码。

## 9 还没有定的

- 标签 `ci:e2e` 的名字。
- PR 打了 `ci:e2e` 时运行什么。
- `aklr/plugins/aiter` 下的 kernel 要不要在 SGLang 和 vLLM 的镜像里也评测。要评测的话，会有三份结果，怎么存，运行时用哪一份。
- tests 只在一个镜像里运行时，vLLM plugin 的测试会因为没有安装 vLLM 而被跳过。这部分测试在哪里运行，还没有定。
- 哪些检查必须通过才能合入。
- 来自 fork 的 PR 怎样才能使用 CI 的 GPU 机器。现在不评测它们。不能让外部的 PR 不经批准就在这些机器上运行代码。
- 发布用的 wheel 怎么构建：每种镜像的库版本不同，提前编译的产物不能共用。
- 巡检检查什么、清理什么。
