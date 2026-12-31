# AKLR 的 KernelForge

KernelForge 让 agent 反复修改一个 kernel，使它更快。每一轮，agent 提出一个改动，KernelForge 先检查结果是否正确，再测速。更快就保留，否则撤销。

KernelForge 是独立的工具，不依赖 `aklr/`，`aklr/` 也不依赖它。

| 文件或目录 | 内容 |
|---|---|
| `cli.py` | 命令行的入口 |
| `utils/` | 各个命令的实现：运行一次优化、测速和计分、选择 GPU、结束后的整理 |
| `kernel_agents/` | 引擎：调用 agent、检查和测速、profile、记录每一轮。它也有自己的命令 `kernel-agents` |
| `tests/` | KernelForge 的测试 |
| `pyproject.toml` | KernelForge 自己的安装配置和依赖 |

文中用到的几个名词：

- 任务：一个 git 仓库，里面有要优化的 kernel，以及检查和测速它的程序。
- workload：测速用的一组输入。
- 基准：计分时用来对比的耗时，默认是开始时的 kernel 的耗时。

## 1 安装

需要 Python 3.10 及以上。从仓库的根目录运行：

```bash
python3 -m pip install -e harness/kernelforge
```

任务用到的库，例如 torch 和 Triton，要另外安装。agent 是 Claude 或 Codex，要先在本机登录。

## 2 准备任务

任务目录里有这些文件：

| 文件 | 内容 |
|---|---|
| `kernel.py` | 要优化的 kernel |
| `driver.py` | 检查和测速的程序 |
| `program.md` | 给 agent 的任务说明 |
| `.gitignore` | 至少包含 `forge_experiments/`、`.stop` 和 `__pycache__/` |

KernelForge 用下面几种方式运行 `driver.py`，读取它的输出：

| 命令 | 做什么 | 输出 |
|---|---|---|
| `python driver.py` | 检查全部 workload 的结果 | `allclose: True` 或 `allclose: False`。不正确时，可以再输出 `aklr_findings: <原因>`，agent 会看到 |
| `python driver.py --bench-mode --warmup <次数> --iters <次数>` | 测速 | 每个 workload 一行 `case_ms: <名字> <毫秒>`。行尾加上 `unscored` 的不计分 |
| `python driver.py --profile-run` | 运行一次 kernel，供 profile 使用 | 不读取 |

得分是各个 workload 的“基准 ÷ 现在的耗时”的平均值。

## 3 使用

优化一个 kernel，需要 GPU：

```bash
python3 -m kernelforge.cli forge-loop \
    --workspace /tmp/my_task \
    --kernel /tmp/my_task/kernel.py \
    --driver /tmp/my_task/driver.py \
    --program-md-file /tmp/my_task/program.md \
    --kernel-backend triton \
    --gpu-target gfx950 \
    --gpu 0 \
    --paired-keep \
    --max-hours 2
```

参数：

| 参数 | 含义 | 默认值 |
|---|---|---|
| `--workspace` | 任务目录 | 必填 |
| `--kernel`、`--driver` | kernel 和 `driver.py` 的路径 | 新开始时必填 |
| `--program-md-file` | 任务说明的路径 | 无 |
| `--source-files` | kernel 由几个文件组成时，列出这些文件，用逗号分隔 | 只有 `--kernel` |
| `--kernel-backend` | kernel 用什么写：`flydsl`、`triton`、`gluon` 或 `tlx` | `flydsl` |
| `--gpu-target` | GPU 的架构 | 环境变量 `GPU_TARGET`，没有设置时是 `gfx950` |
| `--gpu` | 使用哪张 GPU | 环境变量 `HIP_VISIBLE_DEVICES` |
| `--model` | agent 的模型。名字以 `claude` 开头时使用 Claude，其他的使用 Codex | Claude |
| `--paired-keep` | 测速时与当前最快的 kernel 成对运行，减少机器波动的影响 | 关闭 |
| `--baseline-json` | 基准的文件 | 开始时的 kernel |
| `--skill-dir` | 给 agent 的知识，是有 `SKILL.md` 的目录，可以给多个。例如 [kernel-optimization-book](../knowledge/kernel-optimization-book/SKILL.md) | 无 |
| `--max-hours` | 运行几小时后停止 | `1` |
| `--max-rounds` | 运行几轮后停止 | 不限 |
| `--resume` | 继续上一次的优化。不能同时给 `--kernel`、`--driver` 和 `--program-md-file` | 关闭 |

其他参数见 `forge-loop --help`。

要提前停止，在任务目录里新建文件 `.stop`。用 `--resume` 继续之前，先删掉它。

其他命令：

| 命令 | 什么时候用 | 做什么 |
|---|---|---|
| `forge-say` | 运行时 | 给 agent 留言 |
| `forge-ablate` | 结束后 | 测出每个保留的改动各有多少作用 |
| `forge-finalize` | 结束后 | review 全部改动，重新检查和测速，合成一个 commit |
| `forge-distill` | 结束后 | 把学到的内容写成对一个 skill 的 patch，不直接修改 skill |

## 4 输出

| 位置 | 内容 |
|---|---|
| 任务目录的 git 分支 `forge-optimize` | 最快的 kernel |
| 任务目录的 `forge_experiments/` | 每一轮的记录。`dashboard.html` 是汇总的页面 |

## 5 规则

1. 开始之前，任务目录里的改动要全部 commit，否则 KernelForge 报错退出。
2. agent 只能修改 kernel 的文件。修改了其他文件，KernelForge 会还原。
3. `driver.py` 要检查得足够严格。KernelForge 只根据它的输出判断对错，它漏掉的错误，KernelForge 发现不了。
4. `--kernel-backend tlx` 时，`kernel.py` 的入口是 `run`。它要启动用 TLX 写的 kernel，不能调用 torch 或 aiter 现成的计算。不满足的改动不保留。
5. KernelForge 的结果不能代替 AKLR 的评测。要把 kernel 加入 AKLR，按 [../../docs/rules.md](../../docs/rules.md) 写成 kernel 文件，再用 `python3 -m aklr evaluate` 评测。

## 6 测试

只需要 CPU。CI 不运行这些测试，修改 KernelForge 后，提交前要在本地运行：

```bash
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -e "harness/kernelforge[dev]"
python3 -m pytest harness/kernelforge/tests -c harness/kernelforge/pyproject.toml
```
