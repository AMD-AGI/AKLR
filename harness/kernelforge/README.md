# KernelForge

KernelForge 让 agent 反复修改一个 kernel，使它更快。每一轮 agent 提出一个改动，KernelForge 检查结果是否正确，再计时，更快就保留，否则撤销。

它是独立的工具：不 import `aklr`，`aklr/` 也不 import 它。它不知道 AKLR 的算子和 kernel 文件，也不会把结果写进 `aklr/plugins/`。

## 1 安装

需要 Python 3.10 或更新的版本。在仓库的根目录运行：

```bash
python3 -m pip install -e harness/kernelforge
```

它的依赖只写在自己的 `pyproject.toml` 里，不加进 AKLR 的依赖。`driver.py` 用到的库，例如 torch 和 Triton，要自己准备。agent 用 Claude 或 Codex，要先在这台机器上登录。

## 2 准备任务

一个任务是一个单独的 git 仓库，由使用者自己准备：

| 文件 | 内容 |
|---|---|
| `kernel.py` | 要优化的 kernel。拆成几个文件时，用 `--source-files` 列出来 |
| `driver.py` | 检查和计时，格式见下面 |
| `program.md` | 给 agent 的任务说明 |
| `.gitignore` | 至少写上 `forge_experiments/`、`.stop` 和 `__pycache__/` |

开始之前全部 commit，有没提交的改动时 KernelForge 不运行。agent 只能改 kernel 的文件，改了其他文件会被还原。

`driver.py` 的输出：

| 怎么运行 | 输出 |
|---|---|
| `python driver.py` | 检查全部 workload。都正确时输出一行 `allclose: True`，否则输出 `allclose: False`。可以再用 `aklr_findings: <原因>` 说明哪里错了，agent 会看到 |
| `python driver.py --bench-mode --warmup <次数> --iters <次数>` | 每个 workload 输出一行 `case_ms: <名字> <毫秒>`。末尾加上 `unscored` 的 workload 不计分 |
| `python driver.py --profile-run` | 运行一次 kernel，不计时，用来 profile |

得分是每个 workload 的“基准时间 ÷ 现在的时间”的平均值。基准默认是开始时的 kernel，也可以用 `--baseline-json` 给出。

**KernelForge 只相信 `driver.py`。** 它检查得不严，写错的 kernel 也会被保留。

## 3 运行

```bash
python3 -m kernelforge.cli forge-loop \
    --workspace <任务目录> --kernel <任务目录>/kernel.py --driver <任务目录>/driver.py \
    --program-md-file <任务目录>/program.md \
    --kernel-backend triton --gpu-target gfx950 --gpu 0 \
    --paired-keep --max-hours 2 --model <模型>
```

| 参数 | 作用 |
|---|---|
| `--kernel-backend` | `flydsl`、`triton`、`gluon` 或 `tlx`，默认是 `flydsl` |
| `--model` | `claude-` 开头的用 Claude，其他的用 Codex |
| `--paired-keep` | 每次都和当前最好的 kernel 成对计时，受机器波动的影响更小 |
| `--skill-dir` | 给 agent 的知识，是有 `SKILL.md` 的目录。可以用 [kernel-optimization-book](../knowledge/kernel-optimization-book/SKILL.md) |
| `--max-hours`、`--max-rounds` | 什么时候停。默认 1 小时，不限轮数 |

- 停止：在任务目录里新建文件 `.stop`。
- 继续：先删掉 `.stop`，再运行 `forge-loop --workspace <任务目录> --resume`，不要再给 kernel、driver 和任务说明。
- 结果：最好的 kernel 在任务目录的 git 分支 `forge-optimize` 上，记录在 `forge_experiments/` 里。

其他命令，参数见各自的 `--help`：

| 命令 | 作用 |
|---|---|
| `forge-say` | 运行时给 agent 留言 |
| `forge-ablate` | 结束后，测每一个保留的改动各有多少作用 |
| `forge-finalize` | 结束后，review 全部改动，再检查和计时，合成一个 commit |
| `forge-distill` | 结束后，把学到的内容写成对一个 skill 的 patch，由人 review |

`--kernel-backend tlx` 时，KernelForge 还会检查源码：`kernel.py` 里的 `run` 要启动用了 TLX 的 kernel，不能调用 torch 或 aiter 现成的计算。没有通过的改动不会保留。

## 4 用到 AKLR 里

KernelForge 的结论不能代替 AKLR 的评测。写好的 kernel 要进入 AKLR 时，自己做成 kernel 文件，再运行 `python3 -m aklr evaluate`。规则见 [docs/rules.md](../../docs/rules.md)。

## 5 代码和测试

| 目录 | 内容 |
|---|---|
| `cli.py`、`utils/` | 第 3 节的命令：计时、保留或撤销、停止和继续 |
| `kernel_agents/` | 它们使用的引擎：调用 agent、检查、profile。也有自己的命令 `kernel-agents` |
| `tests/` | 测试，只需要 CPU |

```bash
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -e "harness/kernelforge[dev]"
python3 -m pytest harness/kernelforge/tests -c harness/kernelforge/pyproject.toml
```

CI 不运行这些测试。改了 KernelForge 的代码，提交前要在本地运行，并在 PR 里写明结果。

代码从 `origin/main` 原样搬来，保留了原来的写法，方便与来源比较。所以 ruff 的 lint 和格式化，以及 `# noqa` 要写原因的检查都不检查它，其他 pre-commit 检查照常运行。
