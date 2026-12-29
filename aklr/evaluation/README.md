# AKLR 的 Evaluation

Evaluation 做两件事：

- 检查算子的定义有没有写错。有错才报告。
- 评测 kernel：计算结果是否正确，比引擎自己的实现快多少。每个 kernel 输出一份报告和一个结果文件。

引擎是指 aiter、SGLang 和 vLLM。

评测由若干个 task 组成，每个 task 是一项检查，例如检查正确性、测量速度。Evaluation 只负责运行 task，如实给出每个 task 的结果。一个 kernel 能不能被运行时使用，由 core 根据这些结果判断，规则在 `aklr/core/kernel/result.py` 的 `qualified`。

| 文件或目录 | 内容 |
|---|---|
| `runner.py` | 评测的流程：检查哪些算子，评测哪些 kernel，按什么顺序，每个 kernel 依次经过各个 task |
| `processes.py` | 管理评测用的进程：每张 GPU 一个进程，多卡算子用一组进程，以及进程超时的处理 |
| `emulator.py` | 用 `rocjitsu` 在 CPU 上模拟一块 GPU，在里面运行 kernel。`waitcheck` 和 `race` 用它 |
| `tasks/` | 各个 task |
| `report.py` | 生成报告，写出结果文件 |

文中用到的几个名词：

- Reference：算子的参考实现，给出正确的结果。
- Baseline：引擎自己的实现，测速时用来对比。
- workload：kernel 声明自己支持的一类输入，包括各个维度的大小或范围、数据类型。

## 1 使用

评测一个 kernel，需要 GPU：

```bash
python3 -m aklr evaluate \
    --kernels aklr/plugins/aiter/ops/gemm_op_a8w8/impls/gfx942/32f29bb3.json \
    --repeats 3 \
    --out /tmp/aklr_eval
```

kernel 评测完，打印它的报告，每条 workload 一行：

```
kernel 32f29bb3 on gfx942 (MI300X), seed 0, repeats 3
m=1  n=6144  k=2048  n_blocks=48  k_blocks=16  static_check pass  correctness pass  cudagraph pass  torch_compile pass  waitcheck pass  race pass  performance measured  1.52x  qualified
m=2  n=6144  k=2048  n_blocks=48  k_blocks=16  static_check pass  correctness pass  cudagraph pass  torch_compile pass  waitcheck pass  race pass  performance measured  1.51x  qualified
...
```

只做静态检查，不运行 kernel，不需要 GPU：

```bash
python3 -m aklr evaluate --tasks static_check \
    --kernels aklr/plugins/sglang/layers/activation \
    --out /tmp/aklr_eval
```

算子写错时，写明是哪个文件、哪里不对，命令返回 1。例如判据里多写了一个 `nothing`：

```
<仓库>/aklr/plugins/sglang/layers/activation/operator.py: static_check FAIL
    sglang.silu_and_mul@1: criteria compare ['nothing', 'out'], the mutable tensors are ['out']
```

参数：

| 参数 | 含义 | 默认值 |
|---|---|---|
| `--kernels` | 要评测的 kernel 文件或目录，可以给多个。给目录时，评测它下面所有的 `impls/<架构>/*.json`，`static_check` 还检查它下面所有的算子，没有 kernel 的也检查 | `aklr/plugins` 下所有适用于本机 GPU 架构的 kernel。只运行不需要 GPU 的 task 时是所有架构的 kernel |
| `--tasks` | 要运行的 task，用逗号分隔，按给出的顺序运行 | 全部 7 个 |
| `--devices` | 使用哪几张 GPU，例如 `4,5,6,7` | 全部 |
| `--seed` | 随机种子 | `0` |
| `--repeats` | 使用几个种子。每个种子为每条 workload 生成至少一组输入 | `1` |
| `--fail-fast` | 有一个 kernel 没有通过时，不再评测还没有开始的 kernel，退出码不因此改变 | 不加，评测全部 kernel |
| `--out` | 报告和结果文件写入的目录 | 必填 |

kernel 文件必须放在算子目录的 `impls/<架构>/` 下，目录名里的架构要与文件里写的一致。算子目录是 `operator.py` 所在的目录。

## 2 Task

一个 kernel 依次经过 7 个 task：`static_check`、`correctness`、`cudagraph`、`torch_compile`、`waitcheck`、`race`、`performance`。

前 6 个给出通过或不通过，`performance` 只给出耗时。`static_check`、`waitcheck` 和 `race` 不需要 GPU。

每个 task 检查什么，以及计划中的 task，见 [TASK_LIST.md](TASK_LIST.md)。

## 3 评测的过程

1. `--tasks` 里有 `static_check` 时，先检查算子。一个 `operator.py` 里的算子有错，或者这个文件加载不了，就跳过它的 kernel，其他的照常评测。最后命令返回 1。
2. 读入全部 kernel 文件。有 kernel 文件写得不对，或者有两个 kernel 的编号相同，直接报错退出，不评测任何 kernel。在一次评测里编号不能重复，即使这两个 kernel 属于不同的算子或不同的 GPU 架构。
3. 跳过本机无法评测的 kernel，并打印原因。有两种情况：kernel 的架构与本机 GPU 不同；kernel 或算子声明的 `requires` 本机不满足。所有 kernel 都被跳过时，报错退出。只运行不需要 GPU 的 task 时不跳过任何 kernel。
4. 检查剩下的 kernel。下面任何一项有问题，直接报错退出，不评测任何 kernel：
   - 算子的 Reference 比较的张量，与算子定义里会被写入的张量不一致。会被写入的张量是指所有输出，以及被原地修改的输入。
   - kernel 的 workload 引用的 trace 文件不存在。
   - 多卡算子的 kernel 需要的 GPU 数量超过 `--devices` 给出的数量。
5. 单卡算子的 kernel 并行评测，每张 GPU 同时评测一个 kernel。
6. 多卡算子（`DistOperator`）的 kernel 排在单卡之后，一次评测一个：
   - 一条 workload 的 `ranks` 是它需要的 GPU 数量。评测在 `--devices` 的前 `ranks` 张 GPU 上各启动一个进程，这些进程组成一个 torch.distributed 进程组，其中每个进程称为一个 rank。
   - 每个进程开始时调用 Reference 和 Baseline 的 `setup()`，全部 task 通过后调用 `teardown()`。
   - 所有 rank 都通过，这条 workload 才算通过。耗时取最慢的 rank。
7. 每个 kernel 按顺序经过各个 task。`static_check` 在主进程里运行，`waitcheck` 和 `race` 在模拟 GPU 的进程里运行，其余 task 在一个新的进程里运行，每个 kernel 一个进程。
8. 一个 kernel 在某个 task 上只要有一条 workload 没通过，就不再运行后面的 task。
9. 一个 kernel 在一个 task 上最多运行 30 分钟。进程报错、意外退出或超时，在这个进程里评测的 workload 在这个 task 上都记为不通过，原因写进报告。`waitcheck` 和 `race` 不同：最多运行 5 分钟，报错或超时不算不通过，见 [TASK_LIST.md](TASK_LIST.md) 第 1.5、1.6 节。
10. 报告和结果文件不等全部 kernel 结束才写：kernel 按顺序评测完一个，就写出一个。

## 4 输出

每个 kernel 在 `--out` 目录下有两个文件，文件名里的编号与 kernel 文件相同：

| 文件 | 内容 |
|---|---|
| `<编号>.report.txt` | 报告，同时打印到终端 |
| `<编号>.results.json` | 结果文件 |

### 4.1 报告

第一行是 kernel 的编号、架构、GPU 型号、种子和 `--repeats`。之后每条 workload 一行，从左到右依次是：

- workload 的各个维度，例如 `m=1`、`m=17..32`（范围）。如果这个 kernel 的各条 workload 在某个输入上不同，例如数据类型，这个输入也显示在这里。
- 每个 task 的结论：`pass`、`FAIL`，`performance` 是 `measured` 或 `not measured`，它运行时报错则是 `FAIL`。`waitcheck` 和 `race` 没能检查时也是 `not measured`。没有运行的 task 不显示。
- 加速比，例如 `1.52x`。没有测出耗时时不显示。
- `qualified` 或 `not qualified`：这个 kernel 在这条 workload 上能不能被运行时使用。这一列是按 core 的规则算出来的，不是 evaluation 判定的。

例如下面这个 kernel 在第一条 workload 上不够快，不是 `qualified`；在后面的 workload 上是：

```
kernel 86f75258 on gfx942 (MI300X), seed 0, repeats 3
m=1  n=3072  static_check pass  correctness pass  cudagraph pass  torch_compile pass  waitcheck pass  race pass  performance measured  1.01x  not qualified
m=2  n=3072  static_check pass  correctness pass  cudagraph pass  torch_compile pass  waitcheck pass  race pass  performance measured  1.46x  qualified
...
```

task 没通过时，原因写在这条 workload 的下方。Baseline 的结果不对或运行报错时，下方还会多一行 `CHECK`。例如下面这条 workload，kernel 是对的，Baseline 的结果与 Reference 不一致：

```
m=1  n=3072  k=6144  n_blocks=24  k_blocks=48  static_check pass  correctness pass  cudagraph pass  torch_compile pass  waitcheck pass  race pass  performance measured  1.35x  qualified
    correctness: group 0: the baseline's out: 98 against ToleranceCriterion(atol=0.01, rtol=0.01); ...
    correctness: CHECK: the baseline is wrong or raised, to be looked into
```

### 4.2 结果文件

结果文件记录：

- kernel 的编号、架构、GPU 型号、种子和 `--repeats`。
- 这份结果依赖的代码的哈希，在 `hashes` 里，用来判断测出结果之后哪些代码改动过：
  - `kernel`：kernel 的源码。
  - `operator`、`reference`、`baseline`、`initializer`：算子和它的三个部分，各是这个类所在的整个文件的代码的哈希。同一个文件里别的类改动后，哈希也会变。只改注释、docstring 和排版时不变。
  - `traces`：它用到的每个 trace 文件。
- 每条 workload 上每个 task 的结果：是否通过、测量值、没通过的原因。

运行时读取的是算子目录下 `results/<架构>/<型号>/` 里的结果文件，不是 `--out` 目录下的这一份。型号是测出这份结果的 GPU 的型号，运行时只读本机这种型号的结果，见 [../core/README.md](../core/README.md) 第 4 节。`results/` 下的文件只能由 CI 写入。

运行时只检查 kernel 源码的哈希：源码改动后，哈希不再匹配，运行时不再使用原来的结果，需要重新评测。trace 文件或算子的定义改动后，运行时不检查它们的哈希，仍然使用原来的结果，需要重新评测用到它们的 kernel。
