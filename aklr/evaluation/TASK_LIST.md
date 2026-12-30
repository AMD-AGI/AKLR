# Evaluation 的 task 清单

这份清单可以随时增删。怎么运行评测、报告怎么读，见 [README.md](README.md)。

## 1 已有的 task

按运行的顺序排列：

| task | 检查什么 | 需要 GPU | 给出的结果 |
|---|---|---|---|
| `static_check` | 算子的定义和 kernel 的源码有没有写错。不运行 kernel | 否 | 通过或不通过 |
| `correctness` | kernel 的计算结果与 Reference 一致 | 是 | 通过或不通过 |
| `cudagraph` | kernel 能被录进 CUDA graph，重放的结果正确 | 是 | 通过或不通过 |
| `torch_compile` | kernel 被 torch.compile 编译过的代码调用时，结果正确 | 是 | 通过或不通过 |
| `waitcheck` | kernel 编译出的指令没有缺少等待 | 否 | 通过或不通过 |
| `race` | kernel 的线程读写共用的内存时没有冲突 | 否 | 通过或不通过 |
| `performance` | kernel 和 Baseline 各自的耗时 | 是 | 耗时，不判定通过与否 |

### 1.1 static_check

每条规则是 `tasks/static_check/` 里的一个类，类的 docstring 写明规则的内容。类有两种：

- 检查算子的，继承 `OperatorCheck`，写在 `operator_*.py` 里。
- 检查 kernel 源码的，继承 `KernelCheck`，写在 `kernel_*.py` 里。

例如：

```python
class ImportsNoEngine(KernelCheck):
    """The sources import neither AKLR nor an engine."""

    def check(self, kernel: Kernel, operator: type[Operator]) -> Iterator[str]:
        ...  # 每发现一处问题，yield 一行说明：文件:行号: 哪里不对
```

要加一条规则，在这些文件里加一个类就行，不用在别处登记。再到 `tests/evaluation/` 里加一个测试：写一段违反这条规则的代码，确认会报错。

算子要满足下面的规则。有一条不满足，这个 `operator.py` 里所有算子的 kernel 都不评测：

- `operator.py` 能加载。
- 算子的名字不重复。
- Baseline 和 Reference 的 `run`，参数和算子的输入相同。Initializer 的 `generate` 接收 workload 和随机种子两个参数。
- 必须传的输入，写在可以不传的输入前面。
- 标了 `mutable` 的张量都有判据，每种允许的数据类型都要有。没有标的不写判据。
- 调用 `dispatcher` 返回的函数时，必须传的输入都传了。
- `workloads/` 里的每条 workload 都是这个目录里的算子的，写的大小、数据类型和取值都是算子允许的。

kernel 的源码违反下面任何一条，就不通过。

Python 源码：

1. 源码能被解析。
2. 入口是文件顶层的一个函数，参数的名字和顺序与算子的输入一致。`asm` 的 kernel 在这些参数之后还有一个只能按名字传的 `launch`。
3. 不 import `aklr`、`aiter`、`sglang`、`vllm`。
4. 不影响整个进程：
   - 不使用 `global` 和 `nonlocal`。
   - 不修改 torch 的全局设置和随机种子，例如 `torch.set_*`、`torch.manual_seed`。
   - 不调用 `torch.save`、`torch.load`、`open`、`print`、`input`、`breakpoint`、`exit`、`quit`。
   - 不调用 `eval`、`exec`、`compile`、`__import__`、`globals`、`vars` 和 `importlib` 里的函数。

HIP 源码：

5. 只在入口所在的文件里注册一次算子，写法是 `TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m)`。另外：
   - 不调用等待 GPU、申请显存、切换设备或创建 stream 的函数，例如 `hipDeviceSynchronize`、`hipMalloc`、`hipSetDevice`。
   - 不影响整个进程，例如不调用 `getenv`、`fopen`、`printf`、`exit`。
   - 不在两次调用之间保存变量，例如不使用 `thread_local`，`static` 的变量必须是常量。

汇编源码，也就是 `asm` 的 kernel 的 `.s` 文件：

6. 每个文件用 `.amdgcn_target` 写明 GPU 架构，并且与 kernel 的 `arch` 一致。
7. 不读取别的文件：不使用 `.incbin` 和 `.include`。
8. 代码写成指令，不写成数据：不使用 `.byte`、`.long`、`.quad`、`.ascii`、`.fill` 这一类写入数据的指示。这样 kernel 文件里放的是能读的汇编，而不是换了写法的二进制。

   例外只有一条指令：`v_mfma_scale_f32_16x16x128_f8f6f4`。ROCm 的汇编器写不出它的全部内容，所以它可以写成 `.long`，并在同一行的注释里写出这条指令。`static_check` 会核对这几个数字确实是这条指令的编码。

### 1.2 correctness

在每组输入上运行 kernel 和 Reference，由 Reference 判定 kernel 的结果是否正确。

下面的情况不通过：

- kernel 的结果与 Reference 不一致。
- kernel 运行时报错。
- kernel 的入口函数与算子的定义不一致：参数的名字、顺序，或者可以不传的参数的默认值。
- kernel 返回的形式与 Baseline 不一样，例如 Baseline 返回两个值，kernel 只返回一个。引擎按两个值来取，就会出错。

这个 task 也会运行 Baseline，并用同样的方法判定它的结果。Baseline 的结果不对或运行报错时，结果里会记下来，报告里标出 `CHECK`，需要有人去查原因。这不影响这个 task 对 kernel 的判定。

### 1.3 cudagraph

SGLang 和 vLLM 在 decode 时把一步推理录成 CUDA graph，之后只重放。这个 task 按同样的方式使用 kernel：

1. 用一组输入正常调用 kernel 一次。
2. 把一次调用录成 CUDA graph。
3. 重放两次：一次用这组输入的值，一次用另一组形状和类型相同的输入的值。每次重放的结果都由 Reference 判定。

下面的情况不通过：

- kernel 不能被录进 CUDA graph。
- kernel 的结果依赖录制时读到的某个值，换一组输入后结果就不对。例如录制时把张量里的值读回 Python，再根据它做判断。
- kernel 没有把结果写进录制时用的那些张量。重放只更新这些张量，写到别处的结果，SGLang 和 vLLM 读不到。
- 一个输出同时也是输入时，kernel 返回的不是传入的那个张量本身。

### 1.4 torch_compile

vLLM 会用 torch.compile 编译模型的代码。这个 task 按运行时的做法，把 kernel 的函数包装成 torch 自定义算子，再编译一个调用它的函数，在每组输入上运行，结果由 Reference 判定。

下面的情况不通过：

- kernel 输出的形状或类型，与算子声明的不一致。
- 被编译过的代码调用时，kernel 的结果不正确，或者编译报错。

有些算子，运行时不会为它包装自定义算子。这类算子的 kernel 在这个 task 上直接通过，报告里会注明没有检查。

### 1.5 waitcheck

检查 kernel 编译出的指令，不运行它们，不需要 GPU。有提前编译的产物时检查产物，没有时按提前编译的方式当场编译，所以 `triton` 和 `flydsl` 的 kernel 要写 `precompile`，见 [../core/README.md](../core/README.md) 第 3.4.1 节。工具是 ROCm 的 `rj_waitcheck`，先安装：

```bash
bash scripts/install_rocjitsu.sh ~/.aklr-tools
export PATH=~/.aklr-tools/bin:$PATH
```

下面的情况不通过：

- 用到读取的数据之前，没有等它读完。
- 写了线程共用的内存（LDS），没有等它写完就越过屏障 `s_barrier`。

没有安装工具，kernel 不能提前编译，或者取不到编译出的指令时，不判定通过与否，报告里写明原因。

### 1.6 race

用 ROCm 的 `rocjitsu` 在 CPU 上模拟一块 GPU，在里面用测试输入运行 kernel。工具与 `waitcheck` 的一起安装。

下面的情况不通过：

- 一个线程写 LDS，另一个线程读同一个位置，两者之间没有屏障或等待来确定先后。即使写入的值与原来相同，也不通过。

下面的情况没有查完，不判定通过与否，报告里写明原因。但在这之前已经查出冲突的，仍然算不通过：

- 没有安装工具。
- kernel 在模拟的 GPU 上报错。
- 5 分钟没有跑完。

冲突出在 kernel 调用的库里，而不是 kernel 自己的代码里时，kernel 通过，报告里会注明。

CI 暂时不运行这个 task，写完 kernel 后在本地运行。

两个线程写同一个位置，以及测试输入没有执行到的代码，它查不出来。

### 1.7 performance

在每组输入上，把 kernel 和 Baseline 交替各测 3 次，各取中位数。一条 workload 有多组输入时，取各组的几何平均。

结果是两个数：`kernel_ms` 和 `baseline_ms`。这个 task 只测量，不判定通过与否。只有 kernel 在计时的过程中报错时，它才记为不通过。

Baseline 运行报错时，这条 workload 没有测量值，报告里写明原因。

## 2 计划中的 task

| task | 检查什么 | 为什么需要 |
|---|---|---|
| deterministic | 同样的输入运行两次，结果相同 | 现在 `correctness` 在每组输入上只运行一次 kernel，偶尔出错的 kernel 可能正好通过 |
| memory_safety | kernel 只写它该写的输出：不越界，不修改不该修改的输入 | 现在只比较算子会写入的张量。kernel 改了别的输入或写到了别处，查不出来 |
| stress | GPU 上同时有别的任务时，kernel 的结果仍然正确，不会卡住 | 现在评测时 kernel 独占 GPU。main 分支上遇到过：独占时通过的 kernel，在 GPU 繁忙时算出 NaN 或者卡住 |
| kernel 质量 | kernel 源码的质量。怎么评估还没有确定 | kernel 的源码没有人逐行审读，所以它的质量需要由工具来评估 |
