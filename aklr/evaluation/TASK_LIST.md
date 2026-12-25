# Evaluation 的 task 清单

这份清单可以随时增删。怎么运行评测、报告怎么读，见 [README.md](README.md)。

## 1 已有的 task

按运行的顺序排列：

| task | 检查什么 | 需要 GPU | 给出的结果 |
|---|---|---|---|
| `static_check` | 不运行 kernel，只检查源码 | 否 | 通过或不通过 |
| `correctness` | kernel 的计算结果与 Reference 一致 | 是 | 通过或不通过 |
| `cudagraph` | kernel 能被录进 CUDA graph，重放的结果正确 | 是 | 通过或不通过 |
| `torch_compile` | kernel 被 torch.compile 编译过的代码调用时，结果正确 | 是 | 通过或不通过 |
| `performance` | kernel 和 Baseline 各自的耗时 | 是 | 耗时，不判定通过与否 |

### 1.1 static_check

kernel 的源码违反下面任何一条，就不通过。

Python 源码：

1. 源码能被解析。
2. 入口是文件顶层的一个函数，参数的名字和顺序与算子的输入一致。`asm` 的 kernel 在这些参数之后还有一个只能按名字传的 `launch`。
3. 不 import `aklr`、`aiter`、`sglang`、`vllm`。
4. 不影响整个进程：
   - 不使用 `global` 和 `nonlocal`。
   - 不修改 torch 的全局设置和随机种子，例如 `torch.set_*`、`torch.manual_seed`。
   - 不调用 `torch.save`、`torch.load`、`open`、`print`、`input`、`breakpoint`、`exit`、`quit`。

单卡算子的 `triton` 和 `flydsl` kernel 还要满足下面几条。提前编译时，AKLR 在没有 GPU 的机器上用 CPU 张量调用入口，只编译，不启动：

- 只 import `torch`、`triton`、`flydsl`、`numpy`，以及标准库里只做计算的模块，例如 `functools`、`math`、`dataclasses`；完整的名单是 `static_check.py` 的 `DSL_IMPORTED`。不能 import 的有 `os`、`sys`、`ctypes`、`subprocess`、`importlib`、`amdsmi` 等。不写 `from ... import *`。
- 只在确认有 GPU 的分支里使用 GPU。条件写成 `a.is_cuda` 或 `device.type == "cuda"`，例如 `torch.cuda.current_stream(a.device) if a.is_cuda else None`。在这样的分支之外，不使用：
  - `torch` 的子模块（`torch.nn` 除外），例如 `torch.cuda`、`torch.distributed`、`torch._C`，以及 `torch.Stream`、`torch.Event`、`torch.get_device_module`；
  - `triton.runtime.driver`、`triton.knobs`、`triton.backends`、`flydsl.utils.env`、`flydsl.runtime.device_runtime`；
  - 写死的设备：`"cuda"`、`"cuda:0"`、`"hip"` 或编号 `0`。设备取自输入，例如 `a.device`；
  - `.cuda()`、`.pin_memory()`、`pin_memory=`、`.is_pinned()`、`.record_stream()`。
- 不用这样的分支选择 kernel 的版本，例如 `4 if a.is_cuda else 2`：提前编译的会是另一个版本。
- 不读取张量的内容：不使用 `.item()`、`.tolist()`、`.cpu()`、`.numpy()`、`.equal()`、`.nonzero()`、`.is_nonzero()`。只编译时没有计算，内容没有意义。`if tensor:`、`int(tensor)` 也不能写，`static_check` 查不出来，由 `aot build` 报错。
- `flyc.compile(...)` 写成 `flyc.compile(...) or (lambda *args: None)`，因为只编译时它返回 `None`。
- 不使用 `eval`、`exec`、`__import__`；不把 `torch`、`triton`、`flydsl` 模块赋给别的名字或传给函数，否则检查不到用了什么。

HIP 源码：

5. 只在入口所在的文件里注册一次算子，写法是 `TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m)`。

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

### 1.5 performance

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
