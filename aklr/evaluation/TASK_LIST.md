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
| `waitcheck` | kernel 编译出的指令里没有缺少等待 | 是 | 通过、不通过或未检查，不影响 kernel 是否合格 |
| `race` | 在模拟的 GPU 上运行 kernel，各线程对共享内存（LDS）的读写没有冲突 | 否 | 通过、不通过或未检查，不影响 kernel 是否合格 |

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
   - 不调用 `eval`、`exec`、`compile`、`__import__`、`globals`、`vars` 和 `importlib` 里的函数。用它们能绕过上面的检查。

HIP 源码：

5. 只在入口所在的文件里注册一次算子，写法是 `TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m)`。
6. 不使用下面的函数：
   - 等待 GPU 的，例如 `hipDeviceSynchronize`、`hipStreamSynchronize`，以及名字里没有 `Async` 的 `hipMemcpy*`、`hipMemset*` 函数。
   - 自己申请或释放显存的，例如 `hipMalloc`、`hipFree`。需要显存时用 torch 申请张量。
   - 切换设备、创建 stream、录制 graph、加载模块的，例如 `hipSetDevice`、`hipStreamCreate`。
   - 影响整个进程的，例如 `getenv`、`fopen`、`printf`、`exit`。
   - `cuda` 开头的函数，例如 `cudaMalloc`。
7. 不在两次调用之间保存变量：不使用 `thread_local`、`__managed__`，`static` 和 `__device__` 的变量必须是常量。

汇编源码，也就是 `asm` 的 kernel 的 `.s` 文件：

8. 每个文件用 `.amdgcn_target` 写明 GPU 架构，并且与 kernel 的 `arch` 一致。
9. 不读取别的文件：不使用 `.incbin` 和 `.include`。
10. 代码写成指令，不写成数据：不使用 `.byte`、`.long`、`.quad`、`.ascii`、`.fill` 这一类写入数据的指示。这样 kernel 文件里放的是能读的汇编，而不是换了写法的二进制。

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

### 1.6 waitcheck

GPU 的读取指令发出后，数据要过一段时间才到。后面的指令用到这个数据之前，要先有一条等待指令，例如 `s_waitcnt`。缺少它时，kernel 可能读到旧的值，而且只是偶尔出错。

这个 task 在一个新的进程里重新编译 kernel，用 ROCm 的 `rj_waitcheck` 检查编译出的全部指令。它只读指令，不运行，所以没有执行到的分支也能查到。缺少等待时不通过，报告里写明是哪个 kernel 的哪条指令。

运行之前先安装 `rj_waitcheck`：

```bash
bash scripts/install_rocjitsu.sh ~/.aklr-tools
export PATH=~/.aklr-tools/bin:$PATH
```

下面的情况记为未检查，不算通过：

- 没有安装 `rj_waitcheck`，或者它检查不了这个 kernel。
- 找不到 ROCm 的 LLVM 工具，或者反汇编时报错。
- 编译 kernel 时报错。多卡算子的 kernel 会在同样多的卡上另起一组进程，再放一份输入，显存不够时也属于这种情况。
- `flydsl` 的 kernel 链接了外部库。FlyDSL 不保存这种 kernel 的编译结果，所以取不到指令。

它还检查屏障 `s_barrier` 之前的等待：线程写了同一个 workgroup 共用的内存（LDS），没有等写完就越过屏障时，别的线程可能读到旧的值。编译器的 bug 会漏掉这种等待。`rj_waitcheck` 不查这一项，所以由这个 task 反汇编后自己检查，用的是 ROCm 的 LLVM 工具。只检查 `ds_` 开头的写指令，不检查 `buffer_load ... lds`；只有读没有完成时不报，因为这是常见的正常写法。

### 1.7 race

同一个 workgroup 的线程共用一块内存（LDS）。一个线程写、另一个线程读同一个位置时，两者之间要有屏障或等待来确定先后，否则读到的可能是旧的值，而且只是偶尔出错。

这个 task 用 ROCm 的 `rocjitsu` 在 CPU 上模拟一块同样架构的 GPU，在里面用测试输入运行 kernel，检查每一次读写。它不使用真的 GPU，测试输入也在 CPU 上生成。发现冲突时不通过，报告里写明是哪个 kernel 的哪个位置。工具和 `waitcheck` 的一起安装，见 1.6 节；`rocjitsu` 的 Python 接口装进 `python3` 所在的环境，要与运行评测的是同一个。

启动一次模拟要几秒，所以同一个模拟进程会接着检查下一个 kernel。某个 kernel 运行时报错、崩溃或超时后，换一个新的进程。

多数 kernel 要几秒到几十秒，workload 多或输入大的要几分钟。

冲突在 kernel 调用的库里时，例如 `torch.matmul`，kernel 仍算通过，报告里写明是库里的哪个 kernel。判断的方法是看出问题的代码是不是在模拟进程里编译的：是，就算 kernel 自己的；库的代码是预先编译好的，不在其中。分不清时算 kernel 自己的。

下面的情况记为未检查，不算通过：

- 没有安装 `rocjitsu` 或它的 Python 接口。
- kernel 在模拟的 GPU 上运行时报错，或者 30 分钟没有完成。在这之前已经发现冲突的，算不通过。
- 多卡算子的 kernel，在一块模拟的 GPU 上放不下所有 rank 时。工具只能检查一块 GPU，所以各个 rank 共用它；rank 之间互相等待时，放不下的 rank 无法开始，其他 rank 就等不到结果。

它不比较写入的值。一个线程读、另一个线程把相同的值再写一遍时，读到的结果不变，但也会报成冲突，需要看源码判断。

下面的问题它查不出来：

- 测试输入没有执行到的分支里的冲突。
- 屏障 `s_barrier` 之前缺少的等待，有一部分查不出来：实测有两个这样的 kernel 没有报出冲突。`waitcheck` 会检查这一项。
- 两个线程写同一个位置。写的值相同时没有害处，工具分不清这两种情况，所以没有打开这项检查。

## 2 计划中的 task

| task | 检查什么 | 为什么需要 |
|---|---|---|
| deterministic | 同样的输入运行两次，结果相同 | 现在 `correctness` 在每组输入上只运行一次 kernel，偶尔出错的 kernel 可能正好通过 |
| memory_safety | kernel 只写它该写的输出：不越界，不修改不该修改的输入 | 现在只比较算子会写入的张量。kernel 改了别的输入或写到了别处，查不出来 |
| stress | GPU 上同时有别的任务时，kernel 的结果仍然正确，不会卡住 | 现在评测时 kernel 独占 GPU。main 分支上遇到过：独占时通过的 kernel，在 GPU 繁忙时算出 NaN 或者卡住 |
| kernel 质量 | kernel 源码的质量。怎么评估还没有确定 | kernel 的源码没有人逐行审读，所以它的质量需要由工具来评估 |
