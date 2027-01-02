# AKLR 的规则

写 Operator、写 kernel、把 kernel 接到引擎上，都要遵守这里的规则。写之前先读一遍，写完逐条对照，review 时再对照一遍。人和 agent 都一样。

- 第 1 节解释几个词。
- 第 2 节是通用的规则，所有代码都要遵守。
- 第 3 节是各个模块自己的规则。
- 第 4 节讲怎么加一条规则。

提交和 PR 的规则在 [../AGENTS.md](../AGENTS.md)，Python 代码风格的规则在 [code_style.md](code_style.md)，这里不重复。

## 1 先认识几个词

| 词 | 意思 |
|---|---|
| 引擎 | aiter、SGLang 和 vLLM |
| 接管 | 引擎调用某个函数时，改为运行 AKLR 的 kernel |
| Operator（算子） | 对一个被接管的函数的描述：有哪些参数，返回什么，怎样算正确。写在 `operator.py` 里 |
| 声明 | 写明接管引擎的哪个函数、哪个版本的那行代码，例如 `@sgl_kernel(target=..., version=...)` |
| Reference | 正确答案。用 PyTorch 写成，kernel 的结果和它比较 |
| 判据 | 和正确答案相差多少以内算正确。写在 Reference 的 `criteria` 里 |
| Baseline | 引擎自己的实现。kernel 要比它快 |
| workload | 一类调用：输入有多大，是什么数据类型。每个 kernel 都写明自己支持哪些 workload |
| trace | 一个文件，列出实际要测的大小。workload 写的是一个范围，或者有一项没有写明时才需要 |

完整的说明见 [../aklr/core/README.md](../aklr/core/README.md)。

## 2 通用的规则

每张表的最后一列写明这条规则在哪里检查：

| 写的是 | 意思 |
|---|---|
| lint | `pre-commit run --all-files`。每次提交和每个 PR 都运行。后面写的是脚本名，脚本在 `scripts/lint/` 下 |
| `static_check`、`correctness` 等 | `python3 -m aklr evaluate` 里的一项检查，见 [../aklr/evaluation/TASK_LIST.md](../aklr/evaluation/TASK_LIST.md)。`static_check` 后面括号里的是检查这条规则的类 |
| 人工 | 程序查不了。写的人和 review 的人自己对照，agent 也一样 |

### 2.1 Operator

| 规则 | 说明 | 在哪里检查 |
|---|---|---|
| 声明里写的函数、类或模型，在引擎里真的存在 | 路径写它被定义的那个文件。别的文件只是 import 了它，不要写那个文件 | 服务启动时。写错了，vLLM 启动失败；SGLang 照常启动，只在日志里报错，这部分 AKLR 不生效 |
| 引擎的同一个版本里，一个函数、类或模型只声明一次 | 声明两次，就不知道该用哪一个 | lint：`check_plugin_sources.py` |
| 声明写在规定的文件里 | 每个模块写在哪个文件，见 [../aklr/plugins/README.md](../aklr/plugins/README.md) 第 2.1 节 | lint：`check_plugin_sources.py` |
| 声明里的名字和版本，以及 Operator 的 `requires`，直接写成字符串，不要拼接或计算 | lint 只读代码，不运行，算出来的值它读不到 | lint：`check_plugin_sources.py` |
| Operator 的 `name` 在整个仓库里不重复 | | `static_check` |
| Baseline 和 Reference 的 `run`，参数和 Operator 的输入相同。Initializer 的 `generate` 接收两个参数：workload 和随机种子 | 评测按这些参数来调用 | `static_check`（`SignaturesMatchTheInputs`） |
| Initializer 的 `generate` 没有 GPU 也能运行完，生成的输入除了值以外都与有 GPU 时相同，也不随 seed 变化 | 提前编译用它生成输入，没有 GPU，用 seed 0。见 [../aklr/core/README.md](../aklr/core/README.md) 第 2.6 节 | CI 构建 wheel 时，以及 CI 的评测（`AKLR_DISABLE_JIT=1`） |
| 所有输出，以及函数会改写的输入，都标 `mutable=True` | 只有标了的张量，才会和正确答案比较 | 输出：加载 Operator 时。输入：人工 |
| 必须传的输入，写在可以不传的输入前面 | Python 不允许 `f(a=None, b)` 这样的参数顺序 | `static_check`（`RequiredInputsComeFirst`） |
| kernel 处理不了的调用，`supports` 返回 `False` | 例如张量在内存里不连续。返回 `False` 后，这次调用由引擎自己的代码处理 | 人工 |
| `supports` 只看张量的形状、数据类型等，以及标量的值，不读张量里的数据 | 形状等都相同的调用，`supports` 只问第一次，后面沿用同一个答案。具体能看哪些，见 `Operator.fingerprint` | 人工 |
| 只重写 `supports`、`fingerprint` 和 `infer_outputs` 这三个方法 | `Operator` 的其他方法是框架用的 | 人工 |

### 2.2 Reference 和判据

| 规则 | 说明 | 在哪里检查 |
|---|---|---|
| Reference 只用 PyTorch 自带的函数、标准库里做计算的模块和 `aklr.core.operator` | 用了引擎的函数或 kernel 的代码，就成了自己和自己比较，错了也发现不了 | lint：`check_plugin_sources.py` |
| Reference 每一步的精度和引擎相同 | 引擎用 bf16 算的，这里也用 bf16 | 人工 |
| torch 算不了这个精度时，换成高一级的：fp8 换成 bf16，bf16 换成 fp32 | 一般不用 fp64。要用的话，在旁边写明原因 | 人工 |
| Reference 不改写没有标 `mutable` 的输入 | | 人工 |
| 函数改写一个输入并返回它时，Reference 返回的也是传进来的那个张量，不是新建的 | 例如参数 `out` | 人工 |
| 标了 `mutable` 的张量都有判据，每种允许的数据类型都要有。没有标的不写 | 没有判据，结果就没法比较 | `static_check`（`CriteriaMatchTheMutableTensors`、`CriteriaCoverEveryDtype`） |
| 判据的数值是自己定的，就在旁边写明原因 | `aklr/core/operator/criteria.py` 里有现成的，能用就用现成的 | lint：`check_plugin_sources.py`，只提醒，不报错 |
| 判据和测试输入要能查出错误的结果 | 判据太松，或者输入全是 0、每行都一样，错的 kernel 也能通过。可以故意把 kernel 改错一处，看它会不会通过 | 人工 |

### 2.3 Baseline

| 规则 | 说明 | 在哪里检查 |
|---|---|---|
| Baseline 直接调用引擎里被接管的那个函数 | 调用了别的函数，算出来的加速比就是错的 | 人工 |
| 自己写计时的代码（`profile`）时，kernel 和 Baseline 用同一种方法计时 | 一般用框架自带的，不用自己写 | 人工 |

### 2.4 workload 和测试输入

写法见 [../aklr/core/README.md](../aklr/core/README.md) 第 3.2 节。

| 规则 | 说明 | 在哪里检查 |
|---|---|---|
| workload 里写的大小、数据类型和取值，都是 Operator 允许的 | | `workloads/` 目录里的：`static_check`（`WorkloadsMatchTheOperator`）。kernel 文件里的：评测读取文件时 |
| 有一个大小写成了范围，或者有一项没有写明，就要附上 trace | 范围里的大小测不完，评测只测 trace 里列出的 | 同上 |
| trace 要包含范围的两头和中间 | 只测一种大小，别的大小出错发现不了 | 人工 |
| 测试输入和引擎真实传入的一样 | 包括数据类型、数值的大小、张量在内存里的排列，以及补齐用的多余部分 | 人工 |
| `workloads/` 里的每个文件，在 `description` 里写明来源 | 是从真实服务里录的，还是按模型的配置推算的 | 人工 |

### 2.5 kernel 的文件和源码

写法见 [../aklr/core/README.md](../aklr/core/README.md) 第 3 节。

所有 kernel：

| 规则 | 说明 | 在哪里检查 |
|---|---|---|
| kernel 文件的字段齐全，格式正确 | | 评测读取文件时 |
| 文件名是 kernel 的编号，在整个仓库里不重复 | | lint：`check_plugin_layout.py` |
| `requires` 写明所用语言的版本，以及源码用到的其他库的版本 | 本机的版本不符合时，这个 kernel 不会被使用 | 语言的版本：评测读取文件时。其他库：人工 |
| `authors` 写作者的 GitHub 用户名。从别处搬来的 kernel，写原来的作者 | 出了问题要能找到人 | 人工 |
| 入口函数的参数和 Operator 的输入相同，顺序也相同 | | `static_check`（`EntryTakesTheInputs`）。`hip` 的在 `correctness` 里检查 |

用 Python 写的源码，也就是 `triton`、`flydsl`，以及 `asm` 里的 `.py` 文件：

| 规则 | 说明 | 在哪里检查 |
|---|---|---|
| 没有语法错误 | | `static_check`（`SourcesParse`） |
| 不 import `aklr`、`aiter`、`sglang`、`vllm` | kernel 如果调用了它接管的函数，会反复调用到自己 | `static_check`（`ImportsNoEngine`） |
| 不改 torch 的全局设置和随机种子，不读写文件，不 `print` | kernel 和引擎在同一个进程里，改了会影响引擎 | `static_check`（`LeavesTheProcessAsItWas`） |
| 不使用 `triton.next_power_of_2`，在源码里自己写这个函数 | SGLang 导入时会替换它，提前编译的版本和 SGLang 里运行的就不是同一个 | `static_check`（`NamesNothingReplaced`） |
| 写了 `precompile` 时，它只编译评测的每次调用会启动的版本 | 缺少的版本，评测时会报错。调用里没有的值不枚举，运行时遇到再编译。Operator 列出了取值的参数除外，可以每个值都编译，例如 `n_blocks` | CI 的评测（`AKLR_DISABLE_JIT=1`） |
| 随请求或进程变化的值作为参数传给 kernel，不编译进去，例如 rank、序列长度 | 否则每个值是一个版本，提前编译不完 | 人工 |
| `precompile` 只编译，不运行 kernel，不使用 GPU | 编译用的机器可能没有 GPU | 人工 |

用 `hip` 写的源码：

| 规则 | 说明 | 在哪里检查 |
|---|---|---|
| 用 `TORCH_LIBRARY_EXPAND` 向 torch 注册函数，只写一次，写在入口所在的文件里 | 同一个名字注册两次，整个进程会直接退出 | `static_check`（`RegistersItsOpOnce`） |
| 不等待 GPU，不直接申请显存，不切换设备 | 例如不调用 `hipDeviceSynchronize`、`hipMalloc`、`hipSetDevice`。它们会拖慢或打乱引擎。需要显存时，用 torch 新建张量 | `static_check`（`UsesNothingRefused`） |
| 不读写环境变量和文件，不输出到终端，不退出进程 | 例如不调用 `getenv`、`fopen`、`printf`、`exit` | `static_check`（`UsesNothingRefused`） |
| 不把变量留到下一次调用 | 例如不写 `thread_local`。`static` 变量只能是常量 | `static_check`（`KeepsNoState`） |

`asm` 的 `.s` 文件：

| 规则 | 说明 | 在哪里检查 |
|---|---|---|
| 用 `.amdgcn_target` 写明 GPU 架构，和 kernel 的 `arch` 相同 | | `static_check`（`NamesItsArch`） |
| 不读取别的文件 | 不写 `.incbin` 和 `.include` | `static_check`（`ReadsNoOtherFile`） |
| 写成指令，不写成 `.long`、`.byte` 这样的数字 | 写成数字，别人看不懂它做什么。只有一条指令例外，见 [../aklr/evaluation/TASK_LIST.md](../aklr/evaluation/TASK_LIST.md) 第 1.1 节 | `static_check`（`IsWrittenAsInstructions`） |

### 2.6 kernel 的结果

| 规则 | 说明 | 在哪里检查 |
|---|---|---|
| 结果和 Reference 一致 | | `correctness` |
| 返回值的个数和 Baseline 相同，值是 `None` 的也要返回 | 引擎按这个个数来取，少一个就报错 | `correctness` |
| 录进 CUDA graph 之后，换一组输入重放，结果仍然正确 | SGLang 和 vLLM 在 decode 时会把一步推理录下来，之后反复重放。所以不能把录的时候读到的数据当成固定的 | `cudagraph` |
| 输出的每个位置都要写入 | 新申请的显存里是任意的值，不是 0 | `cudagraph` |
| 被 `torch.compile` 编译过的代码调用时，结果正确 | vLLM 会这样编译模型 | `torch_compile` |
| 数据读完或写完之后才能用 | 读写显存需要时间。通常由编译器加上等待，它也可能漏掉 | `waitcheck`。CI 会安装它要用的工具，本地没有安装时跳过 |
| 一个线程写、另一个线程读同一处内存时，中间要有同步 | 没有同步，可能读到旧的值 | `race`。CI 暂时不运行它，写完 kernel 后在本地运行 |
| 只读写传进来的张量和自己申请的张量 | 写到别处，会改坏别人的数据 | 人工 |
| 不改写没有标 `mutable` 的输入 | 引擎后面还要用它 | 人工 |
| 同样的输入，每次的结果相同 | GPU 上同时有别的任务时也一样 | 人工 |

### 2.7 kernel 的速度

| 规则 | 说明 | 在哪里检查 |
|---|---|---|
| 每条 workload 的速度至少是 Baseline 的 1.05 倍 | 达不到的 workload，运行时不会使用这个 kernel | `performance` 测出耗时，没有达到的在报告里写 `not qualified` |
| 一条 workload 测了几组输入时，每一组都不比 Baseline 慢 | 报告里只有平均值，看不出其中一组变慢 | 人工 |
| 一次调用占用的 CPU 时间，不比 Baseline 明显变长 | 测速只测 GPU 的时间，看不出 CPU 变慢 | 人工 |
| 输入的大小在 workload 的范围内变化时，不重新编译 | 编译要几秒甚至更久，服务会卡住 | 人工 |

### 2.8 接到引擎上

| 规则 | 说明 | 在哪里检查 |
|---|---|---|
| 不修改引擎的代码，只用引擎给 plugin 留的入口 | 有一处例外：mono 会包住草稿模型的 `forward`，因为 SGLang 的入口不交出草稿模型的推理。见 [sglang/monokernels 的 README](../aklr/plugins/sglang/monokernels/README.md) 第 3 节 | 人工 |
| 没有可用的 kernel 时，运行引擎自己的代码 | 用一个 kernel 完成整步推理的例外：缺少 kernel 时报错退出 | 人工 |
| 调用 `dispatcher` 返回的函数时，必须传的输入都要传 | `dispatcher` 决定一次调用用 AKLR 的 kernel，还是用引擎的代码 | `static_check`（`DispatcherIsGivenTheInputs`） |
| 计算的精度不比引擎低 | 例如不能为了快，把权重另存成更低的精度来算 | 人工 |
| `operator.py` 等文件的开头不 import 引擎，在用到的函数里才 import | 没有安装引擎的机器上，也要能加载这些文件，例如 CI 的静态检查 | lint：`check_plugin_sources.py` |
| 在真实的服务里验证 | 打开和关闭 AKLR 各运行一次。先确认真的用上了 AKLR 的 kernel，再比较速度和准确率 | 人工 |

### 2.9 目录

| 规则 | 说明 | 在哪里检查 |
|---|---|---|
| `aklr/plugins/` 下的目录和文件，位置和名字按规定来 | 规定见 [../aklr/plugins/README.md](../aklr/plugins/README.md) 第 2 节 | lint：`check_plugin_layout.py` |
| 一个 Operator 或模型的目录，不 import 另一个的代码 | 有重复的代码也各写各的，这样改一个不会影响另一个 | lint：`check_plugin_sources.py` |
| 每个声明在引擎的 `PLUGIN_LIST.md` 里都有一行 | 删掉声明时，那一行也要删 | lint：`check_plugin_sources.py` |

## 3 各个模块自己的规则

除了第 2 节，每个模块还有自己的规则。这里只列出主要的，写这个模块的代码之前，要读右边的 README。

| 模块 | 主要的规则 | 全部规则 |
|---|---|---|
| `aiter` | 只能接管 aiter 支持接管的函数。名字、版本号和参数与 aiter 的相同 | [README](../aklr/plugins/aiter/README.md) 第 3 节 |
| `sglang/kernels` | 只接管名字不以下划线开头的函数。参数的名字、顺序和默认值与它相同。目录的位置与 SGLang 的源文件对应 | [README](../aklr/plugins/sglang/kernels/README.md) 第 3 节 |
| `sglang/layers` | 子类只继承被接管的那个类，只重写它已有的方法；重写的方法由 kernel 整个算完 | [README](../aklr/plugins/sglang/layers/README.md) 第 3 节 |
| `sglang/models` | 新增模型，或者在模型里新增一块计算，先提 issue，同意后再写。整个模型要比 SGLang 快 | [README](../aklr/plugins/sglang/models/README.md) 第 2、3 节 |
| `sglang/monokernels` | 一个声明只支持对照过的 SGLang 版本。kernel 只通过 `choose_kernels` 来选，缺少时报错退出。等待别的卡最多 60 秒 | [README](../aklr/plugins/sglang/monokernels/README.md) 第 3 节 |
| `vllm/custom_ops` | 子类只继承被接管的那个类。重写的方法里只调用 `dispatcher`，不加别的代码 | [README](../aklr/plugins/vllm/custom_ops/README.md) 第 3 节 |
| `vllm/pluggable_layers` | 同上 | [README](../aklr/plugins/vllm/pluggable_layers/README.md) 第 3 节 |
| `vllm/models` | 构造函数照抄 vLLM 的，只改创建 AKLR 模块的那几处 | [README](../aklr/plugins/vllm/models/README.md) 第 3 节。GLM-5.3 整步推理的见 [mono 的 README](../aklr/plugins/vllm/models/glm53/mono/README.md) 第 3 节 |

SGLang 的几个模块共同的规则，见 [../aklr/plugins/sglang/README.md](../aklr/plugins/sglang/README.md) 第 3 节。vLLM 的见 [../aklr/plugins/vllm/README.md](../aklr/plugins/vllm/README.md) 第 3 节。

## 4 怎么加一条规则

1. **写下来。** 所有模块都要遵守的，写在第 2 节。只有一个模块要遵守的，写在那个模块的 README 里。
2. **能让程序检查的，就加上检查。** 加在哪里，看它要用到什么：

   | 要用到什么 | 加在哪里 |
   |---|---|
   | 只读代码就能判断 | `scripts/lint/` 里的脚本，加一个函数 |
   | 要加载 Operator，或者要看 kernel 的源码 | `aklr/evaluation/tasks/static_check/`，加一个类。写法见 [../aklr/evaluation/TASK_LIST.md](../aklr/evaluation/TASK_LIST.md) 第 1.1 节 |
   | 要运行 kernel | 对应的检查，例如 `correctness` |

3. **加一个测试。** 在 `tests/` 里写一段违反这条规则的代码，确认检查会报错。
4. **更新表格。** 把“在哪里检查”从“人工”改成新加的检查。
