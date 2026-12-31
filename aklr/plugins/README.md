# AKLR 的 plugins

plugins 把 AKLR 的 kernel 接入 aiter、SGLang 和 vLLM，不修改它们的代码。下文把这三者统称为引擎。

算子和 kernel 是什么、文件怎么写，见 [../core/README.md](../core/README.md)。这份文档只讲怎么把算子接到引擎上。

接管是指用 AKLR 的 kernel 代替引擎自己的实现。接管的方式有 8 种，每种方式一个目录，下文称为模块。

## 1 模块

| 模块 | 接管什么 | 约束 | 文档 |
|---|---|---|---|
| `aiter/` | aiter 的一个函数 | 有 | [aiter/README.md](aiter/README.md) |
| `sglang/kernels/` | SGLang 的一个 kernel 函数 | 有 | [sglang/kernels/README.md](sglang/kernels/README.md) |
| `sglang/layers/` | SGLang 里各模型共用的一个层的类 | 有 | [sglang/layers/README.md](sglang/layers/README.md) |
| `sglang/models/` | SGLang 里一种模型架构的模型类 | 只约束边界 | [sglang/models/README.md](sglang/models/README.md) |
| `sglang/monokernels/` | SGLang 里一个模型的整步推理 | 有 | [sglang/monokernels/README.md](sglang/monokernels/README.md) |
| `vllm/custom_ops/` | vLLM 的一个算子类 | 有 | [vllm/custom_ops/README.md](vllm/custom_ops/README.md) |
| `vllm/pluggable_layers/` | vLLM 的一个层的类 | 有 | [vllm/pluggable_layers/README.md](vllm/pluggable_layers/README.md) |
| `vllm/models/` | vLLM 里一种模型架构的模型 | 只约束边界 | [vllm/models/README.md](vllm/models/README.md) |

“约束”一列的意思：

- 有：接管的形式是固定的，规则写明了，由框架检查。
- 只约束边界：框架只规定一个模型怎样接入引擎，以及它不能影响别的模块。模型的目录里怎么组织，由它自己决定。

模型架构是指 HF 配置里的 architecture，例如 `GlmMoeDsaForCausalLM`。

每个模块的规则写在它自己的 README 里，结构相同：接管什么、怎么新增、规则、工作方式。aiter 只有一个模块，它的 README 同时讲怎么使用。

SGLang 和 vLLM 各有一份总的 README，讲怎么使用、有哪些开关，以及这个引擎下几个模块共同的原则：[sglang/README.md](sglang/README.md)、[vllm/README.md](vllm/README.md)。

现在能接管什么、已经接管了什么，见 [aiter/PLUGIN_LIST.md](aiter/PLUGIN_LIST.md)、[sglang/PLUGIN_LIST.md](sglang/PLUGIN_LIST.md)、[vllm/PLUGIN_LIST.md](vllm/PLUGIN_LIST.md)。

## 2 目录规则

`aklr/plugins/` 下的目录按规则来建，不能随意新建。规则由 lint 检查，脚本是 `scripts/lint/check_plugin_layout.py`，`git commit` 时和 CI 里都运行。

规则有 4 条。第 1、3、4 条所有模块相同，第 2 条由每个模块自己定。以一个 kernel 文件的路径为例：

```
aklr/plugins/sglang/kernels/attention/dsa/triton_sparse_mla/impls/gfx950/832a714f.json
             └─────┬──────┘└──────────────┬───────────────┘└────────────┬────────────┘
                第 1 条                第 2 条                    第 3、4 条
```

1. **引擎和模块是固定的。** 就是第 1 节列出的 3 个引擎和 8 个模块，不能新建目录。需要新的模块时怎么办，见第 5 节第 5 条。
2. **模块下面的目录怎么建、怎么命名，由模块自己定。** 见 2.1。
3. **算子目录里能有什么是固定的。** 有 `operator.py` 的目录是算子目录。里面只能有 `.py` 文件，以及 `impls/`、`results/`、`traces/`、`workloads/` 这 4 个目录。完整的规则见 [../core/README.md](../core/README.md) 第 1 节。
4. **kernel 文件和结果文件的位置是固定的。** `impls/<架构>/<编号>.json` 和 `results/<架构>/<型号>/<编号>.results.json`，见 [../core/README.md](../core/README.md) 第 1 节。

直接放在 `aklr/plugins/`、引擎目录、模块目录里的文件是框架文件，例如 `declare.py`、各个 README。它们不在这 4 条规则里，修改它们要 reviewer 同意，见 [../../AGENTS.md](../../AGENTS.md) 的规则 2。

### 2.1 模块自己的规则

模块下面的目录称为单元。单元有两种：

- 算子目录：一个或几个算子，以及它们的 kernel。
- 模型目录：一个模型的全部代码，里面有若干个算子目录。

| 模块 | 单元 | 声明写在 | 目录规则 |
|---|---|---|---|
| `aiter/` | 算子目录 | `operator.py`，`@aiter_op` | 目录对应 aiter 的源文件，见 [aiter/README.md](aiter/README.md) 第 3 节 |
| `sglang/kernels/` | 算子目录 | `operator.py`，`@sgl_kernel` | 目录对应 SGLang 的源文件，见 [sglang/kernels/README.md](sglang/kernels/README.md) 第 3 节 |
| `sglang/layers/` | 算子目录 | `layer.py`，`@sgl_layer` | 目录对应 SGLang 的源文件，见 [sglang/layers/README.md](sglang/layers/README.md) 第 3 节 |
| `sglang/models/` | 模型目录 | `model.py`，`@sgl_model` | 默认 |
| `sglang/monokernels/` | 模型目录 | `__init__.py`，`sgl_monokernel(...)` | 模型目录里只有固定的几个文件和一个个块，见 [sglang/monokernels/README.md](sglang/monokernels/README.md) 第 2.1 节 |
| `vllm/custom_ops/` | 算子目录 | `custom_op.py`，`@vllm_custom_op` | 默认 |
| `vllm/pluggable_layers/` | 算子目录 | `pluggable_layer.py`，`@vllm_pluggable_layer` | 默认 |
| `vllm/models/` | 模型目录 | `model.py`，`@vllm_model` | 默认 |

默认规则是最基本的一条，模块还没有定自己的规则时使用：

1. 模块下面的每个目录是一个单元，里面有上表写的那个文件，文件里有声明。没有声明的目录不能建，例如只放公共代码的 `common/`。
2. 单元是算子目录的模块，这个目录本身就是算子目录，遵守第 3 条。
3. 单元是模型目录的模块，模型目录里面怎么组织由这个模型自己定。其中的算子目录遵守第 3、4 条。

### 2.2 给一个模块定规则

每个模块的目录规则由负责这个模块的人来定。规则要能让人从被接管的东西直接知道目录在哪里，不需要起名。例如 `sglang/kernels/` 的规则是目录对应 SGLang 的源文件：`sglang/kernels/ops/attention/dsa/triton_sparse_mla.py` 里的函数，算子在 `kernels/attention/dsa/triton_sparse_mla/` 里。

定好之后改两处：

1. 这个模块的 README 第 3 节：写明规则。上面的表里把“默认”换成指向它的链接。
2. `scripts/lint/check_plugin_layout.py` 的 `MODULES`：把这个模块那一行的 `layout` 换成它的规则。脚本里还没有这种规则时，加一个函数，并在 `tests/lint/` 里加测试。

## 3 怎么加载

安装 AKLR 之后，引擎通过入口点找到它：

| 引擎 | 入口点 | 指向 |
|---|---|---|
| SGLang | `sglang.srt.plugins` | `aklr.plugins.sglang:register` |
| vLLM | `vllm.general_plugins` | `aklr.plugins.vllm:register` |
| aiter | `aiter.plugins` | `aklr.plugins.aiter.provider:Provider` |

- SGLang 和 vLLM 启动时，在每个进程里调用 `register`。`register` 先启用 aiter 的 plugin，再依次登记这个引擎下的各个模块。
- aiter 找到 AKLR 之后不会自动启用它，要由进程里的代码来启用。SGLang 和 vLLM 的 `register` 做的就是这件事。不经过这两个引擎、直接使用 aiter 时，要自己启用，见 [aiter/README.md](aiter/README.md)。
- 开关是几个环境变量，见仓库根目录的 README 和各个 plugin 的 README。

## 4 各模块共用的写法

每个模块的 `__init__.py` 里是同样的三样东西，命名的方式也相同：

| 是什么 | 怎么命名 | 例子 |
|---|---|---|
| 记录：一条声明的内容 | 引擎的前缀，加上被接管的东西 | `AiterOp`、`SglKernel`、`SglLayer`、`SglModel`、`SglMonokernel`、`VllmCustomOp`、`VllmPluggableLayer`、`VllmModel` |
| 装饰器：写在算子或类的上面，声明它接管什么 | 记录的名字，改成小写加下划线 | `@aiter_op`、`@sgl_kernel`、`@sgl_layer`、`@vllm_custom_op` |
| 收集和登记的函数 | `declared()` 收集这个模块下所有的声明，`register()` 向引擎登记 | aiter 的登记函数叫 `enable_aiter_provider` |

- 各模块相同的部分只写一份，在 `declare.py` 里：收集各个目录里的声明，检查声明的版本与安装的引擎是否相符，写日志，检查子类重写的方法。
- 每个模块自己的部分：它特有的检查，以及怎么向引擎登记。
- 声明和登记时的日志只有两种格式：`<谁> serves <接管了什么>` 和 `<谁> is not served: <原因>`。AKLR 的类写成 `Python 模块:类名`。
- 在 `sglang/layers/`、`vllm/custom_ops/`、`vllm/pluggable_layers/` 里，AKLR 的子类直接继承引擎的那个类，中间不隔别的类。
- 例外：`sglang/monokernels/` 的声明是一次函数调用 `sgl_monokernel(...)`，不是装饰器。它声明的是一个对象，SGLang 用到时才导入，没有类可以让装饰器写在上面。

## 5 原则

1. 能固定形式的接管方式，就固定下来：规则写明，由框架检查。
2. 暂时固定不了形式的，可以先放进来，但必须做到两点：不影响框架，不影响其他模块。以后再逐步补上约束。
3. 属于一个模块的代码，放在这个模块里，不为了少写代码而和别的模块共用。模块内部怎么组织，由它自己决定。框架只管 core，以及模块之间的边界。
4. 写或修改一个算子，只需要看它自己的目录和 core。同一个目录里的几个算子可以共用这个目录里的代码。不同目录之间不共用代码，即使有重复。模型目录也是这样：它里面的块可以共用这个模型目录里的代码，不同的模型目录之间不共用。
5. 不能自行新建模块。一个模块是一种接管方式，新建模块等于让 plugin 支持一种新的功能。例如在 `sglang/` 下新建一个 `lora/` 目录，是不允许的。需要新的模块时，先提 RFC，与 code owner 讨论，约定好这种接管方式的规则，然后才能新建。在已有的模块下新增算子或模型的目录，不受这一条限制，但要按第 2 节的目录规则来建。
