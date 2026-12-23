# AKLR 的 vLLM plugin

vLLM plugin 让 vLLM 用 AKLR 的 kernel 代替它自己的实现。它不修改 vLLM 的代码，vLLM 的启动方式也不变。它适用于 vLLM 0.35.0。

算子、kernel、合格这些概念，见 [../../core/README.md](../../core/README.md)。各个 plugin 共用的写法，见 [../README.md](../README.md)。

## 1 使用

装好 AKLR 之后（见仓库根目录的 README），vLLM 照常启动。vLLM 启动时会自动加载这个 plugin。

如果设置了 vLLM 的 plugin 白名单，需要把 `aklr` 加进去：

```bash
VLLM_PLUGINS=aklr vllm serve ...
```

要确认已经生效，启动时加上 `AKLR_LOG_LEVEL=INFO`，日志里会写出接管了什么。例如：

```
aklr.plugins.vllm.custom_ops.activation.custom_op:AklrSiluAndMul serves vllm.model_executor.layers.activation.SiluAndMul
aklr.plugins.vllm.pluggable_layers.gate_linear.pluggable_layer:AklrGateLinear serves vllm.model_executor.layers.fused_moe.router.gate_linear.GateLinear
aklr.plugins.vllm.models.glm53.model:AklrGlm53ForCausalLM serves GlmMoeDsaForCausalLM
```

没有接管的也会写出来，并说明原因，例如 vLLM 的版本不符。

启动时如果报错 `another plugin has a class for ... too`，说明别的 vLLM plugin 也替换了同一个类或同一个模型。这时用 `VLLM_PLUGINS` 选择只加载其中一个，只加载 AKLR 是 `VLLM_PLUGINS=aklr`。

开关：

| 环境变量 | 作用 | 默认值 |
|---|---|---|
| `AKLR_PLUGIN` | 设为 `0`：关闭整个 AKLR | `1` |
| `AKLR_PLUGIN_VLLM` | 设为 `0`：关闭 `custom_ops/`、`pluggable_layers/` 和 `models/`。aiter 的函数仍然由 aiter plugin 接管 | `1` |
| `AKLR_PLUGIN_VLLM_MONO_CHECK` | 设为 `1`：打开 GLM-5.3 的 mono 的对照开关。开发时使用，见 [models/glm53/mono/README.md](models/glm53/mono/README.md) 第 4.4 节 | `0` |
| `AKLR_LOG_LEVEL` | 设为 `INFO`：日志里写出接管了什么，以及没有接管的原因 | `WARNING` |

## 2 三种接管方式

| 模块 | 接管什么 | vLLM 的入口 | 影响哪些模型 | 文档 |
|---|---|---|---|---|
| `custom_ops/` | 一个通用的算子类，例如 `RMSNorm`、`SiluAndMul` | `CustomOp.register_oot` | 所有用到这个类的模型 | [custom_ops/README.md](custom_ops/README.md) |
| `pluggable_layers/` | 一个通用的层类，例如线性层、MoE 的 runner | `PluggableLayer.register_oot` | 所有用到这个类的模型 | [pluggable_layers/README.md](pluggable_layers/README.md) |
| `models/` | 一种模型架构的模型：它的整步推理、解码层、它自己的部分 | `ModelRegistry.register_model` | 只有这个架构的模型 | [models/README.md](models/README.md) |

三种方式都在安装后自动生效。只有 `models/` 里整步的块（mono）需要在启动 vLLM 时加上 `--monokernel`。模型架构是指 HF 配置里的 architecture，例如 `GlmMoeDsaForCausalLM`。

要新增 kernel 时，先确定它属于哪一种接管方式。原则是跟着 vLLM 的目录走：

| vLLM 把它放在 | 是什么 | AKLR 放在 |
|---|---|---|
| `vllm/model_executor/layers/` | 各个模型通用的算子类，继承 `CustomOp` | `custom_ops/` |
| `vllm/model_executor/layers/` | 各个模型通用的层类，继承 `PluggableLayer` | `pluggable_layers/` |
| `vllm/models/<模型>/` | 某个模型自己的 | `models/<模型>/` |

- 一个类属于算子类还是层类，只看它继承的是 `CustomOp` 还是 `PluggableLayer`。
- `models/` 下只为 AKLR 要优化的模型建目录。这个模型的东西都放在它的目录里，包括 vLLM 放在这个模型目录里的算子类和层类。
- vLLM 还有一个旧的放模型的地方 `vllm/model_executor/models/`，一个模型一个文件。AKLR 不为那里的模型建目录。AKLR 要优化的模型用到那里的类时，代码放在这个模型自己的目录里。

在一步推理里，这几种方式按从大到小的顺序生效：

1. `models/` 里这个模型的整步的块。
2. `models/` 里这个模型的其他块，例如解码层里的 MoE。
3. `custom_ops/`、`pluggable_layers/`，以及 aiter plugin。

第 2、3 种没有合格的 kernel 时，运行 vLLM 原来的代码。

现在能接管什么、已经接管了什么，见 [PLUGIN_LIST.md](PLUGIN_LIST.md)。

vLLM 调用的 aiter 函数不在这里，由 AKLR 的 aiter plugin 接管，见 [../aiter/README.md](../aiter/README.md)。vLLM plugin 加载时会一并启用 aiter plugin。

## 3 原则

三种接管方式共同的原则。每种方式自己的规则，见它自己的 README。

1. 只使用 vLLM 提供给 plugin 的入口（见第 6 节），不修改 vLLM 的代码和对象。
2. 算子只描述计算，不依赖 vLLM。它接管 vLLM 的哪个类，在算子之外声明。
3. 没有合格的 kernel 时，运行 vLLM 原来的代码。整步的块除外：它缺少 kernel 时服务报错退出。

## 4 工作方式

vLLM 启动时，通过入口点 `vllm.general_plugins`，在每个进程里、创建模型之前，调用 `aklr.plugins.vllm:register`。`register` 依次做五件事：

1. 启用 aiter plugin。
2. 登记 `custom_ops/` 的子类。
3. 登记 `pluggable_layers/` 的子类。
4. 登记 `models/` 的模型类。
5. 把“编译后的代码里有哪些 AKLR 自定义算子”加入 vLLM 编译缓存的 key。vLLM 读缓存时不核对计算图，不加的话，增加 kernel 之后仍会加载旧的图，用不上新 kernel。vLLM 没有为此提供入口，这里在 `vllm.envs.environment_variables` 里增加一项，是第 3 节原则 1 的唯一例外。

登记时的检查不通过，`register` 就报错。vLLM 不捕获 `register` 里的错误，所以这时 vLLM 启动失败。

## 5 模型被 torch.compile 编译时

core 的两个接口在这种情况下的行为不同：

- `dispatcher`，`custom_ops/`、`pluggable_layers/` 和 `models/` 里的块用的是它。编译器追踪模型时，“选 kernel，选不到就运行原来的方法”这个动作作为一个 torch 自定义算子交给编译器。编译器不展开它，所以每次调用仍然会选 kernel。被编译的模型也能使用 AKLR。算子在本机没有可用的 kernel 时，编译器直接追踪原来的方法，融合不受影响。有两个例外：有可选输出的算子，在被编译的模型里不接管；把写入过的输入原样返回的算子，不能使用 `dispatcher`。
- `select`，aiter plugin 和整步的块用的是它。它只回答“选哪个 kernel”。编译器追踪到它时，它返回 `None`，AKLR 不接管。所以 aiter 的函数在被编译的模型里要能使用 AKLR，需要 aiter 自己把这个函数包装成 torch 自定义算子。aiter 包装了哪些函数，由 aiter 的版本决定，AKLR 不需要修改。

vLLM 0.35.0 在 ROCm 上使用默认配置时，重点模型的主模型都不会被编译；有两个草稿模型会被编译，见 [PLUGIN_LIST.md](PLUGIN_LIST.md) 第 2.3 节。这个结论是逐个检查模型类得出的，没有启动服务验证。

## 6 vLLM 提供给 plugin 的入口

下面的内容来自 vLLM 0.35.0 的代码和文档。

vLLM 的入口点分成几组：

| 入口点 | 用途 | AKLR 是否使用 |
|---|---|---|
| `vllm.general_plugins` | 加载时执行一个函数，在函数里做各种登记 | 使用 |
| `vllm.platform_plugins` | 增加一种 vLLM 不支持的硬件 | 不使用。AMD 是 vLLM 自带的平台 |
| 其余三组 | 请求的前后处理、统计日志、HTTP 路由 | 不使用。与 kernel 无关 |

vLLM 对 `vllm.general_plugins` 的约定：

- vLLM 在每个进程里加载它，时间在创建模型之前。
- 可以用 `VLLM_PLUGINS` 指定只加载哪些 plugin。
- 登记的函数抛出异常时，这个进程启动失败。
- vLLM 只承诺登记的接口不变。被替换的类以后怎么变化，由 plugin 自己跟进。

可以登记的东西：

| 登记的函数 | 替换什么 | vLLM 有没有文档 | AKLR |
|---|---|---|---|
| `CustomOp.register_oot` | 一个算子类 | 有 | `custom_ops/` |
| `PluggableLayer.register_oot` | 一个层类 | 有 | `pluggable_layers/` |
| `ModelRegistry.register_model` | 一个架构的整个模型类 | 有 | `models/` |
| `register_backend` | 一个 attention 后端 | 有 | 不使用 |
| `register_kernels` | 一个 Triton kernel | 没有。vLLM 的设计是由平台来调用它 | 不使用 |
| `register_mla_prefill_backend`、`register_linear_kernel` | MLA prefill 的后端、量化线性层的 kernel | 没有 | 不使用 |

vLLM 没有提供的：

- 接管一个模型整步推理的入口。`--monokernel` 只是一个开关，vLLM 自带的各个模型自己读取它。
- 替换层或模型里某一个方法的入口。
- 通用的打补丁工具。SGLang 有 `HookRegistry`，vLLM 没有。
