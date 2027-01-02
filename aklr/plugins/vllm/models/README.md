# vLLM plugin：`models/`

## 1 接管什么

`models/` 接管 vLLM 里一个架构的模型。架构是模型的 HF 配置里的 architecture，例如 `GlmMoeDsaForCausalLM`。架构相同的模型用同一个类，例如 GLM-5.2 和 GLM-5.3。

vLLM 有一张注册表，按架构名找到模型类。AKLR 为一个架构登记自己的模型类之后，vLLM 创建这个架构的模型时，用的就是 AKLR 的类。模型由 AKLR 的类来创建，所以模型里每个位置放什么，由 AKLR 的类决定。

模型里由 AKLR 自己写的一段，称为块。它放在 vLLM 原来那一段的位置上。块的大小不限：一个 MoE、一个 attention、一整个解码层，或者一整步推理。块的计算由算子接管。

`custom_ops/` 和 `pluggable_layers/` 一次接管一个算子类或一个层类。这里可以接管更大的一段，切多大、怎么切，按这个模型的结构和它的负载来决定。

按架构名替换，只影响这个架构的模型。草稿模型是另一个架构名，要接管它，需要另外登记一个类。安装 AKLR 之后自动生效。没有被接管的部分，与 vLLM 完全相同。

算子、kernel、合格这些概念，见 [../../../core/README.md](../../../core/README.md)。

## 2 新增一个模型

下面以 `glm53/` 为例。

**第 1 步：建目录。** 一个模型一个目录：

```
models/glm53/
├── model.py              模型类：决定每个位置放 AKLR 的块，还是 vLLM 的类
├── server_config.py      几个块都要检查的 server 配置，只写一份
│
├── layers/               解码层里的块，一个块一个目录
│   └── moe/              MoE
│       ├── layer.py      块的类，继承 vLLM 的 MoE
│       ├── operator.py   算子，以及 baseline.py、reference.py、initializer.py
│       ├── workloads/、traces/
│       └── impls/、results/
│
└── mono/                 整步的块，有自己的 README
```

这个目录，以及它里面放 Python 文件的每个子目录，都要有一个 `__init__.py`，里面至少写上两行许可证声明，空文件过不了 lint。没有它，框架找不到这个目录，也不会报错。

还要在 [../PLUGIN_LIST.md](../PLUGIN_LIST.md) 第 1 节加一行，不加的话 lint 会报错。

解码层里的块，不管多大，都放在 `layers/` 下。`mono/` 和 `layers/` 各有各的算子，互不依赖。

**第 2 步：写模型类。** 模型类写在 `model.py` 里。vLLM 的模型一般是几层类套在一起的，`model.py` 里为每一层写一个类，各自继承 vLLM 的那一个。以 GLM-5.3 为例，vLLM 里是三层：`DeepseekV32ForCausalLM` 包着 `DeepseekV32Model`，后者包着许多个 `DeepseekV32DecoderLayer`。

```python
class AklrGlm53DecoderLayer(DeepseekV32DecoderLayer):
    def __init__(self, vllm_config, prefix, config=None, topk_indices_buffer=None):
        torch.nn.Module.__init__(self)                 # 不调用 vLLM 的构造函数，下面自己创建各个部分
        ...                                            # 照着 vLLM 的构造函数抄写，只有创建 MoE 的这一处不同
        # 按顺序询问 MOES 里的每个类，使用第一个支持当前配置的；都不支持时使用 vLLM 的
        moe = next((moe for moe in MOES if not moe.config_disable_reasons(vllm_config)), DeepseekV2MoE)
        self.mlp = moe(config=config, parallel_config=parallel_config,
                       quant_config=quant_config, prefix=f"{prefix}.mlp")
        ...
    # forward 用 vLLM 的


class AklrGlm53Model(DeepseekV32Model):
    def __init__(self, *, vllm_config, prefix=""):
        torch.nn.Module.__init__(self)
        ...                                            # 照着 vLLM 的构造函数抄写，只有一处不同
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: AklrGlm53DecoderLayer(...),  # 每一层是 AKLR 的解码层
            prefix=f"{prefix}.layers",
        )
        ...
    # load_weights 用 vLLM 的


@vllm_model(architecture="GlmMoeDsaForCausalLM", version="==0.35.0")
class AklrGlm53ForCausalLM(DeepseekV32ForCausalLM):
    model_cls = AklrGlm53Model                         # vLLM 的类按它来创建内部的模型
```

`@vllm_model` 写在最外层的类上面，声明它代替哪个架构的模型类：

- `architecture`：架构名。
- `version`：这个类适用于哪些版本的 vLLM。vLLM 的版本不符时，这个类不会被登记，日志里写明原因。

**第 3 步：写块。** 每个块是一个类，继承 vLLM 原来的类，写在 `layers/<块>/layer.py` 里。它的算子和 Reference、Baseline、Initializer 放在同一个目录里，写法见 [../../../core/README.md](../../../core/README.md) 第 2 节。

```python
class AklrGlm53MoEFp8(AklrGlm53MoE):                   # 权重是 FP8 的 MoE
    @classmethod
    def config_disable_reasons(cls, vllm_config) -> list[str]:
        """这个块不支持当前 server 配置的原因。都支持时返回空列表。"""
        reasons = _parallel_disable_reasons(vllm_config)       # 例如 "tensor parallel size 4 is not 8"
        reasons += fp8_weights_disable_reasons(vllm_config)    # 权重不是分块的 FP8
        ...
        return reasons + super().config_disable_reasons(vllm_config)

    def forward(self, hidden_states, already_sequence_parallel=False):
        return self._dispatch(hidden_states, already_sequence_parallel,
                              self.gate.weight, ..., self.experts.router.top_k, ...)
```

每个块要回答两个问题：

| 什么时候 | 问题 | 回答“不”的时候 |
|---|---|---|
| 启动，创建模型时 | 这台 server 的配置，这个块支持吗 | 这个位置用 vLLM 原来的类，日志里写明原因 |
| 运行，每次调用时 | 这次调用，有合格的 kernel 吗 | 运行 vLLM 原来的方法 |

- 第一个问题由块的 `config_disable_reasons` 回答。它返回的是原因，不只是支持或不支持，因为日志里要写出这个块为什么没有被用上。
- 第二个问题由 core 的 `dispatcher` 回答。`forward` 里只有一句：调用 `dispatcher`，`fallback` 是 vLLM 原来的 `forward`。
- 算子负责的是 vLLM 这个 `forward` 的全部计算。所以 `config_disable_reasons` 要检查算子假定的每一个条件。
- 一个块有几种变体时，例如几种权重格式，每种变体一个子类、一个算子，写在同一个目录里。几个算子共用的代码只写一份。

**第 4 步：写 kernel，并评测。** kernel 文件放在块的 `impls/<GPU 架构>/` 下，格式见 [../../../core/README.md](../../../core/README.md) 第 3 节。评测的方法见 [../../../evaluation/README.md](../../../evaluation/README.md)。

```bash
python3 -m aklr evaluate \
    --kernels aklr/plugins/vllm/models/glm53/layers/moe/impls/gfx942/<编号>.json \
    --repeats 3 --out <目录>
```

**第 5 步：在真实的服务里验证。** 打开和关闭 AKLR（`AKLR_PLUGIN=0`）各启动一次服务，比较整体的速度和准确率。

之后要扩展时，改哪里：

| 要做的事 | 改哪里 |
|---|---|
| 多支持一种配置，例如 TP 4 | 这个块的 `config_disable_reasons`，再加上这种配置的 kernel |
| 多支持一种变体，例如一种新的权重格式 | 在块的目录里加一个子类和它的算子，并把子类加进 `model.py` 的 `MOES` |
| 新增一个块，例如 attention | 新建 `layers/attention/`，并修改解码层的构造函数里创建 attention 的那一处 |
| 把块做大，跨出一个类，例如 MoE 连同它后面的多卡求和与 norm | 解码层的类写自己的 `forward` |

## 3 规则

### 3.1 框架检查的

plugin 加载时检查每个模型类。下面任何一项不满足就报错，vLLM 启动失败，不管启动的是哪个模型：

1. `model.py` 能被 import。
2. vLLM 里有这个架构的模型。
3. 一个架构只有一个声明。
4. 没有别的 plugin 在 AKLR 之前登记了同一个架构。如果有，启动 vLLM 的人要用 `VLLM_PLUGINS` 选择只加载其中一个，只加载 AKLR 是 `VLLM_PLUGINS=aklr`。

### 3.2 模型类

3.2 到 3.4 的规则，只有 3.4 的第 2 条由 lint 检查，其余的程序查不了，要人工对照。模型类是否继承了 vLLM 原来的类，框架也不检查。

1. 每个类继承 vLLM 原来的那一个，对外的接口不变。
2. 构造函数照着 vLLM 的抄写，只修改创建块的那几处。其他的语句不改，顺序也不改，方便与 vLLM 的对照。
3. 不写 `forward` 和 `load_weights`，用 vLLM 的。只有块跨出了一个类时，才写自己的 `forward`。
4. 对象创建之后不再修改它。一个位置放什么，在创建模型时就确定了。整步的块除外：它在权重加载之后创建，见 4.3。
5. 只登记自己的架构名。

抄写的构造函数只对 vLLM 的一个版本成立，所以声明里的 `version` 写成 `==x.y.z`。更换 vLLM 的版本时，要与新版本的构造函数重新对照。

### 3.3 块

1. 一个块支持哪些配置，写在这个块自己的类里，不写在 `model.py` 里，也不写在别的块里。
2. 某个块不支持当前的配置时，只有这个块换回 vLLM 的类，别的块不受影响。
3. 不修改构造和权重加载。
4. 逐步实现：一次做一个块，一次支持一种配置。实现了多少，就接管多少。

### 3.4 边界

这些规则保证一个模型不会影响别的模块。第 2 条由 lint 检查：

1. 属于这个模型的代码都放在它自己的目录里。两个模型有相似的代码时各写各的，不抽成公共的。
2. 模型的目录之间不互相 import。core 和 evaluation 的代码不依赖任何模型的目录。
3. 一个模型只通过自己的架构名接入 vLLM，不修改 vLLM 里别的模型也在用的东西。
4. 模型目录里怎么组织，由这个模型自己决定。

### 3.5 支持多个版本的 vLLM

一个模型要支持多个版本的 vLLM 时，每个版本的类都写在同一个 `model.py` 里，各自声明版本。如果新版本的 vLLM 移动了被继承的类，就按版本 import，类也写在判断里面：

```python
from aklr.core.platform.versions import unsatisfied_requirements

if not unsatisfied_requirements({"vllm": "==0.35.0"}):
    from vllm.models.deepseek_v32.amd.model import DeepseekV32ForCausalLM

    @vllm_model(architecture="GlmMoeDsaForCausalLM", version="==0.35.0")
    class AklrGlm53ForCausalLM(DeepseekV32ForCausalLM):
        ...
```

## 4 工作方式

### 4.1 登记

plugin 加载时，import 每个模型的 `model.py`，用 vLLM 的 `ModelRegistry.register_model` 登记声明的类。

vLLM 的文档承诺这个接口保持可用。文档讲的是登记新的架构；覆盖已有的架构，文档没有明确说明，但代码是允许的。

模型创建之后，加上 `AKLR_LOG_LEVEL=INFO`，每个进程的日志里有一行，列出模型里 AKLR 的类各有多少个。AKLR 的 MoE 类都没有被用上时，前面每个类一行，写明原因：

```
AklrGlm53Model has vLLM's MoE, not AklrGlm53MoEFp8: expert parallel is on
AklrGlm53Model has vLLM's MoE, not AklrGlm53MoEMxfp4: expert parallel is on; the weights are fp8, a Quark MXFP4 checkpoint is required
AklrGlm53Model is built with 75 AklrGateLinear, 78 AklrGlm53DecoderLayer, 3 AklrSiluAndMul
```

### 4.2 一步推理由谁计算

| 这一步 | 由谁计算 |
|---|---|
| 启动时加了 `--monokernel`，并且这一步是整步的块支持的 | 整步的块，见 4.3 |
| 其他的 step，或者启动时没有加 `--monokernel` | vLLM 的 `forward` |
| vLLM 的 `forward` 运行到 AKLR 的一个块 | 有合格的 kernel 就运行 kernel，否则运行 vLLM 原来的方法 |
| 当前配置不支持的块 | 这个位置本来就是 vLLM 的类 |

### 4.3 整步的块

整步的块接管一整步推理，称为 mono。GLM-5.3 的 mono 有自己的文档，见 [glm53/mono/README.md](glm53/mono/README.md)。这里只说明它怎么接进 `model.py`。

vLLM 没有给 plugin 提供 mono 的入口。`--monokernel` 只是一个开关，vLLM 自带的各个模型自己读取它。所以入口要做的三件事，由 AKLR 的模型类来做：

```python
class AklrGlm53Model(DeepseekV32Model):
    def __init__(self, *, vllm_config, prefix=""):
        ...
        self.monokernel = vllm_config.kernel_config.monokernel      # --monokernel
        self.mono = None
        if self.monokernel:
            reasons = mono_spec.config_disable_reasons(vllm_config) # 1 启动时检查配置
            if reasons:
                raise ValueError("--monokernel cannot run this setup: " + "; ".join(reasons))

    def process_weights_after_loading(self):       # vLLM 在权重加载和处理完之后调用
        if self.monokernel:
            self.mono = mono_spec.build(self)                       # 2 创建 MonoRunner

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if self.mono is not None and self.mono.supports_step(positions, inputs_embeds):   # 3 判断这一步是否交给 mono
            return self.mono.forward(input_ids, positions, intermediate_tensors, inputs_embeds)
        return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)
```

mono 与其他的块有两点不同：

- 它要由启动 vLLM 的人打开。不加 `--monokernel` 就没有 mono。
- 它不退回 vLLM 的代码。加了 `--monokernel`，而配置不支持或者缺少 kernel 时，服务报错退出，报错里写明原因。

### 4.4 模型被 torch.compile 编译时

`dispatcher` 在编译过的代码里仍然是每次调用时选 kernel。例外和原因见 [../README.md](../README.md) 第 5 节。
