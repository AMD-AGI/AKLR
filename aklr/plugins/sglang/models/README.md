# SGLang plugin：`models/`

## 1 接管什么

`models/` 接管 SGLang 里一个架构的模型类。架构是模型的 HF 配置里的 architecture，例如 `GlmMoeDsaForCausalLM`。架构相同的模型用同一个类，例如 GLM-5.2 和 GLM-5.3。

SGLang 有一张注册表，按架构名找到模型类。AKLR 为一个架构登记自己的模型类之后，SGLang 创建这个架构的模型时，用的就是 AKLR 的类。模型由 AKLR 的类来创建，所以模型里每个位置放什么，由 AKLR 的类决定。

模型里的一部分称为块，例如 MoE、解码层。AKLR 可以把一个块换成自己的类，块的计算由算子接管。

按架构名替换，只影响这个架构的模型。安装 AKLR 之后自动生效。

算子、kernel、合格这些概念，见 [../../../core/README.md](../../../core/README.md)。

## 2 新增一个模型

目标是让这个模型在这款 GPU 上做到最快。块怎么划分、一个算子接管多大一段计算、怎么接进 SGLang，都由这个目标决定，由每个模型自己设计。已有的模型是例子，不是模板。

下面以 `glm53/` 的 MoE 为例，说明要写哪些文件。

**第 1 步：建目录。** 一个模型一个目录：

```
models/glm53/
├── model.py              模型类
└── moe/                  MoE 这一块
    ├── layer.py          MoE 类
    ├── operator.py       它的算子，以及 baseline.py、reference.py、initializer.py
    ├── workloads/、traces/
    └── impls/、results/
```

这个目录，以及它里面放 Python 文件的每个子目录，都要有一个 `__init__.py`，可以是空文件。没有它，框架找不到这个目录，也不会报错。

**第 2 步：写模型类。** 模型类写在 `model.py` 里，用 `@sgl_model` 声明它代替哪个架构的模型类：

```python
@sgl_model(architecture="GlmMoeDsaForCausalLM", version="==1.0.0")
class GlmMoeDsaForCausalLM(glm4_moe.GlmMoeDsaForCausalLM):
    ...


EntryClass = GlmMoeDsaForCausalLM
```

- `architecture`：架构名。
- `version`：这个类适用于哪些版本的 SGLang。SGLang 的版本不符时，这个类不会被登记，日志里写明原因。
- `EntryClass` 是 SGLang 自己的约定。SGLang 的注册表通过它找到模型类，并且把类名当作架构名。所以模型类必须与架构同名。

**第 3 步：写块。** 每个块是一个类，继承 SGLang 原来的类，写在 `<块>/layer.py` 里。它的算子和 Reference、Baseline、Initializer 放在同一个目录里，写法见 [../../../core/README.md](../../../core/README.md) 第 2 节。

下面两种情况要运行 SGLang 的代码，并把原因写进日志：

| 情况 | 怎么办 |
|---|---|
| 这个块不支持这个模型的配置、权重的格式，或者这台 server 的设置。例如 TP 的大小、是否开了 expert parallel | 这个块一直运行 SGLang 的代码 |
| 这次调用没有合格的 kernel | 只有这次调用运行 SGLang 的代码 |

第二种情况由 core 的 `select` 或 `dispatcher` 判断。块只接管算子描述的那一种调用。

**第 4 步：写 kernel，并评测。** kernel 文件放在块的 `impls/<GPU 架构>/` 下，格式见 [../../../core/README.md](../../../core/README.md) 第 3 节。评测的方法见 [../../../evaluation/README.md](../../../evaluation/README.md)。

```bash
python3 -m aklr evaluate \
    --kernels aklr/plugins/sglang/models/glm53/moe/impls/gfx942/<编号>.json \
    --repeats 3 --out <目录>
```

**第 5 步：在真实的服务里验证。** 打开和关闭 AKLR（`AKLR_PLUGIN=0`）各启动一次服务，比较整体的速度和准确率。

## 3 规则

### 3.1 框架检查的

plugin 加载时检查每个模型类。下面任何一项不满足，plugin 就报错，`models/` 下的模型类一个都不登记：

1. SGLang 里有这个架构的模型。
2. 模型类继承 SGLang 给这个架构的模型类。
3. 一个架构只有一个声明。
4. 没有别的 plugin 在 AKLR 之前登记了同一个架构。如果有，启动 SGLang 的人要用 `SGLANG_PLUGINS` 选择只加载其中一个。
5. 目录的 `EntryClass` 列出的类，正好是这个目录里声明的类。

SGLang 不会因为 plugin 报错而停止启动。它把错误写进启动日志（`Failed to execute general plugin: aklr`），然后继续启动。这时 `models/` 以及在它之后登记的 `monokernels/` 都不生效，SGLang 用它自己的模型类；在它之前登记的 aiter plugin、`kernels/`、`layers/` 仍然生效。

### 3.2 边界

模型目录要遵守下面的边界。这些框架不检查，由 review 检查：

1. 一个块支持哪些配置，写在这个块自己的 `layer.py` 里，不写在 `model.py` 里，也不写在别的块里。
2. 某个块不支持当前的配置或设置时，只有这个块运行 SGLang 的代码，别的块不受影响。
3. 属于这个模型的代码都放在它自己的目录里。两个模型有相似的代码时各写各的，不抽成公共的。
4. 模型的目录之间不互相 import。core 和 evaluation 的代码不依赖任何模型的目录。
5. 一个模型只通过自己的架构名接入 SGLang，不修改 SGLang 里别的模型也在用的东西。
6. 模型目录里怎么组织，由这个模型自己决定。

## 4 工作方式

plugin 加载时，用 SGLang 的 `ModelRegistry.register(目录, overwrite=True)` 登记模型类。

写模型类时需要知道：

1. SGLang 的有些模型在构造函数里写死了下一层的类名，没有替换的入口，例如 `DeepseekV2ForCausalLM`、`DeepseekV2Model`、`DeepseekV2DecoderLayer`。
2. 如果要自己写内部的模型或解码层，类名要与 SGLang 的相同。原因是 SGLang 有几处代码按类名来决定做法，例如 two batch overlap 按解码层的类名选择做法。
3. 不管安装的是哪个版本的 SGLang，`model.py` 都会被导入。如果新版本的 SGLang 移动了它导入的模块，plugin 加载时会报错，后果见第 3 节。这时可以先用 `AKLR_PLUGIN_SGLANG=0` 关闭 SGLang plugin。
