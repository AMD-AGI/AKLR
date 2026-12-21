# SGLang plugin：`models/`

## 1 接管什么

`models/` 接管 SGLang 里一个架构的模型类。架构是模型的 HF 配置里的 architecture，例如 `GlmMoeDsaForCausalLM`。架构相同的模型用同一个类，例如 GLM-5.2 和 GLM-5.3。

SGLang 有一张注册表，按架构名找到模型类。AKLR 为一个架构登记自己的模型类之后，SGLang 创建这个架构的模型时，用的就是 AKLR 的类。模型由 AKLR 的类来创建，所以模型里每个位置放什么，由 AKLR 的类决定。

模型里的一部分称为块，例如 MoE、解码层。AKLR 可以把一个块换成自己的类，块的计算由算子接管。

按架构名替换，只影响这个架构的模型。安装 AKLR 之后自动生效。

算子、kernel、合格这些概念，见 [../../../core/README.md](../../../core/README.md)。

## 2 新增一个模型

下面以 `glm53/` 为例。

**第 1 步：建目录。** 一个模型一个目录：

```
models/glm53/
├── model.py              模型类、它内部的模型和解码层
└── layers/
    └── moe/              MoE 这一块
        ├── layer.py      MoE 类
        ├── operator.py   它的算子，以及 baseline.py、reference.py、initializer.py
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

**第 3 步：写块。** 每个块是一个类，继承 SGLang 原来的类，写在 `layers/<块>/layer.py` 里。它的算子和 Reference、Baseline、Initializer 放在同一个目录里，写法见 [../../../core/README.md](../../../core/README.md) 第 2 节。

每个块要回答三个问题：

| 什么时候 | 问题 | 回答“不”的时候 |
|---|---|---|
| 创建模型时 | 这个模型的配置和权重的格式，这个块支持吗 | 这个位置用 SGLang 原来的类 |
| 创建这个块的对象时 | 这台 server 的设置，这个块支持吗。例如 TP 的大小、是否开了 expert parallel | 这个位置仍然是 AKLR 的类，但每次调用都运行 SGLang 原来的方法 |
| 每次调用时 | 这次调用，有合格的 kernel 吗 | 运行 SGLang 原来的方法 |

- 第一个问题由块的 `config_disable_reasons` 回答。它返回不支持的原因，没有原因就是支持。`model.py` 里的 `MOES` 列出 AKLR 的 MoE 类，创建模型时使用第一个支持的类；都不支持时使用 SGLang 自己的 MoE。
- 第二个问题在块的构造函数里检查。
- 第三个问题由 core 的 `dispatcher` 回答。块只接管算子描述的那一种调用，其他的调用仍然运行 SGLang 原来的方法。

三种情况下，原因都会写进日志。

**第 4 步：写 kernel，并评测。** kernel 文件放在块的 `impls/<GPU 架构>/` 下，格式见 [../../../core/README.md](../../../core/README.md) 第 3 节。评测的方法见 [../../../evaluation/README.md](../../../evaluation/README.md)。

```bash
python3 -m aklr evaluate \
    --kernels aklr/plugins/sglang/models/glm53/layers/moe/impls/gfx942/<编号>.json \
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

1. 一个块支持哪些配置，写在这个块自己的类里，不写在 `model.py` 里，也不写在别的块里。
2. 某个块不支持当前的配置或设置时，只有这个块运行 SGLang 的代码，别的块不受影响。
3. 属于这个模型的代码都放在它自己的目录里。两个模型有相似的代码时各写各的，不抽成公共的。
4. 模型的目录之间不互相 import。core 和 evaluation 的代码不依赖任何模型的目录。这一条由 lint 检查，见 [../../../../docs/code_style.md](../../../../docs/code_style.md) 第 2 节。
5. 一个模型只通过自己的架构名接入 SGLang，不修改 SGLang 里别的模型也在用的东西。
6. 模型目录里怎么组织，由这个模型自己决定。

## 4 工作方式

plugin 加载时，用 SGLang 的 `ModelRegistry.register(目录, overwrite=True)` 登记模型类。

写模型类时需要知道：

1. SGLang 的 `DeepseekV2ForCausalLM`、`DeepseekV2Model`、`DeepseekV2DecoderLayer` 在构造函数里写死了下一层的类名，没有替换的入口。所以 `model.py` 里这三个类的构造函数是照着 SGLang 1.0.0 抄写的，只改了需要替换的类。SGLang 升级之后，要对照新版本重新抄写。
2. 模型类内部的模型和解码层，也与 SGLang 的类同名（`DeepseekV2Model`、`DeepseekV2DecoderLayer`）。原因是 SGLang 有几处代码按类名来决定做法，例如 two batch overlap 按解码层的类名选择做法。
3. 不管安装的是哪个版本的 SGLang，`model.py` 都会被导入。如果新版本的 SGLang 移动了它导入的模块，plugin 加载时会报错，后果见第 3 节。这时可以先用 `AKLR_PLUGIN_SGLANG=0` 关闭 SGLang plugin。
