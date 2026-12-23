# vLLM plugin：`custom_ops/`

## 1 接管什么

`custom_ops/` 接管 vLLM 里各个模型通用的算子类，也就是 `vllm/model_executor/layers/` 下继承 `CustomOp` 的类，例如 `SiluAndMul`、`RMSNorm`。

算子类像一个函数：输入张量，输出张量，做一次计算，一般没有权重。vLLM 为每种硬件写一个实现：`forward_native`、`forward_cuda`、`forward_hip`。

AKLR 为要接管的类写一个子类，登记给 vLLM。之后 vLLM 在任何地方创建这个类的对象时，创建出来的都是 AKLR 的子类。子类只重写由算子接管的方法：这个方法被调用时，如果有合格的 kernel 就运行 kernel，否则运行 vLLM 原来的方法。

vLLM 按类名替换，所以所有用到这个类的模型都受影响。只替换这一个类，不包括它的子类。安装 AKLR 之后自动生效。

算子、kernel、合格这些概念，见 [../../../core/README.md](../../../core/README.md)。

## 2 新增一个算子

下面以 `activation/` 为例，它接管 vLLM 的 `SiluAndMul`。

**第 1 步：建目录。** vLLM 的一个文件对应这里的一个目录，名字相同。这个文件里的类共用这个目录：

```
custom_ops/activation/    对应 vllm/model_executor/layers/activation.py
├── custom_op.py    AKLR 的子类，vLLM 的一个类对应一个子类
├── operator.py     算子
├── reference.py
├── baseline.py
├── initializer.py
├── workloads/、traces/
└── impls/、results/
```

这个目录，以及它里面放 Python 文件的每个子目录，都要有一个 `__init__.py`，可以是空文件。没有它，框架找不到这个目录，也不会报错。

新增算子不需要修改这个目录以外的任何文件。

**第 2 步：写算子，以及它的 Reference、Baseline、Initializer。** 写法见 [../../../core/README.md](../../../core/README.md) 第 2 节。这里有四点要注意：

- 算子的输入，要包括计算用到的全部东西：被接管的方法的参数，以及计算时从对象上读取的权重和配置。
- Baseline 调用 vLLM 原来的方法。vLLM 在 AMD GPU 上默认运行哪个实现，Baseline 就调用哪个。
- Baseline 的执行方式也要和服务里一样。它继承 [../vllm_baseline.py](../vllm_baseline.py) 的 `VllmBaseline`，写明 `compiled`，并在同一行注释里写依据，写法见 [activation/baseline.py](activation/baseline.py)。
  - 先查用到这个类的语言模型。模型类带有 `@support_torch_compile` 时，vLLM 默认用 `torch.compile` 编译它，相邻的几个 op 会融合成一个 kernel；不带时，op 逐个执行。
  - 由几个 torch op 组成，并且有语言模型会编译它：写 `compiled = True`，注释写模型类的名字，再用 `self.as_served(...)` 调用 vLLM 的方法。漏写的话，Baseline 比服务里慢，kernel 的加速比会虚高。
  - 只有一个 op、调用现成的 kernel、vLLM 自己已经编译了它、只有视觉编码器用它，或者用它的模型都不编译：写 `compiled = False`，注释写是哪一种。
  - 写了 `True`，还要检查 Reference。vLLM 的测试多数是和逐个执行的 `forward_native` 比，没有测编译后的结果。先保留官方的计算公式，要求完全相等的判据换成官方的容差。实测编译后的结果仍超出容差时，才改成用 float32 计算、最后舍入一次，并在 docstring 里写明官方测试没有覆盖编译后的结果。
  - lint 检查有没有写标记和依据，不能判断写得对不对。对不对由 reviewer 确认。
- `operator.py`、`baseline.py` 等文件不在文件开头 import `vllm`，需要时写在函数里面。在没有安装 vLLM 的环境里，这些文件也会被 import，例如在 SGLang 的镜像里评测全部 kernel 时。所以子类不能写在 `operator.py` 里，要单独放在 `custom_op.py` 里。

```python
class SiluAndMul(Operator):
    name = "vllm.silu_and_mul@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        inputs={"x": ...},
        outputs={"out": ...},
    )
```

**第 3 步：写子类。** 子类写在 `custom_op.py` 里，用 `@vllm_custom_op` 声明它代替 vLLM 的哪个类：

```python
@vllm_custom_op(target="vllm.model_executor.layers.activation.SiluAndMul", version="==0.35.0")
class AklrSiluAndMul(SiluAndMul):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(operator.SiluAndMul, fallback=super().forward)

    def forward(self, x):
        return self._dispatch(x)
```

- `target`：vLLM 的类，写成“定义它的 Python 模块.类名”。vLLM 里有同名的类，例如两个文件里各有一个 `SiluAndMul`，所以要写完整。
- `version`：这个子类适用于哪些版本的 vLLM。vLLM 的版本不符时不登记，日志里写明原因。
- `dispatcher` 负责选择 kernel。`fallback` 是这个对象原来的方法，没有合格的 kernel 时运行它。每个对象创建一个 `dispatcher`。

**第 4 步：写 kernel，并评测。** kernel 文件放在 `impls/<架构>/` 下，格式见 [../../../core/README.md](../../../core/README.md) 第 3 节。评测的方法见 [../../../evaluation/README.md](../../../evaluation/README.md)。

```bash
python3 -m aklr evaluate \
    --kernels aklr/plugins/vllm/custom_ops/activation/impls/gfx942/<编号>.json \
    --repeats 3 --out <目录>
```

**第 5 步：在真实的服务里验证。** 打开和关闭 AKLR（`AKLR_PLUGIN=0`）各启动一次服务，比较整体的速度和准确率。

## 3 规则

### 3.1 框架检查的

plugin 加载时检查每个子类。下面任何一项不满足就报错，vLLM 启动失败：

1. `target` 是 vLLM 的一个算子类（继承 `CustomOp`），写成“定义它的 Python 模块.类名”。
2. 子类只继承目标类，中间不隔别的类。
3. 子类里定义的每个方法（`__init__` 除外），目标类里都有，并且参数相同。子类至少定义一个这样的方法。`forward` 是例外：算子类自己的 `forward` 接受任意参数，所以子类的 `forward` 按目标类的 `forward_native` 的参数来检查。
4. 一个类名只有一个声明。vLLM 是按类名替换的。
5. 没有别的 plugin 在 AKLR 之前登记了同一个类。如果有，启动 vLLM 的人要用 `VLLM_PLUGINS` 选择只加载其中一个，只加载 AKLR 是 `VLLM_PLUGINS=aklr`。

### 3.2 写子类时要遵守的

这些框架不检查，由 review 检查：

1. 重写的方法里只有一句：调用 `dispatcher`。前后不加别的代码。
2. 传给算子的只能是这个方法的参数，或者对象上原样的属性，包括它包含的 module 上的属性，例如 `self.gate.weight`。不能先加工再传。
3. 重写的方法要整个接管，算子负责这个方法里的全部步骤。只替换其中某一步的，不用这种接管方式。
4. 不修改构造和权重加载。`__init__` 里只多创建一个 `dispatcher`。
5. 重写哪个方法，由这个算子自己决定。原则是：vLLM 在 AMD GPU 上默认运行哪个实现，就重写哪个。见 4.2。

### 3.3 支持多个版本的 vLLM

一个类要支持多个版本的 vLLM 时，每个版本的子类都写在同一个 `custom_op.py` 里，各自声明版本。如果新版本的 vLLM 移动了被继承的类，就按版本 import，子类也写在判断里面：

```python
from aklr.core.platform.versions import unsatisfied_requirements

if not unsatisfied_requirements({"vllm": "==0.35.0"}):
    from vllm.model_executor.layers.activation import SiluAndMul

    @vllm_custom_op(target="vllm.model_executor.layers.activation.SiluAndMul", version="==0.35.0")
    class AklrSiluAndMul(SiluAndMul):
        ...
```

## 4 工作方式

### 4.1 登记和调用

1. plugin 加载时，检查每个声明的子类，用 vLLM 的 `CustomOp.register_oot` 登记。
2. vLLM 创建模型时，每创建一个 `SiluAndMul`，实际创建的是 `AklrSiluAndMul`。
3. 每次调用被重写的方法，`dispatcher` 根据这次调用的输入选 kernel。选到了就运行 kernel；选不到就运行这个对象原来的方法，与没有安装 AKLR 时相同。怎么选，见 [../../../core/README.md](../../../core/README.md) 第 5 节。

别的模型也会用到 `AklrSiluAndMul`。它们没有合格的 kernel 时，运行的是原来的方法。

### 4.2 重写哪个方法

算子类的 `forward` 只负责分发：这个算子处于启用状态时运行 `forward_hip`，否则运行 `forward_native`。在 AMD GPU 上，vLLM 默认只启用少数几个算子，例如 `quant_fp8`、`grouped_topk`、`sparse_attn_indexer`。其余的没有启用，例如 `SiluAndMul`、`RMSNorm`。

- 默认启用的算子运行的是 `forward_hip`，重写 `forward_hip`。vLLM 的官方文档给 plugin 的例子，也是重写具体平台的方法。
- 默认没有启用的算子运行的是 `forward_native`，vLLM 可能在创建对象时用 torch.compile 编译它。`AklrSiluAndMul` 重写的是 `forward`，整个分发都由它代替。

### 4.3 模型被 torch.compile 编译时

`dispatcher` 在编译过的代码里仍然是每次调用时选 kernel。例外和原因见 [../README.md](../README.md) 第 5 节。
