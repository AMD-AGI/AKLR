# vLLM plugin：`pluggable_layers/`

## 1 接管什么

`pluggable_layers/` 接管 vLLM 里各个模型通用的层类，也就是 `vllm/model_executor/layers/` 下继承 `PluggableLayer` 的类，例如 `GateLinear`、`RowParallelLinear`。

层类像一个 torch module：它有权重，自己负责加载权重；它的 `forward` 里有好几步，会调用别的 module。

AKLR 为要接管的类写一个子类，登记给 vLLM。之后 vLLM 在任何地方创建这个类的对象时，创建出来的都是 AKLR 的子类。子类只重写由算子接管的方法：这个方法被调用时，如果有合格的 kernel 就运行 kernel，否则运行 vLLM 原来的方法。

vLLM 按类名替换，所以所有用到这个类的模型都受影响。只替换这一个类，不包括它的子类。安装 AKLR 之后自动生效。

算子、kernel、合格这些概念，见 [../../../core/README.md](../../../core/README.md)。

## 2 新增一个算子

下面以 `gate_linear/` 为例，它接管 vLLM 的 `GateLinear`。

**第 1 步：建目录。** vLLM 的一个文件对应这里的一个目录，名字相同。这个文件里的类共用这个目录。复用已有算子的类和该算子放在一起，例如 `LogitsProcessor` 的本地投影使用 `linear/` 的 `ReplicatedLinear`：

```
pluggable_layers/gate_linear/    对应 vllm/model_executor/layers/fused_moe/router/gate_linear.py
├── pluggable_layer.py    AKLR 的子类，vLLM 的一个类对应一个子类
├── operator.py           算子
├── reference.py
├── baseline.py
├── initializer.py
├── workloads/、traces/
└── impls/、results/
```

这个目录，以及它里面放 Python 文件的每个子目录，都要有一个 `__init__.py`，可以是空文件。没有它，框架找不到这个目录，也不会报错。

新增算子不需要修改这个目录以外的任何文件。

**第 2 步：写算子，以及它的 Reference、Baseline、Initializer。** 写法见 [../../../core/README.md](../../../core/README.md) 第 2 节。这里有三点要注意：

- 算子的输入，要包括计算用到的全部东西：被接管的方法的参数，以及计算时从对象上读取的权重和配置。例如 `GateLinear` 的算子，输入是 `forward` 的参数 `x`，加上对象上的 `weight`、`bias`、`out_dtype`、`return_bias`。
- Baseline 调用 vLLM 原来的方法。vLLM 会按是否打开 AITER 选实现的，在 `run` 里自己设置，结束时还原，写法见 [`glm53/layers/mlp/baseline.py`](../models/glm53/layers/mlp/baseline.py)。
- `operator.py`、`baseline.py` 等文件不在文件开头 import `vllm`，需要时写在函数里面。在没有安装 vLLM 的环境里，这些文件也会被 import，例如在 SGLang 的镜像里评测全部 kernel 时。所以子类不能写在 `operator.py` 里，要单独放在 `pluggable_layer.py` 里。

**第 3 步：写子类。** 子类写在 `pluggable_layer.py` 里，用 `@vllm_pluggable_layer` 声明它代替 vLLM 的哪个类：

```python
@vllm_pluggable_layer(
    target="vllm.model_executor.layers.fused_moe.router.gate_linear.GateLinear", version="==0.35.0"
)
class AklrGateLinear(GateLinear):
    def forward(self, x):
        args = (x, getattr(self, "weight", None), self.bias, self.out_dtype, self.return_bias)
        choice = select(operator.GateLinear, args, {})
        if choice is None:
            return GateLinear.forward(self, x)
        output = _kernel_output(choice.run(*args))
        return (output, None) if self.return_bias else output
```

- `target`：vLLM 的类，写成“定义它的 Python 模块.类名”。
- `version`：这个子类适用于哪些版本的 vLLM。vLLM 的版本不符时不登记，日志里写明原因。
- `GateLinear` 用 `select` 选择 kernel，以便只在命中时处理可选输出。评测允许省略末尾的 `None`。[这里的 _kernel_output](gate_linear/pluggable_layer.py) 取出输出张量，再由层按 `return_bias` 还原返回格式。未命中时直接调用原方法。
- `forward` 里，`x` 来自方法的参数，其余的输入从对象上原样读取。

**第 4 步：写 kernel，并评测。** kernel 文件放在 `impls/<架构>/` 下，格式见 [../../../core/README.md](../../../core/README.md) 第 3 节。评测的方法见 [../../../evaluation/README.md](../../../evaluation/README.md)。

```bash
python3 -m aklr evaluate \
    --kernels aklr/plugins/vllm/pluggable_layers/gate_linear/impls/gfx942/<编号>.json \
    --repeats 3 --out <目录>
```

**第 5 步：在真实的服务里验证。** 打开和关闭 AKLR（`AKLR_PLUGIN=0`）各启动一次服务，比较整体的速度和准确率。

## 3 规则

### 3.1 框架检查的

plugin 加载时检查每个子类。下面任何一项不满足就报错，vLLM 启动失败：

1. `target` 是 vLLM 的一个层类（继承 `PluggableLayer`），写成“定义它的 Python 模块.类名”。
2. 子类只继承目标类，中间不隔别的类。
3. 子类里定义的每个方法（`__init__` 除外），目标类里都有，并且参数相同。子类至少定义一个这样的方法。
4. 一个类名只有一个声明。vLLM 是按类名替换的。
5. 没有别的 plugin 在 AKLR 之前登记了同一个类。如果有，启动 vLLM 的人要用 `VLLM_PLUGINS` 选择只加载其中一个，只加载 AKLR 是 `VLLM_PLUGINS=aklr`。

### 3.2 写子类时要遵守的

这些框架不检查，由 review 检查：

1. 普通调用直接使用 `dispatcher`。依赖运行时状态的方法可以先提取本次调用的参数并判断支持范围，再分发一次。需要单独处理 kernel 的可选输出、保留 vLLM 原有的图捕获边界，或 dispatcher 的图算子无法表达返回值与可写输入的别名关系时，使用 `select`，未命中和编译时走原方法。回退必须在首次写入或通信之前决定。
2. 输入可以来自原方法参数、对象属性（如 `self.gate.weight`）、当前 ForwardContext 或共享缓冲区。只提取必要的张量、视图和标量，保留存储关系，避免数值计算、复制和设备同步。运行时依赖必须显式建模，离线评测能从输入恢复原生调用并验证状态写回。
3. 重写的方法要整个接管，算子负责这个方法里的全部步骤。例如 `RowParallelLinear.forward` 依次是：按卡切分输入，做 GEMM，在第 0 张卡上加 bias，多卡之间 all-reduce。算子要负责这全部四步。只替换其中某一步的，不用这种接管方式。
4. 不修改构造和权重加载。`__init__` 里只多创建一个 `dispatcher`。这也是 vLLM 对层类的要求：子类继承原来的类，构造参数和权重加载的方式不变。
5. 重写哪个方法，由这个算子自己决定。层类的 `forward` 就是它的实现，没有按硬件分发，所以一般重写 `forward`。
6. 接管线性层（继承 vLLM 的 `LinearBase`）时，算子要重写 `fingerprint`，把不是张量的输入换成它的类型，写法见 [linear/operator.py](linear/operator.py)。vLLM 的融合 kernel 会把已经量化好的输入放在 `QuantizedActivation` 对象里传给线性层，它不能哈希，默认的 `fingerprint` 会让 `select` 报错。换成类型之后，`supports` 会拒绝这次调用，运行 vLLM 的原方法。

### 3.3 支持多个版本的 vLLM

一个类要支持多个版本的 vLLM 时，每个版本的子类都写在同一个 `pluggable_layer.py` 里，各自声明版本。如果新版本的 vLLM 移动了被继承的类，就按版本 import，子类也写在判断里面：

```python
from aklr.core.platform.versions import unsatisfied_requirements

if not unsatisfied_requirements({"vllm": "==0.35.0"}):
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    @vllm_pluggable_layer(
        target="vllm.model_executor.layers.fused_moe.router.gate_linear.GateLinear", version="==0.35.0"
    )
    class AklrGateLinear(GateLinear):
        ...
```

## 4 工作方式

### 4.1 登记和调用

1. plugin 加载时，检查每个声明的子类，用 vLLM 的 `PluggableLayer.register_oot` 登记。
2. vLLM 创建模型时，每创建一个 `GateLinear`，实际创建的是 `AklrGateLinear`。
3. 每次调用被重写的方法，`dispatcher` 或 `select` 根据这次调用的输入选 kernel。选到了就运行 kernel；选不到就运行这个对象原来的方法，与没有安装 AKLR 时相同。怎么选，见 [../../../core/README.md](../../../core/README.md) 第 5 节。

别的模型也会用到 `AklrGateLinear`。它们没有合格的 kernel 时，运行的是原来的方法。

### 4.2 带多卡通信的层

vLLM 里层的 `forward` 常常带有多卡通信，例如 `RowParallelLinear.forward` 是 GEMM 加 all-reduce。这种层用 core 的多卡算子（`DistOperator`）来接管，见 [../../../core/README.md](../../../core/README.md) 第 2.5 节。vLLM 的每张卡是一个进程，各自创建自己的对象，各自选择 kernel。

要求是各张卡的选择必须相同：要么都运行 kernel，要么都运行原来的方法。各张卡的输入不完全相同时，例如 `RowParallelLinear` 只在第 0 张卡上加 bias，算子的定义要保证这种差别不会让各张卡选出不同的结果。

### 4.3 模型被 torch.compile 编译时

`dispatcher` 在编译过的代码里仍然是每次调用时选 kernel。例外和原因见 [../README.md](../README.md) 第 5 节。
