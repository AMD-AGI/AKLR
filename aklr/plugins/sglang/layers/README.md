# SGLang plugin：`layers/`

## 1 接管什么

`layers/` 接管 SGLang 里各个模型共用的层，也就是 `sglang.srt.layers` 下的类。

AKLR 为要接管的类写一个子类。plugin 加载之后，SGLang 创建这个类的对象时，创建出来的都是 AKLR 的子类。子类只重写由算子接管的方法：这个方法被调用时，如果有合格的 kernel 就运行 kernel，否则运行 SGLang 原来的方法。

替换的是这个类本身，所以所有用到它的模型都受影响。安装 AKLR 之后自动生效。

算子、kernel、合格这些概念，见 [../../../core/README.md](../../../core/README.md)。

## 2 新增一个算子

下面以 `activation/` 为例，它接管 SGLang 的 `SiluAndMul`。

**第 1 步：建目录。** 目录对应 SGLang 的源文件：把 `sglang/srt/layers/` 之后的路径原样搬到 `layers/` 下，去掉 `.py`。例如 `sglang/srt/layers/attention/qsa/qsa_indexer.py` 里的类，目录是 `layers/attention/qsa/qsa_indexer/`。这个文件里的类被接管时共用这个目录。目录不能自己起名，完整的规则见第 3.1 节第 6 条。

```
layers/activation/    对应 sglang/srt/layers/activation.py
├── layer.py          AKLR 的子类，SGLang 的一个类对应一个子类
├── operator.py       算子
├── reference.py
├── baseline.py
├── initializer.py
├── workloads/、traces/
└── impls/、results/
```

从 `layers/` 到这个目录的每一层都要有一个 `__init__.py`，里面至少写上两行许可证声明，空文件过不了 lint。没有它，框架找不到这个目录。

除了这个目录，以及它上面各层目录里还没有的 `__init__.py`，还要在 [../PLUGIN_LIST.md](../PLUGIN_LIST.md) 第 2 节加一行，不加的话 lint 会报错。别的文件不用改。

**第 2 步：写算子，以及它的 Reference、Baseline、Initializer。** 写法见 [../../../core/README.md](../../../core/README.md) 第 2 节。这里有四点要注意：

- 算子的输入，是要接管的那个方法的参数，加上方法从对象上读的张量和配置，例如权重。
- 方法的参数是 SGLang 的对象时，算子的输入写对象里的张量，名字和对象里的相同。
- Baseline 调用 SGLang 原来的方法。SGLang 在 AMD GPU 上默认运行哪个实现，Baseline 就调用哪个。
- `operator.py`、`baseline.py` 等文件不在文件开头 import `sglang`，需要时写在函数里面。这样没有安装 SGLang 时，AKLR 也能加载。

**第 3 步：写子类。** 子类写在 `layer.py` 里，用 `@sgl_layer` 声明它代替 SGLang 的哪个类：

```python
@sgl_layer(target="sglang.srt.layers.activation.SiluAndMul", version="==1.0.0")
class AklrSiluAndMul(SiluAndMul):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(operator.SiluAndMul, fallback=super().forward_cuda)

    def forward_cuda(self, x):
        return self._dispatch(x)
```

- `target`：SGLang 的类，写成“定义它的 Python 模块.类名”。
- `version`：这个子类适用于哪些版本的 SGLang。SGLang 的版本不符时不替换，日志里写明原因。
- `dispatcher` 选 kernel，没有合格的就运行 `fallback`。算子的输入和方法的参数不同时，改用 `select`：它只选 kernel，没选到时自己调用 SGLang 原来的方法。例子见 `attention/linear/kda_backend/`。
- 子类只重写由算子接管的方法，其余的方法都用 SGLang 的。可以重写以下划线开头的内部方法。
- 重写哪个方法，由这个算子自己决定。原则是：SGLang 在 AMD GPU 上默认运行哪个实现，就重写哪个。例如 `SiluAndMul` 默认运行 `forward_cuda`，所以重写 `forward_cuda`。
- `__init__` 只用来创建子类自己的东西，例如 dispatcher。参数原样传给 SGLang 的构造函数。
- 调用 SGLang 原来的方法时用 `super()`，不要写成 `SiluAndMul.forward_cuda`。因为替换之后，这个文件里 `SiluAndMul` 这个名字指的也是 AKLR 的子类。

**第 4 步：写 kernel，并评测。** kernel 文件放在 `impls/<架构>/` 下，格式见 [../../../core/README.md](../../../core/README.md) 第 3 节。评测的方法见 [../../../evaluation/README.md](../../../evaluation/README.md)。

```bash
python3 -m aklr evaluate \
    --kernels aklr/plugins/sglang/layers/activation/impls/gfx942/<编号>.json \
    --repeats 3 --out <目录>
```

**第 5 步：在真实的服务里验证。** 打开和关闭 AKLR（`AKLR_PLUGIN=0`）各启动一次服务，比较整体的速度和准确率。

## 3 规则

### 3.1 程序检查的

1. 目标是 `sglang.srt.layers` 下的一个公开的类，写成“定义它的 Python 模块.类名”。
2. 子类只继承目标类，中间不隔别的类。
3. 子类里定义的每个方法（`__init__` 除外），目标类里都有，并且参数相同。子类至少定义一个这样的方法。
4. 子类里与目标类同名的东西只能是方法。例如不能写 `priority = ...`，因为它决定 SGLang 的 `forward` 按什么顺序选择实现。子类自己新起的名字可以有，例如常量。
5. 在同一个版本的 SGLang 下，一个目标只有一个声明。
6. `layers/` 下的目录对应 SGLang 的源文件：
   - 算子目录对应它接管的类所在的源文件：`sglang.srt.layers.activation` 里的类，子类在 `layers/activation/layer.py` 里，算子在 `layers/activation/operator.py` 里。有 `operator.py` 的目录称为算子目录，算子目录里都有 `layer.py`。
   - 类定义在一个包的 `__init__.py` 里时，算子目录是这个包对应的目录。例如 `sglang/srt/layers/layer_boundary/residual/__init__.py` 里的类，目录是 `layers/layer_boundary/residual/`。这个包里其他文件的算子目录在它下面。
   - 通向算子目录的中间目录里只有一个 `__init__.py`，例如 `layers/attention/`。`layers/` 下没有别的目录：不能有不对应 SGLang 源文件的目录，也不能有里面没有算子的目录。
   - 算子目录里面能有什么，每个模块都一样，见 [../../../core/README.md](../../../core/README.md) 第 1 节。
   - `target` 直接写成字符串，不写成变量或拼接出来的字符串。
7. `layer.py` 里只能用 `dispatcher` 或 `select` 选 kernel，不能 import kernel 直接调用，SGLang 的也不行（`sglang.kernels`）。
8. `layer.py` 里不能替换 SGLang 的函数或方法，例如 `Runner.load = ...`。只能用 `@sgl_layer` 接管。

第 6、7、8 条由 lint 检查，不需要安装 SGLang。第 6 条是这个模块自己的目录规则，见 [../../README.md](../../README.md) 第 2 节。

plugin 加载时检查第 1 到 5 条。任何一条不满足，plugin 就报错，`layers/` 下的子类一个都不登记。

SGLang 不会因为 plugin 报错而停止启动。它把错误写进启动日志（`Failed to execute general plugin: aklr`），然后继续启动。这时 `layers/` 以及在它之后登记的 `models/`、`monokernels/` 都不生效，在它之前登记的 aiter plugin 和 `kernels/` 仍然生效。

### 3.2 review 检查的

重写一个方法，就由 kernel 把它整个算完：一次调用要么整个由 kernel 算，要么整个由 SGLang 原来的方法算。kernel 只能算其中一部分的，不接管。

另外还有 SGLang 各个模块共同的规则，见 [../README.md](../README.md) 第 3 节。

## 4 工作方式

plugin 加载时，用 SGLang 的 `HookRegistry`（`HookType.REPLACE`）登记每个子类。SGLang 在所有 plugin 加载完之后，把它的类换成登记的子类。

写子类时需要知道：

1. `BaseFusedOp` 的 `forward` 负责按 backend 选择实现。SGLang 的源码里写明不要重写它，因为重写之后 SGLang 的 backend 开关就不起作用了。框架不拦截这种重写，但要重写它必须有理由。
2. 替换的只是目标类本身。SGLang 里已经继承了目标类的类，仍然是 SGLang 的。例如继承 `SiluAndMul` 的 `BeamSiluAndMul`。要接管它，需要另外声明。
3. `BaseFusedOp` 的 `forward` 按 server 的设置选择一个 `forward_<...>` 方法。如果选中的不是子类重写的那个，运行的就是 SGLang 的实现。例如 `SiluAndMul`：同时设置了 `SGLANG_USE_AITER` 和 `SGLANG_OPT_USE_AITER_SILU_MUL` 时选择 `forward_aiter`，被 `torch.compile` 编译时选择 `forward_native`。
4. 不管安装的是哪个版本的 SGLang，`layer.py` 都会被导入。如果新版本的 SGLang 移动了它导入的模块，plugin 加载时会报错，后果见第 3.1 节。这时可以先用 `AKLR_PLUGIN_SGLANG=0` 关闭 SGLang plugin。
