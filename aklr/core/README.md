# AKLR 的 core

core 定义算子、kernel、结果文件是什么，并在运行时为每一次调用选择 kernel。core 不依赖 evaluation 和 plugins。

下文把 aiter、SGLang 和 vLLM 统称为引擎。

| 文件或目录 | 内容 |
|---|---|
| `operator/` | 算子：接口、Reference、Baseline、Initializer、判据、workload |
| `kernel/` | kernel：查找、读取和检查 kernel 文件，编译和加载，结果文件，合格的判断 |
| `aot/` | 提前编译 kernel，见 3.6。只由命令使用，运行时不 import 它 |
| `runtime/` | 运行时：为每一次调用选择 kernel |
| `platform/` | 本机的信息：GPU 的架构和型号，安装的库的版本，环境变量开关 |
| `logger.py` | 日志 |

## 1 概念

| 名词 | 是什么 | 在哪里 |
|---|---|---|
| 算子（Operator） | 对引擎里一个可以被接管的函数的描述：它的接口、正确答案、引擎自己的实现、测试输入怎么生成 | 算子目录的 `operator.py` |
| workload | 算子的一类调用：各个维度的大小或范围，各个输入的数据类型或取值 | 写在 kernel 文件里 |
| kernel | 一个算子在一种 GPU 架构上的一份实现，声明它支持哪些 workload | `impls/<架构>/<编号>.json` |
| 结果文件 | 一个 kernel 在一种型号的 GPU 上测出来的结果：它的每条 workload 上各个 task 的评测结果 | `results/<架构>/<型号>/<编号>.results.json` |

架构是 GPU 的指令集，例如 `gfx950`。型号是具体的 GPU，例如 `MI355X`。kernel 按架构存放，因为同一种架构的 GPU 都能运行它。结果文件按型号存放，因为同一种架构的不同型号速度不一样。

架构和型号只能是 `aklr/core/platform/device.py` 的 `Arch` 和 `Machine` 里列出的，每种型号对应一种架构。本机 GPU 的架构或型号不在里面时，框架报错，不会把它当成相近的另一种。要支持新的架构或型号，先把它加进去。

接管是指用 AKLR 的 kernel 代替引擎自己的实现。

一个算子的全部内容放在一个目录里，称为算子目录。相近的几个算子可以放在同一个目录里。

```
aklr/plugins/aiter/gemm/
├── operator.py       算子
├── reference.py      正确答案
├── baseline.py       引擎自己的实现
├── initializer.py    测试输入怎么生成
├── traces/           生成测试输入用的 trace 文件
├── workloads/        这个算子会遇到的 workload，供写 kernel 的人参考，见 3.2
├── impls/gfx942/<编号>.json                     kernel
└── results/gfx942/MI300X/<编号>.results.json    结果文件
```

算子目录里能有什么是固定的，每个模块都一样，由 lint 检查（见 [../plugins/README.md](../plugins/README.md) 第 2 节）：

1. 有 `operator.py` 的目录是算子目录。从模块目录往下到它的每一层目录里都有 `__init__.py`。
2. 算子目录里的文件只能是 `.py` 文件：`operator.py`、`reference.py`、`baseline.py`、`initializer.py`，模块要求的声明文件，以及这个目录里的算子共用的代码。
3. 算子目录里的目录只能是 `impls/`、`results/`、`traces/`、`workloads/`。算子目录不放在另一个算子目录里面；`sglang/kernels/` 是例外，见它的 README。
4. `traces/` 和 `workloads/` 里直接放 `.json` 或 `.jsonl` 文件，没有子目录。文件名由算子自己定。
5. kernel 文件是 `impls/<架构>/<编号>.json`，结果文件是 `results/<架构>/<型号>/<编号>.results.json`。`impls/` 和 `results/` 下面没有别的目录和文件。
6. 结果文件要有对应的 kernel 文件：同一个算子目录、同一种架构、同一个编号。
7. kernel 的编号在整个仓库里不重复。

## 2 算子

### 2.1 组成

一个算子是 `Operator` 的子类，要设置下面 6 个字段：

| 字段 | 内容 |
|---|---|
| `name` | 名字，按惯例写成 `引擎.名字@版本`，例如 `aiter.gemm_a8w8_blockscale@1`。版本是接口的版本 |
| `requires` | 测试过的引擎版本，例如 `{"aiter": ">=0.1.30"}`。本机的版本不满足时，这个算子不会被使用 |
| `definition` | 接口：输入和输出。照着引擎的函数写，输入是它的参数，顺序相同；输出是它的返回值，顺序相同。接管一个类的方法时，输入还包括计算时从对象上读取的权重和配置，见各个模块的 README |
| `reference` | 正确答案。`run` 计算正确的结果；`criteria` 规定 kernel 的结果离它多远算正确 |
| `baseline` | 引擎自己的实现。`run` 调用引擎原来的函数。它还规定一次调用怎么计时，kernel 用同样的方法计时 |
| `initializer` | 为一条 workload 生成测试输入。默认的 `Initializer` 只能处理不带 trace 的 workload：标量用写明的取值，浮点张量用随机数。其他情况要写自己的子类，重写 `generate` |

下面是一个最小的例子，改自 `tests/fake_op/operator.py`。它计算 `y = a + b`：

```python
import torch

from aklr.core.operator import Axis, Baseline, Definition, Initializer, Operator, Reference, Scalar, Tensor
from aklr.core.operator.criteria import FP32_TOLERANCE

F32 = (torch.float32,)
m = Axis(name="m", description="rows")
k = Axis(name="k", description="columns")


class SumReference(Reference):
    criteria = {"y": {torch.float32: FP32_TOLERANCE}}

    def run(self, a, b, negate=False):
        return -(a + b) if negate else a + b


class SumBaseline(Baseline):
    def run(self, a, b, negate=False):
        return -(a + b) if negate else a + b


class Sum(Operator):
    name = "fake.sum@1"
    requires: dict[str, str] = {}
    definition = Definition(
        description="y = a + b, negated where negate",
        inputs={
            "a": Tensor(shape=(m, k), dtypes=F32, description="a"),
            "b": Tensor(shape=(m, k), dtypes=F32, description="b"),
            "negate": Scalar(type=bool, description="whether y is -(a + b)", optional=True, default=False),
        },
        outputs={"y": Tensor(shape=(m, k), dtypes=F32, description="the sum", mutable=True)},
    )
    reference = SumReference
    baseline = SumBaseline
    initializer = Initializer
```

### 2.2 接口的规则

- 输入是张量（`Tensor`）或标量（`Scalar`）。张量要写形状和允许的数据类型，形状由命名的维度（`Axis`）组成。
- 可以不传的输入标 `optional=True`。标量用 `default` 写不传时的默认值。
- 函数会写入的张量标 `mutable=True`。所有输出都必须标。
- 如果函数写入一个输入并把它返回，例如 `out`，这个名字在输入和输出里各写一次，形状和数据类型相同。

### 2.3 判据

`Reference.criteria` 规定每个被写入的张量怎么判断。它是一个两层的字典：先按张量的名字，再按数据类型，给出判据。它必须正好覆盖接口里标了 `mutable` 的张量。

判据有三种：

| 判据 | 什么时候算正确 |
|---|---|
| `SNRCriterion(min_db=...)` | 信噪比不低于 `min_db` |
| `ToleranceCriterion(atol=..., rtol=...)` | 每个元素与正确值的差不超过 `atol + rtol * |正确值|` |
| `EqualCriterion()` | 每个元素都与正确值相等 |

形状、数据类型或设备与正确值不同的张量，直接判为不正确。

常用的判据在 `aklr/core/operator/criteria.py` 里有现成的，例如 `FP32_TOLERANCE`、`BF16_TOLERANCE`、`FP8_E4M3_SNR`。算子需要别的数值时自己写，并在旁边写明原因。

### 2.4 可以重写的方法

| 方法 | 默认的行为 | 什么时候重写 |
|---|---|---|
| `supports(call)` | 这次调用符合接口：数据类型和取值都允许，各张量的维度一致 | 接口表达不了的限制。只能依据指纹里有的信息来判断，因为同一个指纹只问一次 |
| `fingerprint(call)` | 一次调用的指纹。指纹相同的调用，运行时只选一次 kernel，之后重复使用。默认包括每个张量的形状、数据类型等，以及其他输入的值 | 某个输入每次调用都在变，但不影响选哪个 kernel |
| `infer_outputs(call)` | 根据输入推出每个输出的形状和数据类型 | 默认的方法推不出来的时候，例如输出的某个维度不是任何输入的维度 |

`Operator` 的其他方法属于框架，算子不要重写。

### 2.5 多卡算子

由几张 GPU 一起计算的算子继承 `DistOperator`，它的 `reference` 和 `baseline` 分别继承 `DistReference` 和 `DistBaseline`。

- 每张 GPU 一个进程，每个进程用自己的输入调用函数，函数自己和其他进程通信。
- GPU 的数量是 workload 的一个维度 `ranks`，必须写成固定的大小。
- `DistReference` 和 `DistBaseline` 有 `setup()` 和 `teardown()`，用来准备和清理它们额外需要的东西，例如各进程共享的显存。

## 3 kernel 文件

### 3.1 字段

一个 kernel 是一个 JSON 文件，文件名是它的编号，8 位小写的十六进制数。编号在整个仓库里不能重复。例如上面那个算子的一个 kernel：

```json
{
  "operator": "fake.sum@1",
  "description": "y = a + b, negated where negate, for 4 rows of 8 columns",
  "authors": ["your-github-name"],
  "arch": "gfx942",
  "workloads": [
    {
      "operator": "fake.sum@1",
      "axes": {"m": {"fixed": 4}, "k": {"fixed": 8}},
      "inputs": {
        "a": {"tensor": {"dtype": "float32"}},
        "b": {"tensor": {"dtype": "float32"}},
        "negate": {"scalar": false}
      }
    }
  ],
  "language": "triton",
  "requires": {"triton": ">=3.8"},
  "entry": "kernel.py::run",
  "sources": {
    "kernel.py": "def run(a, b, negate=False):\n    return -(a + b) if negate else a + b\n"
  }
}
```

| 字段 | 内容 | 要求 |
|---|---|---|
| `operator` | 算子的名字 | 与所在算子目录里的算子一致 |
| `description` | 这个 kernel 的说明 | 不能为空 |
| `authors` | 作者的 GitHub 用户名。kernel 出了问题时找他们 | 列表，可以为空 |
| `arch` | GPU 架构，例如 `gfx950` | 是 `Arch` 里列出的；与所在目录 `impls/<架构>/` 一致 |
| `workloads` | 这个 kernel 支持的 workload，见 3.2 | 至少一条 |
| `language` | 写 kernel 用的语言，见 3.4 | `triton`、`flydsl`、`hip`、`asm` 之一 |
| `requires` | 需要的库和版本，例如 `{"triton": ">=3.8"}` | 必须写 `language` 这一项的版本。源码用到的其他库，也把版本写在这里 |
| `entry` | 入口，写成 `文件::函数`，见 3.3 | 文件在 `sources` 里 |
| `precompile` | 提前编译这个 kernel 的函数，写成 `文件::函数`，见 3.3.1 | 可以不写。只用于 `triton` 和 `flydsl`，不用于多卡算子。文件在 `sources` 里 |
| `sources` | 源码。一个字典，键是文件名，值是文件的内容 | 路径不能是绝对路径，不能含 `..` |

写了表里没有的字段，读取时报错。

### 3.2 workload

一条 workload 有 4 个字段：

| 字段 | 内容 |
|---|---|
| `operator` | 算子的名字 |
| `axes` | 各个维度。固定的大小写 `{"fixed": 4}`，范围写 `{"range": [1, 16]}`，两端都包含 |
| `inputs` | 各个输入。张量写数据类型 `{"tensor": {"dtype": "float32"}}`，不传的张量写 `{"tensor": null}`；标量写取值 `{"scalar": false}` |
| `traces` | 一个列表，里面是 trace 文件的路径，相对于算子目录。例如 `["traces/m_1_16.json"]` |

规则：

- 写出来的值必须是算子的接口允许的。没有写出来的维度或输入，表示任意值都可以。
- 每个输入都写了，并且每个维度都是固定的大小，这样的 workload 不需要 trace。其余的 workload 必须写 `traces`，评测按 trace 生成测试输入。
- trace 文件的格式由算子自己的 Initializer 决定。

`workloads/` 里的文件列出这个算子在某个模型上会遇到的 workload，供写 kernel 的人参考。文件里有 `description` 和 `workloads` 两项，`description` 里写明来源。这些 workload 可以是真实服务里录到的，也可以是推导和枚举出来的：

| 哪一类 | 例子 | 怎么写 |
|---|---|---|
| 由模型决定 | gemm 的 n、k；归一化的 eps | 按模型的配置推导，或者从服务里录一次。写成固定的大小或取值 |
| 随流量变化，可以枚举 | gemm 的 m | 枚举成固定的大小，例如 1、2、4、…、16384 |
| 随流量变化，枚举不了 | 两个枚举的大小之间的 m；attention 里每个请求的 KV 长度 | 写成范围，或者不写。这样的 workload 要写 `traces` |

trace 是从枚举不了的那些量里抽出来的点，评测在这些点上测。这些点可以是真实服务里录到的，也可以是自己取的。

### 3.3 入口函数

入口函数按算子的接口被调用：参数的名字和顺序与算子的输入一致，可以不传的参数的默认值也一致。

入口怎么写，取决于 kernel 的语言，见 3.4。

源码还要满足评测 `static_check` 的规则。3.4 里给出了每种语言要遵守的规则，完整的条文见 [../evaluation/TASK_LIST.md](../evaluation/TASK_LIST.md) 第 1.1 节。

#### 3.3.1 `precompile`

`triton` 和 `flydsl` 的 kernel 在运行中才编译，编译出哪些版本由源码决定。所以要提前编译（见 3.6）时，由 kernel 的作者写一个函数来编译它们，用 `precompile` 字段指向它。可以不写，不写就不会提前编译。`hip` 和 `asm` 的 kernel 整个编译，不需要它。

函数的名字和写法由作者决定，但要满足：

- 参数与入口相同，即算子的输入，名字和顺序都一致。`static_check` 会检查。
- 只有 `aot build` 调用它。它对每条 workload 的每组测试输入调用一次，张量都在 CPU 上。可以看张量的形状、数据类型和 stride，不能依赖张量里的值。
- 编译这条 workload 在服务中可能用到的**所有**版本，不只是传入的这组输入用到的。例如 `m` 是范围，而源码按 `m` 的大小选择不同的函数或常量时，每一种都要编译。
- 只编译，不启动 kernel，不使用 GPU。需要临时的张量时，建在 CPU 上。

选择函数、grid 和参数的代码只写一处，入口和 `precompile` 都用它，这样编译的和启动的不会不一致。`triton` 用 `warmup` 编译，它的参数与启动时相同：

```python
import torch
import triton
import triton.language as tl


@triton.jit
def add(a, b, y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(y + i, tl.load(a + i, mask=i < n) + tl.load(b + i, mask=i < n), mask=i < n)


def _launch(a, b, y):
    """启动哪个函数，以及它的 grid、参数和选项"""
    n = a.numel()
    block = 1024 if n >= 65536 else 256
    return add, (triton.cdiv(n, block),), (a, b, y, n, block), {"num_warps": 4}


def run(a, b):
    y = torch.empty_like(a)
    fn, grid, args, options = _launch(a, b, y)
    fn[grid](*args, **options)
    return y


def precompile(a, b):
    fn, grid, args, options = _launch(a, b, torch.empty_like(a))
    fn.warmup(*args, grid=grid, **options)
```

这个例子里，固定大小的 workload 只用到一个版本。如果 workload 的大小是范围，并且跨过 65536，`precompile` 就要把两种 `block` 都编译。

`flydsl` 用 `flyc.compile(launch, *args)` 编译，`launch` 是 `@flyc.jit` 的函数，参数与启动时相同。各个版本的 FlyDSL 写法一样，因为 `aot build` 让 FlyDSL 只编译、不启动。张量用 CPU 上的，它们的大小不影响编译的结果；stream 参数传 `fx.Stream(None)`：

```python
import flydsl.compiler as flyc
import flydsl.expr as fx
import torch


@flyc.kernel
def add_kernel(a: fx.Tensor, b: fx.Tensor, y: fx.Tensor):
    i = fx.block_idx.x * 256 + fx.thread_idx.x
    y[i] = a[i] + b[i]


@flyc.jit
def add(a: fx.Tensor, b: fx.Tensor, y: fx.Tensor, blocks: fx.Constexpr[int], stream: fx.Stream):
    add_kernel(a, b, y).launch(grid=(blocks, 1, 1), block=(256, 1, 1), stream=stream)


def _launch(a, b, y):
    """启动哪个函数，以及它的参数，stream 除外。元素的个数是 256 的倍数"""
    return add, (a.view(-1), b.view(-1), y.view(-1), a.numel() // 256)


def run(a, b):
    y = torch.empty_like(a)
    launch, args = _launch(a, b, y)
    launch(*args, fx.Stream(torch.cuda.current_stream()))
    return y


def precompile(a, b):
    launch, args = _launch(a, b, torch.empty_like(a))
    flyc.compile(launch, *args, fx.Stream(None))
```

### 3.4 各种语言的写法

| 语言 | 源码里放什么 | 入口 | `requires` 里必须写 |
|---|---|---|---|
| `triton` | `.py` 文件 | Python 函数 | `triton` 的版本 |
| `flydsl` | `.py` 文件 | Python 函数 | `flydsl` 的版本 |
| `hip` | `.hip` 文件和头文件 | `.hip` 文件里注册的 op | `hip` 的版本 |
| `asm` | `.s` 汇编文件，加一个 `.py` 文件 | Python 函数，多一个参数 `launch` | `asm` 的版本 |

本机不满足 `requires` 时，这个 kernel 不会被使用，见第 4 节。

#### 3.4.1 `triton` 和 `flydsl`

1. **源码**：一个或多个 `.py` 文件。它们属于同一个包，互相之间用相对 import，例如 `from . import common`。
2. **入口**：`entry` 指向的文件里的一个顶层函数，例如 `kernel.py::run`。
3. **`requires`**：例如 `{"triton": ">=3.8"}`、`{"flydsl": ">=0.5.1"}`。版本是指安装的 pip 包的版本。
4. **规则**：源码能被解析；不 import `aklr`、`aiter`、`sglang`、`vllm`；不影响整个进程，例如不修改 torch 的全局设置，不读写文件，不 `print`。这是 `static_check` 的第 1 到 4 条。

#### 3.4.2 `hip`

1. **源码**：`.hip` 文件和头文件。所有的 `.hip` 文件一起编译成一个 torch 扩展，其余的文件只能被它们 include。
2. **入口**：`entry` 写成 `文件.hip::名字`。这个 `.hip` 文件用 `TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m)` 注册一个同名的 op。op 的参数和默认值写在注册的那一行里：

   ```cpp
   #define TORCH_LIBRARY_EXPAND(ns, m) TORCH_LIBRARY(ns, m)
   TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
       m.def("run(Tensor a, Tensor b, bool negate=False) -> Tensor", &run);
   }
   ```

3. **`requires`**：例如 `{"hip": ">=7.15"}`。`hip` 不是库，它的版本是 torch 编译时所用的 HIP 的版本，也就是 `torch.version.hip`。环境里还要有 ROCm 的 `hipcc` 和 `ninja`，否则 `hip` 算作没有安装。
4. **规则**：只在入口所在的 `.hip` 文件里注册一次 op，写法如上。这是 `static_check` 的第 5 条。

#### 3.4.3 `asm`

`asm` 是汇编，直接写 GPU 的指令。kernel 文件里放的是汇编文本，不是编译好的二进制。

1. **源码**：一个或多个 `.s` 文件，加一个 `.py` 文件。AKLR 把所有的 `.s` 文件汇编、链接成一个二进制。一个 `.s` 文件里有这几部分：

   ```
       .amdgcn_target "amdgcn-amd-amdhsa--gfx942"    ; GPU 架构
       .text
       .globl sum
       .type sum,@function
   sum:                                               ; kernel 的指令
       ...
       s_endpgm

       .rodata
       .amdhsa_kernel sum                             ; kernel 的描述：用到多少寄存器等
           ...
       .end_amdhsa_kernel

       .amdgpu_metadata                               ; 元数据：kernel 的名字，每个参数的位置和大小，
       ...                                            ; 参数区的大小
       .end_amdgpu_metadata
   ```

   完整的例子见 `tests/fake_op/kernels.py` 里的 `ASM_SOURCE`。

   手里只有编译好的二进制（`.co`、`.hsaco`）时，先把它转成汇编文本：

   ```bash
   python3 scripts/code_object_to_asm.py <二进制文件> kernel.s
   ```

   这个脚本会把转出来的汇编重新汇编一遍，与原来的二进制逐字节比较。两者相同才写出 `kernel.s`，否则报错并说明原因。

2. **入口**：汇编自己不能启动，所以入口是 `.py` 文件里的一个顶层函数。它的参数在算子的输入之后还有一个 `launch`，只能按名字传。`launch` 由 AKLR 在调用入口时传入。入口把算子的输入拼成汇编需要的参数区，再用 `launch` 启动汇编里的 kernel。一次调用里可以启动几个 kernel，每调用一次 `launch` 启动一个：

   ```python
   import struct

   import torch


   def run(a, b, negate=False, *, launch):
       y = torch.empty_like(a)
       n = a.numel()
       arguments = struct.pack("<QQQfi", a.data_ptr(), b.data_ptr(), y.data_ptr(), -1.0 if negate else 1.0, n)
       launch("sum", [(n + 255) // 256], [256], arguments)
       return y
   ```

   `launch(name, grid, block, arguments)` 的参数：

   | 参数 | 内容 |
   |---|---|
   | `name` | 汇编里 kernel 的名字 |
   | `grid` | workgroup 的个数，1 到 3 维 |
   | `block` | 每个 workgroup 的线程数，1 到 3 维 |
   | `arguments` | kernel 的参数区，`bytes`。各个参数的位置要与元数据里写的一致。上面的例子里依次是 3 个指针、1 个 `float`、1 个 `int` |

3. **`requires`**：例如 `{"asm": ">=7.15"}`。`asm` 的版本与 `hip` 相同，是 torch 编译时所用的 HIP 的版本。环境里还要有 ROCm 的 `clang`、`ld.lld` 和 `llvm-readelf`，否则 `asm` 算作没有安装。
4. **规则**：
   - `.py` 文件的规则与 3.4.1 相同。
   - `.s` 文件：用 `.amdgcn_target` 写明架构，并且与 kernel 的 `arch` 一致；不用 `.incbin`、`.include` 读取别的文件；代码写成指令，不写成 `.long`、`.byte` 这样的数据。这是 `static_check` 的第 6 到 8 条，第 8 条里有一个例外。
   - 传给 `launch` 的参数区，大小必须等于元数据里声明的 `.kernarg_segment_size`，否则 `launch` 报错。
   - `launch` 在当前的卡、当前的 stream 上启动 kernel。
   - 汇编可以读写任意的显存。kernel 只能读写算子传给它的张量，以及它自己申请的张量。

### 3.5 编译和缓存

kernel 在第一次被调用时加载。有提前编译好的产物时直接加载产物，见 3.6；没有时当场编译（JIT）。当场编译时，源码写到 `$AKLR_KERNEL_CACHE_DIR` 下，默认是 `~/.cache/aklr/kernels`，每个 kernel 一个目录，目录名取自 kernel 代码的哈希。

| 语言 | 编译的结果放在哪里 |
|---|---|
| `triton`、`flydsl` | 它们自己的缓存 |
| `hip` | 这个 kernel 的目录下。torch 或 ROCm 的版本变了，会重新编译 |
| `asm` | 这个 kernel 的目录下。ROCm 的版本变了，会重新汇编 |

设置 `AKLR_BUILD_LOG=<文件路径>` 后，每编译一次 kernel，这个文件里就多一行 JSON。`triton` 和 `flydsl` 的 kernel 每编译一个函数的一个版本算一次，引擎自己的 Triton 和 FlyDSL kernel 不记录。加载缓存或提前编译好的产物时不写。写不进去时打印一次警告，不影响编译。各个字段：

| 字段 | 内容 |
|---|---|
| `language` | kernel 的语言 |
| `kernel` | kernel 的编号 |
| `name` | `triton` 是被编译的函数的名字；`flydsl` 是启动它的 `@flyc.jit` 函数的名字；`hip` 和 `asm` 是 kernel 的入口，即 kernel 文件里的 `entry` |
| `seconds` | 编译用的秒数 |
| `pid` | 编译它的进程 |
| `time` | 编译完成的时间，Unix 时间戳 |

### 3.6 提前编译（AOT）

kernel 可以提前编译好，放进 `aklr/data/aot/`，服务时直接加载。支持 `hip`、`asm`，以及写了 `precompile`（见 3.3.1）的 `triton` 和 `flydsl` kernel；没有写的总是当场编译。编译不需要 GPU，但要在与服务相同的环境里进行，例如同一个容器镜像。库的版本和安装的路径都要相同，因为 Triton 的缓存的键里有它自己的安装路径：

```bash
python3 -m aklr aot build --arch gfx950   # 编译
python3 -m aklr aot show                  # 列出编译好的产物，以及编译时和本机的版本
```

`aot build` 的参数：

| 参数 | 含义 | 默认值 |
|---|---|---|
| `--arch` | GPU 架构，`gfx942` 或 `gfx950` | 必填 |
| `--qualified` | 只编译合格的 kernel：在这种架构的至少一种型号上，有一条 workload 合格（见第 4 节） | 不加时，不看结果 |
| `--workers` | 同时编译几份代码 | CPU 数与可用内存除以 4 GB，取较小的，至少为 1 |
| `--kernels` | kernel 文件或目录，可以给多个 | `aklr/plugins` 下这种架构的所有 kernel |
| `--out` | 产物写到哪里 | `aklr/data/aot`，运行时只从这里加载 |

每份代码在一个单独的进程里编译，最多 1 小时。同一个算子的几个 kernel 文件代码相同时，只编译一次，`triton` 和 `flydsl` 的 kernel 会编译所有这些文件的 workload。这些文件的 `precompile` 必须相同，否则算作失败。命令最后打印报告，每个 kernel 都在里面：编译好的、失败的、没有提前编译的，后两种带原因。报告还会列出编译好的 `triton` 和 `flydsl` kernel 里，哪些有大小不固定的 workload：测试输入以外的大小，只有 `precompile` 编译了才有。

- 全部成功时，新的产物整个替换这种架构原来的产物，包括不在 `--kernels` 里的。另一种架构的产物不变。
- 有一个失败时，退出码是 1，原来的产物不变。
- `--out` 里已有另一种架构的产物，并且 `manifest.json` 里的版本与本机不完全相同时，报错退出，不编译。

产物的目录：

```
aklr/data/aot/
├── manifest.json                          编译时的版本：torch、HIP、triton、flydsl
└── gfx950/<算子的名字>/<代码哈希的前 16 位>/    源码和编译的结果，与缓存里的目录相同
    └── cache/                             只有 triton 和 flydsl 有：它们自己的缓存。triton 每个编译好的版本一个目录，
                                           flydsl 每个启动函数至少一个目录，每个版本一个 .pkl 文件
```

加载 `triton` 的产物时，AKLR 在 Triton 自己的缓存（`$TRITON_CACHE_DIR`，默认是 `~/.triton/cache`）里写入指向产物的索引文件，Triton 就会从产物里读。缓存写不进去时打印警告，由 Triton 自己决定怎么办。

加载 `flydsl` 的产物时做法相同：AKLR 在 FlyDSL 自己的缓存（`$FLYDSL_RUNTIME_CACHE_DIR`，默认是 `~/.flydsl/cache`）里为每个 `.pkl` 文件建一个指向产物的符号链接。

使用产物的规则：

- 产物依赖的库，本机的版本与 `manifest.json` 里的不同时，不使用这种语言的产物，当场编译，日志里有一条警告写明原因。`triton` 和 `flydsl` 的产物只依赖它们自己，`hip` 依赖 torch 和 HIP，`asm` 依赖 HIP。
- 版本相同不保证命中：`triton` 和 `flydsl` 的缓存的键里还有别的内容，例如 Triton 的安装路径。产物能不能用，以验收为准：在服务的环境里清空缓存，设置 `AKLR_DISABLE_JIT=1`，运行 kernel，不报错才算能用。
- 有产物而 `manifest.json` 缺失或损坏时，加载 kernel 报错。
- kernel 的代码改动后，哈希不同，原来的产物不再被使用。
- `hip` 和 `asm` 的产物目录存在，但里面缺少编译的结果时，在这个目录里重新编译，设置了 `AKLR_DISABLE_JIT=1` 也一样。
- `triton` 或 `flydsl` 的产物里没有某次调用需要的版本时，当场编译这个版本，放进它们自己的缓存。
- 设置 `AKLR_DISABLE_JIT=1` 后，没有可用产物的 kernel 在加载时报错，即使缓存里有它。`triton` 或 `flydsl` 的 kernel 有产物，但某次调用需要的版本要当场编译时，这次调用报错。`flydsl` 在编译之前报错。Triton 编译完才会通知 AKLR，所以错误在编译之后报出，编译的结果会留在 Triton 的缓存里，之后就能找到。

`aklr/data/aot/` 不提交到 git。构建 wheel 时目录里有产物，产物就会打包进去，其中的 `.pyc` 文件除外。

## 4 合格的标准

一个 kernel 在一条 workload 上合格，运行时才会在这条 workload 上使用它。要同时满足：

1. `static_check`、`correctness`、`cudagraph`、`torch_compile` 这 4 个 task 全部通过。没有运行的 task 视为没通过。
2. 速度至少是 Baseline 的 1.05 倍。没有测出耗时的 workload 不合格。

有一个例外：Baseline 在某条 workload 上算错或报错时，这条 workload 不要求达到 1.05 倍，但仍然要测出耗时。

判断的函数是 `aklr/core/kernel/result.py` 的 `qualified`，运行时和评测的报告用的都是它。

另外，下面的 kernel 整个不会被使用：

- 没有在本机这种型号的 GPU 上测出来的结果文件。在同一种架构的另一种型号上测出来的结果不算，例如 MI355X 上的结果不用于 MI350X。
- 结果文件是用另一份源码测出来的。kernel 的 `sources`、`entry`、`language` 或 `requires` 改动后，原来的结果不再有效，要重新评测。只增加 workload 不影响已有的结果。
- 本机安装的库不满足 kernel 或算子的 `requires`。
- 架构与本机的 GPU 不同。

本机的型号取自 torch 报告的设备名，去掉开头的 `AMD Instinct `。例如虚拟机里的 `AMD Instinct MI300X VF` 不在 `Machine` 里，框架报错，不会把它当成 `MI300X`。

结果文件里记着测出它的架构和型号。它们与文件所在的目录不一致时，运行时报错。

## 5 运行时怎么选 kernel

引擎每次调用一个被接管的函数，运行时按下面的步骤选 kernel。任何一步选不出来，这次调用就运行引擎自己的实现。

1. 这个算子在本机没有任何可以使用的 kernel：不选。
2. 计算这次调用的指纹（`fingerprint`）。同一个指纹只选一次，之后直接用上次的结果。
3. 第一次见到这个指纹时，正在录制 CUDA graph：这一次不选，因为 kernel 还没有编译，不能在录制的过程中编译。
4. 算子不支持这次调用（`supports` 返回 `False`）：不选。
5. 把这次调用读成一条 workload，找出符合条件的 kernel：它有一条 workload 包含这次调用，并且它在这条 workload 上合格。
6. 如果其中有固定大小的 workload，只在这些里面选，因为它们的加速比正是在这个大小上测出来的。没有的话，在带范围的 workload 里面选。
7. 选加速比最高的那个 kernel。

plugin 主要通过两个接口使用运行时，都在 `aklr.core.runtime` 里：

| 接口 | 作用 |
|---|---|
| `select(operator, args, kwargs)` | 只选不运行。返回选中的 kernel 和它的函数；没选出来返回 `None` |
| `dispatcher(operator, fallback)` | 返回一个函数。调用它时，选出了 kernel 就运行 kernel，否则运行 `fallback` |

模型被 torch.compile 编译时：

- `select` 在编译的过程中返回 `None`。
- `dispatcher` 返回的函数在编译过的代码里是一个 torch 自定义算子，所以仍然是每次调用时选 kernel。有可选输出的算子包装不成自定义算子，编译过的代码里运行 `fallback`。

接口里有“写入并返回的输入”的算子不能用 `dispatcher`，会报 `NotImplementedError`，要用 `select`。

加 `AKLR_LOG_LEVEL=INFO`，日志里会写出因为版本不符、没有结果文件、结果文件与源码不匹配而没有被使用的算子和 kernel。结果不合格的 kernel 不会写进日志。
