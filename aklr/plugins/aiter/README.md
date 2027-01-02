# AKLR 的 aiter plugin

## 1 接管什么

aiter plugin 用 AKLR 的 kernel 接管 aiter 的函数，不修改 aiter 的代码。它需要 aiter 0.1.30 及以上，aiter 的 plugin 接口从这个版本才有。

aiter 为已经适配了 plugin 的函数定义了 op。每个 op 有名字和版本号，可以被 plugin 接管。几个函数可以对应同一个 op。aiter 调用一个 op 时，如果 AKLR 有合格的 kernel，就运行这个 kernel；否则运行 aiter 自己的实现，行为与没有安装 AKLR 时相同。

| 文件或目录 | 内容 |
|---|---|
| `__init__.py` | `@aiter_op`：声明一个算子接管哪个 op；`enable_aiter_provider`：启用这个 plugin |
| `provider.py` | provider。aiter 每次调用一个 op 之前，会询问它由谁来运行 |
| 其余的目录 | 算子目录。一个算子一个目录，相近的几个算子也可以放在同一个目录里 |

算子、kernel、合格这些概念，见 [../../core/README.md](../../core/README.md)。

SGLang 和 vLLM 用到了哪些 aiter 的函数，其中哪些 aiter 已经适配了 plugin，AKLR 已经接管了哪些，见 [PLUGIN_LIST.md](PLUGIN_LIST.md)。

### 1.1 使用

装好 AKLR 之后（见仓库根目录的 README），SGLang 和 vLLM 照常启动。AKLR 的 SGLang plugin 和 vLLM plugin 在加载时会启用 aiter plugin。

不经过这两个引擎、直接使用 aiter 时，需要自己启用。参数是一个字符串，说明是谁启用的：

```python
from aklr.plugins.aiter import enable_aiter_provider

enable_aiter_provider("my script")
```

确认已经生效：

```python
from aiter import plugin

plugin.status()["enabled"]   # ('aklr',)
plugin.validate("aklr")      # 每个 op 是 'ok'，problems 是空的
```

加上 `AKLR_LOG_LEVEL=INFO`，日志里会写出接管了哪些 op。没有接管的也会写出来，并说明原因：

```
aiter.gemm_a8w8_blockscale@1 serves aiter's gemm_a8w8_blockscale, version 1
```

开关：

| 环境变量 | 作用 | 默认值 |
|---|---|---|
| `AKLR_PLUGIN` | 设为 `0`：关闭整个 AKLR | `1` |
| `AKLR_PLUGIN_AITER` | 设为 `0`：关闭 aiter plugin | `1` |
| `AITER_PLUGINS` | aiter 自己的开关。设为 `0`：aiter 不再询问任何 plugin | 不设 |

## 2 新增一个算子

一个算子接管 aiter 的一个 op。下面以 `ops/gemm_op_a8w8/` 目录里接管 `gemm_a8w8_blockscale` 的算子为例。

**第 1 步：建算子目录。** 目录建在 `aiter/` 下，路径与这个 op 在 aiter 里的原始源文件一致。同一个 aiter 源文件里的多个 op 放在同一个目录下：

```
aiter/ops/gemm_op_a8w8/
├── operator.py
├── reference.py
├── baseline.py
├── initializer.py
├── workloads/glm53.json     这个函数在 GLM-5.3 上会遇到的 workload，供写 kernel 的人参考
├── traces/                  评测用的 trace
├── impls/gfx942/<编号>.json                   kernel
└── results/gfx942/MI300X/<编号>.results.json  结果文件
```

这个目录，以及它里面放 Python 文件的每个子目录，都要有一个 `__init__.py`，里面至少写上两行许可证声明，空文件过不了 lint。没有它，框架找不到这个目录，也不会报错。

还要在 [PLUGIN_LIST.md](PLUGIN_LIST.md) 第 1 节加一行，不加的话 lint 会报错。

新增算子不需要修改这个目录以外的任何文件。

**第 2 步：写算子，并用 `@aiter_op` 声明它接管哪个 op。** 算子的输入必须与 aiter 这个函数的参数相同，包括名字和顺序。

```python
@aiter_op(
    target="gemm_a8w8_blockscale",
    op_version=1,
    version=">=0.1.30",
    path="aiter/ops/gemm_op_a8w8.py",
)
class GemmA8W8Blockscale(Operator):
    name = "aiter.gemm_a8w8_blockscale@1"
    requires = {"aiter": ">=0.1.30"}
    definition = Definition(...)
    reference = GemmA8W8BlockscaleReference
    baseline = GemmA8W8BlockscaleBaseline
    initializer = GemmA8W8BlockscaleInitializer
```

`@aiter_op` 的四个参数：

- `target`：op 的名字，用 aiter 起的名字。
- `op_version`：aiter 给这个 op 编的版本号。aiter 修改了这个函数的参数或算法时，会把版本号加一。启用 plugin 时，AKLR 把它与本机 aiter 里这个 op 的版本号比较，不同就不接管这个 op（见规则 2）。所以函数变了之后 AKLR 自动不再接管；函数没变时，aiter 升级后 kernel 仍然可用。
- `version`：这个算子适用于哪些版本的 aiter。
- `path`：这个 op 在 aiter 中的源码文件路径，例如 `"aiter/ops/gemm_op_a8w8.py"`。

op 的名字和版本号，见 [PLUGIN_LIST.md](PLUGIN_LIST.md) 的“op 和版本”一列。

算子的 `name` 按惯例写成 `aiter.<op>@<版本>`。它只是一个名字，接管哪个 op 由 `@aiter_op` 决定。

**第 3 步：写 Reference、Baseline、Initializer。** 写法见 [../../core/README.md](../../core/README.md) 第 2 节。aiter plugin 这里有两点要注意：

- Baseline 调用 aiter 原来的函数。
- `import aiter` 写在函数里面，不写在文件开头。这样没有安装 aiter 时，AKLR 也能加载。

**第 4 步：写 kernel，并评测。** kernel 文件放在 `impls/<架构>/` 下，格式见 [../../core/README.md](../../core/README.md) 第 3 节。

```bash
python3 -m aklr evaluate \
    --kernels aklr/plugins/aiter/ops/gemm_op_a8w8/impls/gfx942/32f29bb3.json \
    --repeats 3 --out <目录>
```

kernel 评测合格，并且它的结果文件在 `results/<架构>/<型号>/` 下，运行时才会在这种型号的 GPU 上使用它。合格的标准见 [../../core/README.md](../../core/README.md) 第 4 节。

**第 5 步：在真实的服务里验证。** 打开和关闭 AKLR（`AKLR_PLUGIN=0`）各启动一次服务，比较整体的速度和准确率。

## 3 规则

1. 只能接管 aiter 已经适配了 plugin 的函数，也就是 [PLUGIN_LIST.md](PLUGIN_LIST.md) 第 1、2 节里列出的 op。还没有适配的函数列在第 3 节，要等 aiter 适配之后才能接管。
2. `@aiter_op` 里的 op 名字和版本号要与 aiter 的一致。版本号不一致时，AKLR 不接管这个 op，aiter 运行自己的实现，其他 op 不受影响；日志里有一条 WARNING，写明两边的版本号。看到它时，要按新的函数更新算子。不能只靠 `version` 判断：aiter 的开发版自己的版本号可能还是旧的，里面的 op 已经是新的。op 名字写错时，`plugin.validate("aklr")` 会报告出来。
3. 算子的输入必须与 aiter 这个函数的参数一致，包括名字和顺序。版本号一致的 op，启用 plugin 时会检查这一点，不一致就报错。报错的后果：vLLM 启动失败；SGLang 把错误写进启动日志后继续启动，但 AKLR 不生效。
4. 一个 op 的一个版本只能由一个算子接管。两个算子声明了同一个 op 的同一个版本，启用时报错。
5. `@aiter_op` 的 `version` 和算子的 `requires` 都与本机安装的库相符时，这个算子才会接管。检查的顺序是：先看这两项，再看 op 的版本号，最后看参数。

第 2 到 5 条在启用 plugin 时检查，第 4 条 lint 也检查。第 1 条程序查不了，要人工对照。

## 4 工作方式

1. aiter 通过入口点 `aiter.plugins` 找到 AKLR。找到之后不会自动启用，要由进程里的代码来启用。AKLR 的 SGLang plugin 和 vLLM plugin 做的就是这件事。
2. 启用之后，aiter 每次调用一个 op 之前，先询问 AKLR。AKLR 根据这次调用的输入选 kernel，选到了就交给 aiter 运行，选不到 aiter 就运行自己的实现。怎么选，见 [../../core/README.md](../../core/README.md) 第 5 节。
3. 下面两种情况 AKLR 不接管，aiter 运行自己的实现：
   - 模型被 torch.compile 编译，而 aiter 没有把这个函数包装成 torch 自定义算子。见 [../vllm/README.md](../vllm/README.md) 第 5 节。
   - 在录制 CUDA graph 的过程中才第一次遇到的调用。
