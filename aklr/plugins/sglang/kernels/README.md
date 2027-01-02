# SGLang plugin：`kernels/`

## 1 接管什么

`kernels/` 接管 SGLang 的一个 kernel 函数，也就是 `sglang.kernels.ops` 下的函数。

SGLang 调用这个函数时，如果 AKLR 有合格的 kernel，就运行这个 kernel；否则运行 SGLang 原来的函数，行为与没有安装 AKLR 时相同。

安装 AKLR 之后自动生效，不需要加启动参数。启动 SGLang 时加上 `AKLR_LOG_LEVEL=INFO`，每个被接管的函数在日志里有一行。没有接管的也有一行，并写明原因，例如 SGLang 的版本不符。

```
sglang.triton_sparse_mla_fwd@1 serves sglang.kernels.ops.attention.dsa.triton_sparse_mla.triton_sparse_mla_fwd
```

算子、kernel、合格这些概念，见 [../../../core/README.md](../../../core/README.md)。

## 2 新增一个算子

一个算子接管一个函数。下面以 `triton_sparse_mla_fwd` 为例，它在 SGLang 的 `sglang/kernels/ops/attention/dsa/triton_sparse_mla.py` 里。

**第 1 步：建目录。** 目录对应 SGLang 的源文件：把 `sglang/kernels/ops/` 之后的路径原样搬到 `kernels/` 下，去掉 `.py`。这个文件里的函数被接管时，它们的算子都放在这个目录里，写在同一个 `operator.py` 中。目录不能自己起名，完整的规则见第 3 节第 4 条。

```
kernels/attention/dsa/triton_sparse_mla/
├── operator.py
├── reference.py
├── baseline.py
├── initializer.py
├── workloads/glm53.json     这个函数在 GLM-5.3 上会遇到的 workload，供写 kernel 的人参考
├── traces/                  评测用的 trace
├── impls/gfx950/<编号>.json                   kernel
└── results/gfx950/MI355X/<编号>.results.json  结果文件
```

从 `kernels/` 到这个目录的每一层都要有一个 `__init__.py`，里面至少写上两行许可证声明，空文件过不了 lint。没有它，框架找不到这个目录。

除了这个目录，以及它上面各层目录里还没有的 `__init__.py`，还要在 [../PLUGIN_LIST.md](../PLUGIN_LIST.md) 第 1 节加一行，不加的话 lint 会报错。别的文件不用改。

**第 2 步：写算子，并用 `@sgl_kernel` 声明它接管哪个函数。** 算子的输入必须与这个函数的参数完全相同，包括名字、顺序和默认值。

```python
from aklr.plugins.sglang.kernels import sgl_kernel


@sgl_kernel(
    target="sglang.kernels.ops.attention.dsa.triton_sparse_mla.triton_sparse_mla_fwd",
    version="==1.0.0",
)
class SparseMlaFwd(Operator):
    name = "sglang.triton_sparse_mla_fwd@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(...)
    reference = SparseMlaFwdReference
    baseline = SparseMlaFwdBaseline
    initializer = SparseMlaFwdInitializer
```

- `target`：被接管的函数的完整路径。
- `version`：在哪些版本的 SGLang 里，这个路径指向的是这个函数。写法与 `requires` 相同。

同一个函数在不同版本的 SGLang 里路径不同时，在同一个算子上写多个 `@sgl_kernel`。目录对应其中一个路径。

**第 3 步：写 Reference、Baseline、Initializer。** 写法见 [../../../core/README.md](../../../core/README.md) 第 2 节。这里有三点要注意：

- Baseline 调用 SGLang 原来的函数。
- `import sglang` 写在函数里面，不写在文件开头。这样没有安装 SGLang 时，AKLR 也能加载。
- workload 带 trace 时，Initializer 按 trace 生成评测的输入。trace 可以是真实服务的记录，也可以是自己取的点，见 [../../../core/README.md](../../../core/README.md) 第 3.2 节。文件的第一行是说明，之后每行是一个 step。例如 `triton_sparse_mla_fwd` 的 trace，每行写的是每个请求的行数和它的 KV 长度：

  ```
  [[4, 60875], [4, 74491]]
  ```

**第 4 步：写 kernel，并评测。** kernel 文件放在 `impls/<架构>/` 下，格式见 [../../../core/README.md](../../../core/README.md) 第 3 节。评测的方法见 [../../../evaluation/README.md](../../../evaluation/README.md)。

```bash
python3 -m aklr evaluate \
    --kernels aklr/plugins/sglang/kernels/attention/dsa/triton_sparse_mla/impls/gfx950/832a714f.json \
    --repeats 3 --out <目录>
```

kernel 评测合格，并且它的结果文件在 `results/<架构>/<型号>/` 下，运行时才会在这种型号的 GPU 上使用它。合格的标准见 [../../../core/README.md](../../../core/README.md) 第 4 节。

**第 5 步：在真实的服务里验证。**

1. 启动日志里有这个函数的 `serves` 一行。
2. 打开和关闭 AKLR（`AKLR_PLUGIN=0`）各启动一次服务，比较整体的速度和准确率。

## 3 规则

1. `target` 必须是 `sglang.kernels.ops` 下的函数，函数名不以下划线开头。它写成 SGLang 定义这个函数的模块的路径，不写成导入了这个函数的另一个模块的路径。
2. 算子的输入必须与函数的参数一致，包括名字、顺序和默认值。
3. 在同一个版本的 SGLang 下，一个函数只能由一个算子接管。
4. `kernels/` 下的目录对应 SGLang 的源文件：
   - 算子所在的目录对应它接管的函数所在的源文件：`sglang.kernels.ops.attention.dsa.triton_sparse_mla` 里的函数，算子在 `kernels/attention/dsa/triton_sparse_mla/operator.py` 里。有 `operator.py` 的目录称为算子目录。
   - 函数定义在一个包的 `__init__.py` 里时，算子目录是这个包对应的目录。例如 `sglang/kernels/ops/gemm/__init__.py` 里的函数，算子在 `kernels/gemm/operator.py` 里。这个包里其他文件的算子目录在它下面，例如 `kernels/gemm/mxfp8_aiter_gfx95/`。
   - 通向算子目录的中间目录里只有一个 `__init__.py`，例如 `kernels/attention/`。`kernels/` 下没有别的目录：不能有不对应 SGLang 源文件的目录，也不能有里面没有算子的目录。
   - 算子目录里面能有什么，每个模块都一样，见 [../../../core/README.md](../../../core/README.md) 第 1 节。
   - `target` 直接写成字符串，不写成变量或拼接出来的字符串。
5. `@sgl_kernel` 的 `version` 和算子的 `requires` 都与本机安装的 SGLang 相符时，这个算子才会接管。否则运行 SGLang 原来的函数。
6. `@sgl_kernel` 只做声明，不修改算子。

第 4 条是这个模块自己的目录规则，由 lint 检查，见 [../../README.md](../../README.md) 第 2 节。lint 不需要安装 SGLang。

plugin 加载时检查第 1、2、3 条。任何一条不满足，plugin 就报错，`kernels/` 下的函数一个都不接管。

SGLang 不会因为 plugin 报错而停止启动。它把错误写进启动日志（`Failed to execute general plugin: aklr`），然后继续启动。这时 `kernels/` 以及在它之后登记的 `layers/`、`models/`、`monokernels/` 都不生效，在它之前登记的 aiter plugin 仍然生效。

## 4 工作方式

1. plugin 加载时，找出 `kernels/` 下各层目录里所有算子声明的函数，用 SGLang 的 `HookRegistry`（`HookType.AROUND`）把它们包起来。
2. 之后 SGLang 每次调用这些函数，AKLR 先根据这次调用的输入选 kernel。选到了就运行它，选不到就运行 SGLang 原来的函数。怎么选，见 [../../../core/README.md](../../../core/README.md) 第 5 节。
