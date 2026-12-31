# SGLang plugin：`monokernels/`

## 1 接管什么

`monokernels/` 接管一个模型的整步推理。

SGLang 自己计算一层时，要依次启动很多个 kernel，中间还有跨卡的 all-reduce。这里把模型的一个块，连同它的跨卡通信，放进每张卡的一次 kernel 启动里。块是指模型的 forward 里一个完整的、有名字的单位，例如 token embedding、一层。一层太大时可以分成几块，合起来仍然是完整的一层。

它使用 SGLang 自带的 mono-kernel 入口，不修改 SGLang 的代码。这个目录下，一个子目录是一个模型。模型接管哪些 step、要求哪些启动参数，写在它的 `spec.py` 里。

算子、kernel、合格这些概念，见 [../../../core/README.md](../../../core/README.md)。

### 1.1 启用

SGLang 的启动命令不变，只多加一个参数：

```bash
sglang serve <原来的参数> --enable-amd-monokernel
```

启动日志里有下面这样的一行，就说明生效了。它写明哪些 step 交给了 AKLR，其他的 step 仍然由 SGLang 自己计算。以 GLM-5.3 为例：

```
monokernel aklr_glm53 on gfx950 runs target_verify steps of batch size [1, 2, 3, 4] x 4 tokens (4 of 14 captured decode graphs); every other step runs the standard path
```

草稿模型是推测解码里提出候选 token 的模型。它接管了哪些 step，要看 AKLR 自己打印的这一行，需要加上 `AKLR_LOG_LEVEL=INFO`：

```
[aklr] GLM-5.3's draft model: draft extend steps, and draft decode steps that carry a top-k, of up to 16 rows run AKLR's kernels of its layer's input and of its layer; any other step runs sglang's own forward
```

SGLang 也会为草稿模型打印一行 `monokernel aklr_glm53_nextn ... runs target_verify steps ...`。那一行是按主模型的 step 写的，不代表草稿模型。

环境变量见 [../README.md](../README.md)。

### 1.2 不能使用时

不能使用时，服务启动失败并报错。AKLR 不会悄悄退回 SGLang 自己的代码。

| 报错里有 | 原因 | 怎么处理 |
|---|---|---|
| `--enable-amd-monokernel cannot run this setup:` | 启动参数不满足这个模型的要求 | 报错的下面几行列出了原因，按原因修改启动参数 |
| `another plugin has a mono kernel for ... too` | 别的 plugin 也接管这个模型，例如 sgl-amd-mono | 启动时加上 `SGLANG_PLUGINS=aklr`，只加载 AKLR |
| `... has no kernel for 4 rows, 8 rows: ...` | 某种块在这些行数上没有可用的 kernel。行数是一个 step 里的 token 数 | 冒号后面是原因，按原因处理。例如缺少结果文件，就补上评测 |
| `no monokernel backend 'amd' is registered` 或 `has no spec for ...` | AKLR 没有为这个模型登记 mono kernel。可能的原因：SGLang 的版本不符；GPU 不是这个模型支持的架构；AKLR 被关闭，或者不在 `SGLANG_PLUGINS` 里；AKLR 登记时前面的某一步报错 | 加上 `AKLR_LOG_LEVEL=INFO` 再启动，查看 AKLR 的日志，以及有没有 `Failed to execute general plugin: aklr` |

## 2 新增一个模型或一种块

### 2.1 目录

```
monokernels/
├── __init__.py          声明和登记：sgl_monokernel、register
├── choose.py            各个模型共用的代码：对照开关的名字，choose_kernels，evaluated_sizes
└── glm53/               一个模型
    ├── __init__.py      声明这个模型
    ├── spec.py          SPEC 和 MonoRunner
    ├── draft.py         草稿模型的 SPEC 和 DraftMonoRunner
    ├── check.py         对照开关
    ├── embed/           一种块
    │   ├── operator.py
    │   ├── reference.py
    │   ├── baseline.py
    │   ├── initializer.py
    │   ├── traces/      评测用的 trace
    │   ├── impls/gfx950/<编号>.json                   kernel
    │   └── results/gfx950/MI355X/<编号>.results.json  结果文件
    ├── nextn_entry/     草稿模型那一层的输入
    └── layers/          三种层
```

模型目录里只能有 `__init__.py`、`spec.py`、`draft.py`、`check.py` 这几个文件，和一个个块的目录。`draft.py` 在接管草稿模型时才需要。块的目录直接放在模型目录下，都有 `operator.py`。这样每个 kernel 都属于一个算子，都经过评测。lint 会检查（`scripts/lint/check_plugin_layout.py`）。

一个块的目录里可以放一种块，也可以放几种，怎么分由开发者决定。新增模型时，以 `glm53/` 为模板。

### 2.2 新增一个模型

下面以 `glm53/` 为例。

**第 1 步：声明。** 在 `monokernels/<模型>/__init__.py` 里：

```python
from aklr.plugins.sglang.monokernels import sgl_monokernel

sgl_monokernel(
    package=__name__,
    architecture="GlmMoeDsaForCausalLM",  # HF 的 architecture
    model_type="glm_moe_dsa",             # HF 的 model_type，必须写
    version="==1.0.0",                    # 对照过的 SGLang 版本，见第 3 节规则 6
)
```

模型带有草稿模型时，在同一个 `__init__.py` 里再声明一次。`architecture` 写 SGLang 给草稿模型起的名字，`spec` 写它的 `SPEC` 所在的文件：

```python
sgl_monokernel(
    package=__name__,
    architecture="GlmMoeDsaForCausalLMNextN",
    model_type="glm_moe_dsa",
    version="==1.0.0",
    spec="draft",                         # SPEC 在 draft.py 里。不写时是 spec.py
)
```

**第 2 步：写 `spec.py`。**

```python
SPEC = MonoSpec(
    name="aklr_glm53",
    devices={"gfx950": DeviceLimits(widths=SERVED_ROWS, tp_sizes=TP_SIZES, resident_blocks=RESIDENT_BLOCKS)},
    features=frozenset({Feature.SPECULATIVE_DECODING}),
    requires=Requirements(),
    numerics=NUMERICS,
    model_disable_reasons=model_disable_reasons,
    build=_build,
    api_version=1,
    config_disable_reasons=config_disable_reasons,
)
```

| 字段 | 内容 |
|---|---|
| `devices` | 在每种架构上接管哪些行数，支持哪些 TP 大小 |
| `config_disable_reasons` | 一个函数，返回在这组启动参数下不能使用的原因。返回值里必须包含 `conflict_reasons(hf_config)` 的结果 |
| `model_disable_reasons` | 一个函数，返回模型加载之后不能使用的原因。例如某个权重的类型不是 kernel 读的那一种 |
| `build` | 一个函数，返回 `MonoRunner`。对照开关打开时（`is_checking()` 为真），返回 `CheckedMonoRunner` |

`MonoRunner.forward` 照着 SGLang 这个模型的 forward 来写。它的参数是 `plan` 加上原来 forward 的参数。只保留实际会走到的分支，去掉的分支用断言守住。

草稿模型的 `DraftMonoRunner` 同样照着草稿模型的 forward 来写。NextN 的在构造时包住 `model.forward`，DSpark 的不用，见 4.1。

**第 3 步：写 `check.py`。** `CheckedMonoRunner` 继承 `MonoRunner`，把调用 kernel 的地方换成：先由 SGLang 计算，再由 kernel 计算一遍，然后对比两个结果。

**第 4 步：按 2.3，一种一种地新增块。**

### 2.3 新增一种块

一种块对应一个算子。下面以 `glm53/embed/` 为例。

**第 1 步：写算子。** 算子的输入，就是 SGLang 在这个位置已经有的张量，每张卡各自的那一份。

```python
rows = Axis(name="rows", description="tokens of the step, a row each")
# vocab_rows、d_model 同样是 Axis


class Glm53Embed(DistOperator):
    name = "sglang.glm53_embed@1"        # sglang.<模型>_<块>@<版本>
    requires = {"sglang": "==1.0.0"}     # 对照的 SGLang 版本
    definition = Definition(
        description="...",
        inputs={
            "input_ids": Tensor(shape=(rows,), dtypes=(torch.int64, torch.int32), description="..."),
            "embed_weight": Tensor(shape=(vocab_rows, d_model), dtypes=(torch.bfloat16,), description="..."),
        },
        outputs={
            "embeddings": Tensor(shape=(rows, d_model), dtypes=(torch.bfloat16,), description="...", mutable=True),
        },
    )
    reference = Glm53EmbedReference
    baseline = Glm53EmbedBaseline
    initializer = Glm53EmbedInitializer
```

评测和服务启动时都会 import `operator.py`，所以它必须始终能被 import。先写它引用的三个文件，最后写它。

**第 2 步：写 Reference、Baseline、Initializer。** 一般的写法见 [../../../core/README.md](../../../core/README.md) 第 2 节。这里的要求：

- Reference 给出正确的结果。用什么精度计算，见 [../../../core/README.md](../../../core/README.md) 第 2.3 节。
- Reference 里还要写判据（`criteria`），也就是 kernel 的结果离它多远算正确。数值的旁边要写明依据，例如 SGLang 自己的代码离 Reference 有多远。
- 如果块的输出里带着原样传下去的输入，只比较块自己算出来的部分。例如一层的输出等于输入加上这一层算出来的部分，比较的是后者。
- Baseline 调用 SGLang 自己的函数。它需要的通信环境在 `setup` 里建立，在 `teardown` 里拆除。
- Initializer 按 trace 生成评测的输入。trace 放在 `traces/` 下，一个场景一个文件，例如一种并发数。文件的第一行是说明，之后每行是一个 step，写的是每个请求的行数和上下文的 key 数。例如 `glm53/layers/traces/glm53.c2.mtp4.jsonl`（2 个并发，每个请求 4 行）里的两行：

  ```
  [[4, 16], [4, 1000]]
  [[4, 27676], [4, 223470]]
  ```

  trace 要覆盖这个块会遇到的上下文长度。以 GLM-5.3 的层为例：2048 个 key 以内的（注意力读取全部 key）和超过 2048 个的（要按分数选 top-k）都要有。与上下文长度无关的块，例如 `embed`，trace 里只列行数。

**第 3 步：写 kernel，并评测。** kernel 文件放在 `impls/<架构>/` 下，格式见 [../../../core/README.md](../../../core/README.md) 第 3 节。

```bash
python3 -m aklr evaluate \
    --kernels aklr/plugins/sglang/monokernels/glm53/embed/impls/gfx950/59e2e041.json \
    --devices 0,1,2,3,4,5,6,7 --repeats 3 --out <目录>
```

kernel 评测合格，并且它的结果文件在 `results/<架构>/<型号>/` 下，运行时才会在这种型号的 GPU 上使用它。合格的标准见 [../../../core/README.md](../../../core/README.md) 第 4 节。

**第 4 步：接进 `spec.py`。**

启动时选 kernel。为每个行数准备一次调用的输入，形状与真实的 step 相同：

```python
# MonoRunner.__init__
ids = {f"{rows} rows": torch.zeros(rows, dtype=torch.int64, device=self._embed_weight.device) for rows in widths}
self._embed_kernel = choose_kernels(Glm53Embed, {name: self._embed_call(of) for name, of in ids.items()})
```

每个 step 里，在 SGLang 调用这个块的位置调用 kernel：

```python
# MonoRunner.forward
call = {"input_ids": input_ids, "embed_weight": self._embed_weight}
hidden_states = self._embed_kernel(**call)(**call)
```

`choose_kernels` 只选评测合格的 kernel，确认各张卡选的相同，并且各运行一次，完成编译。缺少 kernel 时它报错，服务启动失败。它返回一个函数：把一次调用的输入传给这个函数，得到这次调用使用的 kernel。

新的块支持的行数比 `spec.py` 的 `SERVED_ROWS` 少时，把 `SERVED_ROWS` 改小。

**第 5 步：接进 `check.py`。** 在同一个位置，先调用 SGLang 自己的代码，再用同一份输入调用 kernel，对比两个结果并写一行日志。返回的是 SGLang 的结果。

```python
# CheckedMonoRunner
def _embed(self, input_ids):
    theirs = self._model.model.embed_tokens(input_ids)
    if self._lines is not None:
        call = self._embed_call(input_ids)
        kernel = self._embed_kernel(**call)  # 没有 kernel 时是 None
        ...                           # kernel(**call) 和 theirs 对比
    return theirs
```

kernel 如果写过 SGLang 的 cache，对比之后要把 SGLang 写入的内容放回去。

**第 6 步：在真实的服务里验证。**

1. 打开对照开关（见 4.2），确认这个块的每一行都有数值，并且不比其他的块低很多。
2. 启动三次服务，比较整体的速度和准确率，三个结果一起报告：
   - 不加 `--enable-amd-monokernel`。
   - 加 `--enable-amd-monokernel`，只加载 sgl-amd-mono，不安装 AKLR。sgl-amd-mono 没有这个模型时跳过这一次。
   - 加 `--enable-amd-monokernel`，只加载 AKLR（`SGLANG_PLUGINS=aklr`）。

   AKLR 的 mono 有没有用，要和前两次里快的那一次比。算子的 Baseline 不变，仍然调用 SGLang 自己的函数。
3. `python3 -m pytest tests/plugins/sglang/` 和 `pre-commit run --all-files` 都通过。

## 3 规则

1. 这个目录里的代码只使用 mono-kernel 入口，不在这里替换 SGLang 和 aiter 的函数、对象，也不改它们的环境变量。例外只有一处，做法与 sgl-amd-mono 相同：包住 NextN 草稿模型的 `forward`，因为 SGLang 的入口不交出它的 step。它只在 AKLR 接管的 step 里起作用，其他的 step 调用原来的 forward。

   这条只管 `monokernels/`。模型 forward 之外的东西要接管时，放到别的模块，按那里的规则做，可以和 mono 同时生效：`sglang.kernels.ops` 下的函数放到 `kernels/`，`sglang.srt.layers` 下的类放到 `layers/`，模型里的一块计算放到 `models/`。都不是时，先和 code owner 讨论。

   logits 由 SGLang 的 logits processor 计算，不做成块：SGLang 的 forward 在 logits processor 内部计算 logits，没有参数可以把 kernel 的结果传进去。要接管它，用 `layers/`。
2. SGLang 的张量（权重、KV cache、页表等）原样传给算子。不为了方便 kernel 而改变它们的布局或精度。
3. AKLR 的块之间传递的量是例外。它的形式可以与 SGLang 的不同，但必须是同一个量，并且要在算子的说明里写清楚。例如 SGLang 的层之间传递“这一层的输出”和“residual”两部分，`glm53` 的层之间传递的是两者之和。
4. 缺少 kernel 时报错，不退回 SGLang 自己的代码。kernel 只在启动时选一次，只通过 `choose_kernels` 来选。模型不自己读环境变量。`SPEC` 只声明每种块都支持的行数。
5. 一层要么整层使用 AKLR 的 kernel，要么整层由 SGLang 计算，不能只接管一层里的一部分。层之间传递的量与 SGLang 的不同时（规则 3），所有的层都要使用 kernel，否则每个交界处都要多运行一个 kernel 来做转换。只写好一部分时，用评测和对照开关来验证，不接进服务。
6. `MonoRunner.forward` 对照的是 SGLang 的确切版本。声明里的 `version` 写成 `==x.y.z`。同一份代码对照过几个版本时，写成 `>=x.y.z,<=x.y.w`，范围里的每个正式版都要对照过。不写没有上限的范围。
7. 声明里必须写 `model_type`。这样别的 plugin 登记的 spec 不会与 AKLR 的互相覆盖。
8. 多卡的 kernel 等待别的卡的数据，最多等 60 秒。超时后让进程报错退出，不带着没等到的数据继续计算。
9. kernel 的源码不 import `aklr`、`aiter`、`sglang`、`vllm`。要使用它们的辅助代码时，把文件复制进 kernel 的源码，并保留文件头和许可证。
10. `tests/plugins/sglang/` 只测框架的部分：声明、登记、`choose_kernels`，用假的算子和假的 kernel。真实的 kernel 由评测检查。
11. 模型的 `__init__.py` 里只有声明，没有别的代码。不管启动的是哪个模型，SGLang 都会加载这个文件。

哪些由程序检查：

- 第 1、4、11 条由 lint 检查（`scripts/lint/check_plugin_sources.py`）。`baseline.py` 和 `initializer.py` 不检查，因为它们要运行 SGLang 自己的代码。
- 缺少 kernel（第 4 条），服务启动时报错。没有写 `model_type`（第 7 条），加载 plugin 时报错。
- 第 9 条由评测的 `static_check` 检查。
- 其余的程序查不了，要人工对照。

## 4 工作方式

### 4.1 启动时和每个 step

启动时：

1. AKLR 把模型登记给 SGLang。只登记 SGLang 版本相符的模型。
2. SGLang 读取这个模型的 `SPEC`（在 `spec.py` 里），检查启动参数。`SPEC` 里写明了接管哪些行数的 step。
3. 模型加载完之后，SGLang 调用 `SPEC.build`。AKLR 在这里为每种块选好 kernel，并各运行一次，完成编译。
4. `SPEC.build` 返回一个 `MonoRunner` 对象。

每个 step：

1. SGLang 把属于 AKLR 的 step 交给 `MonoRunner.forward`。
2. `MonoRunner.forward` 是照着 SGLang 这个模型的 forward 写的。它按同样的顺序，一个块一个块地调用 kernel。
3. 没有做成块的部分，例如最后的 norm 和 logits processor，调用 SGLang 自己的代码。

草稿模型是 SGLang 另外加载的一个模型，有自己的 `SPEC`。它的 step 怎么接管，要看是哪一种：

- **NextN**：SGLang 的入口不交出它的 step，所以它的 `SPEC.build` 自己包住草稿模型的 forward：行数在支持范围内的 step 使用 kernel，其他的 step 调用原来的 forward。例子见 `glm53/draft.py`。
- **DSpark**：SGLang 把它的 step 当作 verify step 交给 spec，不用包。每个请求的行数由 `SPEC` 的 `tokens_per_request` 给出。例子见 `deepseek_v41_flash/draft.py`。

### 4.2 对照开关

对照开关在开发时使用。打开之后，服务仍然由 SGLang 自己计算，同时每个 kernel 用同一份输入再计算一遍，两个结果的差距写进日志。

```bash
AKLR_PLUGIN_SGLANG_MONO_CHECK=1 sglang serve <原来的参数> --enable-amd-monokernel --disable-decode-cuda-graph
```

必须加上 `--disable-decode-cuda-graph`。录进 CUDA graph 的 step，Python 代码只在录制时运行一次，之后没有机会对比。

每种行数的前 10 个 step 各输出一段，每个块一行。各列的意思写在启动日志里。以 GLM-5.3 为例：

```
                        out dB (worst)    KV dB (worst)     index dB (worst)  top-k same
     embed              same
   0 dense_index_layer  no kernel
   1 dense_index_layer  no kernel
   2 dense_index_layer  no kernel
   3 moe_layer          43.2 (42.2)       37.0 (35.1)       -                 -
   4 moe_layer          33.5 (28.9)       33.0 (30.0)       -                 -
  ...
```

草稿模型的 step 另外各有一段：

```
AKLR_PLUGIN_SGLANG_MONO_CHECK: draft model, DRAFT_EXTEND_V2 step 3 of 16 rows, AKLR's kernels against sglang's own on the same inputs
                        out dB (worst)    KV dB (worst)     index dB (worst)  top-k same
     nextn_entry        88.2 (82.9)
     moe_index_layer    21.0 (17.9)       36.6 (34.0)       same              100.0%
```

草稿模型只有一层。这一行的名字，是它在这一步里相当于主模型的哪种层：draft extend 步是 `moe_index_layer`，draft decode 步是 `moe_layer`。

- 没有 kernel 的块不报错，这一行写 `no kernel`。所以只写好一种块时就可以使用对照开关。
- 对照开关只给出数值，不判断对错。对错由评测判断。
- 被对比的 step 里，每个块都多计算了一遍，服务很慢。不要用它来测速度。

### 4.3 更换 SGLang 的版本

一个模型只支持对照过的 SGLang 版本。版本写在两处：模型声明的 `version`，以及每个算子的 `requires`。

更换版本时：

1. 对照新版本的 SGLang，检查 `MonoRunner.forward` 和 `DraftMonoRunner` 照着写的那些 SGLang 函数有没有改动。有改动时，对照着修改。
2. 把声明的 `version` 和各个算子的 `requires` 改成新版本。不改的话，模型不会被登记，评测也会跳过这些 kernel。
3. 重新评测每个 kernel。再按 2.3 的第 6 步，在真实的服务里验证。
