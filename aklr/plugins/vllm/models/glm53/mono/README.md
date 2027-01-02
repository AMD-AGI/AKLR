# GLM-5.3 的 mono kernel（vLLM）

mono kernel 用 AKLR 的 kernel 接管 GLM-5.3 的整步推理。

vLLM 自己计算一步时，要依次启动很多个 kernel，中间还有跨卡的 all-reduce。这里把模型的一个块，连同它的跨卡通信，放进每张卡的一次 kernel 启动里。块是指模型的 forward 里一个完整的、有名字的单位，例如 token embedding、一层。

它用 vLLM 的开关 `--monokernel` 打开，不修改 vLLM 的代码。

这份文档只讲 GLM-5.3 的 mono kernel，简称 mono。`models/` 这个模块的规则见 [../../README.md](../../README.md)。算子、kernel、合格这些概念见 [../../../../../core/README.md](../../../../../core/README.md)。

## 1 接管什么

交给 mono 的 step 是纯 decode 的 step，行数是 1 到 16 行。使用 MTP 时的 verify step 也算在内。其他的 step 仍然由 vLLM 自己计算。

在交给 mono 的 step 里，下面的块由 AKLR 的 kernel 计算。最后的 norm 和 logits 仍然由 vLLM 计算。

| 块 | 算子 | 目录 |
|---|---|---|
| token embedding | `vllm.glm53_embed@1` | `embed/` |
| 自己选 top-k 的 dense 层 | `vllm.glm53_dense_index_layer@1` | `layers/` |
| 自己选 top-k 的 MoE 层 | `vllm.glm53_moe_index_layer@1` | `layers/` |
| 其他的 MoE 层。它不选 top-k，使用前面最近的一个自己选 top-k 的层选出的结果 | `vllm.glm53_moe_layer@1` | `layers/` |

### 1.1 启用

vLLM 的启动命令不变，只多加一个参数：

```bash
vllm serve <原来的参数> --monokernel
```

server 的配置要满足下面的要求：

| 项 | 要求 |
|---|---|
| GPU | gfx950，例如 MI355X |
| 并行 | `--tensor-parallel-size 8`。不开 pipeline parallel、data parallel、expert parallel |
| 权重 | FP8，scale 按 128×128 分块 |
| KV cache | `--kv-cache-dtype fp8_e4m3` |
| speculative decoding | 不开，或者使用 MTP（`--speculative-config.method mtp`）。其他方法不支持。使用 MTP 时，mono 接管主模型的 verify step，草稿模型仍然由 vLLM 自己计算 |
| CUDA graph | decode 的 step 整步录制（`FULL`，vLLM 的默认值），或者不录制（`--enforce-eager`）。不支持只分段录制（`PIECEWISE`），因为那样没有一个 step 会交给 mono |
| 编译 | 不用 `torch.compile` 编译整个模型，也就是 compilation mode 不是 `STOCK_TORCH_COMPILE` |
| dual-batch overlap | 不开 |
| 权重的位置 | 权重留在 GPU 上不动：不开 sleep mode，不把权重卸载到 CPU，不开权重更新。kernel 直接读取权重所在的显存 |

启动日志里有下面这样的一行，就说明生效了。需要加上 `AKLR_LOG_LEVEL=INFO`。它写明哪些 step 交给了 AKLR，其他的 step 仍然由 vLLM 自己计算：

```
[aklr] monokernel aklr_glm53 runs decode steps of up to 16 rows, those that verify draft tokens among them: AKLR's kernels of the embedding and of the layers, then vLLM's own final norm; every other step, and a draft model, runs vLLM's own forward
```

不加 `--monokernel` 就没有 mono，这个目录里的代码不会运行。

环境变量见 [../../../README.md](../../../README.md)。

### 1.2 不能使用时

不能使用时，服务报错退出。AKLR 不会悄悄退回 vLLM 自己的代码。

| 报错里有 | 原因 | 怎么处理 |
|---|---|---|
| `--monokernel cannot run this setup:` | 配置不满足上面的要求 | 冒号后面列出了全部原因，按原因修改启动参数 |
| `... has no kernel for 4 rows, 8 rows: ...` | 某种块在这些行数上没有可用的 kernel。行数是一个 step 里的 token 数 | 冒号后面是原因，按原因处理。例如缺少结果文件，就补上评测 |

报错的时间有两种：

- 配置不满足要求，或者 embedding 缺少 kernel：启动时报错。
- 层缺少 kernel：在第一个交给 mono 的 step 报错。层的 kernel 要到这时才选，因为 vLLM 在模型创建之后才创建 KV cache。vLLM 启动时会录制 CUDA graph，录制之前先把这个 step 运行一遍，所以默认情况下仍然是启动时报错。加了 `--enforce-eager` 时不录制，要到第一个请求才报错。

## 2 新增一种块

### 2.1 目录

```
mono/
├── choose.py            各个文件共用的代码：对照开关的名字，choose_kernels，evaluated_sizes
├── spec.py              MonoRunner、build、config_disable_reasons
├── check.py             对照开关
├── embed/               一种块
│   ├── operator.py
│   ├── reference.py
│   ├── baseline.py
│   ├── initializer.py
│   ├── traces/          评测用的 trace
│   ├── impls/gfx950/           kernel
│   └── results/gfx950/MI355X/  结果文件
└── layers/              三种层，三个算子，文件与 embed/ 相同
```

一个目录里可以放一种块，也可以放几种，怎么分由写的人决定。

SGLang 也有 GLM-5.3 的 mono kernel，见 [../../../../sglang/monokernels/README.md](../../../../sglang/monokernels/README.md)。两边的 `choose.py`、`spec.py`、`check.py`，以及其中的类名和函数名都相同。

### 2.2 步骤

一种块对应一个算子。下面以 `embed/` 为例。

**第 1 步：写算子。** 算子的输入，就是 vLLM 在这个位置已经有的张量，每张卡各自的那一份。

```python
rows = Axis(name="rows", description="tokens of the step, a row each")
# vocab_rows、d_model 同样是 Axis


class Glm53Embed(DistOperator):
    name = "vllm.glm53_embed@1"          # vllm.<模型>_<块>@<版本>
    requires = {"vllm": "==0.35.0"}      # 对照的 vLLM 版本
    definition = Definition(
        description="...",
        inputs={
            "input_ids": Tensor(shape=(rows,), dtypes=(torch.int32, torch.int64), description="..."),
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

评测和服务启动时都会 import `operator.py`，而评测的环境里不一定安装了 vLLM。所以 `operator.py` 不 import `vllm`，并且必须始终能被 import。先写它引用的三个文件，最后写它。

**第 2 步：写 Reference、Baseline、Initializer。** 一般的写法见 [../../../../../core/README.md](../../../../../core/README.md) 第 2 节。这里的要求：

- Reference 给出正确的结果。用什么精度计算，见 [../../../../../core/README.md](../../../../../core/README.md) 第 2.3 节。
- Reference 里还要写判据（`criteria`），也就是 kernel 的结果离它多远算正确。数值的旁边要写明依据，例如 vLLM 自己的代码离 Reference 有多远。
- 如果块的输出里带着原样传下去的输入，只比较块自己算出来的部分。
- Baseline 调用 vLLM 自己的这个块。它需要的通信环境在 `setup` 里建立，在 `teardown` 里拆除。例如 `embed/` 的 Baseline 创建一个 vLLM 的 TP group，再创建一个 vLLM 的 `VocabParallelEmbedding` 来运行。
- Initializer 按 trace 生成评测的输入。trace 放在 `traces/` 下。与上下文长度无关的块，例如 `embed`，trace 里只列行数：`embed/traces/rows_1_16.json`。与上下文长度有关的块，例如层，trace 要覆盖这个块会遇到的上下文长度。

**第 3 步：写 kernel，并评测。** kernel 文件放在 `impls/<GPU 架构>/` 下，格式见 [../../../../../core/README.md](../../../../../core/README.md) 第 3 节。

```bash
python3 -m aklr evaluate \
    --kernels aklr/plugins/vllm/models/glm53/mono/embed/impls/gfx950/<编号>.json \
    --devices 0,1,2,3,4,5,6,7 --repeats 3 --out <目录>
```

kernel 评测合格，并且它的结果文件在 `results/<GPU 架构>/<GPU 型号>/` 下，运行时才会在这种型号的 GPU 上使用它。合格的标准见 [../../../../../core/README.md](../../../../../core/README.md) 第 4 节。

**第 4 步：接进 `spec.py`。**

启动时选 kernel。为每个行数准备一次调用的输入，形状与真实的 step 相同：

```python
# MonoRunner.__init__
ids = {f"{rows} rows": torch.zeros(rows, dtype=torch.int32, device=self._embed_weight.device) for rows in served_rows}
self._embed_kernel = choose_kernels(
    Glm53Embed, {name: self._embed_call(input_ids) for name, input_ids in ids.items()}
)
```

每个 step 里，在 vLLM 调用这个块的位置调用 kernel：

```python
# MonoRunner._embed，MonoRunner.forward 调用它
call = self._embed_call(input_ids)  # {"input_ids": input_ids, "embed_weight": self._embed_weight}
return self._embed_kernel(**call)(**call)
```

`choose_kernels` 返回一个函数。把一次调用的输入传给它，它返回这次调用使用的 kernel。

新的块支持的行数比 `spec.py` 的 `SERVED_ROWS` 少时，把 `SERVED_ROWS` 改小。

**第 5 步：接进 `check.py`。** 在同一个位置，先调用 vLLM 自己的代码，再用同一份输入调用 kernel，对比两个结果并写一行日志。返回的是 vLLM 的结果。

```python
# CheckedMonoRunner
def _embed(self, input_ids):
    theirs = self._model.embed_input_ids(input_ids)
    if self._lines is not None:
        call = self._embed_call(input_ids)
        kernel = self._embed_kernel(**call)  # 没有 kernel 时是 None
        ...                           # kernel(**call) 和 theirs 对比
    return theirs
```

kernel 如果写过 vLLM 的 cache，对比之后要把 vLLM 写入的内容放回去。

**第 6 步：在真实的服务里验证。**

1. 打开对照开关（见第 4.4 节），确认这个块的每一行都不是 `no kernel`，并且 kernel 的差距与“vLLM 自己再算一遍”的差距相近。
2. 加上和不加 `--monokernel` 各启动一次服务，比较整体的速度和准确率。
3. `python3 -m pytest tests/plugins/vllm/` 和 `pre-commit run --all-files` 都通过。

## 3 规则

1. 只在 AKLR 自己的模型类里接入。不修改 vLLM 和 aiter 的函数、对象、环境变量。
2. vLLM 的张量（权重、KV cache 等）原样传给算子。不为了方便 kernel 而改变它们的布局或精度。
3. AKLR 的块之间传递的量是例外。它的形式可以与 vLLM 的不同，但必须是同一个量，并且要在算子的说明里写清楚。
4. 缺少 kernel 时报错，不退回 vLLM 自己的代码。kernel 只选一次：embedding 的在启动时选，层的在第一个交给 mono 的 step 选（见第 4.2 节）。`SERVED_ROWS` 只列出每种块都支持的行数。
5. 层要么全部使用 kernel，要么全部不使用。AKLR 的层之间传递的量与 vLLM 的不同（规则 3），混用时每个交界处都要多做一次转换。只写好一部分层时，用评测和对照开关来验证，不接进服务。
6. `MonoRunner.forward` 对照的是 vLLM 的一个确切的版本。算子的 `requires` 和 `@vllm_model` 的 `version` 写成 `==x.y.z`，不写范围。
7. 多卡的 kernel 等待别的卡的数据，最多等 60 秒。超时后让进程报错退出，不带着没等到的数据继续计算。
8. kernel 的源码不 import `aklr`、`aiter`、`sglang`、`vllm`。要使用它们的辅助代码时，把文件复制进 kernel 的源码，并保留文件头和许可证。
9. 不在 `tests/` 里为 `MonoRunner`、`CheckedMonoRunner` 和各个块写测试。它们要用到真实的算子，而 `tests/` 只用假算子。块由评测来检查，`MonoRunner` 由对照开关和真实的服务来验证（第 2.2 节的第 6 步）。

第 4 条在选 kernel 时检查，第 8 条由评测的 `static_check` 检查。其余的程序查不了，要人工对照。

## 4 工作方式

### 4.1 入口

vLLM 没有给 plugin 提供 mono kernel 的入口。`--monokernel` 只是一个开关，vLLM 自带的各个模型自己读取它。所以入口要做的事，由 AKLR 自己的模型类 `AklrGlm53Model`（[../model.py](../model.py)）来做：

| 什么时候 | `AklrGlm53Model` 做什么 |
|---|---|
| 启动，检查配置 | `__init__` 调用 `config_disable_reasons` |
| 权重加载完，选 kernel | `process_weights_after_loading` 调用 `build`，得到一个 `MonoRunner` |
| 每个 step，决定是否交给 mono | `forward` 调用 `MonoRunner.supports_step` |
| 运行一个交给 mono 的 step | `forward` 调用 `MonoRunner.forward` |

`config_disable_reasons`、`build`、`MonoRunner` 都在 `spec.py` 里。`spec.py` 里还有两个常量：`SERVED_ROWS` 是接管的行数，`TP_SIZES` 是支持的 TP 大小。

### 4.2 启动时

1. vLLM 用 `AklrGlm53Model` 创建模型。加了 `--monokernel` 时，它调用 `config_disable_reasons`。返回了原因，服务就报错退出。
2. 权重加载完之后，vLLM 调用模型的 `process_weights_after_loading`，它调用 `build`。AKLR 在这里为 embedding 选好 kernel，并在每个行数上各运行一次，完成编译。
3. `build` 返回一个 `MonoRunner` 对象。
4. 在第一个交给 mono 的 step，AKLR 为三种层选好 kernel，并用每种层的第一层的 cache，在每个行数上各运行一次，完成编译。这一步要等 vLLM 创建好 KV cache，所以不在 `build` 里做。默认情况下，这个 step 是 vLLM 录制 CUDA graph 之前的预热。如果这个 step 正在被录制，就报错。

### 4.3 每个 step

1. `AklrGlm53Model.forward` 调用 `MonoRunner.supports_step`。满足下面三个条件的 step 交给 `MonoRunner.forward`，其他的 step 运行 vLLM 的 forward：
   - 是纯 decode 的 step。
   - 行数在 `SERVED_ROWS` 里，也就是 1 到 16 行。
   - token 是以 id 传入的。
2. `MonoRunner.forward` 是照着 vLLM 这个模型的 forward（`DeepseekV32Model.forward`）写的。它按同样的顺序，一个块一个块地运行。
3. 没有做成块的部分，调用 vLLM 自己的代码。

`MonoRunner.forward` 到最后的 norm 为止，与 `DeepseekV32Model.forward` 相同。logits 由 vLLM 的另一次调用计算。

使用 MTP 时：

- 主模型的 step 是 verify step：一个请求占几行，也就是上一个 token 加上草稿的 token。vLLM 把它算作 decode step，所以它也交给 mono。
- 行数是所有请求的行数之和，仍然不能超过 16 行。例如有 5 个草稿 token 时，一个请求占 6 行，最多 2 个请求的 step 可以交给 mono，再多就运行 vLLM 的 forward。

层的 kernel 需要每一行自己的 block table，以及每一行能看到的 key 数。vLLM 已经把它们按行展开，放在 indexer 的元数据里（`.decode.block_table`、`.decode.seq_lens`）。`spec.py` 的 `step_rows` 直接读取它们。

`supports_step` 怎么判断：

- vLLM 不告诉模型这个 step 是 prefill 还是 decode。`supports_step` 从这个 step 的 attention 元数据里读取：`get_forward_context().attn_metadata` 里有 `num_prefills` 和 `num_decodes`。
- 它只读取每张卡上都相同的内容，所以各张卡的判断相同。
- 录进 CUDA graph 的 step，重放时不再经过 `forward`，录制时走哪条路径，重放时就是哪条路径。vLLM 对这个模型只把整步的 decode 录成图（`FULL`），这时 `supports_step` 照常判断。分段录制的图（`PIECEWISE`）还会被带有 prefill 的 step 重放，所以在这种模式下 `supports_step` 一律返回否。

### 4.4 对照开关

对照开关在开发时使用。打开之后，服务仍然由 vLLM 自己计算。在被对比的 step 里，AKLR 的 kernel 用同一份输入也计算一遍，两个结果的差距写进日志。

```bash
AKLR_PLUGIN_VLLM_MONO_CHECK=1 vllm serve <原来的参数> --monokernel --enforce-eager
```

必须加上 `--enforce-eager`。录进 CUDA graph 的 step，Python 代码只在录制时运行一次，之后没有机会对比。

流是指在各层之间传递的 hidden states。对比三样东西：

- embedding：kernel 的结果，与 vLLM 的 embedding 的结果。
- 每一层：把 vLLM 这一层收到的流传给 kernel，比较的是这一层加到流上的量。同时，vLLM 自己的这一层在同一份输入上再计算一遍，也比较一次。
- 整步：全部用 kernel 计算一遍，与 vLLM 自己计算的结果比较，比较的是最后的 norm 的输出。vLLM 自己的整步也再计算一遍，比较一次。

“vLLM 自己再算一遍”是用来参照的：vLLM 的层在同一份输入上计算两遍，两次的结果并不完全相同。kernel 与 vLLM 的差距如果和这个差距差不多大，就是正常的。

kernel 也会写这一层的 cache。所以每次都是 kernel 先计算，vLLM 自己的代码最后计算，cache 里留下的是 vLLM 写入的内容。

每个被对比的 step 输出一段：

```
[aklr] AKLR_PLUGIN_VLLM_MONO_CHECK: step 1 of 2 rows, AKLR's kernels against vLLM's own on the same inputs
     embed               same
     the step            14.9 dB the kernels         12.4 dB vLLM's own again
     dense_index_layer@1 3 layers                    the kernel                  least 28.7 dB               median 29.7 dB
     dense_index_layer@1 3 layers                    vLLM's own again            least 28.4 dB               median 30.0 dB
     moe_layer@1         57 layers                   the kernel                  least 13.3 dB               median 24.4 dB
     moe_layer@1         57 layers                   vLLM's own again            least 15.1 dB               median 24.8 dB
   7 moe_layer@1         13.3 dB the kernel          28.6 dB vLLM's own again
```

- `embed`：`same` 表示完全相同。`0.5 apart at the most` 表示相差最大的一个值差 0.5。`no kernel` 表示这个行数没有 kernel。
- dB 越大表示越接近。20 dB 表示相差十分之一。
- `the step`：整步。前一个数是 kernel 与 vLLM 的差距，后一个数是 vLLM 自己两遍之间的差距。
- 每种层有两行，各给出这种层里差距最大的一层（`least`）和中位数（`median`）。
- 最后几行是这一步里 kernel 离 vLLM 最远的 8 层，开头的数字是第几层。

另外：

- 没有 kernel 的块不报错。所以只写好一种块时就可以使用对照开关。
- 每种行数先对比前 10 个 step，之后每 100 个 step 对比 1 个，最多对比 40 个。
- 对照开关只给出数值，不判断对错。对错由评测判断。
- 被对比的 step 要计算好几遍，而且不使用 CUDA graph，服务很慢。不要用它来测速度。

### 4.5 更换 vLLM 的版本

这个模型只支持 vLLM 的一个版本。版本写在两处：`../model.py` 里模型声明的 `version`，以及每个算子的 `requires`。

更换版本时：

1. 阅读新版本的 `DeepseekV32Model.forward`，找出它与 `MonoRunner.forward` 对照的那个版本有哪些不同。
2. 有不同时，对照着修改 `MonoRunner`。
3. 把 `version` 和各个算子的 `requires` 改成新版本。不改的话，AKLR 不登记这个模型，vLLM 使用它自己的模型类，评测也会跳过这些 kernel。
4. 重新评测每个 kernel。再按第 2.2 节的第 6 步，在真实的服务里验证。

## 5 层的评测：设计说明

这一节说明 `layers/` 的 Reference、Baseline、Initializer 为什么这样写。修改这三个文件之前先读这一节。

### 5.1 Baseline 怎么调用 vLLM 的层

Baseline 是 vLLM 自己的 `DeepseekV32DecoderLayer`。它按 8 卡服务的方式创建一次。每次调用时，把层的参数、旋转表和 cache 指向这次调用的张量，不复制。

**交界处多一次 `fused_allreduce_rms_norm`。** 在服务里，一层收到的流还没有加上前一层各卡的 MLP 输出。这一层的第一次 kernel 启动（`fused_allreduce_rms_norm`）把这些输出跨卡求和，加到流上，再做 norm。这一层自己的 MLP 输出，留给下一层去加。而算子的输入是已经加好的、完整的流。所以 Baseline 这样调用：

- 每张卡在流的旁边传入一份全零的 MLP 输出。求和之后流没有变化，norm 也与服务里的相同。
- 这一层自己的 MLP 输出，用下一层本来会做的那一次启动来求和。那一次启动算出的 norm 不使用。
- 因此 Baseline 的一次调用有三次这样的启动，而服务里的一层是两次。

**不用模型的第 0 层来代表一种层。** 第 0 层的流没有东西要加，vLLM 对它使用普通的 `RMSNorm`。两种 norm 的舍入次数不同：

- 普通的 `RMSNorm` 舍入两次：`bf16(bf16(x r) w)`。
- 其他层使用的 `fused_allreduce_rms_norm` 只舍入一次：`bf16(x r w)`。Reference 也是这样计算的。

两种算法在大约三成的值上相差最后一位。norm 的后面是 FP8 的 GEMM，它把这一位的差别放大成输入的一整个 E4M3 台阶：`qkv_a` 的输出与 Reference 的差距是 36 dB，而不是 47 dB，后面的计算都跟着变化。所以三种层各选一个前面还有层的层来代表。

aiter 做这次启动的 kernel 只支持一部分行数：8 卡上的 GLM-5.3 是 8 行，不是 16 行。行数超过时，vLLM 先求和，再使用舍入两次的 `RMSNorm`。服务里是这样，Baseline 里也是这样。

**一个 step 的元数据只创建一次。** 在服务里，attention 和 indexer 的元数据每个 step 创建一次，所有的层共用，不算作某一层的工作。Baseline 用 vLLM 自己的 builder，为每个 step 的张量创建一次（`_step`）。只要这些张量还在，并且没有被写过，就一直使用这一份。

不选 top-k 的层（`moe_layer`）在服务里不读取位置：自己选 top-k 的层已经把位置换成了 KV 的 slot，放在 step 的元数据里。在 Baseline 里，这种层在一个 step 的第一次调用时发现位置还没有换，就自己用 vLLM 的 kernel 换好，放进元数据。所以：

- 一个 step 的第一次调用不能用来计时。
- 第一次调用如果落在 CUDA graph 的录制过程中，会报错。

**forward context 里写的是整步录制。** 服务把交给 mono 的 decode step 都整步录制（`FULL_DECODE_ONLY`）。这种情况下，vLLM 按 `MAX_MODEL_LEN` 选择 indexer 的 top-k kernel，而不是按这个 step 里最长的上下文来选。Baseline 要与它一致。

**top-k 的缓冲区是这次调用自己的张量。** 在服务里，自己选 top-k 的层把选出的 top-k 写进各层共用的缓冲区。Baseline 把这个缓冲区换成这次调用自己的 `[rows, 2048]` 张量，直接返回，不复制。

**`setup` 和 `teardown`。** `setup` 做三件事：设置 `SETTINGS` 里的环境变量；按服务的 worker 的方式创建 vLLM 的 group，也就是在 `torch.distributed` 的 group 上调用 `init_distributed_environment`，再调用 `initialize_model_parallel`；创建 workspace manager。`teardown` 把这些全部撤销，并丢弃创建好的层。`torch.distributed` 自己的 group 不属于 vLLM，不销毁（`_leave_world`）。

### 5.2 Initializer 怎么生成输入

**trace 的文件。** 一个场景一个文件。同一个文件里的 step 结构相同，上下文长度在 5 个值里轮流取：16、1000、27676、223470、381682。

| 文件 | 场景 |
|---|---|
| `glm53.c1.mtp5.jsonl`、`glm53.c2.mtp5.jsonl` | 并发数为 1、2 的 verify step：使用 MTP，5 个草稿 token，一个请求 6 行。3 个请求是 18 行，超过了 kernel 的 16 行，所以没有并发数为 3、4 的文件 |
| `glm53.decode.jsonl` | decode step，一个请求 1 行，分别有 1、2、3、4、8、16 个请求 |
| `glm53.padded.jsonl` | 带有填充行的 step。填充行只有 vLLM 才有，见下面的说明 |

**trace 的格式。** 第一行是模型固定的量。之后每行是一个 step，每个请求一项 `[q, kv]`：在这个 step 里它有 q 行，它的最后一行能看到 kv 个 key。

```
{"model": "zai-org/GLM-5.3", "topk": 2048}
[[1, 16]]
[[6, 16], [6, 1000]]
[[1, 1000], [1, 27676], [1, 223470], [0, 0]]
[[0, 1], [0, 1], [0, 1], [0, 1]]
[[0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6]]
```

- decode step 的请求是 1 行，`q` 是 1。
- verify step 的请求是上一个 token 加上草稿的 token，一共 `q` 行。
- `q` 是 0 的项是填充行，有两种：
  - vLLM 用填充行把一个 step 补到 CUDA graph 的行数。这种填充行的 `kv` 是 0，例如上面第 4 行末尾的 `[0, 0]`。
  - 录制 CUDA graph 时的 step 全部是填充行，这时 `kv` 不是 0。decode 的图里每行的 `kv` 是 1；verify 的图里一个请求的各行依次是 1 到 q。上面的最后两行就是这两种情况。

**行的位置和 slot。** 一个请求的各行在位置 `kv - q` 到 `kv - 1`。每一行能看到它自己和它之前的 key，同一个请求里排在它前面的行也算在内。一行写入的 slot 由它的位置决定，slot 从请求的 block table 里得到。block table 里超出上下文的项，是 vLLM 的空 block（0 号）。两个请求不共用 block。填充行的位置是 0，slot 是 -1，block table 全部是空 block，它看到的是空 block 开头的 kv 个 key。

**传给层的 top-k（`topk_indices`）。** 与 indexer 留下的相同：

- key 多于 2048 个的行：其中 2048 个 key 的位置，顺序任意。
- 其他的行：每个 key 的位置，按顺序排列，后面用 -1 补齐。
- 一个请求有几行时，每一行拿到的位置里，一定包含它自己的位置和同一个请求里前面几行的位置。这些是这个 step 正在写入的 key。indexer 总是会选到一个 token 最后的几个 key。

**哪些量在各张卡上相同。** 输入都在 GPU 上生成。

- 各张卡相同的量，每张卡用同一个种子的生成器来抽取，所以抽出的值相同：流、行的位置、slot、block table、长度、KV cache、index cache、旋转表、各个 norm、`qkv_a`、indexer 的权重、router 和它的 bias。两个 cache 在各张卡上相同，是因为在 vLLM 里 `qkv_a` 和 indexer 在每张卡上都是完整的一份。
- 每张卡各有一份的量：`q_b`、`w_uk_t`、`w_uv`、`o_proj`、experts 或 dense MLP。

权重在每一组输入里都相同。张量按固定的顺序从两个生成器里抽取：先抽权重，再依次抽各个 step。改变顺序，同一个种子就会得到另一组输入。

**权重的大小。** 权重是正态分布的，标准差是 `fan_in ** -0.5`。FP8 的权重存成 E4M3，每个 128×128 的块有一个 scale，等于这个块的最大绝对值除以 448，与 checkpoint 的做法相同。然后各个块的 scale 再乘上 `2 ** u`，`u` 在一个宽度为 `GAIN_SPAN` 的区间里均匀取值，用来拉开各个块的大小。

- 这个区间取在 0 以下，也就是 scale 只缩小、不放大。如果不缩小，experts 加到流上的量会是流的两倍。它们的输入要舍入成 FP8，这时两个都正确的 kernel 在最后一位上的差别，会变成 `layer_out` 上百分之几的差别，无法判断对错。
- `q_b` 和 absorb 的两个权重（`w_uk_t`、`w_uv`）的区间高出 1（`ATTENTION_MOST`），也就是大一倍。这样 attention 的输出是流的十分之一。不能再大：vLLM 把 attention 的 query 舍入成 E4M3，两个都正确的 attention 之间本来就相差大约 26 dB。

linear 的权重在每一行的后面带有 vLLM 的 padding。experts 的权重按 vLLM 传给 aiter 的方式重新排列。cache 里的 KV 项是正态分布的。index key 是正态分布的值，再乘上它自己的、2 的幂的 scale，与层写入的方式相同。

**路由（`ROUTE_LOGITS`）。** 有 experts 的层，流是正态分布的，只调整它在 router 各行张成的空间里的分量：每一行选中的 8 个 expert 是随机抽取的，它们的 logit 取在 `ROUTE_LOGITS` 的范围里，其他 expert 的 logit 是 0。这样做的原因：用正态分布的流算出的 256 个分数里，第 8 名和第 9 名有时相差不到千分之一，router 的输入舍入到 bf16 就可能换掉其中一个。一行如果因此被路由到另一个 expert，它的输出就完全不同，无法与 Reference 比较。

**cache 的两边各有一个全零的 block。** cache 放在一块更大的存储里，前后各多出一个 block（`_between_blocks`）。一次调用不能修改这两个 block。填充行的 slot 是 -1，正好落在前面的那个 block 里。

### 5.3 Reference 怎么比较

**`layer_out` 比较的是层加到流上的量**，也就是 `layer_out - hidden_states`。流是原样传下去的。如果把流也算进去，同样大小的误差会得到不同的读数：层加上的量是流的五分之一时，读数是 38 dB；层加上的量与流一样大时（上下文只有几个 key），读数是 28 dB。

**没有位置的行不比较。** 填充行在补齐的 step 里没有任何位置，它的输出没有定义：

- vLLM 自己的层里，自己选 top-k 的层每次调用给它的值都不相同；不选 top-k 的层给它的是只看 slot 0 的结果。
- Reference 的 `run` 给它的 attention 是 0。

**cache 只比较字节不同的 slot（`_slots_apart`）。** 字节相同，值就相同。一个 step 里每一行只写一个 slot。服务的 cache 有几个 GiB，如果全部解码成 fp32，再转换成判据使用的 fp64，一次检查需要几十 GiB 的内存。

`kv_cache` 比较的是解码之后的值。`index_k_cache` 比较的是解码之后的 key，也就是值乘以 scale：同一个 key 用另一个 2 的幂的 scale 来存，仍然算同一个 key。

**cache 之外的字节不能改动（`_written_beside`）。** 填充行的 slot 是 -1，在 cache 的第一个字节之前。只比较 cache 本身，发现不了写到那里的内容。

**`topk_indices` 的规则。** 排在第 2048 名附近的位置，两个 kernel 可能选得不同：投影的求和顺序不同时，分数相近的位置谁先谁后都有可能。所以：

- Reference 填满的行（没有 -1）：位置的顺序任意。分数与这一行第 2048 名相差不超过 `SWAP_WIDTH` 的位置，可以换成一个没有被选上、分数同样接近的位置。
- Reference 没有填满的行：必须完全相同，位置按顺序排列，后面是 -1。
- kernel 的 `topk_indices` 在每一行都符合上面的规则时，`layer_out` 与“用 kernel 自己选出的位置计算的层”比较，不与“用 Reference 选出的位置计算的层”比较。因为选中的 KV 项只要有几个不同，层的输出就不同。
