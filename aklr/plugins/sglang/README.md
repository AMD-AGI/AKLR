# AKLR 的 SGLang plugin

SGLang plugin 让 SGLang 用 AKLR 的 kernel 代替它自己的实现。它不修改 SGLang 的代码，SGLang 的启动方式也不变。

算子、kernel、合格这些概念，见 [../../core/README.md](../../core/README.md)。各个 plugin 共用的写法，见 [../README.md](../README.md)。

## 1 使用

装好 AKLR 之后（见仓库根目录的 README），SGLang 照常启动。SGLang 启动时会自动加载这个 plugin。

如果设置了 SGLang 的 plugin 白名单，需要把 `aklr` 加进去：

```bash
SGLANG_PLUGINS=aklr sglang serve ...
```

要确认已经生效，启动时加上 `AKLR_LOG_LEVEL=INFO`，日志里会写出接管了什么。例如：

```
sglang.triton_sparse_mla_fwd@1 serves sglang.kernels.ops.attention.dsa.triton_sparse_mla.triton_sparse_mla_fwd
aklr.plugins.sglang.layers.activation.layer:AklrSiluAndMul serves sglang.srt.layers.activation.SiluAndMul
aklr.plugins.sglang.models.glm53.model:GlmMoeDsaForCausalLM serves GlmMoeDsaForCausalLM
aklr.plugins.sglang.monokernels.glm53.spec:SPEC serves the steps of GlmMoeDsaForCausalLM
```

没有接管的也会写出来，并说明原因，例如 SGLang 的版本不符。

开关：

| 环境变量 | 作用 | 默认值 |
|---|---|---|
| `AKLR_PLUGIN` | 设为 `0`：关闭整个 AKLR | `1` |
| `AKLR_PLUGIN_SGLANG` | 设为 `0`：关闭 `kernels/`、`layers/`、`models/` 和 `monokernels/`。aiter 的函数仍然由 aiter plugin 接管 | `1` |
| `AKLR_PLUGIN_SGLANG_MONO_CHECK` | 设为 `1`：打开 `monokernels/` 的对照开关。开发时使用，见 [monokernels/README.md](monokernels/README.md) 第 4.2 节 | `0` |
| `AKLR_LOG_LEVEL` | 设为 `INFO`：日志里写出接管了什么，以及没有接管的原因 | `WARNING` |

## 2 四种接管方式

| 模块 | 接管什么 | 什么时候生效 | 文档 |
|---|---|---|---|
| `kernels/` | SGLang 的一个 kernel 函数，在 `sglang.kernels.ops` 下 | 安装后自动生效 | [kernels/README.md](kernels/README.md) |
| `layers/` | 各个模型共用的一个层的类，在 `sglang.srt.layers` 下。SGLang 创建这个类的对象时，创建出来的是 AKLR 的子类 | 安装后自动生效 | [layers/README.md](layers/README.md) |
| `models/` | 一种模型架构的模型类。SGLang 按架构名创建模型时，用的是 AKLR 的类。模型里的块可以换成 AKLR 的 | 安装后自动生效 | [models/README.md](models/README.md) |
| `monokernels/` | 一个模型的整步推理 | 启动 SGLang 时加上 `--enable-amd-monokernel` | [monokernels/README.md](monokernels/README.md) |

块是指模型里的一部分，例如 MoE、解码层。模型架构是指 HF 配置里的 architecture，例如 `GlmMoeDsaForCausalLM`。

`layers/` 和 `models/` 都是把 SGLang 的类换成 AKLR 的类，但用处不同：

- `layers/` 管各个模型共用的类。替换的是这个类本身，所有用到它的模型都受影响。
- `models/` 管一个模型自己的东西。按架构名替换模型类，只影响这个架构的模型。一个模型一份代码，可以专门为它优化；两个模型各写各的，互不影响。

要新增 kernel 时，先确定它属于哪一种接管方式，再看对应的文档。现在能接管什么、已经接管了什么，见 [PLUGIN_LIST.md](PLUGIN_LIST.md)。

SGLang 调用的 aiter 函数不在这里，由 AKLR 的 aiter plugin 接管，见 [../aiter/README.md](../aiter/README.md)。SGLang plugin 加载时会一并启用 aiter plugin。

## 3 原则

四种接管方式都要遵守下面的原则。每种方式自己的规则，写在它自己的 README 里。

1. 算子只描述计算。它接管 SGLang 的哪一段代码，在算子之外声明。
2. 接管的对象必须是 SGLang 里一个完整的、有名字的单位，并且要整个接管。
3. 不允许下面的做法：
   - 修改 SGLang 的流程或配置。
   - 把一个算子拆到多个钩子上，在钩子之间传递状态。
   - 把钩子挂在构造函数上，或者挂在录制 CUDA graph 的函数上。
   - 绕过算子，直接调用 kernel。
4. 例外只有两处，都在 `monokernels/` 里：替换 SGLang 的 logits processor 的 `_get_logits`，以及包住草稿模型的 `forward`。原因见 [monokernels/README.md](monokernels/README.md) 第 3 节。

## 4 工作方式

SGLang 启动时，通过入口点 `sglang.srt.plugins`，在每个进程里调用 `aklr.plugins.sglang:register`。`register` 依次做五件事：

1. 启用 aiter plugin。
2. 安装 `kernels/` 的钩子。
3. 登记 `layers/` 的子类。
4. 登记 `models/` 的模型类。
5. 登记 `monokernels/` 的模型。

某一步的检查不通过时，`register` 报错，它后面的步骤不再执行。SGLang 不会因此停止启动：它把错误写进启动日志（`Failed to execute general plugin: aklr`），然后继续启动。这时报错的那一步和它后面的步骤都不生效，前面的步骤仍然生效。
