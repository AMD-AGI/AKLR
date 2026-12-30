# 环境变量

这份文档列出 AKLR 读取的全部环境变量。都不设置时，AKLR 按默认值工作。

在启动进程之前设置，例如：

```bash
AKLR_LOG_LEVEL=INFO sglang serve <原来的参数>
```

默认值是 `0` 或 `1` 的变量是开关，只能设为 `0` 或 `1`，设为其他值会报错。

## 1 启用和关闭

| 变量 | 作用 | 默认值 |
|---|---|---|
| `AKLR_PLUGIN` | 总开关。设为 `0` 关闭整个 AKLR；设为 `1` 时，各个 plugin 是否启用由它们自己的开关决定 | `1` |
| `AKLR_PLUGIN_AITER` | 设为 `0` 关闭 aiter plugin | `1` |
| `AKLR_PLUGIN_SGLANG` | 设为 `0` 关闭 SGLang plugin。aiter 的函数仍由 aiter plugin 接管 | `1` |
| `AKLR_PLUGIN_VLLM` | 设为 `0` 关闭 vLLM plugin。aiter 的函数仍由 aiter plugin 接管 | `1` |

## 2 编译

| 变量 | 作用 | 默认值 |
|---|---|---|
| `AKLR_KERNEL_CACHE_DIR` | kernel 的编译目录，见 [../aklr/core/README.md](../aklr/core/README.md) 第 3.5 节 | `~/.cache/aklr/kernels` |
| `AKLR_DISABLE_JIT` | 设为 `1` 时，kernel 只用提前编译的产物，缺少时报错，不当场编译 | `0` |

### `AKLR_DISABLE_JIT`

用来检查提前编译的产物是否齐全。不设置时，产物里缺少的部分会当场编译，日志里不一定有提示。

```bash
AKLR_DISABLE_JIT=1 python3 -m aklr evaluate --tasks correctness --kernels <kernel 文件>
```

设为 `1` 后，下面两种情况报 `RuntimeError`：

| 情况 | 什么时候报错 | 报错信息里有 |
|---|---|---|
| kernel 没有可用的产物：没有编译过、版本与本机不符，或者加载失败 | 加载 kernel 时 | kernel 的编号 |
| `triton` 或 `flydsl` 的产物里，没有这次调用要用的版本 | 调用 kernel 时 | 缺少的版本在缓存里的路径 |

使用时注意：

- 不要在线上服务里打开。产物不齐时，请求会失败，而不只是第一次调用慢。
- 它对整个进程生效。从产物加载过 `triton` 或 `flydsl` 的 kernel 之后，同一个进程里用同一种语言的其他代码也不能当场编译，例如 Baseline。Baseline 因此报错时，评测测不出它的耗时，kernel 在这条 workload 上不合格。
- 某个版本的产物存在，但文件损坏、读不出来时，仍然会当场编译，日志里有警告。

怎么提前编译，见 [../aklr/core/README.md](../aklr/core/README.md) 第 3.6 节。

## 3 日志和调试

| 变量 | 作用 | 默认值 |
|---|---|---|
| `AKLR_LOG_LEVEL` | 日志级别，例如 `INFO`、`WARNING`。设为 `INFO` 时，日志里写出接管了什么，以及没有接管的原因 | `WARNING` |
| `AKLR_PLUGIN_SGLANG_MONO_CHECK` | 设为 `1` 打开 SGLang 的 mono kernel 的对照开关，见 [monokernels/README.md](../aklr/plugins/sglang/monokernels/README.md) 第 4.2 节 | `0` |
| `AKLR_PLUGIN_VLLM_MONO_CHECK` | 设为 `1` 打开 vLLM 的 GLM-5.3 的 mono 的对照开关，见 [mono/README.md](../aklr/plugins/vllm/models/glm53/mono/README.md) 第 4.4 节 | `0` |

两个对照开关只在开发时使用：引擎自己的代码计算每个 step，AKLR 的 kernel 用同样的输入再算一遍，在日志里比较两者的结果。

## 4 新增一个环境变量

1. 名字以 `AKLR_` 开头。
2. 开关用 `aklr/core/platform/env.py` 的 `env_flag` 读取，例如 `env_flag("AKLR_DISABLE_JIT", default=False)`。
3. 写进这份文档。某个 plugin 的开关，也写进这个 plugin 的 README。
