# AKLR

AKLR is a kernel library for LLM inference on ROCm, where agents write the kernels and every kernel is validated automatically before it serves. It is a step toward AI improving the systems that run AI.

We believe kernel performance will no longer come from rare, hand-tuned efforts but from continuous, automatic improvement, with AI driving each speedup on ROCm.

## Quick Start

### 环境

| | 支持的版本 |
|---|---|
| GPU | AMD Instinct MI300X（gfx942）、MI355X（gfx950） |
| SGLang | 1.0.0 |
| vLLM | 0.35.0 |
| aiter | 0.1.30 及以上 |
| Python | 3.11 及以上 |

AKLR 的每个算子都声明了它适用的 SGLang、vLLM、aiter 版本，版本不符的算子不生效，对应的调用仍然运行 SGLang、vLLM、aiter 自己的实现。

### 安装

在 SGLang 或 vLLM 的容器镜像里安装 AKLR：

```bash
git clone https://github.com/AMD-AGI/AKLR.git
cd AKLR
pip3 install -e .
```

SGLang 1.0.0 的镜像自带的 aiter 是 0.1.29，需要先升级到 0.1.30。AKLR 用到的 aiter plugin 接口从 0.1.30 才有。

```bash
AITER_USE_SYSTEM_TRITON=1 pip3 install -e "git+https://github.com/ROCm/aiter.git@v0.1.30#egg=amd-aiter"
```

两处不能省：`AITER_USE_SYSTEM_TRITON=1` 保留镜像里的 Triton，否则 aiter 会换掉它；`-e` 保留 aiter 的源码目录，SGLang 要从里面找 C++ 头文件。

vLLM 0.35.0 的镜像自带 aiter 0.1.30，不需要这一步。

### 提前编译（可选）

安装后不需要编译，kernel 第一次被调用时才编译。要省掉这段等待，安装后运行一次下面的命令，`--arch` 是 GPU 架构，MI300X 用 `gfx942`，MI355X 用 `gfx950`：

```bash
python3 -m aklr build --arch gfx950
```

编译的结果放在 AKLR 安装目录的 `aklr/data/aot/gfx950/` 下，需要有写权限，之后启动的服务会自动使用。升级 AKLR、torch、triton 或 flydsl 后要重新运行。现在只有一部分 kernel 能提前编译，其余的仍在第一次被调用时编译，见 [aklr/core/README.md](aklr/core/README.md) 第 3.6 节。

### 使用

安装后不需要修改启动命令，SGLang 和 vLLM 启动时会自动加载 AKLR。

如果设置了 plugin 白名单（`SGLANG_PLUGINS` 或 `VLLM_PLUGINS`），需要把 `aklr` 加进去。

要确认 AKLR 是否生效，启动服务时加上 `AKLR_LOG_LEVEL=INFO`。AKLR 每接管一处，日志里就有一行。接管是指用 AKLR 的 kernel 代替 SGLang、vLLM、aiter 自己的实现：

```
[aklr] aiter.gemm_a8w8_blockscale@1 serves aiter's gemm_a8w8_blockscale, version 1
```

没有接管的也有一行，并写明原因。

设置 `AKLR_PLUGIN=0` 可以关闭 AKLR。

### 测试

运行框架的测试。在没有 GPU 的机器上，需要 GPU 的测试会自动跳过：

```bash
pip3 install -r requirements.txt
python3 -m pytest tests
```

评测一个 kernel，需要 GPU。评测报告会打印到终端，同时保存到 `--out` 指定的目录：

```bash
python3 -m aklr evaluate \
    --kernels aklr/plugins/aiter/ops/gemm_op_a8w8/impls/gfx942/32f29bb3.json \
    --repeats 3 \
    --out /tmp/aklr_eval
```

## 环境变量

| 变量 | 作用 | 默认值 |
|---|---|---|
| `AKLR_PLUGIN` | 总开关。设为 `0` 关闭整个 AKLR；设为 `1` 时，各个 plugin 是否启用由它们自己的开关决定 | `1` |
| `AKLR_PLUGIN_AITER` | 设为 `0` 关闭 aiter plugin | `1` |
| `AKLR_PLUGIN_SGLANG` | 设为 `0` 关闭 SGLang plugin。aiter 的函数仍由 aiter plugin 接管 | `1` |
| `AKLR_PLUGIN_VLLM` | 设为 `0` 关闭 vLLM plugin。aiter 的函数仍由 aiter plugin 接管 | `1` |
| `AKLR_LOG_LEVEL` | 日志级别，例如 `INFO` | `WARNING` |
| `AKLR_KERNEL_CACHE_DIR` | kernel 的缓存目录 | `~/.cache/aklr/kernels` |
| `AKLR_DISABLE_JIT` | 设为 `1` 时，kernel 只用提前编译的产物，缺少时报错，不当场编译。用来检查产物是否齐全，不要在线上服务里打开 | `0` |

开发时使用的开关，见各个 plugin 的 README。

## 文档

| 内容 | 文档 |
|---|---|
| 如何接入 aiter、SGLang、vLLM，如何新增一个算子 | [aklr/plugins/README.md](aklr/plugins/README.md)，它列出了每种接入方式的文档 |
| 算子和 kernel 文件怎么写，合格的标准是什么，运行时怎么选 kernel | [aklr/core/README.md](aklr/core/README.md) |
| 如何评测一个 kernel，报告怎么读 | [aklr/evaluation/README.md](aklr/evaluation/README.md) |
| 框架的测试怎么运行、怎么写 | [tests/README.md](tests/README.md) |
| CI 运行什么 | [docs/ci.md](docs/ci.md) |
| AKLR 为什么这样设计 | [docs/design.md](docs/design.md) |
| 代码规范 | [docs/code_style.md](docs/code_style.md) |
| 怎么参与开发 | [CONTRIBUTING.md](CONTRIBUTING.md) |
| 必须遵守的规则 | [AGENTS.md](AGENTS.md)，对人和 agent 都适用 |
| 给 agent 用的 skill 和 kernel 优化知识 | [harness/README.md](harness/README.md) |

## License

AKLR 使用 MIT 许可证，见 [LICENSE](LICENSE)。部分 kernel 的源码，以及 `harness/knowledge/kernel-optimization-book/analysis/` 下的 `hotspot_analyzer.py` 和 `pmc_l2_analyzer.py`，改编自 Apache-2.0 许可的项目，这部分见 [LICENSE-APACHE](LICENSE-APACHE)。`harness/skills/tdd/` 改编自 Matt Pocock 的 MIT 许可项目，许可证见该目录下的 LICENSE。
