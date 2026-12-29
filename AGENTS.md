# AGENTS.md

## 开始之前先读

| 任务 | 先读的文档 |
|---|---|
| 编写或修改一个 kernel | [docs/rules.md](docs/rules.md)，[aklr/core/README.md](aklr/core/README.md) 第 3 节，[aklr/evaluation/README.md](aklr/evaluation/README.md)，以及该算子所在模块的 README |
| 新增一个算子，或把算子接入 aiter、SGLang、vLLM | [docs/rules.md](docs/rules.md)，[aklr/core/README.md](aklr/core/README.md) 第 2 节，[aklr/plugins/README.md](aklr/plugins/README.md)，以及对应模块的 README |
| 让 kernel 更快：找瓶颈、选优化方法、查硬件参数和案例 | [harness/knowledge/kernel-optimization-book/SKILL.md](harness/knowledge/kernel-optimization-book/SKILL.md) |
| 修改 Python 代码 | [docs/code_style.md](docs/code_style.md) |
| review 一个 PR | [docs/rules.md](docs/rules.md) |
| 编写或修改测试 | [tests/README.md](tests/README.md) |

模块是 `aklr/plugins/` 下的一种接管方式，例如 `sglang/kernels/`。各个模块的 README 列在 [aklr/plugins/README.md](aklr/plugins/README.md) 第 1 节。

## 规则

1. 不要修改 `results/` 目录下的文件，也不要往里添加文件。结果文件只能由 CI 写入。
2. 任务是写算子或 kernel 时，只修改算子目录或模型目录里的文件，以及 `PLUGIN_LIST.md`。其他的文件都是框架。确实需要修改框架时，在 PR 里讲清楚原因，reviewer 同意才行。
3. 不要在 `aklr/plugins/` 下新建模块目录，例如 `sglang/lora/`。新的接管方式要先提 RFC，与 code owner 讨论并约定规则。在已有的模块下新建目录，要按 [aklr/plugins/README.md](aklr/plugins/README.md) 第 2 节的目录规则来建，lint 会检查。
4. 评测或测试没有通过时，如实报告。不要为了让它通过而修改 Reference、判据、trace 或测试。
5. 提交前运行 `pre-commit run --all-files`，全部通过后才能提交。不要用 `git commit --no-verify` 跳过检查。
6. 不要自行合并 PR 或发布版本。所有 PR 和 release 都需要人批准。
