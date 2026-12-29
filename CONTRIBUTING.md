# 参与开发

这份文档是参与开发的入口。规则写在下面列出的文档里，这里只多写提交 PR 的要求。

## 1 准备环境

在 SGLang 或 vLLM 的容器镜像里，从仓库的根目录运行：

```bash
pip3 install -r requirements.txt   # 安装开发工具：pre-commit、ruff、mypy、pytest
pip3 install -e .                  # 安装 AKLR
pre-commit install                 # 之后每次 git commit 自动运行检查
```

工具的版本固定在 `.pre-commit-config.yaml` 和 `requirements.txt` 里。

## 2 提交之前

```bash
pre-commit run --all-files         # 代码检查，必须全部通过
python3 -m pytest tests            # 框架的测试。修改了 aklr/ 或 tests/ 时运行
```

新增或修改了 kernel 时，运行评测，见 [aklr/evaluation/README.md](aklr/evaluation/README.md)。

## 3 规则在哪里

| 内容 | 文档 |
|---|---|
| 必须遵守的规则，以及做每类任务之前先读什么。对人和 agent 都适用 | [AGENTS.md](AGENTS.md) |
| 写算子、kernel 和接入引擎的代码要遵守的规则，以及每条在哪里检查 | [docs/rules.md](docs/rules.md) |
| 代码规范 | [docs/code_style.md](docs/code_style.md) |
| 测试怎么写 | [tests/README.md](tests/README.md) |
| CI 运行什么 | [docs/ci.md](docs/ci.md) |
| AKLR 为什么这样设计 | [docs/design.md](docs/design.md) |

## 4 提交 PR

1. PR 的说明按模板填写：为什么改，范围，运行了什么，没有运行什么，风险。
2. 所有 PR 都需要人 approve 才能合入。
3. 只改 kernel 的 PR，reviewer 根据评测的结论决定是否批准，不逐行读 kernel 的源码。所以评测的报告要附在 PR 里。
4. 做算子或 kernel 的 PR 不修改框架。框架的范围见 [AGENTS.md](AGENTS.md) 的规则 2。确实需要修改时，在 PR 里讲清楚原因，reviewer 同意才行。
