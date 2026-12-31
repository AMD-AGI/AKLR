# AKLR 的 harness

harness 是给 agent 用的部分：`skills/` 是做一类任务的流程，`knowledge/` 是写快 kernel 的知识，`kernelforge/` 是优化 kernel 的工具，`automations/` 是不需要人值守的流程。它不被 `aklr/` 的代码引用，改动它不影响框架和评测。

## 1 在仓库里使用

不需要安装。`harness/` 是名为 `aklr` 的插件，Claude Code 和 Codex 从仓库里直接加载它。

| agent | 怎样加载 | 怎样调用 skill |
|---|---|---|
| Claude Code | `.claude/skills/aklr` 链接到 `harness/`，插件的清单是 `harness/.claude-plugin/plugin.json`。第一次要在交互式会话里信任这个仓库，之后从仓库的根目录启动 | `/aklr:<skill>`，例如 `/aklr:open-pr`。修改 skill 后运行 `/reload-plugins` |
| Codex | `.agents/skills` 链接到 `harness/skills/` | `$aklr:<skill>` |

## 2 skill

每个 skill 是 `skills/<name>/SKILL.md`，`name` 与目录名相同。skill 用到的脚本放在这个 skill 的目录里。

`open-pr` 会 push 和提交 PR，只能由人启动，agent 不会自己调用：Claude Code 里是 `SKILL.md` 的 `disable-model-invocation: true`，Codex 里是 `agents/openai.yaml` 的 `allow_implicit_invocation: false`。

| skill | 用途 |
|---|---|
| `open-pr` | 提交或更新 PR，PR 的描述里附上每类改动需要的证据。只能由人启动 |
| `review-kernel-pr` | review 一个 kernel 的 PR：接入、正确性、边界情况、性能、比较是否公平、有没有钻评测的空子 |
| `bad-cases` | agent 在 AKLR 里犯过的错，review 和提交 PR 时对照检查 |
| `root-cause-fix` | 修 bug 时先找到根因 |
| `upgrade-stack` | 升级 `stack.json` 里的 SGLang、vLLM 和 aiter，修改受影响的算子，提交 PR |
| `release` | 写一个版本的发布说明，或者给最新的版本打补丁。不批准，也不发布 |
| `tdd` | 先写失败的测试，再改代码 |
| `report-progress` | 长时间的任务定时报告进度 |

## 3 knowledge

`knowledge/kernel-optimization-book/` 讲怎样把 kernel 写得更快：与 AKLR 无关的优化知识和案例。它不在 `skills/` 下，所以不作为插件的 skill 加载，agent 从 [AGENTS.md](../AGENTS.md) 找到它。入口是 [SKILL.md](knowledge/kernel-optimization-book/SKILL.md)，写法和维护脚本见同一目录的 [CONTRIBUTING.md](knowledge/kernel-optimization-book/CONTRIBUTING.md)。

这本书的 Python 按它自己的 CONTRIBUTING.md 写，不按本仓库的代码规范，所以 `pyproject.toml` 让 ruff 的 lint 不检查它；ruff 的格式化和其他 pre-commit 检查照常运行。提交前由 pre-commit 运行书自己的检查：`maintenance/book_lint.py` 检查整本书，`maintenance/book_index.py --check` 检查生成的索引。

## 4 kernelforge

`kernelforge/` 让 agent 一轮一轮地修改一个 kernel，每一轮都检查结果并测速，结果正确而且更快才保留。它是独立的 Python 包，与 `aklr/` 互不依赖，需要单独安装。怎么安装、准备任务、运行和测试，见同一目录的 [README.md](kernelforge/README.md)。

它的 Python 不按本仓库的代码规范写，所以 ruff 的 lint 和格式化，以及 `check_suppression_reasons.py` 都不检查它；其他 pre-commit 检查照常运行。

## 5 automations

`automations/` 在 GitHub 上自动运行：定期升级依赖和发布版本，完成 issue 里的普通任务，诊断失败。它不合并 PR，发布版本要等人批准。有哪些流程、怎么使用和修改，见同一目录的 [README.md](automations/README.md)。

它的 Python 不按本仓库的代码规范写，所以 ruff 的 lint 不检查它和它的测试；ruff 的格式化和其他 pre-commit 检查照常运行。

## 6 测试

`tests/kernel_optimization_book/` 测 book 的维护脚本，只需要 CPU，要装 pytest 和 PyYAML。从仓库的根目录运行 `python3 -m pytest harness/tests`，改了书的维护脚本时提交前运行。它和 book 一样不经过 ruff 的 lint。

`tests/shepherd/` 测 automations 的脚本，见 [automations/README.md](automations/README.md) 第 5 节。
