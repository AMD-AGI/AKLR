# AKLR 的 harness

harness 是给 agent 用的部分：`skills/` 是做一类任务的流程，`knowledge/` 是写快 kernel 的知识，`kernelforge/` 是让 agent 反复优化一个 kernel 的工具。harness 不被 `aklr/` 的代码引用，改动它不影响框架和评测。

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
| `tdd` | 先写失败的测试，再改代码 |
| `report-progress` | 长时间的任务定时报告进度 |

## 3 knowledge

`knowledge/kernel-optimization-book/` 讲怎样把 kernel 写得更快：与 AKLR 无关的优化知识和案例。它不在 `skills/` 下，所以不作为插件的 skill 加载，agent 从 [AGENTS.md](../AGENTS.md) 找到它。入口是 [SKILL.md](knowledge/kernel-optimization-book/SKILL.md)，写法和维护脚本见同一目录的 [CONTRIBUTING.md](knowledge/kernel-optimization-book/CONTRIBUTING.md)。

这本书的 Python 按它自己的 CONTRIBUTING.md 写，不按本仓库的代码规范，所以 `pyproject.toml` 让 ruff 的 lint 不检查它；ruff 的格式化和其他 pre-commit 检查照常运行。提交前由 pre-commit 运行书自己的检查：`maintenance/book_lint.py` 检查整本书，`maintenance/book_index.py --check` 检查生成的索引。

## 4 kernelforge

`kernelforge/` 让 agent 反复修改一个 kernel，使它更快。它是独立的工具，有自己的 `pyproject.toml`，要单独安装，不作为插件的 skill 加载。安装和使用见同一目录的 [README.md](kernelforge/README.md)。

它的 Python 保留自己的写法，不按本仓库的代码规范，所以 `pyproject.toml` 让 ruff 不检查它，`.pre-commit-config.yaml` 让 `check_suppression_reasons.py` 不检查它；其他 pre-commit 检查照常运行。

## 5 测试

`tests/kernel_optimization_book/` 测 book 的维护脚本，只需要 CPU，要装 pytest 和 PyYAML。从仓库的根目录运行 `python3 -m pytest harness/tests`，改了书的维护脚本时提交前运行。它和 book 一样不经过 ruff 的 lint。

`kernelforge/tests/` 测 KernelForge，运行方法见它的 [README.md](kernelforge/README.md) 第 6 节。
