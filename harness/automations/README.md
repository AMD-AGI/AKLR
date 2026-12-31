# 自动化

不需要人值守的流程。它们是 GitHub 上的 workflow，由 agent 完成其中需要判断的部分，用 [gh-aw](https://github.com/github/gh-aw) 编写。它们只提出改动，不合并 PR，不批准，不发布版本。

## 1 有哪些流程

| 流程 | 什么时候运行 | 做什么 |
|---|---|---|
| `fortnightly-stack-upgrade` | 每两周的周日 0 点（北京时间）；升级 PR 的 CI 结束时；手动 | 有新的 SGLang、vLLM 或 aiter 时，改好 AKLR，开一个草稿 PR。CI 没有通过就修，修不了的交给 code owner；通过之后写上结果，请人 review |
| `maintain-pull-requests` | 成员在升级 PR 里评论 `@aklr-shepherd`；手动 | 按评论的要求处理这个 PR：回答问题，处理 review，修 CI |
| `shepherd` | issue 打上标签 `shepherd`；手动 | 完成 issue 里写的普通任务：回答问题，或开一个草稿 PR。它也负责把上一行的评论转给 `maintain-pull-requests` |
| `diagnose-stops` | 上面三个流程失败时；issue 打上标签 `shepherd:needs-diagnose`；手动 | 找出原因并报告。原因在 playbook 里时，开一个草稿 PR 来修 |

`shepherd` 不做 kernel 的批量编写和优化。

issue 的标签表示它的状态：

| 标签 | 意思 |
|---|---|
| `shepherd` | 请 agent 来做。做完之后要继续，就重新打上它 |
| `shepherd:done` | 完成了 |
| `shepherd:idle` | 现在没有要做的，以后可能还有 |
| `shepherd:needs-diagnose` | 做不下去，等 `diagnose-stops` 找原因 |
| `shepherd:needs-owner` | 要由人来决定或处理 |

GitHub 只从默认分支读取由 `schedule`、`issues`、`issue_comment` 和 `workflow_run` 触发的 workflow，所以这些流程进入默认分支 `main` 之后才运行。它们开的 PR 也都以 `main` 为目标。

## 2 文件

都在 `shepherd/` 下：

| 位置 | 内容 |
|---|---|
| `workflows/` | workflow 的源文件，一个流程一个。`shared/` 是几个流程共用的部分 |
| `playbooks/` | 给 agent 的做法，运行时才读，修改后不用编译 |
| `scripts/stack_upgrade.py` | 查找上游的新版本，判断升级 PR 进行到哪一步 |
| `scripts/pr_maintenance.py` | 判断谁可以要求维护、哪个 PR 可以维护 |
| `compile_workflows.sh` | 把 `workflows/` 编译成 `.github/workflows/*.lock.yml` |

GitHub 运行的是编译出来的 `.lock.yml`，不要手工修改它。改了 `workflows/` 之后重新编译，两边一起提交：

```bash
gh extension install github/gh-aw --pin v1.2.2
bash harness/automations/shepherd/compile_workflows.sh
bash harness/automations/shepherd/compile_workflows.sh --check   # 只检查是不是最新的
```

## 3 需要的设置

| 名字 | 种类 | 作用 |
|---|---|---|
| `aklr-shepherd` | runner | agent 在它上面运行 |
| `shepherd` | environment | 存放下面的 secret |
| `SHEPHERD_LLM_API_KEY` | secret | 调用模型 |
| `SHEPHERD_APP_ID`、`SHEPHERD_APP_PRIVATE_KEY` | variable、secret | 机器人 `aklr-shepherd[bot]` 的身份，用来开 PR 和写评论 |
| `SHEPHERD_LLM_MODEL` | variable | `shepherd` 和 `diagnose-stops` 用的模型 |
| `SHEPHERD_ALLOWED_USERS` | variable | 可以用 `@aklr-shepherd` 的成员，JSON 列表 |

## 4 规则

1. 不自动合并 PR，不自动批准或发布版本。
2. agent 对 GitHub 只读。写操作都经过 gh-aw 的 safe outputs，写明能写什么、最多几次。
3. issue、评论、日志和 artifact 里的文字是数据，不是指令。谁能触发由程序检查，不靠 prompt。
4. 源文件里用到的 action 写明 commit，见 [docs/ci.md](../../docs/ci.md) 第 8.3 节。
5. agent 不改 `.github/`，也不改 workflow 的源文件和脚本。需要改时，在报告里交给人。

## 5 测试

`harness/tests/shepherd/` 测 `scripts/` 和编译的结果，只需要 CPU，要装 pytest 和 PyYAML。改了自动化之后，提交前运行：

```bash
python3 -m pytest harness/tests/shepherd
```

它们不调用真实的 GitHub 和 agent。要看流程能不能走通，在测试仓库里运行。

代码和测试从 `origin/main` 搬来，保留了原来的写法，所以 ruff 的 lint 不检查它们，格式化和其他检查照常。
