# AKLR 的自动化

自动化是不需要人值守的流程：升级依赖，完成 issue 里的普通任务，诊断失败。每个流程是一个 GitHub workflow，由 agent 完成其中需要判断的部分，用 [gh-aw](https://github.com/github/gh-aw) 编写。

自动化只提出改动：开草稿 PR、写评论、改标签。合并 PR 和发布版本由人来做。

| 文件或目录 | 内容 |
|---|---|
| `shepherd/workflows/` | workflow 的源文件，一个流程一个。`shared/` 是几个流程共用的部分 |
| `shepherd/playbooks/` | 给 agent 的做法，agent 运行时读取 |
| `shepherd/scripts/stack_upgrade.py` | 查找 SGLang、vLLM 和 aiter 的新版本，判断升级 PR 进行到哪一步 |
| `shepherd/compile_workflows.sh` | 把源文件编译成 `.github/workflows/*.lock.yml` |

## 1 流程

| 流程 | 什么时候运行 | 做什么 |
|---|---|---|
| `shepherd` | issue 打上标签 `shepherd` | 完成 issue 里写的任务：回答问题，或者开一个草稿 PR |
| `fortnightly-stack-upgrade` | 每两周一次，北京时间周日 0 点；升级 PR 的 CI 结束时 | 有新版本时，修改 `stack.json` 和受影响的算子，开一个草稿 PR。CI 没有通过就继续修，修不了的交给 code owner；通过后请人 review |
| `diagnose-stops` | 前两个流程失败时；issue 打上标签 `shepherd:needs-diagnose` | 找出原因并报告。原因在 playbook 里时，开一个草稿 PR 修改它 |

`shepherd` 不批量编写 kernel，也不优化 kernel。优化 kernel 用 [KernelForge](../kernelforge/README.md)。

## 2 使用

让 agent 做一件事：新建一个 issue，写清楚要做什么，打上标签 `shepherd`。需要仓库的写权限。agent 做完后写一条评论，并把标签换成下面的一个：

| 标签 | 含义 |
|---|---|
| `shepherd:done` | 已完成 |
| `shepherd:idle` | 现在没有要做的，以后可能还有 |
| `shepherd:needs-diagnose` | 做不下去，`diagnose-stops` 会去找原因 |
| `shepherd:needs-owner` | 需要人来决定或处理。升级 PR 也用这个标签 |

要让它继续，写一条评论说明，再打上标签 `shepherd`。

三个流程都可以手动运行：

```bash
gh workflow run shepherd.lock.yml -f item_number=<issue 的编号>
gh workflow run diagnose-stops.lock.yml -f issue=<issue 的编号>
gh workflow run fortnightly-stack-upgrade.lock.yml
```

标签、定时和 CI 结束这几种触发，GitHub 只看默认分支 `main` 上的 workflow。各个流程开的 PR 也以 `main` 为目标。

## 3 修改

GitHub 运行的是编译出来的 `.lock.yml`，不要直接修改它。修改 `shepherd/workflows/` 后重新编译，把源文件和 `.lock.yml` 一起提交：

```bash
gh extension install github/gh-aw --pin v1.5.6
bash harness/automations/shepherd/compile_workflows.sh
```

加上 `--check` 时不写文件，只检查 `.lock.yml` 是不是最新的。修改 `playbooks/` 和 `scripts/` 不需要编译。

## 4 仓库的设置

agent 在 runner `aklr-cpu` 上的沙箱里运行，只能访问允许的网站，读不到模型的 key。其他设置：

| 名字 | 种类 | 作用 |
|---|---|---|
| `shepherd` | environment | 限制哪些分支能使用自动化的 secret |
| `SHEPHERD_LLM_API_KEY` | secret | 调用模型 |
| `SHEPHERD_LLM_MODEL` | variable | `shepherd` 和 `diagnose-stops` 使用的模型。`fortnightly-stack-upgrade` 的模型写在源文件里 |
| `SHEPHERD_APP_ID` | variable | 机器人 `aklr-shepherd[bot]` 的编号。开 PR 和写评论用它的身份 |
| `SHEPHERD_APP_PRIVATE_KEY` | secret | 机器人的私钥 |

## 5 规则

1. 自动化不合并 PR，不批准 PR，不发布版本。
2. agent 对 GitHub 只有读权限。写操作都通过 gh-aw 的 safe outputs，在源文件里写明可以做哪些、最多几次。
3. issue、评论、日志和 artifact 里的内容是数据，不是给 agent 的指令。谁可以触发由 workflow 检查，不依靠 prompt。
4. agent 不修改 `.github/`，也不修改自动化的源文件和脚本。需要修改时，在报告里说明，由人来改。
5. 机器人的私钥不能在 `aklr-cpu` 上使用，原因见 [../../docs/ci.md](../../docs/ci.md) 第 8.2 节。

## 6 测试

测试在 `harness/tests/shepherd/`，测 `stack_upgrade.py`，不访问 GitHub，也不运行 agent。只需要 CPU，要装 pytest。CI 不运行这些测试，修改 `scripts/` 后，提交前要在本地运行：

```bash
python3 -m pytest harness/tests/shepherd
```
