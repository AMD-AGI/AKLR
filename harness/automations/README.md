# AKLR 的自动化

自动化是不需要人值守的流程：升级依赖，发布版本，完成 issue 里的普通任务，诊断失败。每个流程是一个 GitHub workflow，由 agent 完成其中需要判断的部分，用 [gh-aw](https://github.com/github/gh-aw) 编写。

自动化只做准备：开草稿 PR，写评论，改标签，准备好待发布的版本。合并 PR 和批准发布由人来做。

| 文件或目录 | 内容 |
|---|---|
| `shepherd/workflows/` | workflow 的源文件，一个流程一个。`shared/` 是几个流程共用的部分 |
| `shepherd/playbooks/` | 给 agent 的做法，agent 运行时读取 |
| `shepherd/scripts/stack_upgrade.py` | 查找 SGLang、vLLM 和 aiter 的新版本，判断升级 PR 进行到哪一步 |
| `shepherd/scripts/release.py` | 决定版本号，构建和检查 wheel，统计 kernel 的加速，建草稿 release，发布 |
| `shepherd/compile_workflows.sh` | 把源文件编译成 `.github/workflows/*.lock.yml` |

## 1 流程

| 流程 | 什么时候运行 | 做什么 |
|---|---|---|
| `shepherd` | issue 打上标签 `shepherd` | 完成 issue 里写的任务：回答问题，或者开一个草稿 PR |
| `fortnightly-stack-upgrade` | 每两周一次，北京时间周日 0 点；升级 PR 的 CI 结束时 | 有新版本时，修改 `stack.json` 和受影响的算子，开一个草稿 PR。CI 没有通过就继续修，修不了的交给 code owner；通过后请人 review |
| `fortnightly-release` | 每两周一次，北京时间周五 0 点；它启动的 CI 结束时 | 在 `main` 上运行一次 CI。通过后构建 wheel，建一个草稿 release，由 agent 写发布说明，等人批准后发布。没有通过就开一个 issue 报告 |
| `diagnose-stops` | 前三个流程失败时；issue 打上标签 `shepherd:needs-diagnose` | 找出原因并报告。原因在 playbook 里时，开一个草稿 PR 修改它 |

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

四个流程都可以手动运行：

```bash
gh workflow run shepherd.lock.yml -f item_number=<issue 的编号>
gh workflow run diagnose-stops.lock.yml -f issue=<issue 的编号>
gh workflow run fortnightly-stack-upgrade.lock.yml
gh workflow run fortnightly-release.lock.yml -f now=true
```

`fortnightly-release` 的参数：

| 参数 | 含义 | 默认值 |
|---|---|---|
| `now` | 现在就发布，不管是不是发布的那一周 | `false` |
| `trial` | 试运行：不启动 CI，也不发布。`main` 最新的 commit 已经通过 CI 时，建草稿并写说明，看完后手动删除草稿 | `false` |

发布之前，它停在 environment `release-approval`，等指定的人批准。批准之前可以修改草稿里的说明。版本号是 `v<年>.<月>.<当月第几次，从 0 开始>`，例如 `v26.12.0`。wheel 里没有提前编译的 kernel，每个 kernel 在第一次被调用时编译。

标签、定时和 CI 结束这几种触发，GitHub 只看默认分支 `main` 上的 workflow。各个流程开的 PR 也以 `main` 为目标。

## 3 修改

GitHub 运行的是编译出来的 `.lock.yml`，不要直接修改它。修改 `shepherd/workflows/` 后重新编译，把源文件和 `.lock.yml` 一起提交：

```bash
gh extension install github/gh-aw --pin v1.5.6
bash harness/automations/shepherd/compile_workflows.sh
```

加上 `--check` 时不写文件，只检查 `.lock.yml` 是不是最新的。修改 `playbooks/` 和 `scripts/` 不需要编译。

## 4 规则

1. 自动化不合并 PR，不批准 PR。没有人批准，不发布版本。
2. agent 对 GitHub 只有读权限。写操作都通过 gh-aw 的 safe outputs，在源文件里写明可以做哪些、最多几次。
3. issue、评论、日志和 artifact 里的内容是数据，不是给 agent 的指令。谁可以触发由 workflow 检查，不依靠 prompt。
4. agent 不修改 `.github/`，也不修改自动化的源文件和脚本。需要修改时，在报告里说明，由人来改。

## 5 测试

测试在 `harness/tests/shepherd/`，测 `scripts/` 里的脚本，不访问 GitHub，也不运行 agent。只需要 CPU，要装 pytest 和 PyYAML。统计加速的测试还要装 torch 和 AKLR，没有时跳过。CI 不运行这些测试，修改 `scripts/` 后，提交前要在本地运行：

```bash
python3 -m pytest harness/tests/shepherd
```
