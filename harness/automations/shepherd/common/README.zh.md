> 本文是 [README.md](README.md) 的中文版，只供阅读，以英文版为准。

# 各场景共用的部分

所有动态场景共用一个循环：人在 Issue 上提出要求，Shepherd 做决定并派发 Worker，每个 Worker 把结果留在自己的 run 里，它的结束会启动 Shepherd 的下一轮，下一轮继续同一个会话。Worker 是 Shepherd 的后台任务：一轮会派发所有能开始的任务，绝不为某一个而等待。

本目录只放各场景共有、而 gh-aw 和 GitHub Actions 又做不到的部分。场景如何完成工作由场景自己决定。这里不提任何场景的名称。

## 场景

一个场景的全部内容都在 `scenarios/<scenario>/` 中，布局见 [`AGENTS.md`](../AGENTS.md) 第 5 节：

| 部分 | 说明什么 |
| --- | --- |
| 场景的 Shepherd，`workflows/<场景>-orchestrator.md` | Shepherd 如何拆分工作、判断结果和结束请求 |
| `workflows/<worker>.yml` | 机器、镜像、权限和 secret |
| `workers/<worker>/target.py` | 一个工作单元：场景的 Shepherd 定义的字段及其检查 |
| `workers/<worker>/worker.py` | 目标如何检查、执行和报告 |
| `acceptance/` | 保留、交付或发布什么 |

`worker/base.py` 中的 `Worker` 是唯一需要重写方法的类。必须提供 `title`、`target_type` 和 `run_target`。`check_plan`、`group_targets`、`run_targets`、`report_columns` 和 `report_details` 都有默认实现。一次运行的目标数量没有上限。

```python
@dataclass(frozen=True, kw_only=True)
class ExampleTarget(Target):
    model: str


class ExampleWorker(Worker[ExampleTarget]):
    title = "Example report"
    target_type = ExampleTarget

    def run_target(self, target):
        ProgressReporter().stage(target.id, "measuring", {"Model": target.model})
        throughput = measure(target.model)
        return Result(
            target=target, outcome=Outcome.SUCCESS, reason="measured", details={"throughput": throughput}
        )


if __name__ == "__main__":
    sys.exit(ExampleWorker().main())
```

Worker 的三个 job 都运行这个模块，各用一个命令：

```text
plan      Target.validate、check_plan、group_targets     占用 GPU 之前
run       run_targets，对每个目标调用 run_target         在机器上
report    report_columns、report_details                 run 被停止时也会执行
```

## 文件

| 文件 | 用途 | 为什么 gh-aw 或 Actions 做不到 |
| --- | --- | --- |
| `worker/target.py`、`worker/result.py`、`worker/base.py` | Worker 的输入和输出：检查过的计划、每个目标的 Result 和报告 | Actions 只知道 job 是否成功，不知道每个目标怎样结束 |
| `worker/reporter.py` | 报告进度的唯一入口：`stage`，可带 Worker 自己的列。另有 `publish`，用于发布不能随机器丢失的文件 | gh-aw 看不到 Worker 脚本内部 |
| `worker/publisher.cjs`，以及 `request/` 中的 `snapshots.py`、`facts.py`、`dashboard.py`、`evidence.py` | publisher 在脚本运行时上传进度，`snapshots.py` 读取进度，`facts.py` 和 `dashboard.py` 把它显示在 Issue 上，`evidence.py` 为 Shepherd 收集证据，包括前几轮留在 `handoff/` 的内容 | 只有 JavaScript SDK 能在步骤运行期间上传。Actions 不能按版本选择 Artifact |
| `request/dispatch.py` | 启动 Worker、按 Issue 的标签选择该启动哪个场景的 Shepherd 还是分诊、启动 Shepherd 下一轮及其所继续的会话，以及 `/shepherd stop` 的规则 | `concurrency` 只会排队，`skip-if-match` 只搜索 Issue 和 PR，`engine.durable` 不知道哪个会话属于哪个 Issue，也没有任何输出能取消 run |
| `request/worker_run.py` | GitHub 所知道的一次 Worker run 的信息：它的 Issue、目标、计划和被拒绝的原因 | Actions 的 run 没有记录 Issue 和目标的字段 |
| `github.py` | 单个仓库的 API，以及评论用的 Markdown | `gh api` 读取失败时不重试。gh-aw 只清理它自己的输出，而看板不经过模型 |

所有 Worker 的 `plan` 和 `finish` job 共用的步骤在 `actions/`，Shepherd 评论的格式在 `common/request/comment.md`。

曾在 gh-aw v1.4.8 上试过 Work Queue。它的编译器不接受不是 gh-aw 工作流的 Worker，也不接受同时带有 Ledger 的派发者。任务失败后，依赖它的任务永远不会被放行，因此没有东西会启动 Shepherd。

## 看板

每个请求有一条显示当前状态的评论。它的三个部分可以各自修改，互不影响：

| 部分 | 说明什么 |
| --- | --- |
| `request/facts.py` | GitHub 所知道的请求情况，不含 Markdown：每个目标及其原因、状态、进度和结果，以及 Shepherd 提出的问题 |
| `request/dashboard.py` | 默认页面 `render(facts)`，每个部分一个函数；以及评论的更新 |
| `scenarios/<scenario>/dashboard.py`，仅在场景想要不同外观时才有 | 场景自己的 `render(facts)`，用这些部分拼成 |

```python
def render(facts):
    targets = newest_targets(facts)
    rows = [ended_row(target, LABELS[target.state], reported_columns(target)) for target in targets]
    return fit(
        lambda limit: [
            f"## Throughput {targets[0].details['throughput']}",
            ended_targets("Tasks", rows, limit),
            footer(facts),
        ]
    )
```

使用的页面来自第一个其场景带有页面的 Worker。由 Agent 或脚本写出的文字要经过 `github.py` 的 `as_text` 或 `as_code` 处理。

## 派发规则

Worker 可以开始处理某个目标，除非：

1. 另一个 run 正在处理它；
2. 自从有人上次留言以来，它已连续失败 3 次，或它的上一次 run 在 GitHub 页面上被取消，或因时间限制被取消；或
3. 有人用 `/shepherd stop` 停止了请求，或关闭了 Issue。这两种操作也会取消正在运行的 Worker。

使用自动化修复的 run，只统计使用同一修复 commit 的失败。

Worker run 结束时启动 Shepherd 的一轮，除非已有一轮在运行。那一轮结束时，如果期间有 Worker 结束或有人留言，就启动下一轮。每个 run 结束时还会检查更早的 run 有没有漏掉的事件，每 6 小时一次的定时任务只是兜底。如果 run 是由人派发的，而 Shepherd 从未处理过该 Issue，则不启动任何一轮。

目标的 `id` 保持不变。之后的 run 靠它找到先前的结果；Worker 保存了检查点时，也靠它找到上一个检查点。除此之外不做任何记录：当前状态每次都从 GitHub 的 run 及其 Artifact 读取。

发布和依赖升级是固定流程，由 Actions 驱动，不经过 Shepherd。它们不需要 Shepherd、目标或 `Worker`，只使用 `github.py` 和两者共用的日历 `fortnight.py`。
