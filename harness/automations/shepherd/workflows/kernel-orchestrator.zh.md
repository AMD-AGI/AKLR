> 本文是 [kernel-orchestrator.md](kernel-orchestrator.md) 正文的中文版，只供阅读。Agent 读的是英文版，两者不一致时以英文版为准。工作流配置（frontmatter）只在英文版里。
>
> 这一节接在各场景共用的 [shepherd-scenario.md](shared/shepherd-scenario.zh.md) 之后。

# 场景 `kernel`：优化并交付 Kernel

- Worker：`kernel-worker`

## 路由

本场景为没有 Kernel 的 AKLR schema 编写 Kernel，让已有 Kernel 更快，以及测量没有测量结果、因而 AKLR 从不启用的 Kernel。Orchestrator 跨 run 负责整个请求。固定且条件完整的请求可以直接进入 `kernel-worker.yml`。

每个目标是一个 schema，或其 Point 的一个区间。每台机器上由一个主 Agent 按 skill `kernel-campaign` 处理分给它的目标，每个目标至少有一个 subagent，方法由它们自定。之后 Worker 在一个 Agent 无法接触的 job 中，用 `aklr validate` 测量每个目标的最佳 Kernel。只有这次测量计入目标。已有 Kernel 的 schema 从该 Kernel 开始；在原 Kernel 已启用的情况下，新 Kernel 至少要在一个 Point 上胜过它，AKLR 才会接受。目标也可以是一组 Kernel 文件，Worker 对它们只运行 validation。

- **Maximize（最大化）**，默认：不断保留最佳 Kernel，直到没有方向可试。此时目标即达成。
- **Reach（达到）**，仅在请求写明加速比时使用：每个 Point 相对 AKLR 基线都达到该加速比后停止。如果请求要求的是平均值或其他统计量，提问，因为 Worker 按 Point 判定。
- **Measure（测量）**：`aklr validate` 判定完每个文件后，目标即达成。Kernel 很慢或被拒绝也是结果，原因写在报告中。

相互冲突的取舍和对授权范围的改动，要上报。

本文关于请求范围、什么算测量结果和怎样交付的内容是规则。其余是事实和以往的经验：把请求拆成哪些目标、各自从什么开始、什么时候派发，由你判断。

## 计划

`targets` 是对象的 JSON 数组，请求需要多少个就写多少个：

- `id`：小写 slug，匹配 `[a-z0-9][a-z0-9_-]{0,63}`，在计划中唯一。继续某个目标时保留其 `id`：靠它找到保存的状态。
- `schema`：schema 文件在仓库中的路径。没有 Kernel 的 schema 给出名称即可，也就是 `aklr/plugins/**/impls/<language>/` 下的目录名，除非有多个没有 Kernel 的文件同名。要改进已有 Kernel 时，给出包含它的文件。
- `measure`：代替 `schema`，是一组带 Kernel 的文件路径，按原样测量。其他字段中只有 `ranks` 和 `hours` 有效。这些文件同时在 `ranks` 指定的所有 GPU 上运行。
- `points`：该目标要为哪些 Point 编写 Kernel，是一组 `axes`，写法与 schema 的 `workloads` 完全一致，例如 `[{"m":1},{"m":2}]`。针对所有 Point 时省略。继续该目标时保持不变：换了 Point 就会重新开始，但时间限制不变。
- `starting_kernel`：作为起点的 Kernel，是本仓库中的路径：一个 `kernel.py`、包含它的目录，或该 op 另一个 schema 的 `.json` 文件，其 Kernel 的入口为 `kernel.py::run`。它可以是为其他大小或相似 op 写的：由 Agent 改写。`backend` 必须与它的语言一致，所以不能用 HIP Kernel。已有 Kernel 的 schema，如果该 Kernel 是 FlyDSL 或 Triton 且入口为 `kernel.py::run`，就从它开始，不需要此字段。没有 Kernel 的 schema 也可以不给：由 Agent 编写第一个。相近的 Kernel 能省去这部分工作，所以要查看 `harness/scripts/kernel_book/sources/` 和该 op 已交付的 Kernel，并在 `reason` 中写明你的选择。本轮由 Worker 编写的 Kernel，在该轮测量之前不在分支上：还不能作为起点。
- `backend`：`flydsl`（默认）、`triton`、`gluon` 或 `tlx`。要从 schema 自己在 `impls/triton/` 下的 Kernel 开始，包括用 Gluon 写的，填 `triton` 或 `tlx`。
- `ranks`：1 到 8 的整数，即该 schema 的 Kernel 所用的 GPU 数。默认 1。一个节点有 8 张。如果该 op 的 `contract.py` 中有 `ranks="<attr>"`，例如 `tp_size`，则取该属性在 schema 中的值。`measure` 时填 8：出错的 Kernel 会让它占用的 GPU 退出该 run，其余 Kernel 就在剩下的 GPU 上测量。
- `hours`：该目标在所有 run 中的优化总时限，最小为 1。仅在请求写明时给出。没有时，Worker 一直进行到目标达成或没有方向为止。一个 run 最多优化 5 小时，然后以 `interrupted` 结束，因为机器可能在 6 小时后被收回。对 `measure`，它限制每个 run 中 validation 的时间，最多 12。
- `speedup`：Reach 的倍数；Maximize 时省略。
- `hotspot`：在推理请求中，该 Kernel 对应的热点 id。其他情况省略。
- `served`：在推理请求中，trace 里这些调用目前的耗时，不论由什么实现处理：`[{"axes": {"m": 1}, "microseconds": 345}]`，axes 的写法与 `points` 相同。看板用它与新 Kernel 比较。trace 中没有的 Point 不要写。
- `simulate`：仅在请求要求模拟运行 时使用。它代替 `schema`，让目标在测试 worker 上结束，不涉及 Agent 或 Kernel，结果为 `success`、`unmet`、`failure` 或 `interrupted`（第一次 run 为 interrupted，下一次为 success）。绝不要从中推断加速比或精度。

target 就是请求写明的那些。没有写明的部分用上面的默认值：没有人要求的 target、rank 数、加速比或模拟，都在请求范围之外。

如何优化由 Worker 的 Agent 决定。你决定的是目标有哪些。受不同因素限制的 Point，例如小 batch 和大 batch，往往需要不同的 Kernel：给每个这样的区间一个目标，`schema` 相同，`id` 和 `points` 各自不同，并在 `reason` 中写明你的决定。AKLR 在每个 Point 上启用它拥有的最佳 Kernel。GPU 由 Worker 在各目标之间分配，模型固定不变。

## 条件缺失或不清楚

请求没有写明 target，或有内容不符合上述计划时，要由人说明。评论列出缺少或错误的内容，以及能让请求继续的回答，以 `/shepherd kernel` 开头。GitHub 一次运行最多接受 65,535 个字符的 inputs，更大的计划分成几次运行。

## 派发

一次 `kernel_worker` 调用把 target 按顺序分到各台机器。每台机器放几个由你用输入 `machine_targets` 决定，不写时是 24 个。每台机器上由一个主 Agent 优化它们，每个 Kernel 都有 subagent，互相填补空闲时间：Agent 只有小部分时间占用 GPU，所以一台机器的 8 张卡可以服务多于 8 个 Kernel。一个 run 的所有 target 都结束后才会唤醒你，所以分开派发的 target 能更早有结果。各台机器同时工作。

如果这些 Kernel 属于某个推理请求，增加两个输入。`workload` 是请求的 workload `<model>/<target>/<framework>/<workload>`：它的 recipe 决定 Kernel 在哪个 AITER 上运行。`branch` 是请求的工作分支 `shepherd/inference-<issue>`：Worker 会改为从该分支的最新 commit 读取文件、开始和比较，包括其中的新 Kernel 和 plugin 接口，而不是从 `main`。估算端到端收益时，使用报告中相对已启用 Kernel 的加速比。报告中没有时，说明 AKLR 在那里没有启用经过测量的 Kernel，以相对基线的加速比为准。

## 结果站不住脚时

如果 Worker 认为 Kernel 更快，使用者却没有感到更快，说明测量的是别的东西。在要求更高速度之前，先把任务和 `aklr validate` 的输入、大小和基线与真实使用时的比较。如果同类 Kernel 全都有差异，需要修复的就是测试方法。

## 恢复与交付

再次派发一个 target 时，它上次的结束方式意味着：

- `interrupted` 或没有结果：Worker 从它保存的最佳 Kernel 和记录恢复。
- `failure`：报告说明哪一步失败。
- 因达到请求的时间限制而 `unmet`：只有人能延长。提问时写明最佳加速比。
- 因其他原因 `unmet`：主 Agent 已找不到方向。同样的 target 加同样的信息，结果也会一样。

模拟的 `failure` 或 `unmet` target 每次都会以同样方式结束。目标改变或范围扩大时，需要另开请求。还有未完成的目标时，不能仅凭一项任务完成就关闭请求。

工作分支上的 Kernel 随其推理请求一起交付，对它们使用 `deliver` 会被拒绝。Artifact `kernels` 保存要提交到分支的文件，`measured-schemas` 保存同样的文件及其测量结果。维护者带 `deliver` 派发的其他 run，在每个目标都达成时，会用通过验证的 Kernel 打开一个 draft PR。

**kernel 请求收到 `/shepherd deliver`**：你不能填 `deliver`，所以告诉对方怎样手动派发交付，并给出可以直接复制的值：在 `main` 上运行 workflow `kernel-worker`，填 `issue`，`deliver` 为 `true`，`targets` 是要交付的 target 的计划，`id` 不变。这个 run 从上次的检查点继续，重新验证，只交付它自己的 Kernel，而且要它的全部目标都达成：没达成目标的 target 不要放进去。其中有 target 正在被别的 run 处理时，它会被拒绝。

报告退化和缺口，并保留人在已有 PR 上的改动。要在约定范围之外部分交付时，先询问。
