# AKLR 的设计

这份文档说明 AKLR 为什么这样组织。具体的规则写在各个目录的 README 里。

## 1 出发点

AKLR 的目标是批量生产高性能 kernel。它要做一座工厂，而不是一间手工作坊。

在手工作坊里，kernel 靠人手工优化，一个人一次只能做几个。交给 agent 之后，每种硬件、每个模型、每个算子、每种数据类型、每种输入大小，都可以有专门优化的 kernel。

要批量生产，瓶颈不在编写 kernel，而在人的 review：

1. **reviewer 读不过来。** agent 生成的 kernel 数量很多，让 reviewer 逐个去读，很痛苦，实际上也读不了。
2. **review 跟不上生成的速度。** agent 生成 kernel 很快，人的 review 很慢，生产的速度被 review 限制住。

如果每个 kernel 都要经过上游仓库的 review 才能使用，就无法批量生产。上游是指 aiter、SGLang 和 vLLM 各自的仓库。下文把 aiter、SGLang 和 vLLM 统称为引擎。

所以 AKLR 围绕两件事来设计，让一个 kernel 从写出来到用在真实的服务里，都不需要人逐行读它：

- **验证**：由评测代替人读 kernel。一个 kernel 能不能用，由评测决定：计算结果是否正确，比引擎自己的实现快多少。所以评测的结果必须可信。这是 core 和 evaluation 的任务。
- **交付**：由 plugin 代替合入上游。合格的 kernel 不经过上游，就能用在真实的服务里。这是 plugins 的任务。

## 2 一个 kernel 从写出来到用上

| 步骤 | 做什么 | 谁来做 |
|---|---|---|
| 1 定义算子 | 写明算子的接口、正确答案（Reference）、引擎自己的实现（Baseline），以及它怎样接入引擎 | 人或 agent 编写，人 review |
| 2 编写 kernel | 为这个算子写 kernel，在本地运行评测 | agent |
| 3 提交 PR | 运行同样的评测 | CI |
| 4 批准 | 根据评测的结论决定是否批准，不逐行读 kernel 的源码 | 人 |
| 5 写回结果 | PR 合入之后再评测一次，把结果文件写回仓库 | CI |
| 6 使用 | 引擎调用这个算子时，有合格的 kernel 就运行它，否则运行引擎自己的实现 | 运行时 |

人读代码的地方是第 1 步。一个算子只定义一次，它下面可以有很多个 kernel。kernel 的数量再多，人要读的代码也不会跟着增加。

CI 还没有全部实现。第 3、5 步的评测，以及由 CI 写入结果文件，现在只对 `aklr/plugins/aiter` 下的 kernel 实现了。已经实现了哪些，见 [ci.md](ci.md)。

## 3 验证：让评测的结果可信

1. **评测只有一套。** agent 在本地运行的评测，和 CI 运行的评测，是同一条命令。
2. **合格的规则只有一份。** evaluation 只运行各项检查，如实给出结果。一个 kernel 是否合格，由 core 根据这些结果判断。运行时和评测的报告用的是同一个判断函数。
3. **结果文件只由 CI 写入。** 结果文件里记录着 kernel 源码的哈希，源码改动之后，原来的结果不再有效。
4. **评测所依赖的代码，由人 review。** kernel 靠评测检查，评测靠下面两类代码。它们改错了，评测的结论就不可信：
   - 框架：core、evaluation、plugins 下各算子共用的代码、tests、CI 等。完整的范围见 [../AGENTS.md](../AGENTS.md) 的规则 2。
   - 算子的定义：Reference、Baseline 等。修改之后，这个算子的全部 kernel 要重新评测。
5. **做算子或 kernel 的任务时不修改框架。** PR 修改了框架或结果文件时，CI 的改动检查会提醒 reviewer。
6. **所有 PR 和 release 都需要人 approve。** 唯一的例外是 CI 的机器人写回结果文件的 PR。

## 4 交付：不经过上游

1. **不修改引擎的代码。** kernel 通过引擎提供给 plugin 的入口接入。
2. **安装之后，引擎的启动方式不变。** 没有合格的 kernel 时，运行引擎自己的实现，行为与没有安装 AKLR 时相同。唯一的例外是需要在启动时显式打开的整步接管：它缺少 kernel 时报错退出。
3. **每个算子声明它适用的引擎版本。** 版本不符时，这个算子不接管。
4. **接管的方式是固定的。** plugins 下每一种接管方式是一个目录，称为模块，例如 `sglang/kernels/`。每个模块有自己的规则，其中能检查的，由 lint 或由框架在 plugin 加载时检查。新建一个模块等于让 plugin 支持一种新的功能，所以要先提 RFC，与 code owner 讨论并约定规则。
5. **接入引擎的代码由人 review，并在真实的服务里验证。** 评测检查不了这类代码：评测只把 kernel 的结果与 Reference 比较，接入时把参数传错了，评测仍然会通过。

## 5 批量：很多 kernel 同时生产

1. **隔离优先于复用。** 一个算子的定义、kernel 和结果文件都放在它自己的目录里。新增一个算子或一个 kernel，不修改这个目录以外的文件。一个模型的代码也都放在它自己的模型目录里。不同的算子目录、不同的模型目录之间不共用代码，即使有重复。这样多项工作可以同时进行，一处改动之后要重新评测的范围也是确定的。
2. **框架只规定边界。** 框架规定算子怎么定义、kernel 文件怎么写、怎么接入引擎。目录内部怎么写，框架不管。
3. **只评测受改动影响的 kernel。** 评测要使用 GPU，耗时长。一次改动之后，只有结果已经过期的 kernel 需要重新评测。
4. **规则尽量由工具检查。** agent 会照着仓库里已有的写法去写，规则只写在文档里是不够的。每条规则都写在文档里，并写明在哪里检查，总入口是 [rules.md](rules.md)。
5. **不为 kernel 手写测试。** tests 只测框架，使用假算子和假 kernel。真实的算子和 kernel 由评测检查。
6. **不依赖某一家的 agent 产品。** 给 agent 的说明使用通用的格式，例如 `AGENTS.md`。

## 6 代码的结构

| 部分 | 做什么 | 文档 |
|---|---|---|
| `aklr/core/` | 算子、kernel、结果文件的定义；合格的判断；运行时为每一次调用选择 kernel | [README](../aklr/core/README.md) |
| `aklr/evaluation/` | 评测 kernel | [README](../aklr/evaluation/README.md) |
| `aklr/plugins/` | 把算子接入引擎。每个算子的目录也在这里 | [README](../aklr/plugins/README.md) |
| `tests/` | 框架的测试 | [README](../tests/README.md) |
| `harness/skills/` | agent 做一类任务的流程，例如提交 PR、review kernel 的 PR。skill 只写流程，讲到某个目录的规则时指向它的 README。工具跟着使用它的 skill 放 | [README](../harness/README.md) |
| `harness/knowledge/` | 怎样把 kernel 写得更快：与 AKLR 无关的优化知识和案例 | [README](../harness/README.md) |
| `harness/kernelforge/` | 让 agent 反复修改一个 kernel，使它更快。独立的工具，与 `aklr/` 互不依赖 | [README](../harness/kernelforge/README.md) |
| `harness/automations/` | 不需要人值守的流程：升级依赖，发布版本，完成 issue 里的普通任务，诊断失败 | [README](../harness/automations/README.md) |

依赖的方向：core 不依赖 evaluation 和 plugins；evaluation 和 plugins 都依赖 core；plugins 不依赖 evaluation。

## 7 文档的组织

| 文档 | 内容 |
|---|---|
| `README.md` | 给使用 AKLR 的人：是什么，怎么安装和使用 |
| `CONTRIBUTING.md` | 给参与开发的人的入口：怎么准备环境，提交之前运行什么，规则在哪几份文档里 |
| `AGENTS.md` | 给 agent 的入口：做每类任务之前先读哪份文档，以及必须遵守的规则。agent 每次开始工作都会读它，所以它只放这两样 |
| 各个目录的 `README.md` | 这个目录的全部内容：做什么，怎么使用，怎么新增，规则，工作方式 |
| `PLUGIN_LIST.md`、`TASK_LIST.md` | 清单：现在有什么，还可以做什么。可以随时增删 |
| `docs/` | 不属于任何一个代码目录的文档：这份设计说明，[规则](rules.md)，[代码规范](code_style.md)，[CI](ci.md) |

规则：

1. 文档跟着代码放。一个目录的规则，写在这个目录的 README 里。所有模块都要遵守的规则，写在 [rules.md](rules.md) 里。
2. 一件事只写在一处，别的文档指向它。同一条规则写在几个地方，时间长了内容会不一致。
3. 每个模块的 README 要写完整，读的人不需要去读别的模块的 README。几份 README 之间可以有重复。
4. README 不写进度、现状和待办。会随时变化的内容放在清单里。
5. 文档与代码一致。修改了代码，同时修改文档。

## 8 计划中的部分

下面的部分还没有。有第一份内容时再建目录，不提前建空目录。

| 位置 | 内容 |
|---|---|
| `benchmarks/` | 端到端的测试：启动真实的服务，打开和关闭 AKLR 各运行一次，比较速度和精度 |

**kernel 优化工具怎样接入。** AKLR 自己定义任务的格式，并提供导出和导入的工具。各个优化工具自己适配这个格式，AKLR 不为某一个工具写专门的代码。任务的格式还没有确定。

- 导出：把一个算子和它的 workload 导出成一个任务。
- 检查：用 AKLR 的评测，与 CI 是同一条命令。这样在优化工具里合格的 kernel，在 CI 里也合格。
- 导入：把写好的 kernel 源码做成 kernel 文件，放回算子目录。
