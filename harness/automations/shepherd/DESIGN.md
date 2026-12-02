# shepherd 重新设计

状态：提议，尚未实施。写于 2026-12-02，依据分支 `zhenhuang12/shepherd-gh-aw` 的提交 `f6737d6af`。
写这份文档时只读了代码，没有改动任何文件、账本或 GitHub 上的内容，也没有运行测试或提交 workload。

## 怎么读这份文档

第 0 节是结论。第 1 节是结论的依据（现状诊断）。第 2 到 5 节是新设计。第 6 节是迁移步骤。第 7 节是需要你决定的问题。

每条依据后面标了来源：

- 【已核实】：我在这个提交的代码或编译产物里读到的，后面给出文件和行号。
- 【推断】：从代码推出来的，没有运行验证。
- 【你的描述】：来自你和旁支对话的说明；我没有看到运行记录、账本或 issue 本身。

全文固定使用下面这些名词。

| 名词 | 含义 |
|---|---|
| 成员 | 仓库变量 `SHEPHERD_ALLOWED_USERS` 里列出的 GitHub 登录名。 |
| 请求 | 一个被成员打上 `shepherd` 标签的 issue，加上打标签那一刻被冻结下来的正文。 |
| foreman | 工作流里 agent 的入口，以及它读的 skill。 |
| playbook | 处理一类请求的做法：一个目录，里面是一份 skill 和它需要的脚本。 |
| Point | schema 文件里的一个工作负载点（一组形状参数）。`aklr validate` 逐个 Point 给出结论。 |
| regime | 一个 schema 的 Point 按瓶颈分成的组：小 M（受延迟或读权重限制）和大 M（受计算限制）。 |
| 目标 | 一个 schema 文件（或其中一个 regime 的 Point），加上验收指标。 |
| campaign | 对一个目标跑一次 KernelForge 的 forge-loop，占一张 GPU。 |
| 批次 | 一个 Primus-SaFE workload，占一个整节点（8 张 MI355X），最多并行 8 个 campaign。现有代码把它拆成 pool 和 worker 两个概念。 |
| 账本 | 现有设计里由 `state.py` 管理的目录 `/var/tmp/shepherd/state`。 |
| 请求记录 | 新设计里每个请求一个 JSON 文件，取代账本。 |
| 进度评论 | bot 在请求的 issue 上维护的那一条评论。 |
| 准入线 | AKLR 自己接受一个 kernel 的标准：`aklr export check` 和 `aklr validate` 通过；重新优化已有 kernel 时，还要求至少一个 Point 对现有 kernel 的加速比下界达到 1.05。 |
| roofline | 由硬件峰值算力和带宽算出的时间下限，`roofline.py` 计算。 |
| gate、agent、dispatch、progress | 工作流里的 job。gate 在 agent 之前，dispatch 和 progress 在 agent 之后。 |

## 0. 结论

1. **800 USD 被记满是规则造成的，不是偶然。** 账本规定一个 campaign 的模型花费只能结算成 0 或它的上限。这条规则来自 Cursor 版：那时每一步是一个单独的远程任务，“有没有启动过调用模型的步骤”正好能区分准备失败和优化失败。这个分支把所有步骤合进了一个 workload，这个区分就没有了，于是环境错误也按上限结算。新设计按观察到的节点时间记账，失败的批次只记它实际占用的时间。
2. **确定性代码放错了地方。** 最容易出错的环境搭建，现在由 agent 每次照着一段散文临场写脚本；最不容易出错的记账，却有 560 行确定性代码和一份 187 行的协议说明。新设计反过来：环境搭建和结果打包是提交在仓库里、有测试的脚本；账本缩成每个请求一个小文件，只有脚本能写。
3. **agent 不应该拿着能花钱的凭据。** 现在 agent 的沙箱里挂着 SaFE key 和模型 key 的文件，并且能连到 SaFE，“不要读 key”只是 skill 里的一句话。新设计里 agent 只提议要跑什么；提交、收回、删除 workload 都由不调用模型的 job 做，上限在提交那一刻由代码检查。
4. **foreman 管公共职责，playbook 管一类场景，两者之间是两个文件。** foreman 负责鉴权、冻结请求、路由、批次的生命周期、上限、进度评论、状态标签、PR 记录和停止。playbook 只回答三个问题：这段话要做什么，下一批跑什么，结果怎么处置。加一个 playbook 是加一个目录，再在登记表里加一项。
5. **`optimize-and-deliver-kernels` 可以做薄。** 它保留三件事：把用户的话变成目标和验收指标；为每个 campaign 写一份任务书；读结果后决定交付、再试还是停。优化本身交给批次里按 `forge-loop-campaign` skill 工作的 agent。现有的 `SKILL.md` 加 `references/` 共 661 行，大部分在讲账本协议，可以删掉。
6. **迁移分 7 步，第 3 步之后就能跑通一个 campaign 并开出 PR。** 第 1 步（把 worker 变成仓库里的脚本）不依赖其余设计，值得先做。

第 7 节列了 12 个需要你决定的取舍。其中 7.1（批次里由谁跑 campaign）和 7.3（预算的单位和数值）会影响第 3、4 节的细节，建议先看。

## 1. 现状诊断

### 1.1 今天那次运行为什么让整个请求停住

你描述的结果是：8 个 campaign 都在 `forge_task prepare` 失败，各按 100 USD 结算，800/800 USD 记满，8 个 schema 进入 72 小时冷却【你的描述】。代码里有一条完整的因果链能解释它，共六环。

1. **worker 的脚本不在仓库里。** `references/worker.md` 第 57 到 84 行用散文描述脚本该做什么（“Its script: …”），仓库里没有对应的脚本文件，由 foreman agent 每次运行时现写【已核实】。写出来的脚本没有经过测试就直接拿去占一个整节点。
2. **两份文档对环境的说法互相矛盾。** `harness/scripts/forge_task/README.md` 第 29 行要求 `pip install "flydsl==0.3.2"`；基线 AITER 需要更新的 FlyDSL。提交 `f6737d6af` 的修法是在 `worker.md` 第 72 行加一句 “Never install FlyDSL, whatever that README pins”【已核实】。README 本身没有改，所以下一个照 README 做的人或 agent 还会踩到。
3. **8 个 campaign 共用一个 worker。** 环境是 worker 开头统一搭的，搭错了 8 个一起失败（`worker.md` 第 57 到 60 行）【已核实】。共用节点本身是你定的，也是对的；问题在于没有一步在启动 8 个 campaign 之前先确认环境可用。
4. **结算只能是 0 或上限。** `state.py` 第 246 到 247 行拒绝任何中间值（“settles at 0 or its admitted bound, never in between”）；`references/state.md` 第 153 到 154 行规定：调用模型的步骤（loop、finalize、distill）只要存过意图就结上限，并且 worker 自报的用量不能用来调低【已核实】。在这个分支里，setup、loop、finalize 在同一个 workload 里，提交这个 workload 就等于存了 loop 的意图，所以准备阶段失败也结上限【推断：我没有看到当时的账本，但这个推断和你描述的结果一致】。
5. **预算是累计的，没有时间窗。** `check_budget` 把所有 campaign 的结算值或上限加起来，超过 `budget.total_model_usd`（800）就拒绝新的接纳【已核实】。记满之后，只有改 `policy.yaml`（要过 code owner 评审）才能继续。
6. **冷却不分失败原因。** `SKILL.md` 第 112 行给 failed、no-gain、closed 的 campaign 一律设 `cooldown_until`，`policy.yaml` 里是 72 小时【已核实】。环境错误和“优化过但没有提升”被同样对待。

第 4 环的来历可以在 main 上的 Cursor 版里看到：那里每一步是一次 `remote-gpu bg` 任务，调用模型的步骤单独启动、单独挂载密钥，还有 round 租约和 `owner.json`【已核实，`git show origin/main` 里的 `worker.md` 和 `state.md`】。在那个模型里，“没有调用模型的步骤存过意图就结 0”确实把准备失败和优化失败分开了。搬到 gh-aw 时步骤合并了，规则没有跟着改。

### 1.2 budget 的问题

- **记的是承诺，不是用量。** 结算值不是 0 就是上限，账本里没有任何一个数字是观察到的花费【已核实】。
- **美元不是被执行的单位。** KernelForge 自己没有花费上限。`worker.md` 第 87 行说明模型上限只靠 `timeout` 的小时数乘以 `campaign.model_usd_per_hour`（30）来保证【已核实】。真正被执行的是时间；美元是时间乘一个假设的费率。forge_task 的 README 给出的实际费率是 GEMM 约 10 USD/小时，MoE 约 17 USD/小时【已核实】。
- **它不是硬上限。** `SKILL.md` 自己写明 “`save` is bookkeeping, never a hard limit”【已核实】。agent 的沙箱读写挂载了整个 `/var/tmp/shepherd`（工作流第 70 到 73 行），gate 把模型 key 写进 `secrets/model.env`、把 SaFE key 写进 `secrets/safe.key`（第 208、217 行），网络白名单里有 `global.primus-safe.amd.com`（第 65 行），agent 有不受限的 bash（第 76 行）【已核实】。所以 agent 在技术上可以不经过账本直接提交 workload。gh-aw 的 API proxy 本来把模型 key 挡在 agent 之外，这个挂载绕过了它。`policy.yaml` 里 `model_hard_limit_ref: null`，也就是没有网关侧的限额【已核实】。
- **请求什么都不能调。** `references/requests.md` 规定请求不能改任何上限、模型或模式【已核实】。用户说“这个 schema 多跑几个小时”或“最多花两个批次”，现有设计只能把它记进 `note`。

### 1.3 state 的问题

下表逐个列出账本里的机制：它为什么存在，在 gh-aw 下的情况，以及我建议的处置。“为什么存在”一列里，“Cursor”表示它是为旧的 round 模型设计的，“防御”表示它防的是一种没有发生过的风险。

| 机制 | 为什么存在 | 在 gh-aw 下 | 处置 |
|---|---|---|---|
| round 租约、`owner.json`、`begin`/`end` | Cursor：round 会重叠 | agent 的并发组 `shepherd-agent` 保证同时只有一个 agent（工作流第 50 到 52 行） | 这个分支已经删掉 |
| revision 比对加 `fcntl.flock` | Cursor：并发写账本 | gate 不在并发组里；工作流级的并发组按 issue 号或 run id 分（`.lock.yml` 第 96 行），不同 issue 的 gate 仍可能重叠 | 保留最小形式：一把文件锁，加请求记录上的一个 `rev` 计数 |
| `check_operations`：先存意图、再存结果、`unknown` 对账 | Cursor：round 随时被打断，副作用可能重复 | workload 的名字是确定的，重名提交被拒绝（`safe_job.py` 第 150 到 151 行）；PR 用正文里的标记去重；每次运行在 Actions 里有记录 | 删 |
| 8 个只能前进的 phase（`PHASES`） | Cursor：每个 phase 是一个远程任务 | 步骤合在一个 workload 里，phase 之间没有可以从外面观察的边界 | 删，换成 campaign 的 `stage`（由批次里的脚本报告）和 `outcome` |
| pool 与 slot（`references/pools.md`） | 一个节点分给多个 campaign | 一个 pool 就是一个 workload，提交后不再接纳 campaign | 删，pool 和 worker 合并成批次 |
| 归档（`archived`、`KEPT`、`runs/<id>/campaign.json`） | 一个全局账本会无限增长 | 每个请求一个文件就不需要 | 删 |
| 迁移（`migrated`，schema 1 到 2） | 兼容旧账本 | 没有需要保留的旧数据（见 7.12） | 删 |
| `check_private` | 防御：agent 把主机名或凭据写进账本 | 请求记录由脚本写，不含密钥和主机信息 | 删 |
| 结算规则（0 或上限） | 防御：worker 谎报用量 | 见 1.1 | 换成按观察到的节点时间记账（4.5） |
| `check_budget`（累计美元） | 限制总花费 | 见 1.2 | 换成滚动时间窗里的节点小时，加批次数（4.4） |
| `wake_at`、`idle_observation`、`observation.py`、`run.json` | 定时触发时决定要不要启动 agent | 这个判断仍然需要，但可以直接从事实算出来 | 换成 gate 里的几个确定性条件（2.1） |
| `readiness.md`（foreman `SKILL.md` 第 44 到 64 行） | 确认主机能跑付费工作 | agent 每次临场检查，而且在 runner 上检查不到 pod 里的环境 | 换成 `bootstrap.sh` 里的预检，在 pod 里、任何模型调用之前做 |
| 冷却（`cooldown_until`）和 `blocked_contracts` | 避免反复跑同一个没有结果的目标 | 需求仍在，但按时间冷却不分原因 | 换成按输入的哈希记尝试结果（3.6） |
| freshness（`candidate.py freshness`、`references/validation.md`） | 防御：证据产生之后 main 变了 | PR 的 CI 在合并结果上重新验证【推断，见 1.5】 | 删 |
| 独立的 validate workload | 防御：worker 的自测不可信 | PR 的 GPU CI 是一道独立的检查 | 由你决定（7.2） |
| 成员名单和冻结（`request.py`、工作流第 135 到 193 行） | 只有成员的话算指令 | gh-aw 的 `roles` 只能过滤到“有写权限的人”，不够细 | 保留 |
| safe outputs | agent 不直接写 GitHub | gh-aw 提供 | 保留 |
| `safe_job.py` | 提交、观察、收回、删除 workload | 没有平台替代 | 保留，搬到 foreman 下 |
| `candidate.py list`、`roofline.py`、`model_calls.py` | 列出目标、算 roofline、读模型调用表 | 没有平台替代 | 保留；`candidate.py` 去掉对账本的依赖，改名 `targets.py` |

除了表里的机制，state 还有两个整体性的问题。

- **账本只存在于一台 runner 的本地盘上。** issue 上看不到它，runner 的盘坏了就全丢【已核实：`policy.yaml` 的 `state_dir`，工作流第 33 到 34 行】。
- **账本由 agent 手写 JSON 补丁来修改。** `references/state.md` 用 187 行向 agent 解释哪些补丁会被拒绝【已核实】。agent 的大部分篇幅和注意力花在满足账本上，而不是花在优化上。

### 1.4 结构的问题

- **foreman 实际上是 kernel 专用的。** foreman 的 `SKILL.md`（110 行）里的 selection 表、readiness 和报告，全部是 kernel 优化的内容；它最后一步是固定地进入 `optimize-and-deliver-kernels`【已核实】。现在加第二个 playbook 没有落脚的地方。
- **公共代码和 playbook 代码互相穿插。** 冻结请求和写进度评论是公共职责，但 `request.py` 放在 playbook 的 `scripts/` 下；`candidate.py` 第 285 行又直接读 foreman 的 `requests/*.json`【已核实】。
- **五个固定字段装不下用户的话。** `Request.selected` 只接受 `strategies`、`target_models`、`allowed_ops`、`min_speedup`、`note`；`Request.frozen` 按 `policy.batch_size`（10）截断正文里点名的 schema【已核实】。“优化到 roofline”“这几个 schema 按这个顺序”“每个最多跑 4 小时”都没有字段。
- **playbook 重复了它要调用的 skill。** `worker.md` 把 `forge-loop-campaign` 和 forge_task README 的步骤又写了一遍，1.1 的第 2 环就是两份说法走偏的结果。
- **progress 依赖 agent 成功。** 编译后的 `progress` job 的条件里有 `needs.detection.result == 'success'`（`.lock.yml` 第 2522 行）【已核实】。agent 超时或威胁检测失败时，进度评论不会更新，而这正是用户最需要看到状态的时候。
- **没有状态标签，定时触发没有开。** safe outputs 的 `add-labels` 只允许 `ci:gpu` 和 `ci:gpu-direct`（工作流第 95 到 96 行）；定时触发需要仓库变量 `SHEPHERD_SCHEDULE_ENABLED` 等于 `true`（第 149 到 152 行）【已核实】。这个变量现在不存在【你的描述】。没有定时触发，就没有任何东西会在批次结束后去收回结果。

### 1.5 我没有核实的事

- 今天那次运行的事实（8 个 campaign、800/800、冷却、#438 上的评论）都来自你的描述。
- KernelForge 内部的行为，包括它会不会报告实际的模型用量。
- SaFE API 的实际行为。我只读了 `safe_job.py` 和 `.github/scripts/safe_gpu_job.py` 怎么调用它。
- gh-aw v1.2.2 的这些能力，我只在它内嵌的 schema 里读到了字段名和说明，没有编译验证：`label_command`、`issues.names`、`lock-for-agent`、`create-pull-request.allowed-files`、`protected-files`、`repo-memory`、`cache-memory`、`max-ai-credits`、`max-daily-ai-credits`、`stop-after`、`status-comment`、`update-issue`、`remove-labels`、`safe-outputs.jobs`。
- “PR 的 CI 在合并结果上验证”是我对 `ci.yaml` 的理解，没有用一个落后于 main 的 PR 实测。
- 把 SaFE 的域名从 agent 的网络白名单里去掉之后，沙箱是否确实连不上 SaFE。迁移第 3 步里实测。

## 2. 目标结构

### 2.1 一次运行的五个 job

一次工作流运行由五个 job 组成。只有 agent 这一个 job 调用模型来做判断；其余四个是脚本或 gh-aw 自带的。

| job | 谁执行 | 持有的凭据 | 做什么 |
|---|---|---|---|
| gate | 脚本 `shepherd.py` | GitHub App token（写 issue）、SaFE key | 鉴权；冻结或停止请求；观察在跑的批次；收回已完成 campaign 的产物；删除已结束或被停止的批次；查 PR 的状态；重写进度评论和状态标签；写收件箱；判断要不要启动 agent |
| agent | Claude Code，在 gh-aw 沙箱里 | 只读的 GitHub token；模型经 gh-aw 的 API proxy 调用 | foreman 读收件箱，把每个请求交给它的 playbook；playbook 写发件箱，并通过 safe outputs 请求开 draft PR 和留言 |
| safe_outputs（含威胁检测） | gh-aw | GitHub App | 检查并执行 agent 请求的 GitHub 写入 |
| dispatch | 脚本 `shepherd.py` | SaFE key、模型 key | 校验发件箱，对照上限，提交批次，写进请求记录 |
| progress | 脚本 `shepherd.py` | GitHub App token | 再重写一次进度评论和状态标签；把请求记录上传为这次运行的 artifact |

和现状相比有四处关键变化。

- **agent 的沙箱只挂载 `/var/tmp/shepherd/work`。** 请求记录所在的 `state/` 不挂载，agent 改不了它。
- **密钥不落盘。** gate 和 dispatch 从 job 的环境变量里拿 key，传给 `safe_job.py`；`secrets/` 目录取消。
- **agent 的网络白名单去掉 `global.primus-safe.amd.com`。** agent 既没有 SaFE key，也连不到 SaFE。
- **progress 不依赖 agent 成功。** gh-aw 编译时会给依赖 agent 的自定义 job 加上威胁检测通过的条件（1.4）。dispatch 需要这个条件；progress 不能有。如果在 gh-aw 里去不掉，就把 progress 做成一个独立的普通工作流，用 `workflow_run` 在 shepherd 工作流结束后触发。这一点要在迁移第 3 步里试出来。

gate 用下面的确定性条件决定要不要启动 agent，取代 `wake_at`、`idle_observation` 和 `observation.py`。任何一条成立就启动，并把成立的原因写进收件箱；都不成立时这次运行不调用模型。

| 原因 | 条件 |
|---|---|
| `new`、`replaced` | 这次运行冻结了一个新请求，或成员重新打标签替换了请求的正文 |
| `results` | 收回了 agent 还没有处置过的 campaign 结果 |
| `ready` | 请求没有在跑的批次，还有批次额度，并且它的计划里还有没做的目标 |
| `pr-changed` | 请求的某个 PR 被合并或关闭，而请求还没结束 |
| `stopping` | 请求被停止，最后的总结还没写 |

### 2.2 公共职责放在哪

下表里的职责都归 foreman（它的 skill 和 `shepherd.py`），playbook 不重复实现。

| 职责 | 谁执行 | 做法 |
|---|---|---|
| 鉴权 | gate，脚本 | 三层，见下 |
| 冻结请求 | gate，脚本 | 从事件自带的 issue 正文冻结，写进请求记录；之后的编辑、评论一律不读 |
| 路由 | gate 加 agent | 见 2.4 |
| 批次的生命周期 | gate 和 dispatch，脚本 | 提交、观察、收回、删除；playbook 只说要跑什么 |
| 上限和记账 | dispatch 和 gate，脚本 | 见第 4 节 |
| 进度评论和状态标签 | gate 和 progress，脚本 | 从请求记录生成；agent 只提供一段 `message` 和每个目标的一行说明 |
| PR 记录 | gate，脚本 | 按 PR 正文里的标记 `shepherd-campaign: <id>` 找到 PR，把编号、状态和 CI 结论写进请求记录和进度评论 |
| 停止 | gate，脚本 | 成员关闭 issue：删除这个请求在跑的批次，已打开的 PR 保留，状态变成 `done` |
| 向用户提问 | agent 提议，脚本发出 | agent 在发件箱里把状态设成 `needs-owner` 并写明问题；同一个问题只发一次 |
| 禁止的动作 | 工作流提示和 foreman 的 skill | 不编辑、rebase、批准或合并任何 PR；不把 PR 从 draft 改成 ready；不改工作流和 `policy.yaml` |

**鉴权的三层。**

1. gh-aw 的 `roles: [admin, maintainer, write]` 让没有写权限的人的事件根本不启动运行（现状，保留）。
2. gate 检查打标签的人和 issue 的作者都在 `SHEPHERD_ALLOWED_USERS` 里（现状，保留）。
3. 请求的文字只取事件自带的 issue 正文，也就是成员打标签那一刻的内容（现状，保留）。之后别人编辑 issue 不起作用；成员想采用编辑后的内容，就重新打一次标签。

我建议补一处：进度评论里折叠显示被冻结的原文。这样成员能看到 bot 实际采用的是哪一版文字。这是对一种情形的补救：别人在成员读完 issue 之后、打标签之前改了正文。

**合并。** shepherd 只开 draft PR。把 PR 改成 ready 和合并都由你在 GitHub 上亲手做，这就是“当次明确批准”。进度评论里列出每个 PR 和它的 CI 结论，方便你决定。

### 2.3 foreman 和 playbook 之间的接口

接口是 `/var/tmp/shepherd/work` 下的两个文件。gate 写收件箱，agent 读；agent 写发件箱，dispatch 和 progress 读。

**收件箱** `work/inbox.json`：

```json
{
  "main_sha": "<gate 取到的 main 的提交>",
  "limits": {"campaigns_per_batch": 8, "batch_hours": 7, "attempts_per_target": 2, "node_hours_left": 41.5},
  "requests": [
    {
      "issue": 438,
      "rev": 7,
      "playbook": "optimize-and-deliver-kernels",
      "why": ["results"],
      "text": "<冻结的正文>",
      "plan": {"...": "上一次运行里 playbook 写的计划，原样带回"},
      "batches": [
        {"name": "shp-438-b1", "state": "ended",
         "campaigns": [{"id": "438-b1-c0", "stage": "validated", "outcome": null,
                        "result": "work/438/shp-438-b1/438-b1-c0/result.json"}]}
      ],
      "prs": [{"number": 451, "campaign": "438-b1-c2", "state": "open", "draft": true, "checks": "pending"}],
      "batches_left": 0
    }
  ]
}
```

**发件箱** `work/outbox/<issue>.json`：

```json
{
  "issue": 438,
  "rev": 7,
  "playbook": "optimize-and-deliver-kernels",
  "status": "idle",
  "message": "给 owner 看的一段话：这次做了什么，下一步是什么，需要你做什么。",
  "plan": {
    "items": [{"target": "<目标的名字>", "state": "delivered", "note": "一行说明"}],
    "...": "其余字段是 playbook 私有的，foreman 原样保存、原样带回"
  },
  "outcomes": [{"campaign": "438-b1-c0", "outcome": "no-gain", "summary": "一行测得的结果"}],
  "batches": [
    {"worker": "optimize-and-deliver-kernels", "timeout_minutes": 420, "campaigns": ["<任务书，见 3.3>"]}
  ]
}
```

foreman 的脚本只理解发件箱里的五个字段：`status`、`message`、`plan.items`（进度表的行）、`outcomes`（agent 给某个 campaign 下的结论）和 `batches`。`plan` 的其余内容对 foreman 是不透明的，这样每个 playbook 可以有自己的计划形状，而 foreman 不用跟着改。

`rev` 是请求记录上的计数，每当记录有实质变化（冻结、提交了批次、收回了结果、记录了 PR、停止）就加一。agent 把读到的 `rev` 原样写回发件箱；dispatch 发现它和请求记录当前的 `rev` 不一致就拒绝这份发件箱。被拒绝没有损失：下一次 gate 会看到事情还没做完，再启动 agent。这一条取代了账本里的 revision 比对和意图对账。

**请求的状态**有五个，同时也是状态标签（7.7）。

| 状态 | 含义 | 谁设置 |
|---|---|---|
| `queued` | 已冻结，还没有批次在跑（等 agent 计划，或等节点额度） | 脚本 |
| `running` | 有批次在排队或在跑 | 脚本 |
| `idle` | 持续请求暂时没有可做的目标，等 main 变化 | agent 提议 |
| `needs-owner` | 需要你回答问题或处理故障；在你重新打标签之前不再提交批次 | agent 提议，或脚本的熔断（4.4） |
| `done` | 请求结束：目标都有结论，或成员关闭了 issue | agent 提议，或脚本（停止时） |

**dispatch 提交之前的检查**全部是确定性的：

1. 发件箱的 `rev` 等于请求记录的 `rev`；请求没有停止；`playbook` 已登记，并且和请求记录里的一致。
2. `worker` 是这个 playbook 登记的 worker。任务书只含白名单里的字段；schema 路径在 `main_sha` 上存在；`loop_hours`、模型、后端都在 `policy.yaml` 允许的范围内；一个批次不超过 8 个 campaign。
3. 第 4.4 节的上限都没有超。`policy.yaml` 的 `mode` 是 `run`。
4. 提交的 workload 运行的是仓库里登记的 worker 脚本，不是 agent 写的脚本。agent 能影响的只有任务书里的数据。

### 2.4 playbook 怎么登记，foreman 怎么路由

登记表是 `foreman/playbooks.yaml`，每个 playbook 一项：

```yaml
optimize-and-deliver-kernels:
  skill: playbooks/optimize-and-deliver-kernels/SKILL.md
  use_when: 请求要为 AKLR 的 schema 写出或加快 kernel（点名 schema、模型或算子，或要求持续优化）
  worker: playbooks/optimize-and-deliver-kernels/worker/batch.sh   # 没有 GPU 工作的 playbook 不写这一项
  pr_paths: [aklr/plugins/aiter/provider/**, harness/skills/kb/**]  # 它的 PR 允许改的路径
```

路由按下面的顺序进行，选定之后在请求被替换之前不再改。

1. 冻结的正文里有一行 `playbook: <名字>`，并且这个名字已登记：gate 直接采用。
2. 否则 agent 按各项的 `use_when` 选一个，写进发件箱，gate 记进请求记录。
3. 没有一个合适：状态设成 `needs-owner`，留言列出已登记的 playbook，只问一次。

每个 playbook 的 `SKILL.md` 有四个固定名字的小节，foreman 按收件箱里的原因调用对应的小节。

| 小节 | 什么时候做 | 产出 |
|---|---|---|
| Plan | 原因是 `new` 或 `replaced` | `plan`：这段话要做什么、验收指标、范围、顺序、用户给的限制 |
| Launch | 有批次额度，并且计划里有没做的目标 | `batches`：下一批的任务书 |
| Harvest | 原因是 `results` 或 `pr-changed` | `outcomes`、开 PR 的请求、更新后的 `plan.items` |
| Close | 原因是 `stopping`，或 Harvest 之后没有剩下的目标 | 最后的 `message`，`status: done` |

加一个 playbook 需要做三件事：建目录并按这四个小节写 `SKILL.md`；在 `playbooks.yaml` 里加一项；如果它有 GPU 工作，提供一个 worker 脚本。`foreman/PLAYBOOKS.md` 写明这份约定。`test_playbooks.py` 用一个假的 playbook 检查登记表的每一项都指向存在的文件、`SKILL.md` 含四个小节，以及 dispatch 拒绝未登记的 worker。

### 2.5 目录结构

```
harness/automations/shepherd/
  README.md  DESIGN.md  policy.yaml
  models/                       # 模型调用表，不变
  runner/                       # runner 镜像，不变
  foreman/
    SKILL.md                    # 入口：谁能指示你、读收件箱、路由、调用 playbook、写发件箱、禁止的动作
    PLAYBOOKS.md                # playbook 的约定：四个小节、收件箱和发件箱的格式
    playbooks.yaml              # 登记表
    scripts/
      shepherd.py               # freeze、stop、observe、dispatch、progress 五个子命令
      safe_job.py               # 从现在的位置搬来
  playbooks/
    optimize-and-deliver-kernels/
      SKILL.md                  # 薄：Plan、Launch、Harvest、Close
      scripts/
        targets.py              # 现在的 candidate.py list，去掉对账本的依赖
        roofline.py  model_calls.py
      worker/
        bootstrap.sh            # 批次开头搭一次环境并预检
        batch.sh                # 每张卡起一个 campaign，套超时，逐个回传
        campaign.md             # 给批次里的 agent 的任务说明
        package.py              # 从运行目录生成 result.json

harness/tests/shepherd/
  test_shepherd_*.py  test_playbooks.py  test_safe_job.py
  test_targets.py  test_roofline.py  test_model_calls.py  test_package.py
```

工作流文件仍是 `.github/workflows/shepherd-foreman.md`。

## 3. 薄的 optimize-and-deliver-kernels

### 3.1 一个绕不开的约束

foreman 的 agent 跑在 runner 上，没有 GPU。批次提交之后，runner 既不能往 pod 里送东西，也不能从 pod 里取东西，只能读 pod 的日志（`safe_job.py` 文件头）【已核实】。所以“用 `forge-loop-campaign` skill 去优化”只有两种实现方式：

- 在批次里放一个 agent，让它读这份 skill 并照着做；
- 在批次里放一个固定的脚本，把 skill 里的命令按顺序跑一遍。

我建议第一种，并且在它外面套一层确定性的外壳：之前的环境搭建和 `forge_task prepare`，之后的验证和打包，都由脚本做，不经过 agent。理由是这份 skill 的后半部分需要判断，而且需要读运行目录里的文件（检查 forge-distill 的知识补丁要对照 `forge_experiments/`，stress 失败要决定怎么处理），这些文件带不回 runner。第二种更简单也更便宜，但 skill 一改，脚本就可能再次和它走偏（1.1 的第 2 环）。这是 7.1 的决定；下面按第一种写，换成第二种时只有 3.3 的第 2b 步不同。

### 3.2 保留什么，删什么，交出去什么

| 去向 | 内容 |
|---|---|
| 保留在 playbook 里 | 把用户的话变成目标和验收指标（Plan）；用 `targets.py`、`roofline.py`、`model_calls.py` 列目标；为每个 campaign 写任务书（Launch）；读 `result.json`，决定交付、再试还是停，并按 `harness/skills/open-pr/SKILL.md` 写 PR（Harvest） |
| 删 | `references/` 下的六个文件；`SKILL.md` 里关于账本的步骤（读取、对账、接纳、结算、清理）；`state.py`、`request.py`、`observation.py`；冷却、`blocked_contracts`、freshness |
| 交给 forge_task | 环境怎么装，以 forge_task 的 README 为准，`bootstrap.sh` 照它执行；README 第 29 行的 `flydsl==0.3.2` 要改成和基线 AITER 一致的说法。准备任务、driver、baseline、publish 本来就是 forge_task 的，不变 |
| 交给 `forge-loop-campaign` | `prepare` 之后的全部步骤和其中的判断；小 M 和大 M 分开跑的规则（已经在那里）；重新优化已有 kernel 的做法（`--schema-file`、`--starting-kernel`、`--anchor start`，现在只写在 `worker.md` 里，搬进这份 skill）；“Called by an automation” 一节补上调用方给什么（任务书、卡、时间上限）和运行结束时要留下哪些文件 |
| 移到 foreman | 请求的冻结和成员规则（`references/requests.md` 的前半）；PR 正文里的标记和 `Refs #<issue>`（`references/delivery.md` 里仍然需要的两条） |

`policy.yaml` 的 `mode` 保留三个值，改由 dispatch 执行：`run` 正常提交；`observe` 时 agent 照常写计划，dispatch 不提交任何批次；`drain` 时不提交新批次，只收回和交付已有的。

新的 playbook `SKILL.md` 预计在 100 行左右（这是估计）。

### 3.3 任务书和批次里的流程

任务书是 playbook 交给一个 campaign 的全部输入：

```json
{
  "id": "438-b1-c3",
  "card": 3,
  "target": {
    "schema": "aklr/plugins/aiter/provider/gemm/impls/flydsl/<name>/<hash>.json",
    "schema_sha256": "<内容哈希>",
    "points": null
  },
  "mode": "new",
  "backend": "flydsl",
  "loop_hours": 2,
  "model": "claude-opus-5-5",
  "goal": {"kind": "speedup", "value": 1.2},
  "brief": "用户关于这个目标的原话，最多 2000 字"
}
```

`points` 为 `null` 表示 schema 的全部 Point；给出列表时表示一个 regime。`mode` 是 `new`（schema 还没有 kernel）或 `reoptimize`（已有 kernel，从它开始，并以它为比较对象）。`goal.kind` 有三种：`entry_bar`（只要求过准入线）、`speedup`（对基线或现有 kernel 的加速比）、`roofline`（roofline 时间除以测得时间要达到的比例）。

批次里的流程由 `batch.sh` 驱动。

1. **`bootstrap.sh`，整个批次一次。** 它安装 Claude Code 和 KernelForge，按工作流所在的提交克隆仓库来取得 `harness/`，然后预检：`python -m kernelforge.cli forge-loop --help` 能打印帮助；`claude -p "reply ok"` 有回答；基线 AITER 和 FlyDSL 能导入并打印版本；8 张卡可见且空闲。任何一项失败，批次以 `bootstrap` 阶段结束，一个 campaign 都不启动。
2. **每张卡一个 campaign**，各有自己的 AKLR 克隆（在 `main_sha` 上）、自己的 `HOME` 和 `HIP_VISIBLE_DEVICES`。一个 campaign 失败不影响其他的。
   - a. 脚本直接运行 `forge_task prepare`。失败时这个 campaign 以 `prepare` 阶段结束。
   - b. 批次里的 agent 读 `campaign.md`、任务书和 `forge-loop-campaign` skill，从启动 loop 做到 finalize、stress 和 distill。它外面套着 `timeout`。
   - c. 脚本在一个新的克隆里做验证，不给模型 key：`aklr export check`、`aklr validate`，以及用新 `prepare` 出来的 driver 跑 `--stress`（见 7.2）。
   - d. `package.py` 生成 `result.json`，连同要交付的文件立刻回传（第 5 节）。
3. 所有 campaign 结束后批次退出。

`result.json` 记录事实：到达的阶段（`bootstrap`、`prepare`、`loop`、`finalize`、`validated`）、每一步的退出码和起止时间、每个 Point 的基线时间和最终时间、每个 Point 对 `goal` 的对照、stress 和 validate 的结论。`package.py` 只读运行目录里的文件和脚本自己记下的退出码，不采信批次里的 agent 的自述。随 `result.json` 回传的文件是：冻结的提交（一个基于 `main_sha` 的 Git bundle）、知识补丁、日志的末尾。

### 3.4 逐个场景

下面每个场景说明 agent 怎么从用户的话得到目标和验收指标。所有场景里，用户没有给指标时，指标就是准入线。

**A. 用户给出具体的 schema。** 例：“优化 `aklr/plugins/aiter/provider/gemm/impls/flydsl/<name>/<hash>.json`”，或者只说名字 `bmm_n128_k512`。路径直接采用；名字对照 `aklr/plugins/aiter/provider/*/impls/*/*/` 的目录名找到路径；对不上的不猜，列出来问。schema 已有 kernel 时 `mode` 是 `reoptimize`，否则是 `new`。小 M 和大 M 的 Point 并存时，按 `forge-loop-campaign` 的规则拆成两个目标。没有 kernel 又不是 plain GEMM 的 schema，forge_task 需要一个起始 kernel：用户给了就用，没给就设 `needs-owner` 去问。现状是静默跳过（`SKILL.md` 第 165 行）。点名的 schema 超过 8 个时按顺序分批，不再像现在这样截断到 10 个。

**B. 用户指定模型。** 例：“优化 Kimi-K3 用到的算子”。`targets.py` 从 `models/kimi-k3.json` 得到这个模型调用的 schema 和 Point，分成两组：没有 kernel 的排在前面；有 kernel 的按 `gap_us`（离 roofline 的时间差乘以调用次数）从大到小排。模型的名字在 `models/` 里对不上时不猜，去问。用户没说做多少时只跑一批，在 `message` 里列出剩下的目标，等用户说继续（7.9）。

**C. 用户要求优化到 roofline。** `goal.kind` 是 `roofline`。`roofline.py` 给出每个 Point 的时间下限。用户给了比例（“达到 roofline 的 80%”）就用它。用户没有给数时我不替他定：按“尽力”处理，跑到尝试次数用完，报告每个 Point 离 roofline 还差多少（7.6）。有三点要向用户说明：只有 GEMM 类的 contract 和 `fused_moe` 有 roofline 公式【已核实】，其他的退回准入线；基线时间接近 4.1 µs 的 Point，AKLR 的计时器显示不出任何提升，这些 Point 列出来但不计入指标；roofline 是理论下限，实际的 kernel 通常到不了。

**D. 用户要求一个根本达不到的性能。** 分两种情况。

- 事先能证明达不到：要求的加速比大于“现在的时间 ÷ roofline 时间与 4.1 µs 两者中较大的那个”。这时不提交任何批次，状态设成 `needs-owner`，把这三个数贴出来，问用户是改成一个可达的数，还是改成“尽力”。
- 事先证明不了（没有 roofline 公式，或者目标在界内但很激进）：照常跑，按 3.5 的规则停，报告测到的最好结果和离目标的差距。过了准入线但没到目标的 kernel 交不交付，见 7.5。

**E. 用户要求不停地优化，按某种顺序自动选 schema。** 例：“一直优化 GEMM，离 roofline 远的先做”。计划里只记范围（算子、模型、后端）和顺序，不记具体的列表。支持的顺序是：没有 kernel 的优先、按 `gap_us` 从大到小、按模型调用次数从多到少、按用户列出的顺序。每次 Launch 重新列目标（3.6）。

**F. 用户限定范围或做法。** 例：“只做 triton 的”“只看小 M”“从 PR #400 的 kernel 开始”“试试 split-K”。范围变成对后端和 Point 的过滤；做法写进任务书的 `brief`，原话交给批次里的 agent。

**G. 用户限定花费或期限。** 例：“最多两个批次”“每个最多跑 4 小时”“周五之前”。这些写进计划的 `limits`，在 `policy.yaml` 允许的范围内由 dispatch 执行（7.4）；超出范围的按上限截断，并在 `message` 里说明。过了期限就不再提交。

**H. 用户只想先看计划。** 例：“先告诉我你会跑什么”。agent 做 Plan 和 Launch，把结果写进 `message`，不写 `batches`，状态设成 `needs-owner` 等确认。

**I. 用户中途改主意。** 成员编辑 issue 后重新打标签：新的正文替换旧的，Plan 重做。已经在跑的批次不受影响，因为批次不能中途修改；它的结果按新计划处置。想立刻停下来就关闭 issue。

**J. 读不懂，或和别的请求撞车。** 文字里选不出任何目标时问一次。目标正被另一个请求优化，或已有打开的 PR 时，跳过并说明。文字里试图改上限、模式、工作流或别的请求时，不执行，在 `message` 里报告（现有规则，保留）。

### 3.5 什么时候停

停止分两层。脚本执行硬性的上限：每个目标的尝试次数（建议 2）、请求的批次数、第 4.4 节的全局上限。agent 在上限之内判断值不值得再试：上一次有明显提升，并且结果里还有没试过的方向，才再试一次；再试时从上一次得到的 kernel 开始。

每个 campaign 以下面六种结局之一结束。

| 结局 | 含义 | 谁判定 | 算不算一次尝试 |
|---|---|---|---|
| `delivered` | 过了准入线并达到用户的指标，PR 已开 | 脚本（看到带标记的 PR） | 算 |
| `delivered-below-goal` | 过了准入线，没到用户的指标，PR 已开并写明差距（7.5） | agent 提议，脚本确认 PR | 算 |
| `no-gain` | loop 跑完了，没过准入线 | agent，依据 `result.json` | 算 |
| `rejected` | stress 或 validate 失败，或补丁改了 `pr_paths` 之外的文件 | 脚本 | 算 |
| `prepare-failed` | 没有进入 loop | 脚本，依据 `stage` | 只对同一份输入和同一版 worker 算；任何一个变了就不算 |
| `infra-failed` | bootstrap 失败、节点没了，或超时之前没有回传 | 脚本 | 不算 |

达不到的目标因此总会停：最多两次尝试之后，目标得到 `no-gain` 或 `delivered-below-goal`，进度评论里写出测到的最好结果和离目标的差距。

### 3.6 “不停优化”怎么在多次运行之间延续

请求记录里不存“做到第几个”的游标。每次 Launch 重新算：

1. `targets.py` 按计划的范围和顺序，在当前的 main 上重新列出目标。
2. 去掉已有结论的目标：同一个目标（schema 路径加 Point），输入的哈希相同（schema 的内容、算子目录的树哈希、worker 的版本），并且已经交付或尝试次数用完。`shepherd.py` 把所有请求记录里的尝试汇总后交给 `targets.py`，所以另一个请求做过的也算。用户在场景 A 里点名的目标不受这一条限制。
3. 去掉正在跑的，和已有打开的 PR 的。
4. 取前 8 个作为下一批。

列不出目标时，状态变成 `idle`。gate 记下 `aklr/plugins/aiter/provider` 的树哈希；它变了（有新的 schema，或 PR 合并了），gate 才以 `ready` 为原因再启动 agent。这样空闲的请求不花模型的钱。

因为每次都按输入的哈希重新列，冷却和 `blocked_contracts` 都不再需要：环境修好之后 worker 的版本变了，之前 `prepare-failed` 的目标自动回到列表里；schema 或算子的代码变了，`no-gain` 的目标也自动回来。

持续请求在下面四种情况下停：成员关闭 issue；达到请求自己的批次上限（7.9）；达到全局上限；连续两批没有任何交付（状态变成 `needs-owner`）。

延续依赖定时触发。没有它，批次结束之后没有任何运行去收回结果（7.8）。

## 4. state 和 budget 的新设计

### 4.1 最少需要持久化什么

| 数据 | 存不存 | 理由 |
|---|---|---|
| 冻结的正文，打标签的人和时间 | 存 | issue 之后可能被编辑，事后取不回来 |
| playbook 和 `plan` | 存 | agent 不记得上一次运行 |
| 批次的名字、提交时间、超时、任务书 | 存 | 名字用来观察和删除，时间用来记账 |
| campaign 的阶段、结局、结果文件的哈希 | 存 | 尝试次数靠它 |
| PR 的编号 | 存 | 也能按正文里的标记重新找到，存下来省一次搜索 |
| 进度评论的编号 | 存 | 保证每个请求只有一条进度评论 |
| 批次现在的状态，PR 现在的状态和 CI 结论 | 不存，每次现查 | SaFE 和 GitHub 才是它们的真实来源 |
| 密钥 | 不存 | 只在 job 的环境变量里 |

没有全局账本。全局的上限（在跑的批次数、时间窗里的节点小时）由脚本读目录下所有请求记录算出来。

### 4.2 放在哪

| 位置 | 好处 | 问题 | 建议的用途 |
|---|---|---|---|
| runner 本地盘 | 快；agent 的沙箱不挂载它，只有脚本能写；不需要额外的写权限 | 只有一台机器上有；盘坏了就丢；用户看不到 | 主副本 |
| 进度评论 | 用户看得到，跟着 issue 走 | 有写权限的人都能编辑；长度有限；不适合机器读 | 只作视图，不作判断的依据 |
| Actions 的 artifact | 每次运行一份，不可修改，有历史；不需要额外权限 | 有保留期限；恢复要手工下载 | 备份和审计 |
| git 分支，或 gh-aw 的 `repo-memory` | 持久，有历史，不依赖某一台 runner | gate 需要仓库内容的写权限；不另加保护的话，有写权限的人都能推这个分支；每次运行多一个提交 | 现在不用；runner 不止一台时再考虑 |
| gh-aw 的 `cache-memory` | 配置简单 | 缓存会被淘汰，不适合必须保住的数据【这是我对 Actions 缓存的一般了解，没有验证 gh-aw 的实现】 | 不用 |
| SaFE 和 GitHub 自身 | 批次状态和 PR 状态的真实来源 | 只回答“现在是什么” | 每次现查 |

我的建议：主副本放在 runner 本地盘，只有脚本写；每次运行把请求记录上传为 artifact；进度评论是给人看的视图。凡是和花费有关的判断只读主副本。

runner 的盘丢了会怎样：请求记录没了，gate 找不到记录就不提交任何批次；已经在跑的批次最多跑到它的 SaFE 超时，所以损失有上界。恢复的办法是把最近一次运行的 artifact 手工放回去，或者重新打标签从头开始。

### 4.3 请求记录的形状

文件是 `/var/tmp/shepherd/state/requests/<issue>.json`：

```json
{
  "issue": 438,
  "rev": 7,
  "frozen": {"text": "<正文>", "by": "<打标签的人>", "at": "<时间>", "sha256": "<正文的哈希>"},
  "playbook": "optimize-and-deliver-kernels",
  "status": "running",
  "message": "<agent 上一次写的话>",
  "limits": {"max_batches": 3, "loop_hours": 2},
  "plan": {"...": "playbook 的计划，原样保存"},
  "batches": [
    {
      "name": "shp-438-b1",
      "submitted_at": "...", "timeout_minutes": 420,
      "started_at": "...", "ended_at": "...", "deleted_at": "...",
      "campaigns": [
        {"id": "438-b1-c0", "spec": {"...": "任务书"}, "collected_at": "...", "sha256": "...",
         "stage": "validated", "outcome": "delivered", "pr": 451}
      ]
    }
  ],
  "comment": 1234567890,
  "stopped_at": null
}
```

批次的名字 `shp-<issue>-b<n>` 是确定的，SaFE 拒绝重名提交，所以一次提交即使回复丢了也不会变成两个批次。写请求记录时拿一把文件锁并原子地替换文件，因为不同 issue 的 gate 可能同时运行。

### 4.4 预算：三层

**第一层是物理上限，由脚本和平台执行，agent 绕不过去。**

- 一个批次最多 8 个 campaign，占一个节点，最长 `batch_hours`；到点由 SaFE 的 `timeout` 杀掉。
- 每个 campaign 的 loop 有 `--max-hours`，外面再套一层 `timeout`。
- agent 不能提交批次：它没有 SaFE key，也连不到 SaFE。
- dispatch 在提交那一刻检查：同时在跑的批次数；这个请求已经提交的批次数；滚动时间窗里的节点小时（已用的、在跑批次预留的、这一批要预留的，三者之和）；打开着的 shepherd PR 数；每个目标的尝试次数。
- foreman 自己的模型花费由 gh-aw 的 AI credits 护栏管，每次运行和每 24 小时各有一个上限（`.lock.yml` 里缺省是 1000 和 5000）【已核实它存在；这个单位折合多少美元我没有核实】。
- campaign 的模型花费要有美元的硬上限，只有一个办法：给 campaign 用的那把 key 在网关侧设限额。现在没有（`model_hard_limit_ref: null`）。没有它的时候，模型花费的上界是“时间 × 并行数 × 实际费率”，是估算，不是保证。

**第二层是熔断，由脚本执行。**

- 一个批次里没有任何 campaign 进入 loop：请求变成 `needs-owner`，进度评论贴出 bootstrap 或 `prepare` 的日志末尾。同一版 worker 在版本变化之前不再被任何请求提交。
- 一个请求连续两批没有任何交付：请求变成 `needs-owner`。
- `needs-owner` 的请求在成员重新打标签之前不再提交批次。

**第三层是判断，归 agent。** 哪些目标值得跑，要不要再试，`loop_hours` 给多少，都在前两层的范围之内由 agent 决定。

新的 `policy.yaml` 大致是下面的样子。数值只是示例，由你定（7.3）。

```yaml
mode: run
limits:
  campaigns_per_batch: 8
  batch_hours: 7
  max_running_batches: 1
  window_days: 7
  node_hours_per_window: 56     # 例：一周 8 个满时长的批次
  max_open_prs: 8
  attempts_per_target: 2
request:                        # 请求可以在这些范围内自己定（7.4）
  loop_hours: {default: 2, max: 6}
  max_batches: {default: 1, max: 20}
  models: [claude-opus-5-5]
  backends: [flydsl, triton]
estimate:                       # 只用于展示
  model_usd_per_campaign_hour: {gemm: 10, moe: 17}
```

去掉的字段：`budget.authorization`、`budget.total_model_usd`、`budget.total_node_hours`、`campaign.max_model_usd`、`campaign.model_usd_per_hour`、`campaign.total_node_hours`、`execution.pool_hours`、`policy.cooldown_hours`、`policy.batch_size`、`execution.safe.key_file`。

供你定数值时参考：按 forge_task README 的费率，一个满的批次（8 个 campaign，`loop_hours` 为 2）在 loop 阶段的模型花费大约是 160 到 270 USD；finalize、distill 和批次里的 agent 另算【估算】。

**用新设计重放今天的情形。** 如果 `bootstrap.sh` 的预检能发现 FlyDSL 和基线 AITER 不匹配，批次以 `bootstrap` 阶段结束，一个 campaign 都不启动，8 个目标的结局是 `infra-failed`，不算尝试。如果预检没有发现，8 个 campaign 各自在 `prepare` 失败，结局是 `prepare-failed`，只对这一版 worker 算尝试。两种情况下都没有调用模型去优化，记账是实际占用的十几分钟节点时间；熔断让 #438 变成 `needs-owner`，进度评论里是报错的那几行日志。修好 worker 之后重新打标签，同样的 8 个目标进入下一批。没有东西被记满，也没有东西进入冷却。

### 4.5 怎么记账

- **节点小时按观察到的记。** 一个批次从 pod 开始运行算起，到 gate 观察到 workload 已删除为止。排队不占节点，不算。批次在跑的时候按它的超时预留，结束后换成实际值。
- **时间窗是滚动的。** 超过 `window_days` 的批次不再计入。额度用完之后会自己恢复，不需要改 `policy.yaml`。
- **美元只是估算，用于展示。** 它等于 loop 实际跑的小时数乘以 `estimate` 里的费率。如果 KernelForge 或 Claude Code 的输出里有实际用量，`package.py` 一并记下来展示【它们是否报告用量，我没有核实】。
- **可信度。** 时间来自 SaFE 的状态和 `batch.sh` 打印的时间戳。批次里的 agent 理论上可以伪造日志，让记账偏低；但节点占用的上界由 SaFE 的超时保证，和日志无关。我认为不需要为这种假想的风险再加机制。

### 4.6 哪些由脚本执行，哪些交给 agent 判断

| 约束或决定 | 谁 |
|---|---|
| 谁能触发，采用哪一版正文 | 脚本 |
| 走哪个 playbook | 正文里写明时是脚本，否则是 agent |
| 这段话指的是哪些目标、什么指标 | agent |
| 目标的排序 | agent 选顺序规则，`targets.py` 排 |
| 一个批次跑哪些 campaign | agent 提议，脚本校验 |
| 批次能不能提交（上限、熔断、`mode`） | 脚本 |
| 批次里运行什么脚本 | 脚本（登记的 worker） |
| 环境搭建、`prepare`、验证、打包 | 脚本 |
| loop 里怎么优化 | KernelForge 和批次里的 agent |
| campaign 到了哪个阶段，测得多少 | 脚本（`package.py`） |
| 值不值得交付，要不要再试 | agent，在尝试次数之内 |
| PR 能改哪些文件 | 脚本（`pr_paths`）和 gh-aw |
| 开 PR、留言 | agent 请求，gh-aw 的 safe outputs 执行 |
| 给 PR 加 `ci:gpu` 标签 | 脚本，在 gate 记录新 PR 时，按 `policy.yaml` 的许可 |
| 合并 | 你 |
| 停止 | 成员关闭 issue，脚本执行 |

## 5. SaFE 执行

8 个 campaign 共用一个整节点的 workload，这一点保留。它和 GPU CI 用的是同一种做法（`.github/scripts/safe_gpu_job.py`）。

### 5.1 workload 和 runner 不共享存储带来的五个影响

1. **送进去的东西要小。** 脚本和输入随 workload 的环境变量走，上限是 512 KiB（`safe_job.py` 的 `CARRIED_BYTES`）【已核实】。所以只带任务书，再试时再加上一次的 kernel；代码由 pod 按提交号自己克隆，和 GPU CI 一样（`safe_gpu_job.py` 第 184、295 行）【已核实】。
2. **带回来只能走 pod 的日志，节点在 10 MiB 轮转日志**【已核实，`safe_job.py` 文件头】。现在是整个 step 结束之后一次收回，所以批次超时或节点没了，8 个 campaign 的结果一起丢（`worker.md` 第 91 到 92 行）【已核实】。新设计改成每个 campaign 结束时立刻把自己的结果打印成一段带校验和的数据，gate 每次运行收回新出现的段。每个 campaign 的结果限制在 512 KiB 以内，8 个编码之后约 5.5 MiB，留在 10 MiB 之下；批次的其他输出写文件，不打印。好处是先完成的先开 PR，后面的失败不拖累前面的。日志轮转对已经打印的段有什么影响，需要实测。
3. **提交之后不能干预。** 不能给在跑的批次加 campaign、改任务书，也不能单独停一个 campaign。所以一个批次只服务一个请求，停止请求就是删除它的 workload。代价是请求只有 3 个目标时，另外 5 张卡空着。
4. **不能跨 workload 续跑。** 批次没了，运行目录也就没了。再试只能从带回来的 kernel 重新开始，不能接着上一次的 loop。
5. **step 结束之后 pod 还占着节点，直到 workload 被删除。** 所以需要有运行及时来收回并删除。这是要开定时触发的第二个理由；SaFE 的超时是兜底。

### 5.2 一个隐患：排队时间算在超时里

`safe_job.py` 提交时的注释写明，SaFE 的超时从派发算起，包括等节点的时间；它设的是 `timeout = (minutes + queue_minutes) × 60`，`queue_minutes` 是 60【已核实】。排队超过 60 分钟时，SaFE 会在 step 自己的时限之前杀掉 workload【推断】。在现在的做法里，这意味着跑了几个小时的结果在回传之前丢掉。

新设计有两处应对。dispatch 把截止时间作为环境变量交给批次；`batch.sh` 启动时算出剩余时间，按它缩短 `loop_hours`，连一个最短的 loop 都不够时直接以 `infra-failed` 结束，不调用模型。逐个回传（上面第 2 点）保证已经完成的 campaign 不受影响。

### 5.3 产物怎么回来

1. 批次里，`package.py` 生成 `result.json`，`batch.sh` 把它和要交付的文件打印成带校验和的一段。
2. gate 用 `safe_job.py collect` 校验并写到 `work/<issue>/<批次>/<campaign>/`，然后检查 bundle 里改动的路径都在 playbook 登记的 `pr_paths` 之内；不在的话结局是 `rejected`。
3. agent（playbook 的 Harvest）读 `result.json`。决定交付时，从 bundle 里取出提交放到本地分支，按 `harness/skills/open-pr/SKILL.md` 写正文（含标记 `shepherd-campaign: <id>` 和 `Refs #<issue>`），请求 `create_pull_request`。
4. gh-aw 的 safe_outputs 做威胁检测，开出 draft PR。
5. 下一次运行的 gate 按标记找到 PR，把编号写进请求记录和进度评论，并按 `policy.yaml` 的许可加上 `ci:gpu` 标签。

带回来的文件在 runner 上只当数据，不执行其中的任何代码（现有规则，保留）。

交付的时候 main 可能已经越过了 `main_sha`。PR 能不能干净地合并由 GitHub 显示，GPU CI 在 PR 上重新验证【推断，见 1.5】。新设计不再有 freshness 检查；有冲突的 PR 留给你处理，或者留给下一次尝试。

## 6. 迁移步骤

从当前分支到新设计分 7 步，每一步可以单独评审、单独验证。改脚本的步骤都先写测试，看到它失败，再写代码；shepherd 的测试在 `harness/tests/shepherd/`。**第 3 步做完，就能跑通一个 campaign 并开出 PR。**

issue 事件和定时事件运行的是默认分支上的工作流（工作流第 7 行的注释）。所以在 PR #435 合并之前，分支上的端到端验证仍然要靠那个临时的 `push` 触发；它保留到第 4 步。

### 第 1 步：worker 变成仓库里的脚本

- **加**：`playbooks/optimize-and-deliver-kernels/worker/` 下的 `bootstrap.sh`、`batch.sh`、`campaign.md`、`package.py`；`harness/tests/shepherd/test_package.py`。
- **改**：`harness/scripts/forge_task/README.md` 第 29 行（FlyDSL 的说法和基线 AITER 一致）；`harness/skills/forge-loop-campaign/SKILL.md`（“Called by an automation” 一节补上调用方的输入和要留下的文件，加上重新优化已有 kernel 的做法）。这两处是方法的改动，按那份 skill 自己的规定单独开一个 PR。`references/worker.md` 第 57 到 84 行的散文换成一句“提交 `worker/batch.sh`”。
- **删**：这一步不删文件。
- **验证**：`test_package.py` 用假的运行目录检查 `result.json`。然后手工提交一个不带模型 key 的批次，只做 bootstrap 和一个 plain GEMM schema 的 `prepare`，带回 `baseline.json`。这要占用一次节点，大约十几分钟，没有模型花费，需要你同意。

这一步不依赖其余的设计。做完之后，今天那种失败会在预检或 `prepare` 就暴露出来，并且是在有测试的脚本里。

### 第 2 步：`shepherd.py` 和它的测试，先不接线

- **加**：`foreman/scripts/shepherd.py`（`freeze`、`stop`、`observe`、`dispatch`、`progress`）和 `test_shepherd_*.py`。
- **改、删**：没有。旧的工作流继续用旧脚本。
- **验证**：单元测试。测试至少覆盖：非成员打标签或非成员写的 issue 不冻结；冻结的是事件自带的正文；进度表列出请求的全部 campaign；批次在 bootstrap 失败时按观察到的分钟数记账，请求变成 `needs-owner`；滚动时间窗之外的批次不计入；`rev` 过期的发件箱被拒绝；任务书里的未知字段被拒绝；未登记的 worker 被拒绝；在跑的批次按超时预留，结束后换成实际值。

### 第 3 步：切换（做完即可跑通一个 campaign 并开出 PR）

- **改**：`.github/workflows/shepherd-foreman.md`。gate 改调 `shepherd.py`；加 dispatch；progress 不再依赖 agent 成功；沙箱的挂载收窄到 `/var/tmp/shepherd/work`；网络白名单去掉 SaFE；去掉把密钥写到盘上的步骤；`create-pull-request` 加上允许的路径。然后用 `gh aw compile` 重新生成 `.lock.yml`。`policy.yaml` 换成 4.4 的形状。
- **加**：`foreman/SKILL.md`、`foreman/PLAYBOOKS.md`、`foreman/playbooks.yaml`、`playbooks/optimize-and-deliver-kernels/SKILL.md`（这一步只需要覆盖场景 A）、`test_playbooks.py`。
- **搬**：`safe_job.py` 到 `foreman/scripts/`，key 改从环境变量读；`roofline.py`、`model_calls.py` 到 playbook 的 `scripts/`；`candidate.py` 去掉对账本的依赖后成为 `targets.py`，`test_candidates.py` 跟着成为 `test_targets.py`。
- **删**：`skills/` 整个目录，其中包括 `state.py`、`request.py`、`observation.py`、六个 `references/` 文件和两份旧的 `SKILL.md`；`test_state.py`、`test_request.py`、`test_observation.py`、`test_freshness.py`。runner 上旧的 `/var/tmp/shepherd/state` 改名留存，不迁移（7.12）。
- **验证**：单元测试通过；编译成功，并人工看一遍 `.lock.yml` 的差异；在 runner 上确认 agent 的沙箱连不上 SaFE，也看不到 `state/`。最后做端到端：开一个 issue，点名一个没有 kernel 的 plain GEMM schema，`loop_hours` 为 1，走完“批次、结果、draft PR、GPU CI”全程。CI 通过后由你当次批准并合并。这就是“至少跑通一个 campaign，并有 PR 提交和合入”的验收。

### 第 4 步：触发和展示

- **改**：状态标签由脚本设置（7.7）；进度评论里折叠显示冻结的原文；触发形式（7.8）；去掉临时的 `push` 触发和写死的 `438`（工作流第 15 到 18 行和第 168 行）。
- **需要你同意的两个操作**：建仓库变量 `SHEPHERD_SCHEDULE_ENABLED=true`；删除 #438 上那条多余的进度评论。
- **验证**：成员打标签后，标签随状态变化；非成员打标签什么都不发生；成员打标签之后别人编辑 issue，进度评论里的原文不变；关闭 issue 后在跑的批次被删除；定时运行在没有事情可做时不启动 agent。

### 第 5 步：场景铺开

- **改**：`targets.py` 加上按模型筛选和四种顺序，先写 `test_targets.py`；playbook 的 `SKILL.md` 补上场景 B 到 J。
- **验证**：先把 `mode` 设成 `observe`，对每个场景用一段固定的文字看 agent 写出的计划和任务书，不提交批次。然后用 `run` 跑一个 8 个 campaign 的满批次。

### 第 6 步：少丢结果

- **改**：`safe_job.py` 支持在 step 中途逐段回传（现在只在 step 结束时打印数据，并且只读日志的最后 4000 行）；`batch.sh` 按剩余时间缩短 `loop_hours`；再试时把上一次的 kernel 带进批次。
- **验证**：`test_safe_job.py` 覆盖逐段收回和校验和；在一个批次里故意让一个 campaign 失败，其余 campaign 的 PR 照常开出。

### 第 7 步：为第二个 playbook 做好准备

- **改**：用一个不做 GPU 工作的假 playbook 在 `observe` 模式下走一遍路由和四个小节，按结果修正 `PLAYBOOKS.md`；重写 `README.md`；把这份文档里已经完成的部分并进 README，删掉这份文档或改成记录。
- **验证**：`test_playbooks.py`；假 playbook 的请求得到正确的路由和进度评论。

### 一条捷径，以及我为什么不建议走

第 1 步做完之后，用现有的 foreman 也有机会跑通一个 campaign：重置旧账本，绕开冷却，再触发一次。我不建议把它当作验收，因为旧账本的结算规则还在，下一次任何失败仍然会把预算记满（7.12）。

## 7. 需要你决定的问题

每个问题给出选项和我的建议。前三个影响设计的细节，建议先定。

### 7.1 批次里由谁跑 campaign

- **A（建议）**：批次里放一个 agent，读 `forge-loop-campaign` skill；环境搭建、`prepare`、验证、打包由脚本做。它不重复 skill 的内容，能处理意外，能在运行目录里审查知识补丁。代价是多一个 agent 的模型花费，行为不完全确定。无人值守的 Claude Code 能不能稳定地守着一个跑几小时的 loop，我没有验证。
- **B**：批次里放一个固定脚本，按 forge_task README 的步骤跑。它便宜、确定。代价是 skill 改了要同步改脚本，后半段需要判断的事没有人做。

建议先按 A 做。第 3 步的端到端验证里如果 A 不稳定，就退到 B；任务书和 `result.json` 的格式不用变。

### 7.2 独立的验证放在哪

- **A**：保留独立的 validate workload（现状）。它最独立，但每个批次多占一个节点，多排一次队。
- **B（建议）**：验证并入同一个批次，由脚本在新的克隆里做，不给模型 key；完全独立的那一道由 PR 的 GPU CI 承担。
- **C**：批次里不验证，只靠 PR 的 GPU CI。它最简单，但 PR 开出来才知道过不过，而且 stress 没有任何地方跑。

如果你希望 stress 也有完全独立的一道，可以把它加进 GPU CI。

### 7.3 预算的单位和数值

- **单位**：A（建议）用节点小时加批次数，美元只做展示；B 继续用美元上限。B 在没有网关侧限额时执行不了（1.2）。
- **数值**：`node_hours_per_window`、`window_days`、`max_running_batches`、`attempts_per_target` 需要你给。4.4 里的数只是示例。
- **网关侧有限额的 key**：建议为 campaign 申请一把。它是唯一的美元硬上限。

### 7.4 请求能不能自己定 `loop_hours`、批次数、模型和后端

- **A（建议）**：能，在 `policy.yaml` 给的范围之内。这是“给用户足够的自由度”所需要的。
- **B**：不能（现状），只能改 `policy.yaml`。

### 7.5 过了准入线但没达到用户指标的 kernel 交不交付

- **A（建议）**：交付，PR 的标题和正文写明没有达到用户的指标。它已经比现有的快。
- **B**：不交付（现状，结局是 `no gain`）。

### 7.6 达不到的目标，以及“到 roofline”的容差

- **事先能证明达不到时**：A（建议）先问，不提交批次；B 照跑，跑完再报告。
- **“到 roofline”没有给数时**：A（建议）按“尽力”处理并报告差距；B 由你给一个缺省比例。

### 7.7 状态标签

- **A（建议）**：五个标签 `shepherd:queued`、`shepherd:running`、`shepherd:needs-owner`、`shepherd:idle`、`shepherd:done`，由脚本设置，和 2.3 的状态一一对应。
- **B**：不做标签，只用进度评论。
- **C**：只做 `shepherd:needs-owner` 一个，用来提醒你。

### 7.8 触发形式和定时触发

- **触发形式**：A 保持现状，监听 `issues: labeled`，再触发要先摘掉标签再打上；B 用 gh-aw 的 `label_command`，触发后自动摘掉 `shepherd` 标签，再打一次就是再触发，请求是否存在改由请求记录和状态标签表示。建议先试 B；编译不过或行为不符，就留在 A。
- **定时触发**：建议在第 3 步验收通过之后打开。新设计里定时运行本身不花模型的钱，因为 gate 判断没有事情可做时不启动 agent；自动继续提交付费的批次只发生在请求自己的批次额度之内，缺省是 1 批。不打开的话，每次都要你手工触发才能收回结果，节点会空占到超时。打开它需要你同意。

### 7.9 持续请求缺省做多少

- **A（建议）**：用户没说做多少时只跑 1 批。用户说了“持续”但没给上限时，跑 3 批之后变成 `needs-owner`，问是否继续。
- **B**：一直跑到全局上限。

### 7.10 请求记录放在哪

- **A（建议）**：runner 本地盘，加每次运行的 artifact。
- **B**：一个 git 分支。它不依赖某一台 runner，但 gate 需要仓库内容的写权限，分支也需要保护。

### 7.11 要不要给 workload 共享存储或对象存储

- **A（建议）**：先不要。日志回传够交付用。
- **B**：加。它能带回完整的运行目录，也能让下一个批次接着跑；代价是新的凭据、新的清理工作，以及和 GPU CI 不再是同一种做法。

### 7.12 旧账本和 #438

- **旧账本**：A（建议）不迁移，改名留存；B 写迁移脚本。里面只有 8 个没有跑起来的 campaign，没有值得带走的结果【你的描述】。
- **#438 上多余的进度评论**：建议删除。我没有动它，需要你同意。
- **要不要现在就用现有代码再跑一次**（调高预算，手工解除冷却）：建议不要，除非今天就必须有 PR。即使要走，也先做第 1 步。
