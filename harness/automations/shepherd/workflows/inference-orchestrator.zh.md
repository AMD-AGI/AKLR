> 本文是 [inference-orchestrator.md](inference-orchestrator.md) 正文的中文版，只供阅读。Agent 读的是英文版，两者不一致时以英文版为准。工作流配置（frontmatter）只在英文版里。
>
> 这一节接在各场景共用的 [shepherd-scenario.md](shared/shepherd-scenario.zh.md) 之后，共用部分说过的内容不再重复。

# 场景 `inference`：端到端优化部署的模型

- Worker：`inference-worker`、`plugin-worker`、`experiment-worker`，以及 `kernel` 场景的 `kernel-worker`。
- 还能打开和下载 vLLM、SGLang 的文档和 `lmsys.org`。

本场景让请求指定的 workload 的一个指标达到请求的目标，并把成果交付到 `main`。只有端到端测量的结果算数，Kernel 单独测得更快、run 全部成功都只是线索。

`inference-worker` 的一次 run 下文称为端到端步骤，其中 `mode` 为 `round` 的称为端到端轮，以区别于你自己的一轮。必须遵守的内容标为“规则”并写明理由，程序会检查的约定标为“程序检查”。

## 请求

请求要说明：

- **workload**：模型、引擎、硬件、输入输出长度和并发，对应 `benchmarks/e2e_perf/e2e.yaml` 里的 id `<model>/<target>/<framework>/<workload>`。不在其中的 workload 要先由人加进去。
- **目标**：要提升的指标，可以是 benchmark 测量的任何指标，没有写时是 `tput_per_gpu`，以及请求写明的收益。
- **限制**：为了目标，其他指标最多可以变差多少，只在请求写了时才有。

workload 或目标缺失、不清楚时，先由人说明才能开始测量。

规则，因为范围、授权和指标之间的取舍归人决定：

- **可以改什么**：Kernel 和 AKLR 接口始终可以。部署参数和环境变量，只有请求写明了名称和取值才可以。引擎和 AITER 的源码不可以，只报告位置和预期收益。模型、精度、负载和并发固定不变。
- **限制只来自请求**：不要替用户设定，需要回答的取舍会在端到端轮里出现。请求只说“其他指标不能变差”而没有点名时，限制的是两个官方指标里的另一个，并让用户知道是这样理解的。官方指标是 benchmark 用来给 run 评级的 `tput_per_gpu` 和 `p90_full_response_intvty`。

最终验收要求模型在 `benchmarks/accuracy/accuracy.yaml` 里（程序检查）。不在时只有最终验收要等它，但要让人知道，到那时请求的分支上也要有它。

## 端到端步骤：`inference-worker`

一个 run 只有一个 target，`id` 固定是 `e2e`（程序检查），所以一个请求同时只有一个端到端步骤，否则两个会写同一个版本。它耗时长，占一整台机器。

请求至今保留的改动是累计版本，在分支 `shepherd/inference-<issue>` 上。只有程序向它提交，它不跟随 `main`。端到端步骤的结果在 `evidence/<run>/results/e2e.json`：保留或放弃了什么及原因，`gain`、`total_gain`、`noise` 和 `reason`。

target 的字段：

- `workload`、`concurrency`：请求的 workload id 和并发。
- `metric`：要提升的指标，用 benchmark 里的名称。默认 `tput_per_gpu`，也可以是 `p90_full_response_intvty`、`p90_ttft_ms`、`p90_tpot_ms` 或它测量的其他吞吐、交互性或延迟指标，全部列在 `measured.json` 的 `metrics` 里。
- `goal`：相对原始基线的收益，用小数，`0.1` 即 10%，延迟降低算收益。请求没有写时省略。
- `limits`：用户接受其他指标变差多少。`{"p90_ttft_ms": {"loss": 0.05, "said": "TTFT may rise by 5%"}}` 表示最多比原始基线差 5%，“不能变差”时 `loss` 是 0，也可以用 `value` 按该指标的单位给出最差的允许值。`said` 逐字引用 Issue 或评论，必须出自有写权限的人（程序检查）。每次派发都给出全部有效的限制，验收和交付时也一样。
- `mode`：`round`（默认）、`acceptance`（最终验收）或 `delivery`（交付的验收）。
- `settings`：这一轮要测试的设置，每项一个：`[{"arguments": {"mem-fraction-static": "0.9"}}]`。只用请求许可的名称和取值。
- `granted_by`：许可这些设置的评论的 id，Issue 本身许可时省略。有写权限的人必须在那里写出每个设置的名称和取值（程序检查），所以请用户许可时给出可以直接使用的回答 `/shepherd allow <name>=<value>`。
- `remove`：请求改过、现在要撤回的文件或目录的路径，例如之前保留的 Kernel。它们连同测量结果恢复为基线，不论代价如何，这一轮先测量这个差异。
- `simulate`：见“模拟”。

`settings` 和 `remove` 只用于端到端轮。`workload`、`concurrency` 和 `metric` 必须与第一个端到端轮相同（程序检查），因为不同负载下的收益不能相乘，其他负载或指标需要另开 Issue。

### 第一个端到端轮

它测量原始基线及其噪声，并录制 trace。基线包含 `main` 上所有符合条件的 Kernel。

- AKLR 不启用没有测量结果的 Kernel，workload 调用了这样的 Kernel 时这一轮以 `kernels without measurements` 失败。`kernel-worker` 的 target `{"id": "baseline", "measure": [...], "ranks": 8}` 可以先测它们，不带 `branch`，因为分支还不存在。它们是 `aklr/plugins/**/impls/**/*.json` 里 `kernel.sources` 不为空、`workloads` 都没有 `speedup` 的文件。
- workload 调用了、却没有任何文件包含的 Point，会得到不带 Kernel 的 schema。结果的 `schemas` 给出每个路径和它的 Point，这些文件只在请求的分支上。
- 结果里有两种情况要在报告里写明：`differs from the measured kernel` 的 Kernel 在测量之后又在 `main` 上被改过，基线里不启用它；有 `export_failure` 时没有加上任何 schema，需要它们的热点暂时无法处理。

### 之后的端到端轮

每个端到端轮自动纳入请求里所有已经结束、还没有被测试过的 Kernel run 的 Kernel，不需要列出，还在运行的留给之后的轮。

自上一轮以来 `plugin-worker` 提交的接口，先不带新 Kernel 单独测量。只有接口就让版本变差时，这一轮把它们全部从分支上移除，并放弃它们的 Kernel。结果的 `new interfaces` 一行说明变差了多少，但看不出是哪个接口造成的。被放弃的接口要等某一轮保留了它的新版本，它的 Kernel 才能启用。

保留什么由程序按固定规则判定，依据是目标、限制和官方指标：

- 违反限制的改动被放弃。
- **取舍**：改动改善了目标，却让某个官方指标变差，而没有限制说明这能否接受。它暂时被放弃，写在该轮的 `reason` 里，由用户决定。提问里写明收益、代价和可以直接使用的回答，例如 `/shepherd p90_full_response_intvty may be 3% worse than the baseline`。`limits` 里有了答案后，下一个端到端轮自动重新测试这个 Kernel，设置要在 `settings` 里重新列出，接口要重新派发 `plugin-worker`。用户拒绝时保持放弃。
- 其他指标不影响判定。结果里每次试验的 `also_worse` 列出其中明显变差的，要转告用户。

端到端轮结束后：

- `reason` 是程序按固定规则得出的下一步，`diagnose again` 表示连续两个端到端轮没有收益。
- 各个端到端轮可能在不同的机器上运行，所以收益取自 `gain` 和 `total_gain`。
- 测试的改动全部被放弃的一轮不录制新 trace，上一份诊断仍然属于当前版本。trace 没有取回或已经过期时，没有新 Kernel 的一轮会重新录制。
- AKLR 没有启用任何新 Kernel 的一轮什么也没有测量，不算没有收益的一轮。原因消除之前，同一热点的其他 Kernel 也会是同样的结果。
- `reason` 说 trace 录了两次仍不完整时，它的占比是错的，不能作为 Kernel 工作的依据。

## 诊断和热点

诊断由你自己在本会话里做，这样后面的轮也知道它的内容。方法和 `hotspots.json` 的格式在 `harness/skills/diagnose-inference/SKILL.md`，程序会读这个文件。

规则：端到端轮留下新 trace 后要重新诊断，因为旧诊断的占比属于另一个版本。在那之前，最新的一份诊断一直有效。

输入在 `/tmp/gh-aw/agent/evidence/<run>/traces/`：各 rank 的 trace 和说明录了什么的 `manifest.json`，不开 profiler 时的测量结果 `measured.json`，以及这次测量的引擎日志 `server.log`。部署 recipe 是 `benchmarks/e2e_perf/recipes/<family>/<hardware>/<engine>/serving.<model>.json`。工作区里已经为最新的 trace 装好了 TraceLens。

一份诊断是 `handoff/` 里的 `hotspots.json`、`diagnosis.md` 和 `tracelens.md`。最后一个是 TraceLens 的 `analysis/analysis.md`，去掉内嵌的图、主机名和工作区以外的路径。上一份诊断里已有的热点保留原来的 `id`，因为程序按 `id` 记录处理每个热点的 run。让 `diagnosis-checker` 复核时，只给它证据和结果的路径，不给你的推理，它的判断才独立。

这个 skill 不了解 AKLR。热点有没有适用于它的调用位置、shape 和 dtype 的 AKLR 接口，按 `harness/skills/add-aklr-plugin/SKILL.md` 第 1 步查，其中运行 workload 的部分不做。有接口时，热点的 Point 在该 op 的 `impls/` 下的文件里，或者在第一个端到端轮的 `schemas` 里。

规则（程序检查）：不遗漏热点。`evidence/hotspot_status.json` 的 `diagnosed` 是最新诊断的热点，`handled` 是其中已处理的：有 run 在处理它，或者它最近的 Kernel run 以 `success` 或 `unmet` 结束。只加了接口的 run 结束后，以及 Kernel run 以 `interrupted` 或 `failure` 结束后，热点仍是未处理的。你的每一轮里，每个未处理的热点要么在某个派发里，要么在 `handoff/deferred_hotspots.json` 里写明推迟的原因，不值得做的也一样。这个文件是由热点 `id` 和原因组成的对象：`{"allreduce-decode": "follows allreduce-prefill, which changes the same op"}`。它每次都重新写，因为热点等待的事情可能已经结束。只有本轮既不派发也不写新诊断、而且还有 run 在工作时可以不写，上一轮的原因继续有效。

同样的检查可以先自己运行，每个派发的 `targets` 各给一次：

```bash
python3 harness/automations/shepherd/scenarios/inference/hotspot_status.py check \
  --status /tmp/gh-aw/agent/evidence/hotspot_status.json --handoff handoff --targets '<targets>' ...
```

## 热点的工作

run 按派发的顺序得到 GPU。一个热点属于三种情况之一：

- **已有带 Kernel 的文件包含它的 Point**：派发 `kernel-worker`，以这个文件作为 `schema`。
- **只有不带 Kernel 的 schema 包含它的 Point**：派发 `kernel-worker`，以这个 schema 的路径作为 `schema`。第一个端到端轮导出的 schema 包含引擎捕获过的所有 batch 大小，`points` 里该有哪些要看诊断里的 shape。
- **AKLR 没有接口**：派发 `plugin-worker`。它成功后，报告列出的 schema 属于第二种情况，不需要先有端到端轮测量接口。

`kernel-worker` 的 target 和输入由 `harness/automations/shepherd/workflows/kernel-orchestrator.md` 的 “The plan” 和 “Dispatch” 两节定义，包括推理请求要给的输入 `branch`（`shepherd/inference-<issue>`）和 `workload`，以及每个 target 的 `hotspot` 和 `served`。上面的热点检查靠 `hotspot` 认出热点。

### `plugin-worker`

它为热点写 AKLR 接口。一个 run 可以有任意多个 `workload` 相同的 target，每个各有一个 Agent 和一台机器。run 结束才会叫醒你，所以分开派发的 target 更早有结果。target 的字段：

- `id`：`plugin-<hotspot id>`。
- `workload`、`concurrency`。
- `hotspot`：`hotspots.json` 里这个热点的对象，带上你的修正，必须有 `id` 和 `call_site`（程序检查）。
- `findings`：之前的尝试得出的结论，文本。接口 Agent 只能从这里知道它们，例如基线为什么不能运行、接口的实测开销，或者热点没有 `stack`、从 trace 看不出途经的函数。
- `language`：`flydsl`（默认）或 `triton`。

只有 workload 调用了接口、并且 AKLR 的 validation 能运行它的基线时，接口和它的 schema 才提交到分支，否则分支上没有可以开始 Kernel 工作的 schema，`reason` 说明原因。结果里还有：

- `results/files/<id>/agent_report.md`：Agent 对接口的说明。
- `results/files/<id>/calls.json`：AKLR 的 route 和 op 看到的调用和各自的结果。不在其中的函数没有被调用，`out_of_contract` 等原因说明调用为什么被拒绝。

run 失败而 target 的结果是 `success`，说明它的改动与分支上的另一个改动冲突，没能提交。再次派发时它从最新的版本开始。

规则：会改同一个 op 的 target 一个接一个派发，不放进同一个 run，否则后提交的会冲突。这指的是调用经过引擎的同一个函数或类（看 `call_site`），或者会扩展 AKLR 的同一个 op 的热点，例如 prefill 和 decode 的 all-reduce 都经过 `GroupCoordinator.all_reduce`。后一个在前一个提交的内容上扩展。

## 实验：`experiment-worker`

它在 GPU 机器上运行你设计的实验，用来确定 trace 和代码都确定不了的问题，或者在写 Kernel 或接口之前先试一个方向。它的版本是临时的：不进入请求的分支，数字不算收益，trace 不能作为累计版本的诊断依据。一个 run 里多个 target 的情况与 `plugin-worker` 相同。target 的字段：

- `id`：说明它问什么的 slug，实验变了就用新的。
- `workload`、`concurrency`。
- `question`：它要确定什么，每种结果各意味着什么。
- `arms`：要比较的版本，`[{"name": "as-is"}, {"name": "record", "patch": "...", "env": {"NAME": "value"}}]`。`patch` 是相对请求分支最新 commit 的 `git diff`，分支还不存在时相对 `main`。它只能改 AKLR，引擎和 aiter 在镜像里，要记录它们的函数可以从 AKLR 的 plugin 里包装。`remove` 与端到端轮的相同。
- `run`，对每个 arm 生效：
  - `measure`（默认）：测量第一个 arm 的指标，其他每个 arm 与它交替测量，各测 `repeats` 次（默认 1）。
  - `served`：workload 的哪些调用到了 AKLR，各自结果如何。
  - `profile`：录制 trace，只能有一个 arm，在证据的 `<run id>/traces/<id>/` 里。
  - `script`：在 GPU 上运行 `script` 给出的 Python 程序，它由补丁加入，不启动服务，也不运行 workload。

诊断代码和 `env` 里的诊断开关不需要许可。部署参数和打算保留的设置用端到端轮的 `settings` 测试，那里需要许可。

代码写进目录 `$EXPERIMENT_DIR` 的文件，之后在证据的 `results/files/<id>/<arm>/` 里，合计最多 50 MB，只写计数和汇总，不写 prompt。一次派发的全部输入合计最多 65,000 个字符。结果是 `unmet` 表示实验自己的改动没有运行起来，没有回答它的问题。

## 最终验收和结束

规则：最终验收只针对已经达到目标的版本，或者已经没有办法再改进的版本。后者指剩余所有热点的 `max_gain` 合计低于噪声或超出许可的范围，或者 `diagnose again` 之后重新诊断仍然没有方向。剩余热点的 `max_gain` 合计达不到目标时，要立即告知用户，其中值得做的继续做。

最终验收是 `mode` 为 `acceptance` 的端到端步骤，测试当时的累计版本，还在运行的 run 的 Kernel 不在其中。它在每个并发下测量原始基线和累计版本，在目标的并发下重复测量，并运行精度 benchmark。在目标的并发下，目标达成、没有违反限制、官方指标没有在缺少相应限制时变差、精度通过，请求就完成。其他并发不影响判定，`reason` 列出其中变差的，要转告用户。

没有通过时：

- 只是收益不够，而且还有方向：请求继续。下一个端到端轮从验收测得的收益开始，并重新录制 trace，没有新 Kernel 也一样。
- 影响判定的指标变差，或者精度没有通过：原因是保留的某项改动，或者几个小损失的累加。用 `remove` 撤回之后可以再次验收，最后剩下的取舍由用户决定。
- 没有方向了：请求结束。说明 `/shepherd deliver` 可以交付已有的成果，并报告最佳版本的收益、离目标的差距、现在限制 workload 的因素，以及哪些许可会有帮助。

没有任何端到端轮保留过改动时，没有可以验收的版本，报告诊断。带有保留的设置的版本，精度是 `unknown`，因为精度 benchmark 不能测试设置，再验收一次或交付时也一样，怎样继续由人根据实测收益决定。

## 交付

交付是把请求的成果放进 `main`。通过了最终验收的请求不需要有人提出，在读到验收结果的那一轮交付。`/shepherd deliver` 可以随时要求交付，目标达成之前也可以，之后请求继续。有端到端步骤在运行时，交付排在它之后。没有任何端到端轮保留过改动时没有可以交付的内容，如实说明。

每个请求有一个草稿 PR，在分支 `shepherd/deliver-<issue>` 上，内容是最新的 `main` 加上 `shepherd/inference-<issue>` 的改动：

- 不含 `measured/`（程序检查），因为 `main` 里的测量结果来自它自己的 CI。
- 只改 `aklr/plugins/` 和 `tests/plugins/` 下的文件，每次最多 10 MB，超出时说明情况，交给人处理。
- 分支最初是 `main` 上的一个 commit。之后的交付更新它，用 merge 而不是 rebase 纳入最新的 `main`，调用工具时 `main` 必须是最新的。
- 冲突由你解决，两边的内容都保留，因为 `main` 期间可能改过同一个 op 或 Kernel。

交付的验收是 `mode` 为 `delivery` 的端到端步骤，带上请求的 `workload`、`concurrency`、`metric`、`goal` 和 `limits`。它测试开始时分支上的内容，所以要排在推送分支的输出之后：把那个输出的 `output_id` 填进它的 `depends-on`。如果最终验收正是针对这份代码和这些限制通过的，它的结果继续有效，不使用 GPU。否则它把分支与它所基于的 `main` 对比测量，要求收益超过噪声、其他指标满足最终验收的要求、精度通过，但不要求达到目标。

通过后由这个 run 把 PR 标为可审查，你不要自己标。没有通过时 PR 保持草稿并写明原因。

PR 是写给不了解这个请求的审查者看的。除了改动、实测收益和所对比的 `main`、离目标的差距和精度，还要写明请求分支的 `measured/settings.json` 里的部署设置，因为交付的文件不带它们。结果出来后用 `update_pull_request` 补上。

## 以往的经验

以下是以往请求的经验，不是规则。

决定过这类请求成败的问题：

- 手里的方向加起来够不够达到目标？不够时，trace 里还有哪些时间没有人解释过，例如等待、通信、host、Kernel 之间的空隙、各 rank 负载不均？
- 每个方向预期的端到端收益，来自 step 里多大的占比和多大的加速比？占比是在当前版本上测的吗？
- 在实测负载里，AKLR 在哪些大小上启用了新 Kernel，有多少调用绕过了它？`run` 为 `served` 的实验能回答。
- Kernel 单独测更快而模型没有更快时，两边运行的内容相同吗？可以比较 Point 和各自出现的频率，输入的数值而不只是 shape（哪些 expert 或 token，分布是否均匀），batch 大小随时间的变化，cache 的状态，GPU 上同时运行的内容，以及两次测量各自的基线。
- `max_gain` 依据的极限对不对？其他最好的实现能达到多少？

除了 `diagnose-stops` 列出的，这些迹象也说明该改的是自动化：

- 不止一个 Kernel 的单独加速比与该轮的收益不一致，而且偏差方向相同。
- `aklr validate` 或 Kernel 任务测量的输入，在 workload 里并不存在。

其他：

- `hypothesis` 所说的时间可能并不存在，用实验确认通常比写一个 Kernel 便宜。
- `max_gain` 最大的热点可以同时有几个 target，各用不同的 `backend`。
- 接口在启用 Kernel 之前应当没有开销。端到端轮放弃的接口，多半是 route 在做决定之前做了太多事。
- 交付的验收没有通过，见过的原因有：`main` 改过同一个 Kernel 或 op，冲突解决错了，或者 `main` 现在自己也有了这份收益。

## 模拟

只在请求要求时使用。它全程不使用 GPU，数字不说明 AKLR 的任何情况，也不交付任何内容。端到端步骤的 `simulate` 是一个对象，给出该轮每个虚构 Kernel 的收益，`null` 表示 AKLR 没有启用它：`{"a": 0.06, "b": -0.05}`。第一个端到端轮和验收时是 `{}`。请求按它给出的数字进行，由 `reason` 决定下一步，没有要补全的基线、要诊断的 trace 和要派发的热点。
