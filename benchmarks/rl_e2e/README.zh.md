# RL CI 指南

[English](README.md)

AKLR 在 Miles 上的 RL CI（AMD Instinct MI355X）：涉及 RL 路径的 PR 要过哪些检查、单台 8 卡节点上的天级两段式运行、以及手动触发的长跑收敛认证。被测对象是 Qwen3.5-35B-A3B 的 Miles Fully-Async 4+4（4 个 TP1 SGLang rollout 引擎 + 4 张训练卡），对比 AKLR 关与开。

推理侧的精度检查看不到 RL 运行会坏在哪里：权重热更新后派生缓存过期、routing replay 不再记录专家、KL 随步数漂移。这里的检查针对这些。

| 层级 | Workflow、job | 触发 | GPU | 检查内容 |
| --- | --- | --- | --- | --- |
| 每个 commit | `AKLR-CI` 的 `code-lint`（步骤 `miles-cpu-compat`） | 每个 PR 与 push | 无 | Miles 漂移测试中 CPU runner 能跑的部分（1.1 节） |
| RL PR | `AKLR-CI`：`aiter-test`、`sglang-test`、`rl-bench-contract`、`rl-mechanism-gate` | 非 draft 的 PR 同时带 `ci:rl` 与 `ci:gpu` | 测试 job 自己的 pod；diff 命中门禁时再加一个短 pod | 改动 kernel 的逐 bit 可重复、改动工作点提速超过 5%、按改动文件触发 G1 / G2 / `moe_routing_check.py` |
| 天级 | `AKLR-rl-daily-ci` | 定时（没有变更就跳过），或手动复测某个 commit | 一台 8 卡 SaFE 节点，约 105–110 分钟 | rollout sweep，然后 25 步关 / 开成对运行，含机制校验与末步 Eval |
| 按需 | `AKLR-rl-convergence-ci` | 手动，发版前 | 一台 8 卡 SaFE 节点，50 步约 90 分钟 | L4：长跑按 P1–P5 对照黄金基线判定 |

没有 `ci:rl` 的 PR 走的 `AKLR-CI` 与以前完全一样。它如果改坏了 RL 共用的算子，天级运行会变红，工单会给出自上次全绿以来各 commit 的嫌疑排序。

**没有任何检查要求整模型两次前向的 log-prob 逐 bit 一致。** SGLang 自己的 Qwen3.5-35B-A3B BF16 前向不可重复：同一个 AKLR 关的 server 对同一提示词打分两次，每 token 相差约 0.08 nat，约 75% 的（token，层）单元路由到相同专家。这样的检查会让镜像自己不过。逐 bit 可重复只在单个 kernel 上要求（`aklr validate --check-repeat`）；G1、G2 把 AKLR 开的 server 与“两个 AKLR 关的 server 之间的差异”比较；天级成对运行按红线和窗口均值的容差判定。

## 1. Pull Request

### 1.1 每个 commit：Miles 漂移测试

`tests/plugins/sglang/test_miles_compat.py` 检查 AKLR 的 route 所挂接的 sglang-miles 函数签名是否仍与审计时一致。这些测试要读 sglang-miles 本身，CPU runner 上没有它：`code-lint` 每个 commit 都跑，但除了构成这些检查的基础断言外都会被跳过。完整的漂移测试在每个 RL pod（`rl-mechanism-gate`、天级运行、长跑）开头、用卡之前在 Miles 镜像里跑；有测试被跳过就判 pod 失败——说明 AKLR 不认这个镜像的 sglang 是 Miles 构建。

### 1.2 `ci:rl` 加 `ci:gpu`

给非 draft 的 PR 同时贴两个标签（`ci:gpu-direct` 等同 `ci:gpu`）。`code-lint` 会按相对 validation base 的 diff 规划 RL 检查，并把规划写进 job summary：

| 检查 | 何时运行 | 内容 |
| --- | --- | --- |
| `aklr validate --check-repeat` | 总是（PR 的 validation 一定有 base） | 在 `aiter-test` 与 `sglang-test` 里，改动涉及的每个 kernel 在每个 trial 的输入上再跑两次，输出有一 bit 不同就把该 workload 降级。没有 base 的全量 validation 不加这项 |
| `rl-bench-contract`（CPU） | 改动有需要 bench 的 schema | [`gates/verify_bench_contract.py`](gates/verify_bench_contract.py) 读两个 job 的 validation 报告：改动新增或修改的每个工作点都被计时、通过、未降级，且提速严格大于 5%，不论它的记录按哪个阈值准入 |
| G1，[`gates/gate_g1_weight_reload.py`](gates/gate_g1_weight_reload.py) | diff 触及 `aklr/plugins/sglang/weight_epoch.py`、`hook.py`、`__init__.py`、持有权重派生副本的包，或提到 weight-epoch API 的代码 | 带在途请求，沿 Miles 的路径做 4 次整 checkpoint 更新；打分随扰动权重变化并能回到原值 |
| G2，[`gates/gate_g2_routing_replay.py`](gates/gate_g2_routing_replay.py)，以及 [`gates/moe_routing_check.py`](gates/moe_routing_check.py) | diff 触及 aiter provider 的 `fused_moe*/` 或 `topk/`、sglang 的 MoE route，或 BF16 fused_moe schema | 三个 server 上按训练侧的读法检查 routing replay 的行；对每个改动的 BF16 fused_moe kernel 跑均匀采样覆盖不到的路由（全部 token 落在同一专家、Zipf、padding id） |

G1、G2 起 server 时用的是该 commit 已提交的 schema。PR 新增的 kernel 还没有实测值，AKLR 开的 server 不会服务它：这两个门禁检查的是它周围的机制（weight epoch、routing replay），kernel 本身由 `moe_routing_check.py` 和 validation 的重复性检查直接覆盖。把 PR 自己的 validation 产出（`--measured-dir`）喂给门禁，目前还没有接进 CI。

规则及其依据的 AKLR 代码见 [`gates/run_pr_rl_gates.py`](gates/run_pr_rl_gates.py) 的 `PATH_RULES` 与 `CONTENT_RULES`。G1、G2 与路由检查共用一个 pod（`rl-mechanism-gate`），在 Miles 镜像里用 4 层缩层模型跑，固定走 SaFE。RL job 失败时，必过检查 `coverage-report` 也失败。各门禁详见 [`gates/README.md`](gates/README.md)。

## 2. 天级运行

[rl-daily-ci.yaml](../../.github/workflows/rl-daily-ci.yaml)（workflow 名 `AKLR-rl-daily-ci`）：

| 阶段 | 内容 |
| --- | --- |
| A，sweep | [`runners/rollout_sweep_abba.py`](runners/rollout_sweep_abba.py)：8 张卡每张卡上起一对（关、开）全新的 TP1 server，卡自身的快慢被抵消。decode batch 32 / 16 / 8 / 4 / 1 与 prefill 4K / 8K，对照 A/A 标定（[`recipes/sweep_mde_calibration.yaml`](recipes/sweep_mde_calibration.yaml)）判定：每个点是 `GAIN_CONFIRMED`、`REGRESSION` 或 `INCONCLUSIVE`，出现 `REGRESSION` 运行即变红 |
| B，成对运行 | 同一节点上每臂 25 步，先关后开。**性能**：冷启动积压之后的连续约 20 步，运行中不做 Eval。**机制**（读成对运行自己的日志）：计时的 AKLR 开臂按 op 级追踪（`AKLR_TRACE=op`），必须服务配方登记的算子；每个 scheduler 的 weight epoch 在首次同步和每一步各加一；Miles 的 `--check-weight-update-equal` 没有发现不等的张量；routing replay 守卫成立（没有 hook `select_experts`，没有接管整块 MoE block）。**收敛**：每臂最后一步之后跑 MATH-500（100 题，贪心）并逐题对比，另比较最后 10 步的 reward 与 KL loss 均值，都带容差 |

汇总里只有一个判定：`PASS`、`FAIL`、`INVALID_NO_TARGET_SERVED`（AKLR 开臂没有服务任何登记的算子，不发布收益）或 `INCOMPLETE`。一个 group 的 run key 是 AKLR commit、GPU 后端、Miles 镜像 digest、AITER 模式与 commit、配方、权重 revision、训练集 digest 与 seed 的摘要。定时运行发现 run key 与已发布的完整结果相同就跳过，不占 GPU。

### 2.1 手动触发

打开 [AKLR-rl-daily-ci workflow](https://github.com/AMD-AGI/AKLR/actions/workflows/rl-daily-ci.yaml) 点 **Run workflow**。只有 `main` 上 [`allowlist.yaml`](../allowlist.yaml) 里的 reviewer 能手动触发，且只能从 `main` 触发。手动运行是对某个 commit 的复测，永不发布。

| 入参 | 默认 | 含义 |
| --- | --- | --- |
| `ref` | 空：本次运行的 commit | 要测的 AKLR commit（SHA、分支或 tag）。bench 用 `main` 的 |
| `stages` | `sweep,e2e` | `sweep,e2e,evidence` 另加一段全量追踪的 AKLR 开短跑和一个 Kineto 窗口：看板的表 B |
| `enable_kineto` | 不勾 | 加上 evidence 阶段，同上 |
| `eval_before_train` | 不勾 | 每臂训练前也 Eval 一次（排障用；每臂约 1.5 分钟，第 1 步会延后） |
| `measured_dir` | 空 | 被测 commit 的一次 validation 产出目录（共享盘上，含 `report.json` 与 `schemas/`）：kernel 还没有实测值的 commit，AKLR 开臂从它的 schema 服务（`AKLR_MEASURED_DIR`）。`report.json` 的 `head_sha` 必须就是被测 commit |
| `pruned_smoke_models` | 空 | 要做 2 步冒烟的缩层配方（[`recipes/pruned_models/`](recipes/pruned_models/) 下的文件名，逗号分隔）；只有 `status: ready` 的配方会跑 |

### 2.2 运行变红

判定不是 `PASS` 时，[`triage.py`](triage.py) 的工单会写进 job summary：什么失败了、自上次全绿以来各 commit 按“改动路径与失败的吻合程度”排序、以及复测某个 commit 的命令：

```bash
gh workflow run rl-daily-ci.yaml --repo AMD-AGI/AKLR --ref main -f ref=<commit> -f stages=sweep,e2e,evidence
```

修复里的 kernel 还没有实测值时，在节点上手动复测：`run_track_b.py run --measured-dir <它的 validation 产出的 schemas>`（即 AKLR 原生的 `AKLR_MEASURED_DIR`），这种运行永不发布。要立即停掉某个算子，用 `AKLR_DISABLE=<contract id>`。

### 2.3 发布

只有 `main` 上的定时运行会发布，红的运行按红的发布（不会推进“上次全绿”的 commit）。`publish` job 在 `rl-e2e-bot` environment 里运行，通过 [`commit_site_data.sh`](../../.github/scripts/commit_site_data.sh) 写 site-data 的 `rl/`；随后 [site.yaml](../../.github/workflows/site.yaml) 部署站点。`rl/` 就是结果根目录（`rl_e2e/latest.json`、`rl_e2e/daily/`、`gates/`、`sweeps/`、`runs/`、`convergence/`），外加看板页面（[`site/index.html`](site/index.html)）、数据（`data.js`）与 `section.json`。发布内容不带任何产生它的位置信息：运行自己的目录、共享存储与节点本地路径、IP 地址都会被替换（[`report.py`](report.py)）。

## 3. 长跑（L4）

[rl-convergence-ci.yaml](../../.github/workflows/rl-convergence-ci.yaml)（workflow 名 `AKLR-rl-convergence-ci`）只能由 allowlist 里的 reviewer 从 `main` 手动触发：发版前，或改精度、改 MoE 核心之前。

| 入参 | 默认 | 含义 |
| --- | --- | --- |
| `ref` | 空：本次运行的 commit | 要跑的 commit |
| `arm` | `on` | `off`：黄金基线，会加入所属分组。`on`：候选，对照分组判定 |
| `steps` | `50` | `50` 或 `100` |
| `seed` | `1234` | 训练 seed；一个分组的三条基线分别用 1234、2345、3456 |
| `eval_set` | `fixed_eval_math500_v2` | 固定 Eval 的清单（[`recipes/eval_sets/`](recipes/eval_sets/)）；训练前和每 25 步各评一次 |
| `recheck_of` | 空 | 本次复跑所对应的、已发布的 `NEEDS_RECHECK` 运行的 run id（复跑要换 seed）：第二次仍是临界结果即判失败 |
| `publish` | 勾选 | 发布到 site-data 的 `rl/convergence/`；只有 `main` 上的 commit 才发布 |

状态有 `PASS`、`BASELINE_CALIBRATING`（分组里基线不足三条）、`NEEDS_RECHECK`、`FAIL`；P1–P5 的规则写在 [`convergence_verdict.py`](convergence_verdict.py) 的文件头。一个分组对应同一个模型、镜像、AITER、步数、Eval 集与数据顺序。

## 4. 命令行

CPU 上在 `benchmarks/` 下（与 workflow 一致）：`python3 -m rl_e2e {plan,run,report,verdict,eval-sets,triage,prune,pr-gates,bench-contract} [args]`，各命令的 `--help` 说明入参。GPU 节点上按路径直接启动模块：在 Miles 镜像里以 root 运行，AKLR 与 `stack.json` 的 AITER 放在 `PYTHONPATH` 上，不向镜像里安装任何东西；workflow 的 pod 在运行前 source [`runners/pod_setup.sh`](runners/pod_setup.sh)。常用命令与目录说明见 [README.md](README.md) 第 4 节。

## 5. 仓库设置

1. **标签**：新建 `ci:rl`。

2. **变量**（**Settings → Secrets and variables → Actions → Variables**）：

| 仓库变量 | 是否必填 | 值与用途 |
| --- | --- | --- |
| `AKLR_RL_SHARED_DIR` | 必填 | `/shared_nfs` 下 RL 目录的绝对路径（第 4 项），每个 RL pod 只读挂载 |
| `AKLR_SHARED_HF_HUB_DIR` | 必填（天级与长跑） | `/shared_nfs` 下的 HF hub 缓存，与 e2e perf 共用：需包含配方钉住 revision 的 `Qwen/Qwen3.5-35B-A3B` |
| `AKLR_RL_DAILY_SCHEDULE_ENABLED` | 启用定时运行时 | 字符串 `true` |
| `AKLR_RL_DAILY_SCHEDULE_CRON` | 可选 | 五段式 cron（UTC）。不设为每天 16:17 UTC |
| `AKLR_RL_E2E_BOT_LOGIN` | 发布时 | 作为提交者的 bot login（`<app name>[bot]`）；不设则不发布、不重渲染 |
| `AKLR_RL_E2E_DISPLAY_ENABLED` | 隐藏 RL 栏目时 | 设为 `false`（不分大小写）则站点不显示该栏目；结果仍留在 `site-data` |
| `AKLR_RL_GATE_GPUS` | 可选 | CI 工作区允许整机切片时设为 `2`：`rl-mechanism-gate` 与缩层冒烟只申请 2 张卡。不设则申请整机 |
| `AKLR_MILES_CPU_RUNNER` | 可选 | 一台缓存了 Miles 镜像的自托管 CPU runner 的标签：设了之后 `miles-cpu-compat` 每个 commit 在镜像里完整跑 17 项漂移测试。不设则这个 job 跳过，完整测试只在 RL pod 里跑 |

3. **发布**：新建 environment `rl-e2e-bot`（deployment branches 只允许 `main`），放入一个对本仓库有 `contents: write` 权限的 GitHub App 的 secrets `AKLR_RL_E2E_BOT_APP_ID` 与 `AKLR_RL_E2E_BOT_PRIVATE_KEY`。把这个 App 加进保护 `site-data` 的 ruleset 的 bypass 名单，与其他 benchmark 的 bot 一样。

4. **共享 RL 目录**（`AKLR_RL_SHARED_DIR`，对 pod 只读）：

```text
datasets/dapo-math-17k/dapo-math-17k.jsonl    训练提示词；rl_e2e.yaml 里记着它的 sha256
datasets/eval/math500_100.jsonl               python3 -m rl_e2e eval-sets build --manifest rl_e2e/recipes/eval_sets/fixed_eval_math500_v2.json
                                                --math500 <MATH-500 test.jsonl> --out datasets/eval
datasets/eval/aime-2024.jsonl                 只在 L4 选 eval_set fixed_eval_v1 时需要：
                                              python3 -m rl_e2e eval-sets build --manifest rl_e2e/recipes/eval_sets/fixed_eval_v1.json
                                                --math500 <MATH-500 test.jsonl> --aime <aime-2024.jsonl> --out datasets/eval
                                              验收：python3 -m rl_e2e eval-sets check --manifest <同一份清单> --dir datasets/eval
pruned/Qwen3.5-35B-A3B-4layer/                python3 -m rl_e2e prune build --recipe rl_e2e/recipes/pruned_models/qwen35_35b_a3b_4layer.yaml
                                                --source <完整 checkpoint> --out pruned/Qwen3.5-35B-A3B-4layer
stack/<stack.json 的 aiter>/site/             可选：为 Miles 镜像装好的该版本 AITER（pip install --target，然后 touch site/.ok）
stack/<stack.json 的 aiter>/aiter_jit/          及其已编译模块。没有的话每个作业自己安装，模块在首次调用时编译，头几个 server 启动更慢
```

5. **Miles 镜像**钉在 [`recipes/rl_e2e.yaml`](recipes/rl_e2e.yaml) 的 `image`，不放在 `stack.json`：改 `stack.json` 会让所有 kernel 重测。CI 工作区要能拉到这个镜像。

## 6. 测试

```bash
python3 -m pytest -q tests/benchmarks/rl_e2e tests/benchmarks/test_rl_e2e.py
```

只用 CPU。`tests/benchmarks/rl_e2e/fakes/` 里是 SGLang 的替身（按 rollout 引擎的耗时睡眠的 server）与 Miles runner 的替身，整条天级作业、长跑与发布都能在没有 GPU 的情况下端到端跑通。
