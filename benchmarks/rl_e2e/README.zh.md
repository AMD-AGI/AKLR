# RL CI

[English](README.md)

检查 Miles 上的 RL 运行（AMD Instinct MI355X）会坏、而推理侧检查看不到的地方：权重热更新后派生缓存过期、routing replay 不再记录专家、KL 随步数漂移。被测模型是 Qwen3.5-35B-A3B，Miles Fully-Async 4+4（4 个 TP1 SGLang rollout 引擎，4 张训练卡），AKLR 关与开对比。

| 层级 | 在哪里 | 触发 | GPU |
| --- | --- | --- | --- |
| PR | `AKLR-CI` | 非 draft，同时带 `ci:rl` 与 `ci:gpu` | 测试 job 自己的 pod；diff 命中门禁时再加一个短 pod |
| 天级 | `AKLR-rl-daily-ci` | 定时，或手动复测一个 commit | 一台 8 卡 SaFE 节点，约 110 分钟 |
| 长跑（L4） | `AKLR-rl-convergence-ci` | 手动：发版前，或改精度、改 MoE 核心之前 | 一台 8 卡 SaFE 节点，50 步约 90 分钟 |

没有任何检查要求整模型两次前向的 log-prob 逐 bit 一致：SGLang 自己的 BF16 前向就不可重复（同一个 AKLR 关的 server 前后两次，每 token 相差约 0.08 nat）。逐 bit 可重复按单个 kernel 检查；G1、G2 以两个 AKLR 关的 server 之间的差异为准绳。

## 1. PR

`code-lint` 按标签和 diff 规划检查，并写进 job summary。任何一项失败，必过检查 `coverage-report` 就失败。

| 检查 | 何时运行 | 内容 |
| --- | --- | --- |
| `aklr validate --check-repeat` | 总是 | 改动的每个 kernel 重复运行，输出逐 bit 相同 |
| [`verify_bench_contract.py`](gates/verify_bench_contract.py) | 改动有需要 bench 的 schema | 新增或修改的每个工作点都已计时、通过、未降级，且快 5% 以上 |
| G1，[`gate_g1_weight_reload.py`](gates/gate_g1_weight_reload.py) | diff 触及 weight epoch、sglang hook，或持有权重派生副本的包 | 带在途请求，沿 Miles 的更新路径热更新权重：得分随扰动变化，恢复权重后得分复原 |
| G2，[`gate_g2_routing_replay.py`](gates/gate_g2_routing_replay.py) 与 [`moe_routing_check.py`](gates/moe_routing_check.py) | diff 触及 fused MoE、它的路由，或 BF16 fused_moe schema | 回放的专家就是实际运行的专家；改动的 kernel 在极端路由下结果正确 |

选择规则是 [`run_pr_rl_gates.py`](gates/run_pr_rl_gates.py) 里的 `PATH_RULES` 与 `CONTENT_RULES`。门禁用 4 层缩层模型。PR 新增的 kernel 还没有实测值，门禁的 server 不会服务它：由 `moe_routing_check.py` 和重复性检查直接运行它。

每个 pod 先在 Miles 镜像里跑一遍 Miles 漂移测试（`tests/plugins/sglang/test_miles_compat.py`）。有 runner 缓存了该镜像时，`miles-cpu-compat` 对每个 commit 都跑。

## 2. 天级运行

1. **Sweep**（[`rollout_sweep_abba.py`](runners/rollout_sweep_abba.py)）：每张卡上起一对（关、开）全新的 server，卡自身的快慢被抵消。每个 decode、prefill 工作点对照 A/A 标定判为 `GAIN_CONFIRMED`、`REGRESSION` 或 `INCONCLUSIVE`（[`sweep_verdict.py`](gates/sweep_verdict.py)）；出现 `REGRESSION` 即失败。
2. **成对运行**（[`g3_verdict.py`](gates/g3_verdict.py)）：先关后开，各 25 步。比较稳态步的速度与显存；用日志检查 RL 机制（weight epoch、Miles 的权重更新校验、routing replay 守卫）；指标不得越过红线；最后一步之后跑 MATH-500（100 题，贪心）。

判定为 `PASS`、`FAIL`、`INCOMPLETE`，或 `INVALID_NO_TARGET_SERVED`（AKLR 开臂没有服务配方登记的任何算子）。run key（commit、镜像、AITER、配方、权重、数据、seed）与已发布的相同时，定时运行直接跳过。

判定不是 `PASS` 时，job summary 里有一张工单（[`triage.py`](triage.py)）：自上次全绿以来的 commit 按与失败的吻合程度排序，并给出复测命令。要立即停掉某个算子，用 `AKLR_DISABLE=<contract id>`。

**手动运行**：`main` 上 [`allowlist.yaml`](../allowlist.yaml) 里的 reviewer 从 `main` 启动[该 workflow](https://github.com/AMD-AGI/AKLR/actions/workflows/rl-daily-ci.yaml)。它测 `ref` 指定的 commit，不发布。kernel 还没有实测值的 commit，用 `measured_dir` 指向它在共享盘上的 validation 产出（`report.json` 与 `schemas/`），AKLR 开臂从那里取 schema。其余入参见表单说明。

**发布**：`main` 上的定时运行写入 site-data 的 `rl/`，红的按红的发布。路径、地址和节点编号先去掉（[`report.py`](report.py) 的 `SANITIZE`）。

## 3. 长跑

单臂 50 或 100 步，训练前和每 25 步跑一次固定 Eval，按 [`convergence_verdict.py`](convergence_verdict.py) 里的规则 P1–P5 对照同组的黄金基线判定。同组指模型、镜像、AITER、步数、Eval 集和数据顺序都相同的 AKLR 关运行。

1. 先跑基线：`arm=off`，seed 用 1234、2345、3456。不足三条时，候选的状态是 `BASELINE_CALIBRATING`。
2. 再跑候选：`arm=on`。
3. 状态是 `NEEDS_RECHECK` 时，换一个 seed 再跑一次，`recheck_of` 填第一次运行的 id。第二次仍是临界结果即失败。

只有 `main` 上的 commit 才发布。

## 4. 命令

CPU 上在 `benchmarks/` 下运行：`python3 -m rl_e2e {plan,report,verdict,eval-sets,prune} --help`。GPU 节点上在 Miles 镜像里按路径启动脚本；[`pod_setup.sh`](runners/pod_setup.sh) 准备节点，完整命令见各 workflow。

```bash
# 一个 diff 会选中哪些门禁；不运行任何东西
python3 benchmarks/rl_e2e/gates/run_pr_rl_gates.py plan --base origin/main --aklr-root . \
  --labels '["ci:rl", "ci:gpu"]' --out rl-gates-plan.json

# 测试，只用 CPU
python3 -m pytest -q tests/benchmarks/rl_e2e tests/benchmarks/test_rl_e2e.py
```

Miles 镜像钉在 [`recipes/rl_e2e.yaml`](recipes/rl_e2e.yaml)，不放在 `stack.json`：改 `stack.json` 会让所有 kernel 重测。换镜像、驱动或卡型号之后，两臂都关掉 AKLR，重新标定 sweep：

```bash
python3 benchmarks/rl_e2e/runners/rollout_sweep_abba.py --model-path <checkpoint> --work-dir <临时目录> --out aa_raw.json \
  --arm off_a:off --arm off_b:off --compare aa:off_a:off_b --rounds 8
python3 benchmarks/rl_e2e/gates/sweep_verdict.py calibrate --raw aa_raw.json --out benchmarks/rl_e2e/recipes/sweep_mde_calibration.yaml
```

## 5. 仓库设置

1. 标签 `ci:rl`。
2. 仓库变量：

| 变量 | 是否必填 | 值 |
| --- | --- | --- |
| `AKLR_RL_SHARED_DIR` | 必填 | `/shared_nfs` 下的 RL 目录（第 4 项），只读挂载 |
| `AKLR_SHARED_HF_HUB_DIR` | 必填 | `/shared_nfs` 下的 HF hub 缓存，含配方钉住 revision 的 checkpoint |
| `AKLR_RL_DAILY_SCHEDULE_ENABLED` | 定时运行时 | `true` |
| `AKLR_RL_DAILY_SCHEDULE_CRON` | 可选 | 五段式 cron，UTC；不设为每天 16:17 |
| `AKLR_RL_E2E_BOT_LOGIN` | 发布时 | bot 的 login，`<app name>[bot]` |
| `AKLR_RL_E2E_DISPLAY_ENABLED` | 可选 | `false` 隐藏站点的 RL 栏目 |
| `AKLR_RL_GATE_GPUS` | 可选 | CI 工作区允许切片时设为 `2`：门禁与缩层冒烟只申请 2 张卡 |
| `AKLR_MILES_CPU_RUNNER` | 可选 | 缓存了 Miles 镜像的自托管 CPU runner 的标签 |

3. environment `rl-e2e-bot`，只允许从 `main` 部署，secrets 为 `AKLR_RL_E2E_BOT_APP_ID` 与 `AKLR_RL_E2E_BOT_PRIVATE_KEY`，对应一个有 `contents: write` 权限的 GitHub App。该 App 要能绕过保护 `site-data` 的 ruleset。
4. 共享 RL 目录：

```text
datasets/dapo-math-17k/dapo-math-17k.jsonl    训练提示词；sha256 记在 rl_e2e.yaml
datasets/eval/                                Eval 集，构建一次（见下）
pruned/Qwen3.5-35B-A3B-4layer/                门禁用的模型，构建一次（见下）
stack/<stack.json 的 aiter>/{site,aiter_jit}/ 可选：为 Miles 镜像装好的该版本 AITER（pip install --target，然后
                                              touch site/.ok）及其已编译模块。没有的话每个作业自己安装
```

```bash
python3 -m rl_e2e eval-sets build --manifest rl_e2e/recipes/eval_sets/fixed_eval_math500_v2.json \
  --math500 <MATH-500 test.jsonl> --out <共享目录>/datasets/eval
# 只在长跑的 eval_set 选 fixed_eval_v1 时需要
python3 -m rl_e2e eval-sets build --manifest rl_e2e/recipes/eval_sets/fixed_eval_v1.json \
  --math500 <MATH-500 test.jsonl> --aime <aime-2024.jsonl> --out <共享目录>/datasets/eval
python3 -m rl_e2e prune build --recipe rl_e2e/recipes/pruned_models/qwen35_35b_a3b_4layer.yaml \
  --source <完整 checkpoint> --out <共享目录>/pruned/Qwen3.5-35B-A3B-4layer
```
