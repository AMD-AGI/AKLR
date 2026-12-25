# RL CI

[English](README.md)

检查 Miles 上的 RL 运行（AMD Instinct MI355X）会坏、而推理侧检查看不到的地方：权重热更新后派生缓存过期、routing replay 不再记录专家、KL 随步数漂移。被测模型是 Qwen3.5-35B-A3B，Miles Fully-Async 4+4（4 个 TP1 SGLang rollout 引擎，4 张训练卡），AKLR 关与开对比。

| 层级 | 在哪里 | 触发 | GPU |
| --- | --- | --- | --- |
| PR | `AKLR-CI` | 非 draft，同时带 `ci:rl` 与 `ci:gpu` | 测试 job 自己的 pod；diff 命中门禁时再加一个短 pod |
| 天级 | `AKLR-rl-daily-ci` | 定时，或手动复测一个 commit | 一台 8 卡 SaFE 节点，约 110 分钟 |

没有任何检查要求整模型两次前向的 log-prob 逐 bit 一致：SGLang 自己的 BF16 前向就不可重复（同一个 AKLR 关的 server 前后两次，每 token 相差约 0.08 nat）。逐 bit 可重复按单个 kernel 检查；权重热更新与 routing replay 两个门禁要求 AKLR 开与关的 server 之间的差异，不超过两个 AKLR 关的 server 之间的差异。

## 1. PR

`code-lint` 按标签和 diff 规划检查，把选中了什么、为什么写进 job summary。任何一项失败，必过检查 `coverage-report` 就失败。

| 检查 | 何时运行 | 内容 |
| --- | --- | --- |
| `aklr validate --check-repeat` | 改动有需要 bench 的 schema | aiter、sglang 插件中改动的每个 kernel 重复运行，输出逐 bit 相同 |
| [`verify_bench_contract.py`](gates/verify_bench_contract.py) | 同上 | 其中新增或修改的每个工作点都已计时、通过、未降级，且快 5% 以上 |
| 权重热更新，[`gate_weight_reload.py`](gates/gate_weight_reload.py) | diff 触及 weight epoch、sglang hook，或持有权重派生副本的包 | 带在途请求，沿 Miles 的更新路径热更新权重：得分随扰动变化，恢复权重后得分复原 |
| Routing replay，[`gate_routing_replay.py`](gates/gate_routing_replay.py) 与 [`moe_routing_check.py`](gates/moe_routing_check.py) | diff 触及 fused MoE、它的路由，或 BF16 fused_moe schema | 回放的专家就是实际运行的专家；改动的 kernel 在极端路由下结果正确 |

选择规则是 [`run_pr_rl_gates.py`](gates/run_pr_rl_gates.py) 里的 `PATHS` 与 `TEXTS`。门禁在两张卡上运行全尺寸 Qwen3.5-35B-A3B。PR 新增的 kernel 还没有实测值，门禁的 server 不会服务它：由 `moe_routing_check.py` 和重复性检查直接运行它。

每个 RL pod 先在 Miles 镜像里跑一遍 Miles 漂移测试（`tests/plugins/sglang/test_miles_compat.py`）。有 runner 缓存了该镜像时，`miles-cpu-compat` 对每个 commit 都跑。

## 2. 天级运行

1. **Sweep**（[`rollout_sweep.py`](runners/rollout_sweep.py)）：每张卡上起一对（关、开）全新的 server，卡自身的快慢被抵消。每个 decode、prefill 工作点对照 A/A 标定判为 `GAIN_CONFIRMED`、`REGRESSION` 或 `INCONCLUSIVE`（[`sweep_verdict.py`](gates/sweep_verdict.py)）；出现 `REGRESSION` 即失败。
2. **成对运行**（[`pair_verdict.py`](gates/pair_verdict.py)）：先关后开，各 25 步。比较稳态步的速度与显存；用日志检查 RL 机制（weight epoch、Miles 的权重更新校验、routing replay 守卫）；指标不得越过红线；最后一步之后跑 MATH-500（100 题，贪心）。

判定为 `PASS`、`FAIL`、`INCOMPLETE`，或 `INVALID_NO_TARGET_SERVED`（AKLR 开臂没有服务配方登记的任何算子）。rollout 要用的 kernel，由加入它的 commit 登记到 [`rl_e2e.yaml`](recipes/rl_e2e.yaml) 的 `expect_served`；服务了没有登记的 contract，判 `FAIL`。run key（commit、镜像、AITER、配方、权重、数据、seed）与已发布的相同时，定时运行直接跳过。

判定不是 `PASS` 时，job summary 里有一张工单（[`triage.py`](triage.py)）：自上次全绿以来的 commit 按与失败的吻合程度排序，并给出复测命令。要立即停掉某个算子，用 `AKLR_DISABLE=<contract id>`。

**手动运行**：`main` 上 [`allowlist.yaml`](../allowlist.yaml) 里的 reviewer 从 `main` 启动[该 workflow](https://github.com/AMD-AGI/AKLR/actions/workflows/rl-daily-ci.yaml)。它用 `main` 的 bench、配方、镜像和 AITER 测 `ref` 指定的 commit，不发布。`eval_before_train` 让每臂在训练前也跑一次 Eval。kernel 还没有实测值的 commit，用 `measured_dir` 指向它在共享盘上的 validation 产出（`report.json` 与 `schemas/`），AKLR 开臂从那里取 schema。

**发布**：与[站点](https://amd-agi.github.io/AKLR/)的其他栏目相同。[`report.py`](report.py) 渲染本次运行的页面，手动运行也有（artifact `rl-daily-site`）；[`publish.py`](publish.py) 把 `main` 上定时运行的页面合并到 site-data 的 `rl/`，红的按红的发布，并保留历史状态。路径、地址和节点编号先去掉（`report.py` 的 `SANITIZE`）。

## 3. 命令

CPU 上在 `benchmarks/` 下运行：`python3 -m rl_e2e {plan,report,publish,rerender,eval-sets} --help`。GPU 节点上在 Miles 镜像里按路径启动脚本；[`pod_setup.sh`](runners/pod_setup.sh) 准备节点，完整命令见各 workflow。

```bash
# 一个 diff 会选中哪些门禁；不运行任何东西
python3 benchmarks/rl_e2e/gates/run_pr_rl_gates.py plan --base origin/main --aklr-root .

# 测试，只用 CPU
python3 -m pytest -q tests/benchmarks/rl_e2e
```

Miles 镜像钉在 [`recipes/rl_e2e.yaml`](recipes/rl_e2e.yaml)，不放在 `stack.json`：改 `stack.json` 会让所有 kernel 重测。换镜像、驱动或卡型号之后，按天级运行的测法重新标定 sweep：8 张卡同时跑，用 `stack.json` 的 AITER（`--site`：在 Miles 镜像里用 `pip install --target` 装好的目录），两臂都关掉 AKLR：

```bash
for card in {0..7}; do
  AITER_JIT_DIR=<临时目录>/jit$card python3 benchmarks/rl_e2e/runners/rollout_sweep.py --model-path <checkpoint> \
    --work-dir <临时目录>/$card --out aa/gpu$card.json --site <AITER 目录> --arm off_a:off --arm off_b:off \
    --rounds 1 --first-round $card --gpu $card --port $((31000 + card)) &
done
wait
python3 benchmarks/rl_e2e/gates/sweep_verdict.py calibrate --raw aa/gpu*.json \
  --out benchmarks/rl_e2e/recipes/sweep_mde_calibration.yaml --set image=... --set aiter=... --set gpu=... --set driver=...
```

## 4. 仓库设置

1. 标签 `ci:rl`。
2. 仓库变量：

| 变量 | 是否必填 | 值 |
| --- | --- | --- |
| `AKLR_RL_SHARED_DIR` | 必填 | `/shared_nfs` 下的 RL 目录（第 4 项），只读挂载 |
| `AKLR_SHARED_HF_HUB_DIR` | 必填 | `/shared_nfs` 下的 HF hub 缓存，含配方钉住 revision 的 `Qwen/Qwen3.5-35B-A3B`，天级运行与门禁共用 |
| `AKLR_RL_DAILY_SCHEDULE_ENABLED` | 定时运行时 | `true` |
| `AKLR_RL_DAILY_SCHEDULE_CRON` | 可选 | 五段式 cron，UTC；不设为每天 16:17 |
| `AKLR_RL_E2E_BOT_LOGIN` | 发布时 | bot 的 login，`<app name>[bot]` |
| `AKLR_RL_E2E_DISPLAY_ENABLED` | 可选 | `false` 隐藏站点的 RL 栏目 |
| `AKLR_RL_GATE_GPUS` | 可选 | CI 工作区允许切片时设为 `2`：门禁只申请 2 张卡 |
| `AKLR_MILES_CPU_RUNNER` | 可选 | 缓存了 Miles 镜像的自托管 CPU runner 的标签 |

3. environment `rl-e2e-bot`，只允许从 `main` 部署，secrets 为 `AKLR_RL_E2E_BOT_APP_ID` 与 `AKLR_RL_E2E_BOT_PRIVATE_KEY`，对应一个有 `contents: write` 权限的 GitHub App。该 App 要能绕过保护 `site-data` 的 ruleset。
4. 共享 RL 目录：

```text
datasets/dapo-math-17k/dapo-math-17k.jsonl    训练提示词；sha256 记在 rl_e2e.yaml
datasets/eval/math500_100.jsonl               Eval 集，构建一次（见下）
stack/<stack.json 的 aiter>/{site,aiter_jit}/ 可选：为 Miles 镜像装好的该版本 AITER（pip install --target，然后
                                              touch site/.ok）及其已编译模块。没有的话每个作业自己安装
```

```bash
python3 -m rl_e2e eval-sets build --manifest rl_e2e/recipes/eval_math500_100.json \
  --math500 <MATH-500 test.jsonl> --out <共享目录>/datasets/eval
```

## 5. 不在这里的

- kernel 级 profile（Kineto）与 50、100 步的收敛长跑。天级成对运行覆盖前 25 步，更晚才显露的漂移这里查不到。
- TODO：单台 8 卡节点装不下的模型，按同构缩成几层来验证。引入第一个这样的模型时再接入。
