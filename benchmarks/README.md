# 整模型测试

启动真实的模型服务，不开 AKLR 和开 AKLR 各测一遍，看快了多少、答案对不对。

| 任务 | 测什么 | 程序 |
|---|---|---|
| Perf-E2E-8K1K | 速度。输入 8K，输出 1K，内容随机 | `perf_e2e_8k1k.py` |
| Perf-E2E-AgentX | 速度。回放录下来的 coding agent 对话 | `perf_e2e_agentx.py` |
| Accuracy | 开 AKLR 后，答题的分数有没有变低 | `accuracy.py` |
| Perf-Kernel | 每个 kernel 快多少。不启动模型，只读仓库里已有的结果 | `perf_kernel.py` |

支持 SGLang 和 vLLM。

## 1 运行

CI 里怎么运行，见 [../docs/ci.md](../docs/ci.md) 第 6 节。下面是自己在机器上运行。

在框架的镜像里运行，镜像是 [../stack.json](../stack.json) 里的 `sglang_image` 或 `vllm_image`。

先在仓库根目录安装。vLLM 用镜像自带的 aiter，只要最后一条：

```bash
aiter=$(python3 -c 'import json; print(json.load(open("stack.json"))["aiter"])')
AITER_USE_SYSTEM_TRITON=1 python3 -m pip install --src /tmp -e "git+https://github.com/ROCm/aiter.git@$aiter#egg=amd-aiter"
python3 -m pip install -e .
```

然后选一个配置，用对应的程序跑：

```bash
python3 benchmarks/perf_e2e_8k1k.py \
  --config benchmarks/configs/qwen38-flash-next/sglang/mi355x/fp4.perf-e2e-8k1k.yaml \
  --out /tmp/results/8k1k
```

- 权重要先下载好，用 `HF_HUB_CACHE` 指定位置。每次启动服务前，程序会先把它读进内存。
- 默认用所有 GPU，每个服务占几张卡写在配置里，能同时跑几个就跑几个。只想用几张，加 `--gpu-ids 0,1`。
- `--out` 是一个新目录。结果在 `result.json`，旁边是服务和测试工具的日志，文件名里的 `off`、`on` 是 AKLR 关、开。

Accuracy 和 Perf-E2E-AgentX 还要装发请求的工具。装在单独的环境里，免得改动框架的依赖：

```bash
python3 -m pip install uv
uv venv --python 3.12 /tmp/clients
uv pip install --python /tmp/clients/bin/python3 -r benchmarks/requirements.txt
export PATH=$PATH:/tmp/clients/bin
```

Perf-Kernel 不需要 GPU，也不需要配置：

```bash
python3 benchmarks/perf_kernel.py --out /tmp/results/kernels
```

## 2 看结果

把一个目录里所有的 `result.json` 做成网页，用浏览器打开 `/tmp/site/index.html`：

```bash
python3 benchmarks/dashboard/build.py --results /tmp/results --out /tmp/site
```

- **每个并发有两个加速**：每张卡的吞吐，和 P90 interactivity。后者是每个用户每秒收到几个 token，90% 的请求至少有这么快。
- **模型的页面有一张图**，纵轴和横轴就是这两项。一种颜色是一种机器上的一个框架，虚线没有 AKLR，实线有。一个点是一个并发，也就是同时有几个请求。

## 3 怎么测的

**Perf-E2E-8K1K**

- 每个并发先热身，再正式测，至少 100 个请求。热身时 kernel 要编译，不计时。

**Perf-E2E-AgentX**

- 用 InferenceX 的工具和数据，每个并发测 1200 秒。指标的算法也一样，结果可以直接和它官网的比。
- 每次都用新启动的服务，否则上一次的对话还在缓存里，会显得更快。
- 出错的请求超过 10%，这个并发算失败，和 InferenceX 一样。其他并发的结果照样保留。

**Accuracy**

- GSM8K：1319 道数学题，最多低 1 分。
- NIAH 32K：在 32K 的长文本里找信息，300 题，最多低 2 分。
- 低得更多就算失败。不开 AKLR 时不到 50 分也算失败，说明测法有问题。

**Perf-Kernel**

- 平均快多少，是所有测试条目的几何平均。
- 两种条目不算：AKLR 没有快到 1.05 倍，用的还是框架自己的 kernel；框架自己的 kernel 算错了，没法比。

## 4 加一个模型

加一个 yaml，再把模型的目录名加到 `.github/workflows/e2e-perf-ci.yaml` 开头的选项里。位置是：

```
configs/<模型>/<框架>/<机器>/<精度>.<任务>.yaml
```

照着 [qwen38-flash-next](configs/qwen38-flash-next/sglang/mi355x/) 写：

| 字段 | 内容 |
|---|---|
| `model`、`precision` | 看板上的模型名和精度。同一个模型的不同精度，`model` 写一样的 |
| `weights` | Hugging Face 上的权重 |
| `source` | 启动命令是从哪里来的，一般是框架的 cookbook，或者 InferenceX |
| `changes` | 和 `source` 有哪些不同，为什么 |
| `servers` | 启动命令。不同并发要用不同的命令时，写几段 |

`servers` 里的每一段：

| 字段 | 内容 |
|---|---|
| `concurrency` | 用这条命令测哪些并发 |
| `gpus` | 一个服务用几张卡 |
| `server_args`、`env` | 启动参数和环境变量。权重、端口和 GPU 编号由程序加 |
| `aklr_args`、`aklr_env` | 只在开 AKLR 时加的启动参数和环境变量。只用来打开框架自己没有的功能，例如 AKLR 的 mono kernel |
| `client_args` | 只有 Perf-E2E-AgentX 用：测多久，回放哪些对话 |

写启动命令时注意：

- **要用框架自己最快的配置。** 框架被配慢了，AKLR 就会显得更快。写完和 `source` 逐项比一遍，漏一个环境变量都可能有影响。
- **测速度时，投机采样每步接受几个 token 要固定。** SGLang 用 `SGLANG_SIMULATE_ACC_LEN` 等三个环境变量，vLLM 用 `--speculative-config` 里的 `synthetic_acceptance_length`。**测 Accuracy 时不能固定**，否则答案不可信。

第一次加一种机器，还要在 `dashboard/build.py` 的 `_SERIES` 里加上它，在 `dashboard/page.html` 里给它配颜色。

## 5 加一种任务

写一个程序，里面有一个函数 `measure(config, out)`，返回测出的结果，其余的交给 `run_task`：

```python
sys.exit(run_task("Perf-E2E-8K1K", __doc__, measure))
```

配置文件名里的任务，就是这个名字的小写。启动服务用 `server.py`，其他共用的在 `task.py`。看板不用改。

`result.json` 里，看板要用到的是：

| 字段 | 内容 |
|---|---|
| `table` | 表格里显示什么，例如 `{"c1": ["1.30x", "1.32x"]}`，`c1` 是并发 1，两个数是图上纵轴和横轴各快多少。只有一个数时直接写 `"96.7 ✓"`。末尾是 `✓` 的显示成绿色，`✗` 的红色，表示失败 |
| `details` | 原始数据：`{"off": {"c1": {"P90 TTFT (s)": 0.44}}, "on": …}` |
| `curve` | 可以没有。`details` 里的哪些数画成图：`{"y": 纵轴, "x": [可以选的横轴]}` |
| `error` | 失败的原因，没失败是 `null` |
