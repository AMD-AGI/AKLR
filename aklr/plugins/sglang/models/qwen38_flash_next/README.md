# Qwen3.8-Flash-Next（SGLang）

为 Qwen3.8-Flash-Next 和它的草稿模型定制的计算，目标是在一张 gfx950 GPU（例如 MI355X）上尽可能快。它接管模型的四种块，其他部分仍然是 SGLang 的代码。`models/` 的规则见 [../README.md](../README.md)。

下文的 verify 指 speculative decoding 里主模型验证草稿的 step，每个请求 4 个 token。

## 1 模型长什么样

48 层，每层先做 attention，再做 MoE，相邻的两个块之间由 mHC 连接。草稿模型只有一层，由 QSA、MoE 和 mHC 组成。

| 块 | 做什么 | 在哪里 | 目录 |
|---|---|---|---|
| MoE | 512 个专家里每个 token 选 10 个，再加一个共享专家 | 每一层 | `moe/` |
| GDN | 线性 attention，每个请求保存一份固定大小的状态 | 36 层 | `gdn/` |
| QSA | 稀疏 attention，每个 token 只看选出来的最多 512 块和最后没凑满的一块，一块是 4 个 token | 12 层 | `qsa/` |
| mHC | 4 路残差：写回一个块的输出，再混合成下一个块的输入 | 块与块之间 | `hyper_connection/` |

## 2 SGLang 有什么问题

- **kernel 太碎。** 主模型和草稿模型跑一轮要启动约 2000 个 kernel，中间结果反复进出显存。
- **QSA 重复读索引。** 选块要给上下文里的每一块打分，一个请求的 4 个 token 各读一遍同样的索引。
- **QSA 多一次复制。** 先把选出的 K、V 复制出来，再算 attention。
- **QSA 的索引会算错。** 一块的 key 是 4 个 token 的平均值。等待求平均的 key 每个请求只有 4 个位置，verify 一次写 4 个 token，常常提前覆盖掉其中一些。

## 3 我们怎么设计

**一个算子算完一整块，少启动 kernel，少读写中间结果。** verify 时每一块启动 kernel 的次数：

| 块 | SGLang | 这里 | 怎么切 |
|---|---|---|---|
| MoE | 7 | 3 到 4 | router、专家、共享专家在一个算子里 |
| GDN | 10 | 4 到 5 | 前后的投影和 norm 都在算子里；verify 和 prefill 各一个算子 |
| mHC | 7 | 2 | 前一个块的写回和后一个块的混合合成一个算子 |
| QSA | 27 | 8 | 分成算 q、k、v，选块，attention 三步；verify 和 prefill 各一套 |

**QSA 另外改了三处：**

- 一个请求的 4 个 token 一起打分，索引只读一遍。
- attention 直接从 KV cache 里读选中的 K、V，不先复制。
- 等待求平均的 key 留 8 个位置，不会被提前覆盖。只在单卡、开 speculative decoding、不做 PD 分离时这样做。

**KV cache 和 GDN 的状态保持 SGLang 的格式。** 没有合格的 kernel 时，那一次调用改用 SGLang 的代码。

## 4 提升了多少

在一张 MI355X 上用 AgentX 回放编程 agent 的会话：

![每张卡的总吞吐和 P90 interactivity](agentx.svg)

箭头左边是 SGLang 1.0.0，右边加上 AKLR：

| 并发会话 | P90 interactivity（tok/s/user） | 倍数 | 总吞吐（千 tok/s/GPU） | 倍数 | P90 第一个 token（秒） |
|---|---|---|---|---|---|
| 1 | 174 → 284 | **1.6** | 13 → 17 | **1.3** | 0.8 → 0.6 |
| 2 | 162 → 268 | **1.7** | 13 → 20 | **1.5** | 0.7 → 0.4 |
| 4 | 154 → 229 | **1.5** | 18 → 25 | **1.4** | 0.6 → 0.4 |
| 8 | 126 → 212 | **1.7** | 38 → 41 | **1.1** | 0.6 → 0.4 |
| 16 | 74 → 156 | **2.1** | 76 → 91 | **1.2** | 0.8 → 0.5 |
| 24 | 57 → 134 | **2.3** | 110 → 134 | **1.2** | 1.0 → 0.5 |
| 48 | 33 → 83 | **2.5** | 146 → 201 | **1.4** | 1.3 → 0.6 |
| 80 | 18 → 44 | **2.5** | 178 → 277 | **1.6** | 2.0 → 1.0 |

## 5 使用条件

安装 AKLR 之后自动生效。不满足条件的块改用 SGLang 的代码，完整的条件在每个块的 `layer.py` 里：

| 条件 | 影响的块 |
|---|---|
| SGLang 1.0.0，gfx950，单卡 | 全部 |
| Quark 量化的权重：MoE 是 MXFP4，GDN 和 QSA 的投影是 FP8 | MoE、GDN、QSA |
| `SGLANG_USE_AITER=1` | MoE、GDN、QSA |
| `flydsl` 不低于 0.5.1 | 每一种块的一部分 kernel |
| `--page-size 64` | QSA 的 verify，只影响选块 |
| `--mamba-ssm-dtype bfloat16`，模型的默认值是 float32 | GDN |
| `--enable-linear-replayssm-spec`，`--speculative-num-draft-tokens 4` | GDN 的 verify |

加上 `AKLR_LOG_LEVEL=INFO` 启动服务，日志里会写明接管了哪些块。
