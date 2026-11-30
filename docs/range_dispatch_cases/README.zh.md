# 按范围分派的用例

这里的文件是给「按范围分派」准备的用例，只描述需求，不含实现。每个用例说明：一个现成的 kernel 能处理某个算子在一段 token 数范围内的任意调用，希望框架只要调用落在这个范围里，就把它派给这个 kernel，而不是只认 schema 里列出的固定点。

## 为什么需要范围

AKLR 现在的 schema 里列的是一个个固定的点，比如 `n_tokens = 8192`。服务来一次调用，token 数要和某个点完全相等才会派给 AKLR 的 kernel，差一点就退回框架自己的实现（`no_workload`）。

解码时 token 数只有固定的那几档，列点就够了。预填充每一步的 token 数都不一样（9344、9472、1280……），列点永远列不全。所以需要按范围：落在区间里就派给这个 kernel。

## `kimi_k3_kda_prefill_checkpoint.json`

算子：vLLM 跑 Kimi-K3.1-Pro 时的 KDA 预填充（带快照的版本，`kimi_k3_kda_prefill_checkpoint@1.0`），每个 rank 12 个头、每个头 128 维。

| 字段 | 意思 |
|---|---|
| `case` | 一句话说明这个用例 |
| `contract_id` / `schema_name` | 是哪个算子、哪个 schema |
| `kernel.from_schema` | 用仓库里现成的哪个 kernel 文件，不写新代码 |
| `kernel.range_safe_because` | 凭什么说它能按范围用：token 数、序列数和 `cu_seqlens` 是运行时传进去的参数，kernel 只按头数、是否带快照、切分方式缓存编译结果，不会为每个 token 数单独编译 |
| `range` | 希望它接的范围：token 数 64–16384，序列数 1–2；`n_offsets`（每条序列的起始位置）固定等于序列数 + 1；`n_slots`（state cache 的槽数）随意，kernel 按下标取槽，和槽的总数无关 |
| `constraints` | 额外条件：序列数不多于 token 数 |
| `bench_points` | 在范围里挑出的 29 个尺寸，交给 CI 测精度和速度，用来判断范围能不能接 |
| `serving_calls` | 为什么要做：Kimi-K3.1-Pro 在 vLLM 官方 Kimi-K3.1 镜像上跑 8K/1K（并发 1–48，8 个 rank 的 `AKLR_EXPORT`）时，这个算子实际收到的调用，每种尺寸各多少次、今天派给了谁 |
| `expected_dispatch` | 做完后应该怎样：范围内的调用，CI 在 bench 点上测过达标就走这个 kernel；范围外照旧退回 vLLM |
| `acceptance` | 怎么验收：每个 bench 点都过合同的精度门槛；某一段的 bench 点不到 1.05 倍，就在那里把范围切开，那段不接 |

举个例子：服务里调用最多的是 9344 个 token、2 条序列，8 个 rank 一共 78936 次。今天 schema 里没有这个点，全部退回 vLLM。9472 个 token 和 1280–7040 个 token 的调用也一样，只有 8192 这一档 schema 里列了，才派给了 AKLR。按范围分派以后，这些调用都落在 64–16384、1–2 条序列的范围里，都会派给这个 kernel。
