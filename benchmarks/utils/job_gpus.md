# 共享机器上的 GPU 检查

在 ROCm 容器中启动基准测试前，检查作业能看到的 GPU 数量，并等待分配到的 GPU 释放显存。
例如，整机有 8 张卡，当前配方至少需要 1 张，最多等待 60 秒。

```bash
python3 benchmarks/utils/job_gpus.py --target-gpus 8 --recipe-gpus 1 --timeout 60
```

省略 `--recipe-gpus` 时，作业须能看到整机的全部 GPU。可见卡数来自 PyTorch。
显存检查用 `amd-smi list` 中的 PCI 地址找到系统中的 DRM 渲染节点，再与容器内的
`/dev/dri` 对照。显存占用按整数百分比向下取整，全部为零时退出码为 0。
检查失败或超时会以非零状态退出。GPU 型号、架构和互联拓扑仍需由调用者单独验证。

容器只用环境变量限制可见卡数、却挂载了全部设备节点时，显存检查仍会等待整机所有卡。
无法解析到渲染节点的 GPU 也会被检查。缺失显存记录会报错。

在仓库根目录运行无需 GPU 的测试。

```bash
python3 -m pytest -q benchmarks/tests/test_job_gpus.py
```
