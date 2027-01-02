# AKLR 的 tests

tests 只测框架：core、evaluation，plugins 里各算子共用的部分，以及 lint 的脚本。

真实的算子和 kernel 不在这里测，它们由评测来检查，见 [../aklr/evaluation/README.md](../aklr/evaluation/README.md)。tests 用的是假算子和假 kernel。假 kernel 里有正确的，也有故意写错的，用来检查框架的选择和判定是否正确。

| 文件或目录 | 内容 |
|---|---|
| `core/` | `aklr/core` 的测试 |
| `evaluation/` | `aklr/evaluation` 的测试 |
| `plugins/` | `aklr/plugins` 里各算子共用的代码的测试：算子怎么声明自己要接管什么，框架怎么检查这些声明，怎么向 aiter、SGLang、vLLM 登记 |
| `benchmarks/` | `benchmarks/configs` 里的配置都能读取，并且都能在 CI 的选项里选到 |
| `lint/` | `scripts/lint/` 下脚本的测试。目前有目录规则的检查 `check_plugin_layout.py`，用测试里造出来的目录树 |
| `fake_op/` | 假算子：`Sum` 是单卡算子，`AllSum` 是多卡算子。`kernels.py` 里是生成它们的 kernel 文件和结果文件的函数 |
| `conftest.py` | 公共的 fixture。`operator` 和 `dist_operator` 把假算子放进一个临时的算子目录；kernel 也编译到临时目录里，不使用 `~/.cache/aklr/kernels` 里已有的缓存 |
| `machine.py` | 测试对机器的要求：需要 GPU、需要几张 GPU、需要能编译 HIP、需要能汇编、需要 Triton、需要 FlyDSL |

## 1 运行

在 SGLang 或 vLLM 的容器镜像里，从仓库的根目录运行：

```bash
pip3 install -r requirements.txt   # 安装开发工具，其中有 pytest
pip3 install -e .                  # 安装 AKLR

python3 -m pytest tests                              # 全部测试
python3 -m pytest tests/core/test_platform.py        # 一个文件
python3 -m pytest tests/core/test_platform.py::test_a_switch_set_to_anything_but_0_or_1_raises   # 一个测试
```

有些测试会自动跳过：

- 需要 GPU 的测试，在没有 GPU 或 GPU 数量不够的机器上跳过。
- 需要编译 HIP 的测试，在没有 `hipcc` 或 `ninja` 的机器上跳过。
- 需要汇编的测试，在没有 ROCm 的 `clang`、`ld.lld` 或 `llvm-readelf` 的机器上跳过。
- 需要同一种架构的另一种型号的测试，在 `Machine` 里这种架构只有一种型号时跳过。
- 需要用 Triton 或 FlyDSL 编译的测试，在没有安装它的环境里跳过。它们不需要 GPU。
- SGLang plugin 的测试，在没有安装 SGLang 的环境里跳过。vLLM plugin 的测试同理。aiter plugin 的测试需要 aiter 0.1.30 及以上。要把 SGLang 和 vLLM 的都测到，需要在两个镜像里各运行一次。

## 2 规则

1. 只用 `fake_op/` 里的假算子，或者在测试里自己定义的算子。不测真实的算子和 kernel，不读仓库里真实的 kernel 文件和结果文件。有几个测试会调用真实的 `declared()` 或 `register()`，它们只检查框架找到并登记了什么，不运行算子。
2. 能不用 GPU 就不用。确实需要的，用 `machine.py` 里的标记：

   ```python
   from tests.machine import needs_asm, needs_flydsl, needs_gpu, needs_gpus, needs_hip, needs_triton

   @needs_gpu
   def test_on_one_gpu(): ...

   @needs_gpus(2)
   def test_on_two_gpus(): ...
   ```

3. 测试文件按被测的源文件或目录命名，放在对应的目录下。例如 `aklr/core/kernel/` 的测试是 `tests/core/test_kernel.py`。
4. 同一个行为只测一次，不写重复的测试。
5. 测试怎么写，见 [../docs/code_style.md](../docs/code_style.md) 第 3.6 节。
