# AKLR 代码规范

写 AKLR 的 Python 代码前先读这份文档。它对人和 agent 都适用。

规范分两部分：

- 第 2 节的规则由工具检查。
- 第 3 节的规则工具查不了。写代码的人读了照做，review 时按它检查。

## 1 范围和检查方法

规范管 `aklr/`、`tests/`、`scripts/` 和 `.github/scripts/` 下的 Python 文件。

kernel 文件（`impls/` 下的 json）里的源码不在这份规范里。它由评测的 `static_check` 检查。

代码、注释、docstring、日志和报错信息用英文。README 等文档用中文。

克隆仓库后装一次钩子：

```bash
pip3 install -r requirements.txt
pre-commit install
```

之后每次 `git commit` 自动检查。也可以手动检查全部文件：

```bash
pre-commit run --all-files
```

提交前必须全部通过。不要用 `git commit --no-verify` 跳过检查。

一部分问题可以自动修：

```bash
ruff check --fix .   # 自动修 lint 问题
ruff format .        # 自动排版
```

ruff 和 mypy 的规则在 `pyproject.toml` 里配置。个别规则在那里关掉了，每条都写了原因。

AKLR 自己写的检查，脚本在 `scripts/lint/`，由 `.pre-commit-config.yaml` 调用。pre-commit 调用的脚本都放在这个目录下。

## 2 工具检查的规则

| 规则 | 工具 |
|---|---|
| 格式统一，一行不超过 110 个字符 | `ruff format`、ruff `E` |
| 函数和变量用 `snake_case`，类用 `CapWords` | ruff `N` |
| 名字不和 Python 内置的名字重复（`list`、`type`、`id` 等） | ruff `A` |
| import 按顺序排好，没有用不到的 import 和变量 | ruff `I`、`F` |
| 函数的参数和返回值有类型标注。拿不到类型的外部对象可以标 `Any`。测试不要求 | ruff `ANN` |
| 类型前后一致（只查 `aklr/`） | mypy |
| 没有注释掉的代码，没有 `print` | ruff `ERA`、`T20` |
| 函数不能过于复杂：分支和循环的复杂度不超过 15 | ruff `C901` |
| 不写 `except Exception:` 这样不分类型的捕获 | ruff `BLE` |
| 常见的 bug 写法和可以简化的写法 | ruff `B`、`SIM`、`RET`、`C4`、`PIE`、`UP`、`RUF` |
| `# noqa` 和 `# type: ignore` 写明规则号和原因 | ruff `PGH003`、`PGH004`，`scripts/lint/check_suppression_reasons.py` |
| 每个文件以 SPDX 许可证和版权两行开头 | `scripts/lint/check_license_header.py` |
| `aklr/plugins/` 下的目录按规则来建，见 [../aklr/plugins/README.md](../aklr/plugins/README.md) 第 2 节 | `scripts/lint/check_plugin_layout.py` |
| 每个声明写在模块规定的文件里，名字写成字面量，version 是 PEP 440；算子的 `requires` 在类里写成字面量；同一注册键的版本范围（含 `requires`）互斥。`sglang/layers`、`vllm/custom_ops`、`vllm/pluggable_layers` 的 target 是引擎的类，声明下面的子类直接继承它，不继承别的类 | `scripts/lint/check_plugin_sources.py` 的 `check_declarations` |
| 每个声明在引擎的 `PLUGIN_LIST.md` 里恰好有一行，每行都有声明；“算子”一列写的是这个目录里的算子，声明写在算子上时就是这个算子；模型目录里的每个算子都在这个模型的块表里有一行 | `scripts/lint/check_plugin_sources.py` 的 `check_plugin_list` |
| `reference.py` 和它导入的本目录的文件只用标准库里做计算的模块、PyTorch 自带的算子和 `aklr.core.operator`，不用 `torch._*`、`torch.ops` 下别的命名空间、`eval`、`exec`、`compile` | `scripts/lint/check_plugin_sources.py` 的 `check_reference_independence` |
| 加载算子的 `operator.py`、`baseline.py`、`initializer.py`、`reference.py` 时，只导入标准库、`torch` 和 AKLR。检查覆盖加载时执行的包初始化文件和直接或间接导入的插件文件，包括用 `import_module` 或 `__import__` 按字面量模块名加载的文件。引擎和它的库在用到的地方才导入，仅供类型检查的导入可放在 `if TYPE_CHECKING:` 下 | `scripts/lint/check_plugin_sources.py` 的 `check_lazy_engine_imports` |
| 算子目录、模型目录之间不互相 import，`aklr/core` 和 `aklr/evaluation` 不 import 任何算子目录、模型目录，见 [../aklr/plugins/README.md](../aklr/plugins/README.md) 第 5 节 | `scripts/lint/check_plugin_sources.py` 的 `check_unit_boundaries` |

`check_plugin_layout.py` 和 `check_plugin_sources.py` 只看 Git 跟踪的文件，新文件要先 `git add`。

### 2.1 例外

确实需要违反某条规则时，在那一行写例外，带上规则号和原因：

```python
print(report)  # noqa: T201 - the command prints its report to the terminal
body.__signature__ = signature  # type: ignore[attr-defined]  # a function's type has none
```

两种写法不同：`# noqa` 的原因跟在 ` - ` 后面，`# type: ignore` 的原因写成另一个 `#` 注释。

例外只写在那一行上。不要自己给整个文件、整个目录关规则；确实需要时，改 `pyproject.toml` 并写明原因。

## 3 工具查不了的规则

### 3.1 命名

1. 名字要让人看出它做什么或是什么。`collect_layer_weights` 比 `weights` 好，`MAX_KV_CACHE_BYTES` 比 `KV_BYTES` 好。
2. 常量用 `UPPER_CASE`。例外：Operator 的轴用轴的名字，小写，比如 `rows = Axis(name="rows")`。
3. 只在本文件里用的函数、类、常量，名字前加下划线。别的文件要用的不加。
4. 一个名字在一个包里只有一个意思。不要在一个文件里用 `_layers` 表示方法，在另一个文件里表示字典。
5. 实现别的库的接口时，用那个库的名字。比如 SGLang 的字段叫 `config_disable_reasons`，实现它的函数也叫这个名字。
6. 少用缩写和单字母的名字。领域里通用的可以用（`kv`、`moe`、`tp`、`fp8`），数学公式里的也可以用（`x`、`q`、`k`）。

### 3.2 文件和函数

1. 文件里同类的东西放在一起，不要混着放。先后顺序不规定，被别的地方用到的写在前面。
2. 不同的模型、不同的 Operator 之间可以有相同的代码。各写各的，互不依赖，改一个不会影响另一个。
3. 同一个模型或同一个 Operator 内部，必须保持一致的逻辑只写一处。比如同一个上限检查、同一种输入的取法。
4. 不留用不到的代码，不为“以后可能用到”写代码。

### 3.3 docstring 和注释

1. 公开的类要有 docstring。函数一眼看不出做什么、或者有要注意的地方时，写 docstring。
2. docstring 第一行用一句话说它做什么。
3. 注释只写代码表达不了的东西：为什么这样做、有什么约束。不写“这行做了什么”。
4. 注释和 docstring 里不写改动历史。历史在 git 里。
5. 用短句。一句话只说一件事。

### 3.4 错误处理

1. 出错就报错。不加设计里没有的退路（fallback）。设计里有的退路，走到时要写日志。
2. 报错信息写清楚三件事：哪里出错、为什么、使用者该怎么办。
3. 不捕获自己处理不了的异常。

### 3.5 文档（README）

1. 面向使用者和开发者。先写是什么、为什么、怎么用。
2. 给能直接运行的命令和代码例子。
3. 不写进度、现状清单和开发历史。
4. 文档里的每句话都要和代码一致。改了代码，同时改文档。

### 3.6 测试

1. 一个测试只测一件事，测试名说清楚测的是什么。
2. 改了行为，同时改测试。
3. 不为了让测试或评测通过，去放宽断言、判据或 trace。通不过就如实报告。
