# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import ast
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TypeGuard

from packaging.specifiers import SpecifierSet

try:
    from scripts.lint import check_plugin_layout as layout
except ModuleNotFoundError:  # run as python3 scripts/lint/check_plugin_sources.py
    import check_plugin_layout as layout

PLUGINS = Path(layout.PLUGINS)
FRAMEWORK = (Path("aklr/core"), Path("aklr/evaluation"))  # what may import no operator and no model
CATALOG = "PLUGIN_LIST.md"

Trees = dict[Path, ast.Module]  # each Python file that parses


def main() -> int:
    """Checks the files that git tracks in the repository the command runs in. 1 if something is wrong."""
    directories = map(str, (PLUGINS, *FRAMEWORK))
    listed = subprocess.check_output(["git", "ls-files", "-z", *directories], text=True)
    paths = [Path(file) for file in listed.split("\0") if file]
    files = {
        path: path.read_text()
        for path in paths
        if path.is_file() and (path.suffix == ".py" or path.name == CATALOG)
    }
    errors = check(files)
    for error in errors:
        sys.stderr.write(error + "\n")
    return 1 if errors else 0


def check(files: dict[Path, str]) -> list[str]:
    """Checks the plugins' sources and catalogs. Returns a line for each thing wrong. files has the text of
    each file by its path from the repository's root. Nothing is imported, so neither torch nor an engine is
    needed.
    """
    return [
        *_check_syntax(files),
        *check_declarations(files),
        *check_plugin_list(files),
        *check_reference_independence(files),
        *check_lazy_engine_imports(files),
        *check_unit_boundaries(files),
        *check_layers(files),
        *check_monokernels(files),
    ]


def _check_syntax(files: dict[Path, str]) -> list[str]:
    """Every .py file is Python. The other checks leave out one that is not."""
    errors = []
    for path, source in files.items():
        if path.suffix == ".py":
            try:
                ast.parse(source, filename=str(path))
            except SyntaxError as e:
                errors.append(f"{path}:{e.lineno}: not Python: {e.msg}")
    return errors


# ---- declarations: can what a plugin takes over be read, and is it taken over once? ----


@dataclass(frozen=True, kw_only=True)
class _Naming:
    """How a module names what it takes over, in its declarations and in PLUGIN_LIST.md."""

    table_header: str  # the first column of the module's table in PLUGIN_LIST.md
    arguments: tuple[str, ...] = ("target",)  # the declaration's arguments that make the name, joined by @
    name_column: str = ""  # the column with the name, where that is not the first
    file_column: str = ""  # the column with the engine's file, where a row writes that apart from the name
    namespace: str = ""  # with file_column: what the name starts with, before the file
    class_map: str = ""  # the engine's map that has only one class of each name, whatever its file
    subclass_of: str = ""  # where a subclass is declared: what the name of the engine's class starts with


_VLLM_CLASS = {
    "file_column": "所在文件",
    "namespace": "vllm.",
    "class_map": "vllm out-of-tree",  # vLLM keeps CustomOps and PluggableLayers in the same one
    "subclass_of": "vllm.",
}
_NAMING = {
    f"{PLUGINS}/aiter": _Naming(
        table_header="aiter 的函数", arguments=("target", "op_version"), name_column="op 和版本"
    ),
    f"{PLUGINS}/sglang/kernels": _Naming(table_header="SGLang 的函数"),
    f"{PLUGINS}/sglang/layers": _Naming(table_header="SGLang 的类", subclass_of="sglang.srt.layers."),
    f"{PLUGINS}/sglang/models": _Naming(table_header="架构名", arguments=("architecture",)),
    f"{PLUGINS}/sglang/monokernels": _Naming(table_header="架构名", arguments=("architecture",)),
    f"{PLUGINS}/vllm/custom_ops": _Naming(table_header="vLLM 的算子类", **_VLLM_CLASS),
    f"{PLUGINS}/vllm/pluggable_layers": _Naming(table_header="vLLM 的层类", **_VLLM_CLASS),
    f"{PLUGINS}/vllm/models": _Naming(table_header="架构名", arguments=("architecture",)),
}


@dataclass(frozen=True, kw_only=True)
class _Declaration:
    """A call that says what a plugin takes over, as @sgl_kernel(target=..., version=...)."""

    path: Path
    line: int
    module: str  # a key of layout.MODULES
    cls: ast.ClassDef | None  # the class it is written above
    arguments: dict[str, ast.expr]  # a module constant is replaced by its value
    imported: dict[str, str]  # what _imported_names_of gives for the file

    @property
    def where(self) -> str:
        return f"{self.path}:{self.line}"

    @property
    def spec(self) -> layout.Module:
        return layout.MODULES[self.module]

    @property
    def naming(self) -> _Naming:
        return _NAMING[self.module]

    @property
    def above_operator(self) -> bool:
        """Whether the module declares above an Operator, and not in a layer.py or a model.py."""
        return self.spec.declares_in == layout.DECLARING


@dataclass(frozen=True, order=True)
class _Place:
    """What a row of a catalog and a declaration have in common."""

    catalog: Path  # the engine's PLUGIN_LIST.md
    name: str  # what is taken over
    directory: str  # below the engine's directory, with a / at its end


@dataclass(frozen=True, kw_only=True)
class _Registration:
    """A declaration whose name and version could be read."""

    declaration: _Declaration
    name: str
    version: str

    @property
    def engine(self) -> str:
        return Path(self.declaration.module).relative_to(PLUGINS).parts[0]

    @property
    def place(self) -> _Place:
        engine = PLUGINS / self.engine
        directory = self.declaration.path.parent.relative_to(engine).as_posix() + "/"
        return _Place(engine / CATALOG, self.name, directory)

    @property
    def key(self) -> tuple[str, str]:
        """What the engine can have only one of at a time."""
        naming = self.declaration.naming
        if naming.class_map:
            return naming.class_map, _last_part(self.name)
        return self.declaration.module, self.name


Requirements = dict[str, list[str]]  # the version specifiers each library has to meet


def check_declarations(files: dict[Path, str]) -> list[str]:
    """Every declaration is in its place, can be read without running it, and collides with no other."""
    errors = []
    earlier: dict[tuple[str, str], list[_Registration]] = {}
    for declaration in _declarations(_parse(files)):
        unreadable = _check_place(declaration) or _check_literals(declaration)
        if unreadable:
            errors += unreadable
            continue
        registration = _read_registration(declaration)
        errors += _check_engine_class(registration)
        no_requires = _check_requires(registration)
        if no_requires:
            errors += no_requires
            continue
        same_key = earlier.setdefault(registration.key, [])
        errors += _check_overlaps(registration, same_key)
        same_key.append(registration)
    return errors


def _check_place(declaration: _Declaration) -> list[str]:
    """A declaration is in the file its module declares in, in a directory of its own.

    Wrong:  @sgl_kernel(...) in sglang/kernels/foo/baseline.py
    Right:  @sgl_kernel(...) in sglang/kernels/foo/operator.py
    """
    spec, module, directory = declaration.spec, Path(declaration.module), declaration.path.parent
    below_module = directory != module and directory.is_relative_to(module)
    if declaration.path.name == spec.declares_in and below_module:
        return []
    return [
        f"{declaration.where}: declare {spec.declares_with} in a {spec.declares_in} of a directory under"
        f" {module}/"
    ]


def _check_literals(declaration: _Declaration) -> list[str]:
    """The name and the version are written out, or are module constants that are.

    Wrong:  @sgl_kernel(target=f"sglang.kernels.ops.{NAME}", version="1.0")
    Right:  @sgl_kernel(target="sglang.kernels.ops.foo.bar", version="==1.0")
    """
    try:
        _read_registration(declaration)
    except ValueError:
        names = ", ".join(declaration.naming.arguments)
        return [f"{declaration.where}: write {names} as literals, version as a PEP 440 specifier"]
    return []


def _check_engine_class(registration: _Registration) -> list[str]:
    """A subclass is declared for a class of the engine's, and inherits that one alone.

    Wrong:  @sgl_layer(target="sglang.srt.layers.activation.SiluAndMul", version="==1.0.0")
            class AklrSiluAndMul(MyBase, SiluAndMul): ...
    Right:  class AklrSiluAndMul(SiluAndMul): ...
    """
    declaration, target = registration.declaration, registration.name
    prefix = declaration.naming.subclass_of
    if not prefix:
        return []
    errors = []
    if not target.startswith(prefix):
        errors.append(f"{declaration.where}: target {target} is no class of {prefix.rstrip('.')}")
    if not _inherits_only(declaration.cls, target, declaration.imported):
        errors.append(
            f"{declaration.where}: write @{declaration.spec.declares_with} above a class that inherits"
            f" {target} directly, and nothing else"
        )
    return errors


def _check_requires(registration: _Registration) -> list[str]:
    """An operator that is declared writes its requires out, once.

    Wrong:  requires = make_requires()
    Right:  requires = {"torch": ">=2.9"}
    """
    try:
        _requirements(registration)
    except ValueError:
        return [
            f"{registration.declaration.where}: write the operator's requires once in its class, as a dict"
            " literal of PEP 440 specifiers"
        ]
    return []


def _check_overlaps(registration: _Registration, earlier: list[_Registration]) -> list[str]:
    """No installation is served by two declarations of the same name.

    Wrong:  version=">=1.0" in a/operator.py, version=">=1.2" in b/operator.py
    Right:  version="<1.2" in a/operator.py, version=">=1.2" in b/operator.py
    Right:  the same version in both, requires {"torch": "<2.9"} in one and {"torch": ">=2.9"} in the other
    """
    declaration = registration.declaration
    return [
        f"{declaration.where}: duplicate {declaration.spec.declares_with} {registration.name}: versions"
        f" {registration.version} overlap those at {other.declaration.where}"
        for other in earlier
        if _can_both_hold(_requirements(registration), _requirements(other))
    ]


def _declarations(trees: Trees) -> Iterator[_Declaration]:
    for path, tree in trees.items():
        constants = _module_constants(tree)
        imported = _imported_names_of(tree)
        bound = _names_bound_in(tree)
        for module, spec in layout.MODULES.items():
            for cls, call in layout.declarations(tree, spec.declares_with):
                if _is_of_aklr(call.func, imported, bound):
                    arguments = {
                        keyword.arg: constants.get(ast.unparse(keyword.value), keyword.value)
                        for keyword in call.keywords
                        if keyword.arg
                    }
                    yield _Declaration(
                        path=path,
                        line=call.lineno,
                        module=module,
                        cls=cls,
                        arguments=arguments,
                        imported=imported,
                    )


def _is_of_aklr(function: ast.expr, imported: dict[str, str], bound: set[str]) -> bool:
    """Whether a function with the name of a module's decorator is that decorator.

    Left out:  vllm_model = load(); vllm_model(x)
    Why:       it calls a model that a baseline has loaded.
    """
    root = ast.unparse(function).partition(".")[0]
    if root in imported:
        return imported[root] == "aklr" or imported[root].startswith(("aklr.", "."))
    return isinstance(function, ast.Name) and root not in bound


def _names_bound_in(tree: ast.Module) -> set[str]:
    """The names a file gives a value itself: variables, parameters, functions and classes."""
    bound = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            bound.add(node.name)
    return bound


def _read_registration(declaration: _Declaration) -> _Registration:
    """Raises ValueError where the name or the version cannot be read."""
    arguments = declaration.arguments
    try:
        names = [ast.literal_eval(arguments[argument]) for argument in declaration.naming.arguments]
        version = ast.literal_eval(arguments["version"])
        SpecifierSet(version)
    except (AttributeError, KeyError, TypeError) as e:
        raise ValueError(f"{declaration.where}: {e}") from e
    if not isinstance(names[0], str):
        raise ValueError(f"{declaration.where}: {names[0]!r} is no name")
    return _Registration(declaration=declaration, name="@".join(map(str, names)), version=version)


def _requirements(registration: _Registration) -> Requirements:
    """What an installation has to meet to be served: the engine's version, and an operator's requires. Raises
    ValueError where requires cannot be read.
    """
    found = {registration.engine: [registration.version]}
    declaration = registration.declaration
    if not declaration.above_operator:
        return found
    try:
        (requires,) = map(ast.literal_eval, _values_in_class(declaration.cls, "requires"))
        for library, specifier in requires.items():
            found.setdefault(library, []).append(str(SpecifierSet(specifier)))
    except (AttributeError, TypeError) as e:
        raise ValueError(f"{declaration.where}: {e}") from e
    return found


def _can_both_hold(first: Requirements, second: Requirements) -> bool:
    """Whether one installation can meet both."""
    for library in first.keys() | second.keys():
        specifiers = ",".join(first.get(library, []) + second.get(library, []))
        if SpecifierSet(specifiers, prereleases=True).is_unsatisfiable():
            return False
    return True


def _inherits_only(cls: ast.ClassDef | None, target: str, imported: dict[str, str]) -> bool:
    """Whether the target may be a class's only base. The engine may hand its class on from another module,
    so a class of that name from the same engine will do: AKLR checks the class itself when it registers it.
    """
    if cls is None or len(cls.bases) != 1 or cls.keywords:
        return False
    written = ast.unparse(cls.bases[0])
    root, _, rest = written.partition(".")
    if root not in imported:
        return _last_part(written) == _last_part(target)
    name = f"{imported[root]}.{rest}" if rest else imported[root]
    same_engine = name.split(".")[0] == target.split(".")[0]
    return same_engine and _last_part(name) == _last_part(target)


# ---- catalogs: does PLUGIN_LIST.md list what the plugins declare? ----

_BLOCK_HEADER = "块"  # the first column of a table of a model's blocks
_OPERATOR_COLUMN = "算子"
_DIRECTORY_COLUMNS = ("算子目录", "模型目录")

OperatorNames = dict[Path, set[str] | None]  # by directory; None: operator.py computes a name


@dataclass(frozen=True, kw_only=True)
class _TableRow:
    """A row of a table with a column for a directory, as it is written."""

    catalog: Path
    line: int
    header: str  # the table's first column
    cells: dict[str, str]  # by column
    directory: str  # below the engine's directory, with a / at its end

    @property
    def where(self) -> str:
        return f"{self.catalog}:{self.line}"

    @property
    def engine(self) -> Path:
        return PLUGINS / self.catalog.parent.name

    @property
    def path(self) -> Path:
        return self.engine / self.directory

    @property
    def operators(self) -> tuple[str, ...] | None:
        """The operators it names; None where the table has no column for them."""
        cell = self.cells.get(_OPERATOR_COLUMN)
        return None if cell is None else tuple(name for name in _names_in(cell) if name)

    @property
    def modules(self) -> dict[Path, _Naming]:
        """The modules whose table it is in. sglang/models and sglang/monokernels have the same header."""
        return {
            Path(module): naming
            for module, naming in _NAMING.items()
            if naming.table_header == self.header and Path(module).is_relative_to(self.engine)
        }


@dataclass(frozen=True, kw_only=True)
class _Row:
    """One name that a row lists, or a row of a model's block."""

    written: _TableRow
    place: _Place | None  # None for a model's block


def check_plugin_list(files: dict[Path, str]) -> list[str]:
    """Every engine's PLUGIN_LIST.md has one row for each declaration, and names each operator."""
    trees = _parse(files)
    registrations = [
        _read_registration(declaration)
        for declaration in _declarations(trees)
        if not _check_place(declaration) and not _check_literals(declaration)
    ]
    declared = {registration.place for registration in registrations}
    serving = _serving_operators(registrations, trees)
    operators = _operator_names(trees)

    catalogs = {path: text for path, text in files.items() if path.name == CATALOG}
    rows = [row for path, text in catalogs.items() for row in _rows(path, text)]
    listed = {row.place for row in rows if row.place}

    errors = [
        *_check_row_directories(catalogs),
        *_check_repeated_rows(rows),
        *_check_missing_rows(declared, listed),
        *_check_undeclared_rows(declared, listed),
    ]
    for row in rows:
        errors += _check_row_operators(row, operators, serving)
    errors += _check_serving_operators(rows, serving)
    errors += _check_block_operators(catalogs, rows, operators)
    return list(dict.fromkeys(errors))


def _check_row_directories(catalogs: dict[Path, str]) -> list[str]:
    """A row names a directory of a module its table is for.

    Wrong:  | `sglang.kernels.ops.foo.bar` | `sglang.bar@1` | `kernel/foo/` |
    Right:  | `sglang.kernels.ops.foo.bar` | `sglang.bar@1` | `kernels/foo/` |
    """
    errors = []
    for catalog, text in sorted(catalogs.items()):
        for row in _table_rows(catalog, text):
            modules = row.modules
            if modules and not any(row.path.is_relative_to(module) for module in modules):
                expected = " or ".join(f"{module.relative_to(row.engine)}/" for module in modules)
                errors.append(
                    f"{row.where}: {row.directory} is under no module of the {row.header} table: write a"
                    f" directory under {expected}"
                )
    return errors


def _check_repeated_rows(rows: list[_Row]) -> list[str]:
    """No row is there twice. Two rows of one name may differ in the function or the operators they name."""
    counts = Counter(
        (row.place, row.written.cells[row.written.header], row.written.operators) for row in rows if row.place
    )
    return [
        f"{place.catalog}: {place.name} in {place.directory} has {count} identical rows"
        for (place, _, _), count in counts.items()
        if count > 1
    ]


def _check_missing_rows(declared: set[_Place], listed: set[_Place]) -> list[str]:
    """Every declaration has a row, with its name and its directory."""
    return [
        f"{place.catalog}: add a row for {place.name} in {place.directory}, which is declared"
        for place in sorted(declared - listed)
    ]


def _check_undeclared_rows(declared: set[_Place], listed: set[_Place]) -> list[str]:
    """Every row has a declaration, of its name and in its directory."""
    return [
        f"{place.catalog}: {place.name} in {place.directory} has a row but no declaration there"
        for place in sorted(listed - declared)
    ]


def _check_row_operators(
    row: _Row, operators: OperatorNames, serving: dict[_Place, set[str | None]]
) -> list[str]:
    """The operators a row names are defined in its directory, and serve what the row lists.

    Wrong:  | `sglang.kernels.ops.foo.bar` | `sglang.typo@1` | `kernels/foo/` |
    Right:  | `sglang.kernels.ops.foo.bar` | `sglang.bar@1` | `kernels/foo/` |
    """
    where, directory, named = row.written.where, row.written.directory, row.written.operators
    if named is None and row.place:
        return []
    if row.written.path not in operators:
        return [f"{where}: {directory} has no {layout.DECLARING}, so it is no operator's directory"]
    if not named:
        return [f"{where}: name the operators of {directory} in the {_OPERATOR_COLUMN} column"]
    defined = operators[row.written.path]
    if defined is None:
        return []
    errors = [
        f"{where}: {name} is no operator of {directory}{layout.DECLARING}"
        for name in named
        if name not in defined
    ]
    serves = serving.get(row.place, set()) if row.place else set()
    if row.place and serves and None not in serves and not set(named) <= serves:
        expected = ", ".join(sorted(map(str, serves)))
        errors.append(
            f"{where}: {row.place.name} is served by the operator {expected}, not {', '.join(named)}"
        )
    return errors


def _check_serving_operators(rows: list[_Row], serving: dict[_Place, set[str | None]]) -> list[str]:
    """Every operator that serves a name is in a row of that name.

    Wrong:  bar@1 serves the function up to 1.1 and bar@2 from 1.2 on, and the rows name bar@1 alone
    """
    named: dict[_Place, set[str]] = {}
    for row in rows:
        if row.place and row.written.operators:
            named.setdefault(row.place, set()).update(row.written.operators)
    return [
        f"{place.catalog}: name {operator}, which serves {place.name}, in its {_OPERATOR_COLUMN} column for"
        f" {place.directory}"
        for place, names in named.items()
        for operator in sorted(filter(None, serving.get(place, set())))
        if operator not in names
    ]


def _check_block_operators(
    catalogs: dict[Path, str], rows: list[_Row], operators: OperatorNames
) -> list[str]:
    """Every operator of a model is in a row of a table of the model's blocks.

    Right:  | MoE | `sglang.glm53_moe@1` | `models/glm53/layers/moe/` |
    """
    listed = {
        (row.written.path, name) for row in rows if not row.place for name in row.written.operators or ()
    }
    errors = []
    for catalog in sorted(catalogs):
        models = [
            Path(module)
            for module, spec in layout.MODULES.items()
            if spec.unit == "model" and Path(module).is_relative_to(PLUGINS / catalog.parent.name)
        ]
        for directory, names in sorted(operators.items()):
            if any(directory.is_relative_to(module) for module in models):
                errors += [
                    f"{catalog}: add {name} of {directory}/ to a table of its model's blocks"
                    for name in sorted(names or ())
                    if (directory, name) not in listed
                ]
    return errors


def _serving_operators(registrations: list[_Registration], trees: Trees) -> dict[_Place, set[str | None]]:
    """The operators declared for each name; None among them for one whose own name is computed."""
    serving: dict[_Place, set[str | None]] = {}
    for registration in registrations:
        declaration = registration.declaration
        if declaration.above_operator:
            constants = _module_constants(trees[declaration.path])
            serving.setdefault(registration.place, set()).add(_operator_name(declaration.cls, constants))
    return serving


def _operator_names(trees: Trees) -> OperatorNames:
    """The names of the operators in each operator.py."""
    names: OperatorNames = {}
    for path, tree in trees.items():
        if path.name != layout.DECLARING or not path.is_relative_to(PLUGINS):
            continue
        constants = _module_constants(tree)
        found = {
            _operator_name(node, constants)
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and _is_operator(node) and _values_in_class(node, "name")
        }
        written = {name for name in found if name is not None}
        names[path.parent] = None if None in found or _makes_classes(tree) else written
    return names


def _is_operator(cls: ast.ClassDef) -> bool:
    inherits = any(_last_part(ast.unparse(base)).endswith("Operator") for base in cls.bases)
    return inherits or bool(_values_in_class(cls, "definition"))


def _makes_classes(tree: ast.Module) -> bool:
    """Whether a file calls type(name, bases, members)."""
    return any(
        isinstance(node, ast.Call) and ast.unparse(node.func) == "type" and len(node.args) == 3
        for node in ast.walk(tree)
    )


def _operator_name(cls: ast.ClassDef | None, constants: dict[str, ast.expr]) -> str | None:
    """The name written in an operator's class, or in a module constant; None where it is computed."""
    for value in _values_in_class(cls, "name"):
        written = constants.get(ast.unparse(value), value)
        if isinstance(written, ast.Constant) and isinstance(written.value, str):
            return written.value
    return None


def _rows(catalog: Path, text: str) -> Iterator[_Row]:
    """What the tables of declarations and of models' blocks list. Other tables, as those of candidates, are
    left out, and so are the rows that _check_row_directories reports.
    """
    for row in _table_rows(catalog, text):
        if row.header == _BLOCK_HEADER:
            yield _Row(written=row, place=None)
            continue
        for module, naming in row.modules.items():
            if row.path.is_relative_to(module):
                for name in _names_in(_listed_name(row, naming)):
                    yield _Row(written=row, place=_Place(catalog, name, row.directory))


def _table_rows(catalog: Path, text: str) -> Iterator[_TableRow]:
    header: list[str] = []  # of the table the line is in; empty outside one
    for number, line in enumerate(_without_examples(text).splitlines(), 1):
        line = line.strip()
        if not line.startswith("|"):
            header = []
            continue
        cells = [_cell_text(cell) for cell in re.split(r"(?<!\\)\|", line[1:].removesuffix("|"))]
        if not header:
            header = cells
            continue
        if not set(line) - set("|-: "):  # the line below the header
            continue
        by_column = dict(zip(header, cells, strict=False))
        directory = next(filter(None, map(by_column.get, _DIRECTORY_COLUMNS)), None)
        if directory:
            yield _TableRow(
                catalog=catalog,
                line=number,
                header=header[0],
                cells=by_column,
                directory=directory.rstrip("/") + "/",
            )


def _without_examples(text: str) -> str:
    """The text with its code blocks and HTML comments blank, each line where it was."""
    examples = re.compile(r"^ *(```|~~~).*?^ *\1|<!--.*?-->", re.MULTILINE | re.DOTALL)
    return examples.sub(lambda example: "\n" * example[0].count("\n"), text)


def _cell_text(cell: str) -> str:
    """A cell without markup: [`foo`](foo.py) is foo."""
    without_links = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", cell)
    return without_links.replace("\\|", "|").strip().strip("`")


def _names_in(cell: str) -> list[str]:
    return [name.strip("` ") for name in cell.split("、")]


def _listed_name(row: _TableRow, naming: _Naming) -> str:
    """What a row lists, named as a declaration names it: vllm.layers.activation.Gelu for the file
    layers/activation.py and the class Gelu.
    """
    name = row.cells.get(naming.name_column or naming.table_header, "")
    if not naming.file_column:
        return name
    file = row.cells.get(naming.file_column, "").removesuffix(".py").replace("/", ".")
    return f"{naming.namespace}{file}.{name}"


# ---- references: is the answer computed without the code it checks? ----

_REFERENCE_MODULES = ("aklr.core.operator",)  # besides torch, _REFERENCE_STDLIB and its own directory
_REFERENCE_STDLIB = {
    "__future__",
    "abc",
    "bisect",
    "cmath",
    "collections",
    "contextlib",
    "copy",
    "dataclasses",
    "decimal",
    "enum",
    "fractions",
    "functools",
    "heapq",
    "itertools",
    "math",
    "numbers",
    "operator",
    "re",
    "statistics",
    "string",
    "struct",
    "types",
    "typing",
    "warnings",
    "weakref",
}
_FORBIDDEN_TORCH = ("torch.library", "torch.utils.cpp_extension", "torch.compile")
_FORBIDDEN_BUILTINS = {"__import__", "compile", "eval", "exec"}
_PYTORCH_OP_NAMESPACES = {"aten", "prims"}
_CRITERION_CLASSES = {"SNRCriterion", "ToleranceCriterion"}

_Function = ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda


def check_reference_independence(files: dict[Path, str]) -> list[str]:
    """Every reference.py, and each file of its directory that it imports, computes with PyTorch's own
    operators. A criterion that nothing explains is written to stderr for review, and is no error.
    """
    trees = _parse(files)
    units = _units(trees)
    references = [path for path in trees if path.name == "reference.py" and _unit_of(path, units)]

    def in_same_unit(path: Path, file: Path) -> bool:
        return _unit_of(file, units) == _unit_of(path, units)

    errors = []
    for path in sorted(_files_reached(references, trees, _nodes_that_run, in_same_unit)):
        errors += _check_reference_imports(path, trees, _unit_of(path, units))
        errors += _check_reference_names(path, trees[path])
    for path in references:
        for line in _unexplained_criteria(files[path], trees[path]):
            sys.stderr.write(f"review: {path}:{line}: verify the rationale for the local criterion\n")
    return errors


def _check_reference_imports(path: Path, trees: Trees, unit: Path | None) -> list[str]:
    """A reference imports a few modules of the standard library, torch, aklr.core.operator, and files of its
    own directory other than the baseline and the kernels.

    Wrong:  import numpy
    Wrong:  from .baseline import run
    Right:  from .shapes import split_gate
    """
    return [
        _reference_error(path, node.lineno, name)
        for node in _nodes_that_run(trees[path])
        if isinstance(node, ast.Import | ast.ImportFrom)
        for name in _names_imported_by(node)
        if not _reference_may_import(_absolute_name(path, name), unit, trees)
    ]


def _check_reference_names(path: Path, tree: ast.Module) -> list[str]:
    """A reference uses nothing of torch that runs other code than PyTorch's, by whatever name it calls it,
    and no builtin that runs a string.

    Wrong:  ops = torch.ops; ops.aiter.gemm(x)
    Wrong:  getattr(torch.ops, name)(x)
    Wrong:  eval(expression)
    Right:  torch.nn.functional.silu(x)
    """
    forbidden = _forbidden_uses(tree, {}, _conditions_never_true(tree))
    return [_reference_error(path, line, name) for line, name in sorted(set(forbidden))]


def _reference_error(path: Path, line: int, name: str) -> str:
    return f"{path}:{line}: reference code depends on {name}, use independent PyTorch"


def _reference_may_import(name: str, unit: Path | None, trees: Trees) -> bool:
    """name is absolute, unit is the reference's own directory."""
    parts = name.split(".")
    if unit and Path(*parts).is_relative_to(unit):
        below = parts[len(unit.parts) :]
        for depth in range(1, len(below)):
            file = unit.joinpath(*below[:depth]).with_suffix(".py")
            if file in trees:  # what follows is a name in that file, and may well be `baseline`
                below = below[:depth]
                break
        return "baseline" not in below and "impls" not in below
    if parts[0] == "torch":
        return not _forbidden_torch(name)
    return parts[0] in _REFERENCE_STDLIB or _is_in_module(name, _REFERENCE_MODULES)


def _forbidden_torch(name: str) -> str:
    """The part of a name that a reference may not use, or "": torch.ops.aiter of torch.ops.aiter.gemm, and
    torch._C of torch._C._nn.gelu.
    """
    parts = name.split(".")
    if parts[0] != "torch":
        return ""
    if parts[1:2] == ["ops"] and len(parts) > 2 and parts[2] not in _PYTORCH_OP_NAMESPACES:
        return ".".join(parts[:3])
    for index, part in enumerate(parts):
        is_dunder = part.startswith("__") and part.endswith("__")
        if part.startswith("_") and not is_dunder:
            return ".".join(parts[: index + 1])
    return next((module for module in _FORBIDDEN_TORCH if _is_in_module(name, (module,))), "")


def _forbidden_uses(scope: ast.AST, outer: dict[str, str], never: set[str]) -> list[tuple[int, str]]:
    """The line and the name of each forbidden use in a file or a function, and in the functions in it.

    aliases has what each name stands for as the code is read from top to bottom: torch.ops for ops after
    `ops = torch.ops`, and "" for what is not of torch. A function starts with those its surroundings end
    with, as it is called after they have run.
    """
    aliases = dict(outer)
    if isinstance(scope, _Function):
        aliases |= {node.arg: "" for node in ast.walk(scope.args) if isinstance(node, ast.arg)}
    found: list[tuple[int, str]] = []
    functions: list[_Function] = []

    def read(node: ast.AST) -> None:
        for child in _children_that_run(node, never):
            if isinstance(child, _Function):
                functions.append(child)
                if not isinstance(child, ast.Lambda) and not isinstance(node, ast.ClassDef):
                    aliases[child.name] = ""
                continue
            forbidden = _forbidden_use(child, aliases)
            if forbidden:
                found.append((child.lineno, forbidden))  # type: ignore[attr-defined]  # an expression
            read(child)
            _follow_binding(child, aliases)

    read(scope)
    for function in functions:
        found += _forbidden_uses(function, aliases, never)
    return found


def _forbidden_use(node: ast.AST, aliases: dict[str, str]) -> str:
    """The name of what a node uses and a reference may not, or ""."""
    if isinstance(node, ast.Name):
        is_builtin = isinstance(node.ctx, ast.Load) and node.id not in aliases
        return node.id if is_builtin and node.id in _FORBIDDEN_BUILTINS else ""
    if _is_getattr(node) and not isinstance(node.args[1], ast.Constant):
        return "torch.ops.<computed>" if _full_name(node.args[0], aliases) == "torch.ops" else ""
    if isinstance(node, ast.Attribute) or _is_getattr(node):
        return _forbidden_torch(_full_name(node, aliases))
    return ""


def _follow_binding(node: ast.AST, aliases: dict[str, str]) -> None:
    """Updates aliases where a node imports or assigns something."""
    if isinstance(node, ast.Import | ast.ImportFrom):
        aliases |= _bindings_of_import(node)
        return
    if not isinstance(node, ast.Assign | ast.AnnAssign | ast.NamedExpr) or not node.value:
        return
    pending = [(target, node.value) for target in _targets(node)]
    while pending:
        target, value = pending.pop()
        if isinstance(target, ast.Name):
            name = _full_name(value, aliases)
            aliases[target.id] = name if name.split(".")[0] == "torch" else ""
        elif isinstance(target, ast.Tuple | ast.List):  # a, b = torch.ops, x
            values = value.elts if isinstance(value, ast.Tuple | ast.List) else []
            if len(values) != len(target.elts):
                values = [value] * len(target.elts)
            pending += zip(target.elts, values, strict=True)


def _full_name(node: ast.expr, aliases: dict[str, str]) -> str:
    """What an expression names, or "": torch.ops.aiter for getattr(ops, "aiter") where ops is torch.ops."""
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.NamedExpr):
        return _full_name(node.value, aliases)
    if isinstance(node, ast.Attribute):
        owner, attribute = _full_name(node.value, aliases), node.attr
    elif _is_getattr(node) and isinstance(node.args[1], ast.Constant):
        owner, attribute = _full_name(node.args[0], aliases), str(node.args[1].value)
    else:
        return ""
    return f"{owner}.{attribute}" if owner else ""


def _is_getattr(node: ast.AST) -> TypeGuard[ast.Call]:
    return isinstance(node, ast.Call) and ast.unparse(node.func) == "getattr" and len(node.args) >= 2


def _unexplained_criteria(source: str, tree: ast.Module) -> Iterator[int]:
    """The line of each criterion a reference sets with no comment or docstring on it or right before it.

    Right:  # the engine rounds here, which costs 3 dB
            criteria = {"out": {torch.float16: SNRCriterion(...)}}
    """
    lines = source.splitlines()
    docstring_ends = {
        node.end_lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    }
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign | ast.AnnAssign) or not _makes_criterion(node):
            continue
        before = node.lineno - 1  # the line before it that is not blank, counted from 1; 0 for none
        while before > 0 and not lines[before - 1].strip():
            before -= 1
        nearby = lines[max(0, before - 1) : node.end_lineno]
        has_comment = any(line.partition("#")[2].strip() for line in nearby)
        if before not in docstring_ends and not has_comment:
            yield node.lineno


def _makes_criterion(assignment: ast.Assign | ast.AnnAssign) -> bool:
    return any(
        isinstance(node, ast.Call) and _last_part(ast.unparse(node.func)) in _CRITERION_CLASSES
        for node in ast.walk(assignment)
    )


# ---- load-time imports: does an operator load where the engine is missing? ----

_OPERATOR_FILES = {"baseline.py", "initializer.py", "operator.py", "reference.py"}
_LOAD_TIME_MODULES = ("aklr", "torch")  # besides the standard library


def check_lazy_engine_imports(files: dict[Path, str]) -> list[str]:
    """Every operator's files load without an engine, and so do the packages they are in and the files of
    aklr/plugins they import. The plugin of another engine, lint and Evaluation load them too.
    """
    trees = _parse(files)
    units = _units(trees)
    operator_files = [path for path in trees if path.name in _OPERATOR_FILES and _unit_of(path, units)]
    packages = {
        directory / "__init__.py"
        for path in operator_files
        for directory in path.parents
        if directory.is_relative_to(PLUGINS)
    }
    starts = [*operator_files, *(packages & trees.keys())]

    def in_plugins(_: Path, file: Path) -> bool:
        return file.is_relative_to(PLUGINS)

    errors = []
    for path in sorted(_files_reached(starts, trees, _nodes_that_run_on_load, in_plugins)):
        errors += _check_load_time_imports(path, trees[path])
    return errors


def _check_load_time_imports(path: Path, tree: ast.Module) -> list[str]:
    """What runs when a file loads imports only the standard library, torch and AKLR.

    Wrong:  from sgl_kernel import foo         at the top of baseline.py
    Wrong:  def run(x, op=__import__("aiter"))  a default is computed when the file loads
    Right:  from sgl_kernel import foo         in the function that calls foo
    """
    return [
        f"{path}:{found.line}: defer the {found.name} import to where it is used: an operator's files load"
        " where an engine or a library of its is missing"
        for found in _imports(path, tree, _nodes_that_run_on_load(tree))
        if not _may_load(found.name)
    ]


def _may_load(name: str) -> bool:
    is_relative = name.startswith(".")
    is_standard = name.split(".")[0] in sys.stdlib_module_names
    return is_relative or is_standard or _is_in_module(name, _LOAD_TIME_MODULES)


# ---- boundaries: does each directory keep to its own code? ----


def check_unit_boundaries(files: dict[Path, str]) -> list[str]:
    """No operator or model imports another's code, and the framework imports none of theirs."""
    trees = _parse(files)
    units = _units(trees)
    errors = []
    for path, tree in trees.items():
        own = _unit_of(path, units)
        if own or any(path.is_relative_to(directory) for directory in FRAMEWORK):
            errors += _check_unit_imports(path, tree, own, units)
    return errors


def _check_unit_imports(path: Path, tree: ast.Module, own: Path | None, units: set[Path]) -> list[str]:
    """A file imports no code of a unit other than its own, in a function's body neither.

    Wrong:  from aklr.plugins.sglang.layers.activation import reference   in sglang/kernels/foo/operator.py
    Right:  from .layers.moe import operator                              in sglang/models/glm53/model.py
    Right:  from aklr.plugins.sglang import sgl_model                     the framework's
    """
    names: dict[tuple[int, Path], str] = {}  # what is imported, by its line and the unit it is of
    for found in _imports(path, tree, ast.walk(tree)):
        for module in found.modules:
            unit = _unit_of(Path(*module), units)
            if unit and unit != own:
                names.setdefault((found.line, unit), found.name)
    rule = f"{own}/ imports no other directory's code" if own else "aklr/core and aklr/evaluation import none"
    return [
        f"{path}:{line}: {name} is code of {unit}/, and {rule}: see {layout.RULES}, section 5"
        for (line, unit), name in sorted(names.items(), key=lambda item: (item[0][0], str(item[0][1])))
    ]


# ---- sglang's layers: what may the file of the subclasses do? ----

_LAYERS = PLUGINS / "sglang/layers"
# what runs a kernel that evaluation did not qualify for the call, or a part of a method
_AROUND_DISPATCHER = (
    "aiter", "vllm", "triton", "flydsl", "ctypes", "aklr.core.kernel", "sglang.kernels",
)  # fmt: skip


def check_layers(files: dict[Path, str]) -> list[str]:
    """A layer.py takes kernels from dispatcher or select alone, and replaces no method of sglang's: it
    takes a class over with sgl_layer.
    """
    return [
        f"{path}:{line}: {what}: see {_LAYERS}/README.md, section 3"
        for path, tree in _parse(files).items()
        if path.is_relative_to(_LAYERS) and path.name == "layer.py"
        for line, what in (*_ways_around_dispatcher(path, tree), *_replaced_methods(path, tree))
    ]


def _ways_around_dispatcher(path: Path, tree: ast.Module) -> Iterator[tuple[int, str]]:
    """Wrong:  from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn
    Right:  from aklr.core.runtime import select, and super()._convolve_prefill(...) where it picks none
    """
    for found in _imports(path, tree, ast.walk(tree)):
        if _is_in_module(found.name, _AROUND_DISPATCHER):
            yield (
                found.line,
                f"a layer.py does not import {found.name}: its kernels come from dispatcher or select, and"
                " sglang's run in sglang's own method",
            )


# ---- mono kernels: what may a model's own files do? ----

_MONOKERNELS = PLUGINS / "sglang/monokernels"
_RUN_SGLANG = ("baseline.py", "initializer.py")  # as sglang does, by whatever that takes: not checked
# what runs a kernel, or switches one, without choose_kernels
_AROUND_CHOOSE_KERNELS = (
    "aiter", "vllm", "triton", "flydsl", "ctypes", "os", "aklr.core.runtime", "aklr.core.platform.env",
)  # fmt: skip


def check_monokernels(files: dict[Path, str]) -> list[str]:
    """A mono model's __init__.py declares it and does nothing else. The other files of its directory take
    AKLR's kernels from choose_kernels alone, and replace no method of sglang's.
    """
    errors = []
    for path, tree in _parse(files).items():
        below = path.relative_to(_MONOKERNELS).parts if path.is_relative_to(_MONOKERNELS) else ()
        if len(below) < 2 or path.name in _RUN_SGLANG:
            continue
        if below[1] == "__init__.py":
            found = _more_than_declarations(tree)
        else:
            found = [*_ways_around_choose_kernels(path, tree), *_replaced_methods(path, tree)]
        errors += [f"{path}:{line}: {what}: see {_MONOKERNELS}/README.md, section 3" for line, what in found]
    return errors


def _more_than_declarations(tree: ast.Module) -> Iterator[tuple[int, str]]:
    """Wrong:  CONFIG = {"hidden_size": 6144}
    Right:  from aklr.plugins.sglang.monokernels import sgl_monokernel, and sgl_monokernel(...)
    """
    for node in tree.body:
        value = node.value if isinstance(node, ast.Expr) else None
        is_docstring = isinstance(value, ast.Constant)
        declares = isinstance(value, ast.Call) and ast.unparse(value.func) == "sgl_monokernel"
        imports = isinstance(node, ast.ImportFrom) and [item.name for item in node.names] == [
            "sgl_monokernel"
        ]
        if not (is_docstring or declares or imports):
            yield node.lineno, "this file only calls sgl_monokernel: sglang loads it whatever model it serves"


def _ways_around_choose_kernels(path: Path, tree: ast.Module) -> Iterator[tuple[int, str]]:
    """Wrong:  from aklr.core.runtime import dispatcher
    Why:    with no kernel for a call, it runs sglang's own code, and nobody is told.
    Right:  from aklr.plugins.sglang.monokernels.choose import choose_kernels
    """
    for found in _imports(path, tree, ast.walk(tree)):
        if _is_in_module(found.name, _AROUND_CHOOSE_KERNELS):
            yield (
                found.line,
                f"a mono model does not import {found.name}: its kernels come from choose_kernels, and it"
                " reads no switch of its own",
            )


def _replaced_methods(path: Path, tree: ast.Module) -> Iterator[tuple[int, str]]:
    """Wrong:  layer.forward = forward; LogitsProcessor._get_logits = mine; setattr(model, name, mine)
    Right:  model.forward = forward   in draft.py: sglang's entry hands no step of a draft model over
    Right:  output.hidden_states = x  a value, not a method
    """
    imported = _imported_names_of(tree)
    functions = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node.func) in ("setattr", "delattr"):
            changed = [ast.unparse(node)] if ast.unparse(node.args[0]) != "self" else []
        elif isinstance(node, ast.Assign | ast.AnnAssign) and node.value:
            is_function = isinstance(node.value, ast.Lambda) or ast.unparse(node.value) in functions
            changed = [
                ast.unparse(target)
                for target in _targets(node)
                if isinstance(target, ast.Attribute)
                and ast.unparse(target.value) != "self"
                and (is_function or target.attr == "forward" or _root(target) in imported)
            ]
        else:
            continue
        for what in changed:
            if (path.name, what) != ("draft.py", "model.forward"):
                yield (
                    node.lineno,
                    f"{what} changes an object of sglang's: take it over in sglang/kernels, sglang/layers or"
                    " sglang/models instead",
                )


def _root(node: ast.expr) -> str:
    """The name an expression begins with: a for a.b[0].c."""
    while isinstance(node, ast.Attribute | ast.Subscript):
        node = node.value
    return ast.unparse(node)


# ---- units: which operator or model is a file of? ----


def _units(paths: Iterable[Path]) -> set[Path]:
    """The directories of the operators and the models that the paths are in: each with an operator.py where
    the module follows the engine's source files, and each right under the module elsewhere.
    """
    units = set()
    for path in paths:
        module = next((module for module in layout.MODULES if path.is_relative_to(module)), None)
        if module is None:
            continue
        below = path.relative_to(module).parts
        if len(below) < 2:  # right in the module's directory: the framework's
            continue
        if layout.MODULES[module].layout != "by_source_file":
            units.add(Path(module, below[0]))
        elif path.name == layout.DECLARING:
            units.add(path.parent)
    return units


def _unit_of(path: Path, units: set[Path]) -> Path | None:
    """The innermost unit that a file or a directory is in."""
    around = [unit for unit in units if path.is_relative_to(unit)]
    return max(around, key=lambda unit: len(unit.parts), default=None)


# ---- imports: what does a file import, and what does that load? ----

_IMPORT_CALLS = {"__import__", "importlib.import_module"}


@dataclass(frozen=True, kw_only=True)
class _Import:
    line: int
    name: str  # as it is written, a relative one with its dots
    modules: list[tuple[str, ...]]  # what it may load: a and a.b for `from a import b`, b may be a module


def _imports(path: Path, tree: ast.Module, nodes: Iterable[ast.AST]) -> Iterator[_Import]:
    """The imports among some nodes of a file. import_module("a.b") is one too."""
    imported = _imported_names_of(tree)
    for node in nodes:
        if isinstance(node, ast.Import):
            for item in node.names:
                yield _Import(line=node.lineno, name=item.name, modules=[tuple(item.name.split("."))])
        elif isinstance(node, ast.Call):
            name = _module_of_import_call(node, imported)
            module = _absolute_name(path, name)
            if module:
                yield _Import(line=node.lineno, name=name, modules=[tuple(module.split("."))])
        elif isinstance(node, ast.ImportFrom) and node.level <= len(path.parents):
            package = path.parents[node.level - 1].parts if node.level else ()
            parent = (*package, *(node.module.split(".") if node.module else ()))
            for item, name in zip(node.names, _names_imported_by(node), strict=True):
                yield _Import(line=node.lineno, name=name, modules=[parent, (*parent, item.name)])


def _names_imported_by(node: ast.Import | ast.ImportFrom) -> list[str]:
    """The full name of each thing imported, a relative one with its dots: ..common.pack."""
    if isinstance(node, ast.Import):
        return [item.name for item in node.names]
    prefix = "." * node.level + (f"{node.module}." if node.module else "")
    return [prefix + item.name for item in node.names]


def _bindings_of_import(node: ast.Import | ast.ImportFrom) -> dict[str, str]:
    """What each name an import binds stands for: `import a.b` binds a, `import a.b as c` binds c to a.b."""
    bindings = {}
    for item, name in zip(node.names, _names_imported_by(node), strict=True):
        if isinstance(node, ast.Import) and not item.asname:
            root = item.name.split(".")[0]
            bindings[root] = root
        else:
            bindings[item.asname or item.name] = name
    return bindings


def _imported_names_of(tree: ast.Module) -> dict[str, str]:
    """What each name that a file imports, at whatever depth, stands for."""
    imported = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            imported |= _bindings_of_import(node)
    return imported


def _module_of_import_call(call: ast.Call, imported: dict[str, str]) -> str:
    """The module that import_module("a.b") or __import__("a.b") loads, or "" for another call and for a name
    that is computed. A relative one is made absolute where its package is written out, and keeps its dots
    where that is __package__.
    """
    root, _, rest = ast.unparse(call.func).partition(".")
    function = imported.get(root, root) + (f".{rest}" if rest else "")
    if function not in _IMPORT_CALLS:
        return ""
    keywords = {keyword.arg: keyword.value for keyword in call.keywords}
    name = _string(call.args[0] if call.args else keywords.get("name"))
    if not name or not name.startswith("."):
        return name or ""
    package = call.args[1] if len(call.args) > 1 else keywords.get("package")
    written = _string(package)
    if written is not None:
        parts = written.split(".")
        kept = parts[: len(parts) - _dots(name) + 1]
        return ".".join([*kept, *filter(None, name.split("."))])
    return name if package is not None and ast.unparse(package) == "__package__" else ""


def _string(node: ast.expr | None) -> str | None:
    """The string a node writes out; None where it does not."""
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _absolute_name(path: Path, name: str) -> str:
    """The name without its dots, as a file at path means it; "" where they lead out of the repository."""
    level = _dots(name)
    if not level:
        return name
    if level > len(path.parents):
        return ""
    return ".".join([*path.parents[level - 1].parts, *filter(None, name[level:].split("."))])


def _dots(name: str) -> int:
    return len(name) - len(name.lstrip("."))


def _files_reached(
    starts: list[Path],
    trees: Trees,
    nodes_of: Callable[[ast.Module], Iterator[ast.AST]],
    follow: Callable[[Path, Path], bool],
) -> set[Path]:
    """The files in starts, and those they import, directly or through another. nodes_of gives the nodes of a
    file whose imports count, and follow says whether to go from one file to another.
    """
    reached = set(starts)
    pending = list(reached)
    while pending:
        path = pending.pop()
        tree = trees[path]
        for found in _imports(path, tree, nodes_of(tree)):
            for module in found.modules:
                for file in _files_loaded_by(path, module, trees):
                    if file not in reached and follow(path, file):
                        reached.add(file)
                        pending.append(file)
    return reached


def _files_loaded_by(path: Path, module: tuple[str, ...], trees: Trees) -> Iterator[Path]:
    """The files that run when the file at path imports a module: the module's, and the __init__.py of each
    package around it. Those around path itself have run already.
    """
    for depth in range(1, len(module) + 1):
        location = Path(*module[:depth])
        for file in (Path(f"{location}.py"), location / "__init__.py"):
            has_run = file.name == "__init__.py" and path.is_relative_to(file.parent)
            if file in trees and not has_run:
                yield file


# ---- syntax trees: what does a file run, and what does it write out? ----


def _parse(files: dict[Path, str]) -> Trees:
    """The Python files. One that does not parse is left to _check_syntax."""
    trees = {}
    for path, source in files.items():
        if path.suffix == ".py":
            try:
                trees[path] = ast.parse(source, filename=str(path))
            except SyntaxError:
                continue
    return trees


def _nodes_that_run(tree: ast.Module) -> Iterator[ast.AST]:
    """The nodes of a file, those in functions too, without the branches that never run."""
    never = _conditions_never_true(tree)
    pending: list[ast.AST] = [tree]
    while pending:
        node = pending.pop()
        yield node
        pending += _children_that_run(node, never)


def _nodes_that_run_on_load(tree: ast.Module) -> Iterator[ast.AST]:
    """The nodes that run when a file is imported. Of a function those are its decorators and its defaults,
    and its body where the file calls it.
    """
    never = _conditions_never_true(tree)
    not_called = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    pending: list[ast.AST] = list(tree.body)
    while pending:
        node = pending.pop()
        yield node
        if isinstance(node, _Function):
            pending += [*node.args.defaults, *filter(None, node.args.kw_defaults)]
            if not isinstance(node, ast.Lambda):
                pending += node.decorator_list
        else:
            pending += _children_that_run(node, never)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in not_called:
            pending += _statements_every_call_runs(not_called.pop(node.func.id))


def _statements_every_call_runs(function: ast.FunctionDef) -> list[ast.stmt]:
    """The statements of a function outside its branches and loops, up to one that may return or raise."""
    if any(isinstance(node, ast.Yield | ast.YieldFrom) for node in ast.walk(function)):
        return []  # calling a generator runs nothing
    statements: list[ast.stmt] = []
    for statement in function.body:
        if not isinstance(statement, ast.If | ast.For | ast.While | ast.Match):
            statements.append(statement)
        elif any(isinstance(node, ast.Return | ast.Raise) for node in ast.walk(statement)):
            break
    return statements


def _children_that_run(node: ast.AST, never: set[str]) -> list[ast.AST]:
    """The nodes right under a node. Of an if whose condition is known, only the branch it takes."""
    if isinstance(node, ast.If):
        value = _known_value(node.test, never)
        if value is not None:
            return [node.test, *(node.body if value else node.orelse)]
    return list(ast.iter_child_nodes(node))


def _known_value(condition: ast.expr, never: set[str]) -> bool | None:
    """What a condition is whenever the file is imported; None where that depends."""
    if ast.unparse(condition) in never:
        return False
    if isinstance(condition, ast.Constant):
        return bool(condition.value)
    if isinstance(condition, ast.UnaryOp) and isinstance(condition.op, ast.Not):
        value = _known_value(condition.operand, never)
        return None if value is None else not value
    if isinstance(condition, ast.BoolOp):
        values = [_known_value(value, never) for value in condition.values]
        decisive = isinstance(condition.op, ast.Or)  # one True makes an or true, one False an and false
        if decisive in values:
            return decisive
        return None if None in values else not decisive
    return None


def _conditions_never_true(tree: ast.Module) -> set[str]:
    """The conditions that are false whenever a file is imported, as the file writes them: that it runs as a
    script, and TYPE_CHECKING, of typing or set to False in the file.
    """
    conditions = {"__name__ == '__main__'"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            modules = [item.asname or item.name for item in node.names if item.name == "typing"]
            conditions |= {f"{module}.TYPE_CHECKING" for module in modules}
        elif isinstance(node, ast.ImportFrom) and node.module == "typing":
            conditions |= {item.asname or item.name for item in node.names if item.name == "TYPE_CHECKING"}
    value = _module_constants(tree).get("TYPE_CHECKING")
    if isinstance(value, ast.Constant) and value.value is False:
        conditions.add("TYPE_CHECKING")
    return conditions


def _module_constants(tree: ast.Module) -> dict[str, ast.expr]:
    """What a file assigns to each name at its top level."""
    return {
        target.id: node.value
        for node in tree.body
        if isinstance(node, ast.Assign | ast.AnnAssign) and node.value
        for target in _targets(node)
        if isinstance(target, ast.Name)
    }


def _values_in_class(cls: ast.ClassDef | None, name: str) -> list[ast.expr]:
    """What the body of a class assigns to a name."""
    return [
        node.value
        for node in (cls.body if cls else [])
        if isinstance(node, ast.Assign | ast.AnnAssign)
        and node.value
        and any(isinstance(target, ast.Name) and target.id == name for target in _targets(node))
    ]


def _targets(node: ast.Assign | ast.AnnAssign | ast.NamedExpr) -> list[ast.expr]:
    return node.targets if isinstance(node, ast.Assign) else [node.target]


def _last_part(name: str) -> str:
    return name.rpartition(".")[2]


def _is_in_module(name: str, modules: tuple[str, ...]) -> bool:
    """Whether a name is one of the modules or in one."""
    return any(name == module or name.startswith(f"{module}.") for module in modules)


if __name__ == "__main__":
    sys.exit(main())
