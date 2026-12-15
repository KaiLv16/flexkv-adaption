"""Static AST guard for Cython release-mode compatibility across ``flexkv/``.

Release builds in ``setup.py`` cythonize ``flexkv/**/*.py`` with:
  - ``language_level=3``
  - ``boundscheck=False``
  - ``wraparound=False``
  - ``initializedcheck=False``
  - Cython 3's default ``annotation_typing=True``

Under those directives:
  1. Literal negative subscripts (e.g. ``arr[-1]``) bypass wraparound on
     Cython-optimized containers/indices and crash or mis-index at runtime.
  2. Non-``Optional`` parameter annotations with ``= None`` defaults, concrete
     ``set[...]`` annotations with ``= frozenset()`` defaults, or builtin
     scalar annotations whose bodies explicitly accept ``None`` cause Cython 3
     to emit strict ``TypeError`` checks at call boundaries.
"""

from __future__ import annotations

import ast
import fnmatch
from pathlib import Path
from typing import Iterator, List, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
FLEXKV_ROOT = REPO_ROOT / "flexkv"

# Mirrors ``excluded_files`` in setup.py.
EXCLUDED_GLOBS = (
    "flexkv/**/__init__.py",
    "flexkv/**/test_*.py",
    "flexkv/**/benchmark_*.py",
    "flexkv/benchmark/**/*.py",
    "flexkv/benchmark/test_kvmanager.py",
    "flexkv/transfer/ce_replay.py",
)

STRICT_SCALAR_ANNOTATIONS = frozenset(
    {"int", "float", "bool", "str", "bytes", "list", "dict", "set", "tuple"}
)


def _is_excluded(rel_path: str) -> bool:
    for pattern in EXCLUDED_GLOBS:
        if fnmatch.fnmatch(rel_path, pattern):
            return True
        # fnmatch does not collapse ``**/`` for top-level files like ``flexkv/__init__.py``
        if "/**/" in pattern and fnmatch.fnmatch(rel_path, pattern.replace("/**/", "/")):
            return True
    return False


def _cythonized_python_files() -> Iterator[Tuple[Path, str, str]]:
    for path in sorted(FLEXKV_ROOT.rglob("*.py")):
        rel_path = path.relative_to(REPO_ROOT).as_posix()
        if _is_excluded(rel_path):
            continue
        yield path, rel_path, path.read_text(encoding="utf-8")


def _header_directives(source: str) -> str:
    header_lines: List[str] = []
    for line in source.splitlines()[:10]:
        stripped = line.strip()
        if stripped.startswith("#") or not stripped:
            header_lines.append(stripped)
        else:
            break
    return " ".join(header_lines)


def _annotation_allows_none(ann: str) -> bool:
    return (
        ann.startswith("Optional[")
        or "None" in ann
        or ann in ("Any", "object")
    )


def _iter_param_defaults(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> Iterator[Tuple[ast.arg, ast.expr | None]]:
    args = node.args
    positional = list(args.posonlyargs) + list(args.args)
    offset = len(positional) - len(args.defaults)
    for idx, arg in enumerate(positional):
        default = args.defaults[idx - offset] if idx >= offset else None
        yield arg, default
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        yield arg, default


def _body_checks_param_is_none(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    param_name: str,
) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Compare) and len(child.ops) == 1 and len(child.comparators) == 1:
            op = child.ops[0]
            if not isinstance(op, (ast.Is, ast.IsNot)):
                continue
            left, right = child.left, child.comparators[0]
            if (
                isinstance(left, ast.Name)
                and left.id == param_name
                and isinstance(right, ast.Constant)
                and right.value is None
            ):
                return True
            if (
                isinstance(right, ast.Name)
                and right.id == param_name
                and isinstance(left, ast.Constant)
                and left.value is None
            ):
                return True
    return False


def test_no_negative_subscripts_under_wraparound_false() -> None:
    violations: List[str] = []
    for path, rel_path, source in _cythonized_python_files():
        if "wraparound=True" in _header_directives(source):
            continue
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Subscript):
                continue
            sl = node.slice
            if (
                isinstance(sl, ast.UnaryOp)
                and isinstance(sl.op, ast.USub)
                and isinstance(sl.operand, ast.Constant)
                and isinstance(sl.operand.value, int)
            ):
                violations.append(f"{rel_path}:{node.lineno}: {ast.unparse(node)}")
    assert not violations, (
        "Negative integer subscripts break under Cython wraparound=False:\n"
        + "\n".join(violations)
    )


def test_no_annotation_typing_none_or_frozenset_mismatches() -> None:
    violations: List[str] = []
    for path, rel_path, source in _cythonized_python_files():
        if "annotation_typing=False" in _header_directives(source):
            continue
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for arg, default in _iter_param_defaults(node):
                if arg.annotation is None:
                    continue
                ann = ast.unparse(arg.annotation)
                if (
                    isinstance(default, ast.Constant)
                    and default.value is None
                    and not _annotation_allows_none(ann)
                ):
                    violations.append(
                        f"{rel_path}:{arg.lineno}: {node.name}({arg.arg}: {ann} = None)"
                    )
                if (
                    isinstance(default, ast.Call)
                    and isinstance(default.func, ast.Name)
                    and default.func.id == "frozenset"
                    and (
                        ann == "set"
                        or ann.startswith("set[")
                        or ann == "Set"
                        or ann.startswith("Set[")
                    )
                ):
                    violations.append(
                        f"{rel_path}:{arg.lineno}: {node.name}({arg.arg}: {ann} = frozenset())"
                    )
                if ann in STRICT_SCALAR_ANNOTATIONS and _body_checks_param_is_none(
                    node, arg.arg
                ):
                    violations.append(
                        f"{rel_path}:{arg.lineno}: {node.name}({arg.arg}: {ann}) checks `is None`"
                    )
    assert not violations, (
        "Parameter annotations incompatible with Cython 3 annotation_typing=True:\n"
        + "\n".join(violations)
    )
