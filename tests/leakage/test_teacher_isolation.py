"""Öğretmen izolasyonu (CLAUDE.md kural 2): dtb.models.teacher yalnız offline eğitim hattından
(validation/) ve kendi paketinden import edilebilir."""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "dtb"
TEACHER = "dtb.models.teacher"
ALLOWED = (SRC / "models" / "teacher", SRC / "validation")


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{a.name}" for a in node.names)
    return names


def test_teacher_not_imported_outside_training() -> None:
    offenders = []
    for py in SRC.rglob("*.py"):
        if any(py.is_relative_to(a) for a in ALLOWED):
            continue
        if any(n == TEACHER or n.startswith(TEACHER + ".") for n in _imports(py)):
            offenders.append(str(py.relative_to(SRC)))
    assert offenders == []


def test_no_teacher_columns_in_features() -> None:
    text = (SRC / "features" / "engine.py").read_text(encoding="utf-8")
    assert "teacher" not in text.lower()
