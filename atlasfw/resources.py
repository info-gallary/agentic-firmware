"""Where the shipped modules, templates and examples live.

In a source checkout they sit beside the package; in an installed wheel they
are packed inside it under `_shipped/` (see pyproject.toml). Everything that
needs one of them goes through `RESOURCE_ROOT`.
"""
from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
_SHIPPED = PACKAGE_ROOT / "_shipped"
RESOURCE_ROOT = _SHIPPED if _SHIPPED.is_dir() else PACKAGE_ROOT.parent

MODULES_DIR = RESOURCE_ROOT / "modules"
TEMPLATES_DIR = RESOURCE_ROOT / "templates"
EXAMPLES_DIR = RESOURCE_ROOT / "examples"
