"""Guard against imports of the removed ``geoprior.nn`` package."""

from __future__ import annotations

import ast
from pathlib import Path

import geoprior

PKG = Path(geoprior.__file__).resolve().parent


def _stale_imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            mods = [node.module]
        elif isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        else:
            continue
        for mod in mods:
            if mod == "geoprior.nn" or mod.startswith(
                "geoprior.nn."
            ):
                bad.append(f"{path.name}:{node.lineno} {mod}")
    return bad


def test_no_geoprior_nn_imports():
    bad = []
    for path in PKG.rglob("*.py"):
        bad.extend(_stale_imports(path))
    assert not bad, "stale geoprior.nn imports: " + ", ".join(bad)


def test_natutils_model_helpers_import():
    from geoprior.models import GeoPriorSubsNet
    from geoprior.models.keras_metrics import coverage80_fn
    from geoprior.models.losses import make_weighted_pinball
    from geoprior.models.utils import prepare_pinn_data_sequences

    assert all(
        callable(o)
        for o in (
            GeoPriorSubsNet,
            coverage80_fn,
            make_weighted_pinball,
            prepare_pinn_data_sequences,
        )
    )
