import importlib

import pytest

SUBPACKAGES = ["ingest", "features", "models", "evaluation", "simulation"]


def test_package_imports():
    import soccer_model  # noqa: F401


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackages_import(name):
    importlib.import_module(f"soccer_model.{name}")
