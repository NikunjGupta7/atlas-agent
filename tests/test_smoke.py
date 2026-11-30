from importlib.metadata import version

import atlas


def test_package_imports() -> None:
    assert atlas.__name__ == "atlas"


def test_version_matches_pyproject() -> None:
    assert version("atlas") == "0.1.0"
