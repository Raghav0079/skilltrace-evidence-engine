"""Smoke tests for the package scaffold."""

import skilltrace


def test_package_imports() -> None:
    """The application package is importable."""
    assert skilltrace.__doc__ == "Evidence-based skill evaluation pipeline."
