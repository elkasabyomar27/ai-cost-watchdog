import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    monkeypatch.setenv("WATCHDOG_DB", str(path))
    return path


@pytest.fixture(autouse=True)
def no_budgets(tmp_path, monkeypatch):
    """Keep a real budgets.toml in the repo from affecting tests."""
    path = tmp_path / "budgets.toml"
    monkeypatch.setenv("BUDGETS_FILE", str(path))
    monkeypatch.delenv("BUDGET_WEBHOOK_URL", raising=False)
    return path


@pytest.fixture(autouse=True)
def autosave_file(tmp_path, monkeypatch):
    """Keep a real autosave.toml in the repo from affecting tests. Write to it to switch auto-save on."""
    path = tmp_path / "autosave.toml"
    monkeypatch.setenv("AUTOSAVE_FILE", str(path))
    return path
