"""Test setup: a temporary SQLite database seeded from data/processed, and an API client.

The settings are read when the app is imported, so DATABASE_URL is set here first.
"""
import os
import sys
import tempfile
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
_tmp = Path(tempfile.mkdtemp(prefix="foodpulse-test-"))
os.environ["DATABASE_URL"] = f"sqlite:///{(_tmp / 'test.db').as_posix()}"
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "scripts"))


@pytest.fixture(scope="session")
def client():
    import seed_db
    from fastapi.testclient import TestClient

    from app.main import app

    seed_db.main()
    with TestClient(app) as c:
        yield c
