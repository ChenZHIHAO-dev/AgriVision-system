import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services/api"))
sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def default_reviewer_ids(monkeypatch):
    # Tests use the default reviewer list unless a case sets AGRIVISION_REVIEWER_IDS itself,
    # so a list configured on the machine or in CI cannot change their outcome.
    monkeypatch.delenv("AGRIVISION_REVIEWER_IDS", raising=False)



@pytest.fixture(scope="session")
def admin_hash():
    from app.auth import hash_admin_password

    return hash_admin_password("test-account")


def certified_leaf(*_):
    """Crop model evidence whose organ head verified a clear leaf.

    An upload that names a crop still goes through the organ check, so a test
    that wants the named crop to reach a disease expert supplies this.
    """
    return {"status": "recognized", "crop_id": "wheat", "candidates": [], "model_version": "crop-test",
            "organ": "leaf", "organ_status": "recognized", "organ_source": "model", "organ_score": .98}


def latest(record):
    """The inference request that produced a record's current result."""
    return record["versions"][-1]["request_id"]


@pytest.fixture
def account_headers():
    def login(client):
        response = client.post(
            "/api/auth/login",
            json={"username": "admin", "password": "test-account"},
        )
        assert response.status_code == 200
        return {"Authorization": "Bearer " + response.json()["access_token"]}

    return login
