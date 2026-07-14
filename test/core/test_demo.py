import pytest


# 1. Define the fixture
@pytest.fixture
def sample_user():
    return {"username": "alice", "role": "admin"}


# 2. Inject it into your test by matching the parameter name
def test_user_role(sample_user):
    assert sample_user["username"] == "alice"
    assert sample_user["role"] == "admin"
