"""Explicit dual-password configuration keeps one identity and revokes old sessions on change."""
import pytest
from app.auth import AuthManager, hash_admin_password
from app.store import Store


def test_both_passwords_share_identity_and_survive_restart(tmp_path, admin_hash):
    alternate = hash_admin_password('alternate-test-password')
    configured = admin_hash + ',' + alternate
    db = tmp_path / 'auth.sqlite3'
    auth = AuthManager(configured, database=Store(db))
    first = auth.login('admin', 'test-account', remember=True)
    second = auth.login('admin', 'alternate-test-password', remember=True)
    assert first['user'] == second['user']
    restarted = AuthManager(configured, database=Store(db))
    for login in [first, second]:
        assert restarted.verify(login['access_token']) == first['user']
    for username, password in [('admin', 'incorrect'), ('someone', 'alternate-test-password')]:
        with pytest.raises(ValueError):
            restarted.login(username, password)
    restarted.logout(first['access_token'])
    assert restarted.verify(first['access_token']) is None
    assert restarted.verify(second['access_token']) is not None


def test_adding_and_removing_alternate_revokes_all_previous_sessions(tmp_path, admin_hash):
    db = tmp_path / 'auth.sqlite3'
    first = AuthManager(admin_hash, database=Store(db))
    original_token = first.login('admin', 'test-account', remember=True)['access_token']
    alternate = hash_admin_password('alternate-test-password')
    dual = AuthManager(admin_hash + ',' + alternate, database=Store(db))
    assert dual.verify(original_token) is None
    assert first.verify(original_token) is None
    second_token = dual.login('admin', 'alternate-test-password', remember=True)['access_token']
    single = AuthManager(admin_hash, database=Store(db))
    assert single.verify(second_token) is None
    assert dual.verify(second_token) is None
    with pytest.raises(ValueError):
        single.login('admin', 'alternate-test-password')
    assert single.login('admin', 'test-account')['user']['username'] == 'admin'


@pytest.mark.parametrize('suffix', ['', 'invalid', 'extra,entry'])
def test_invalid_second_hash_fails_closed(tmp_path, admin_hash, suffix):
    auth = AuthManager(admin_hash + ',' + suffix, database=Store(tmp_path / 'auth.sqlite3'))
    with pytest.raises(RuntimeError):
        auth.login('admin', 'test-account')
