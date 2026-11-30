"""微信凭证全部模拟；覆盖成员身份、单次授权、会话和数据隔离。"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from threading import Event

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.application import create_app
from app.config import Settings
from app.wechat_auth import WechatProvider

ROOT = Path(__file__).resolve().parents[2]
APPID = "wx" + "a" * 16
SECRET = "mock-provider-secret-for-test"


@pytest.fixture
def configured(tmp_path, admin_hash):
    return Settings(root=ROOT, runtime=tmp_path / "runtime", models=tmp_path / "models",
                    admin_password_hash=admin_hash, wechat_login_enabled=True,
                    wechat_app_id=APPID, wechat_app_secret=SECRET)


@pytest.fixture
def provider(monkeypatch):
    calls = []
    def response(self, method, path, *, query=None, body=None):
        calls.append((method, path, query, body))
        if path == "/sns/jscode2session":
            code = query["js_code"]
            if code.startswith("bad"):
                return {"errcode": 40029, "errmsg": "sensitive-code-and-secret:" + code + SECRET}
            return {"openid": "provider-openid-" + code.split("-")[0], "session_key": "discarded-provider-session-key"}
        if path == "/cgi-bin/token":
            return {"access_token": "discarded-provider-access-token", "expires_in": 7200}
        assert path == "/wxa/business/getuserphonenumber"
        return {"errcode": 0, "phone_info": {"countryCode": "86", "purePhoneNumber": "13800138000",
                "watermark": {"appid": APPID}}}
    monkeypatch.setattr(WechatProvider, "_request", response)
    return calls


def sign_in(client, code, phone_code=None, remember=False):
    return client.post("/api/auth/wechat", json={"code": code, "phone_code": phone_code, "remember": remember})


def headers(result):
    return {"Authorization": "Bearer " + result["access_token"]}


def photo(color="#597d45"):
    stream = BytesIO()
    Image.new("RGB", (320, 320), color).save(stream, "JPEG")
    return stream.getvalue()


def test_disabled_or_missing_credentials_never_call_provider(configured, provider):
    for settings in (replace(configured, wechat_login_enabled=False), replace(configured, wechat_app_secret="")):
        with TestClient(create_app(settings)) as client:
            assert client.get("/api/auth/wechat/status").json() == {"ready": False, "phone_required": True}
            assert sign_in(client, "unused", "unused-phone").status_code == 503
    assert provider == []
    assert APPID not in repr(configured) and SECRET not in repr(configured)


def test_new_user_requires_phone_then_stable_member_keeps_defaults(configured, provider):
    app = create_app(configured)
    with TestClient(app) as client:
        assert client.get("/api/auth/wechat/status").json() == {"ready": True, "phone_required": True}
        required = sign_in(client, "a-first")
        assert required.status_code == 409 and required.json()["detail"]["code"] == "phone_required"
        assert sign_in(client, "a-first", "phone-a").status_code == 409
        result = sign_in(client, "a-fresh", "phone-a").json()
        user = result["user"]
        assert user["role"] == "member" and user["name"] == "用户000001"
        assert user["phone_masked"] == "138****8000" and user["avatar_url"] is None
        assert "13800138000" not in str(result) and "openid" not in str(result)
        again = sign_in(client, "a-returning").json()
        assert again["user"] == user
        assert client.get("/api/admin/status", headers=headers(result)).status_code == 403
        assert client.get("/api/auth/me", headers=headers(result)).json() == {"user": user, "account_provider": "wechat-mini-program"}
        # Same verified phone on another WeChat identity is never an account merge.
        other = sign_in(client, "b-first", "phone-b").json()
        assert other["user"]["id"] != user["id"]
        with app.state.store.persistent.connection() as db:
            dump = "\n".join(db.iterdump())
        for secret in ("a-fresh", "phone-a", "13800138000", "discarded-provider-access-token", "discarded-provider-session-key", SECRET, result["access_token"]):
            assert secret not in dump


def test_wechat_fields_are_not_client_identity_and_errors_are_sanitized(configured, provider, caplog):
    with TestClient(create_app(configured)) as client:
        assert client.post("/api/auth/wechat", json={"code": "a-1", "openid": "forged-admin", "role": "admin"}).status_code == 422
        assert client.post("/api/auth/wechat", json={"code": "x" * 257}).status_code == 422
        result = sign_in(client, "bad-sensitive-credential")
        assert result.status_code == 401
        assert "bad-sensitive-credential" not in result.text and SECRET not in result.text
        assert "sensitive-code-and-secret" not in caplog.text and SECRET not in caplog.text


def test_phone_appid_mismatch_does_not_create_member(configured, provider, monkeypatch):
    original = WechatProvider._request
    def changed(self, method, path, **kwargs):
        result = original(self, method, path, **kwargs)
        if "phone_info" in result:
            result["phone_info"]["watermark"]["appid"] = "wrong-app"
        return result
    monkeypatch.setattr(WechatProvider, "_request", changed)
    app = create_app(configured)
    with TestClient(app) as client:
        result = sign_in(client, "a-first", "phone-a")
        assert result.status_code == 401 and "access_token" not in result.json()
        with app.state.store.persistent.connection() as db:
            assert db.execute("SELECT count(*) FROM member_users").fetchone()[0] == 0


def test_member_sessions_remember_restart_and_logout(configured, provider):
    with TestClient(create_app(configured)) as client:
        remembered = sign_in(client, "a-1", "phone-a", remember=True).json()
        temporary = sign_in(client, "a-2").json()
    with TestClient(create_app(configured)) as client:
        assert client.get("/api/auth/me", headers=headers(remembered)).status_code == 200
        assert client.get("/api/auth/me", headers=headers(temporary)).status_code == 401
        assert client.post("/api/auth/logout", headers=headers(remembered)).status_code == 204
        assert client.get("/api/auth/me", headers=headers(remembered)).status_code == 401


def test_same_login_code_is_claimed_once_under_concurrency(configured, provider, monkeypatch):
    started, release = Event(), Event()
    original = WechatProvider.openid
    def blocked(self, code):
        started.set()
        assert release.wait(5)
        return original(self, code)
    monkeypatch.setattr(WechatProvider, "openid", blocked)
    app = create_app(configured)
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(sign_in, client, "a-race", "phone-race")
        assert started.wait(5)
        second = sign_in(client, "a-race", "phone-race")
        assert second.status_code == 409
        release.set()
        assert first.result().status_code == 200
    assert sum(call[1] == "/sns/jscode2session" for call in provider) == 1


def test_phone_code_is_single_use_and_wechat_login_is_rate_limited(configured, provider):
    with TestClient(create_app(configured)) as client:
        assert sign_in(client, "a-1", "one-phone-code").status_code == 200
        assert sign_in(client, "b-1", "one-phone-code").status_code == 409
    with TestClient(create_app(replace(configured, login_attempts=2))) as client:
        assert sign_in(client, "bad-one").status_code == 401
        assert sign_in(client, "bad-two").status_code == 401
        count = len(provider)
        assert sign_in(client, "bad-three").status_code == 429
        assert len(provider) == count


def test_normal_phone_challenges_do_not_exhaust_shared_ip_login_failures(configured, provider):
    with TestClient(create_app(configured)) as client:
        members = set()
        # All six users share TestClient's IP and exceed the five-failure default.
        for number in range(6):
            challenge = sign_in(client, f"user{number}-challenge")
            assert challenge.status_code == 409
            assert challenge.json()["detail"]["code"] == "phone_required"
            session = sign_in(client, f"user{number}-authorized", f"phone-{number}")
            assert session.status_code == 200
            members.add(session.json()["user"]["id"])
        assert len(members) == 6


@pytest.mark.parametrize("failure", ("invalid", "replay"))
def test_failed_or_replayed_wechat_credentials_still_consume_login_limit(configured, provider, failure):
    with TestClient(create_app(replace(configured, login_attempts=2))) as client:
        if failure == "replay":
            challenge = sign_in(client, "a-once")
            assert challenge.status_code == 409
            assert challenge.json()["detail"]["code"] == "phone_required"
        for number in range(2):
            code = "a-once" if failure == "replay" else f"bad-{number}"
            response = client.post("/api/auth/wechat", json={"code": code}, headers={
                "X-Verified-Wechat-Phone-Challenge": "true",
            })
            assert response.status_code == (409 if failure == "replay" else 401)
            assert response.json()["detail"]["code"] == (
                "wechat_credential_replayed" if failure == "replay" else "wechat_credential_invalid"
            )
        calls_before = len(provider)
        assert sign_in(client, "fresh-valid", "fresh-phone").status_code == 429
        assert len(provider) == calls_before


def test_members_cannot_access_other_records_or_forge_image_owner(configured, provider, account_headers):
    app = create_app(configured)
    with TestClient(app) as client:
        a = sign_in(client, "a-1", "phone-a").json()
        b = sign_in(client, "b-1", "phone-b").json()
        record = client.post("/api/cases", headers=headers(a), data={"crop": "wheat"}, files={"file": ("photo.jpg", photo(), "image/jpeg")}).json()
        assert client.get(record["images"][0]["url"]).status_code == 200
        case_id, image_id = record["id"], record["images"][0]["id"]
        forged = app.state.auth.image_token("u_" + a["user"]["id"], case_id, image_id, b["access_token"])
        assert app.state.auth.image_owner(forged, case_id, image_id) is None
        for auth in (headers(b), account_headers(client)):
            assert client.get("/api/cases/"+case_id, headers={**auth, "X-Client-ID": "u_"+a["user"]["id"]}).status_code == 404
            assert client.get(record["images"][0]["url"], headers=auth).status_code == 404
        assert client.get("/api/cases", headers=headers(b)).json()["items"] == []
        assert client.post("/api/auth/logout", headers=headers(a)).status_code == 204
        assert client.get(record["images"][0]["url"]).status_code == 401


def test_optional_profile_and_signed_uploaded_avatar(configured, provider):
    app = create_app(configured)
    with TestClient(app) as client:
        session = sign_in(client, "a-1", "phone-a").json()
        auth = headers(session)
        assert client.patch("/api/auth/me", headers=auth, json={"name": "  田间观察者  "}).json()["user"]["name"] == "田间观察者"
        assert client.post("/api/auth/me", headers=auth, json={"name": "微信昵称"}).json()["user"]["name"] == "微信昵称"
        assert client.patch("/api/auth/me", headers=auth, json={"name": " "}).status_code == 422
        assert client.patch("/api/auth/me", headers=auth, json={"name": "a\nb"}).status_code == 422
        assert client.patch("/api/auth/me", headers=auth, json={"name": "member", "role": "admin"}).status_code == 422
        assert client.patch("/api/auth/me", headers=auth, json={"name": "member", "avatar_url": "https://example.org/private"}).status_code == 422
        assert client.post("/api/auth/me/avatar", headers=auth, files={"file": ("x.svg", b'<svg/>', "image/svg+xml")}).status_code == 422
        assert client.post("/api/auth/me/avatar", headers=auth, files={"file": ("x.jpg", b'x'*(2*1024*1024+1), "image/jpeg")}).status_code == 413
        result = client.post("/api/auth/me/avatar", headers=auth, files={"file": ("avatar.png", photo(), "image/jpeg")})
        assert result.status_code == 200 and "access_token" not in result.json()
        user = result.json()["user"]
        assert user["id"] == session["user"]["id"] and user["avatar_url"].startswith("/api/auth/me/avatar?access_token=")
        image = client.get(user["avatar_url"])
        assert image.status_code == 200 and Image.open(BytesIO(image.content)).size == (256, 256)
        assert client.get("/api/auth/me", headers=auth).json()["user"]["avatar_url"]
        assert client.get("/api/admin/status", headers=auth).status_code == 403
        client.post("/api/auth/logout", headers=auth)
        assert client.get(user["avatar_url"]).status_code == 401


def test_server_secret_file_is_backend_only(configured, tmp_path):
    path = tmp_path / "wechat.env"
    path.write_text("AGRIVISION_WECHAT_APP_ID="+APPID+"\nAGRIVISION_WECHAT_APP_SECRET="+SECRET+"\n")
    settings = replace(configured, wechat_app_id="", wechat_app_secret="", wechat_secret_file=path)
    assert settings.get_wechat_credentials() == (APPID, SECRET)
    assert replace(settings, wechat_login_enabled=False).get_wechat_credentials() is None


def test_official_transport_has_fixed_host_no_redirect_and_sanitizes_network_errors(monkeypatch):
    seen = []
    class Connection:
        def __init__(self, host, timeout):
            assert host == "api.weixin.qq.com" and timeout == 8
        def request(self, method, target, body=None, headers=None):
            seen.append((method, target, body))
        def getresponse(self):
            return self
        status = 302
        def read(self, limit):
            return b'{"openid":"must-not-follow-redirect"}'
        def close(self):
            pass
    monkeypatch.setattr("app.wechat_auth.http.client.HTTPSConnection", Connection)
    from app.wechat_auth import WechatError
    provider = WechatProvider(APPID, SECRET)
    with pytest.raises(WechatError) as error:
        provider.openid("single-use-code")
    assert error.value.status == 503 and SECRET not in str(error.value)
    assert len(seen) == 1 and seen[0][0] == "GET"
    assert seen[0][1].startswith("/sns/jscode2session?")

    def fail(*args, **kwargs):
        raise OSError("sensitive-upstream-url:" + SECRET)
    monkeypatch.setattr(Connection, "request", fail)
    with pytest.raises(WechatError) as error:
        provider.openid("different-code")
    assert SECRET not in str(error.value) and "sensitive-upstream-url" not in str(error.value)


def test_provider_caches_token_and_discards_provider_credentials(provider):
    client = WechatProvider(APPID, SECRET)
    assert client.phone("first-phone") == ("86", "13800138000")
    assert client.phone("second-phone") == ("86", "13800138000")
    assert sum(call[1] == "/cgi-bin/token" for call in provider) == 1


def test_avatar_pixel_limit_checked_before_decode(configured, provider):
    from unittest.mock import patch
    with TestClient(create_app(configured)) as client:
        session = sign_in(client, "a-1", "phone-a").json()
        class HeaderOnly:
            format = "PNG"
            width, height = 10000, 10000
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def convert(self, *args):
                raise AssertionError("Oversized image must never be decoded")
        with patch("app.imaging.Image.open", return_value=HeaderOnly()):
            response = client.post("/api/auth/me/avatar", headers=headers(session), files={"file": ("large.png", b"header-only", "image/png")})
        assert response.status_code == 422
