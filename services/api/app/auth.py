"""解析管理员与成员身份，签发会话和单图授权；各账户存储独立管理。"""

import base64
import hashlib
import hmac
import json
import re
import secrets
import time

from .session_store import SessionStore
from .store import Store
from .member_store import MemberStore

ACCOUNT_PROVIDER = "configured-admin"
ADMIN_USER = {"id": "dev-admin", "username": "admin", "name": "Admin", "role": "admin"}
PBKDF2_ITERATIONS = 600_000
HASH_PREFIX = f"pbkdf2_sha256:{PBKDF2_ITERATIONS}"
ADMIN_HASH_FORMAT = re.compile(
    rf"{re.escape(HASH_PREFIX)}:([0-9a-f]{{32}}):([0-9a-f]{{64}})"
)


def _password_digest(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ITERATIONS)


def hash_admin_password(password: str) -> str:
    if not 12 <= len(password) <= 64:
        raise ValueError("管理员密码长度需为 12–64 个字符")
    salt = secrets.token_bytes(16)
    return f"{HASH_PREFIX}:{salt.hex()}:{_password_digest(password, salt).hex()}"


def verify_password_hash(value, password):
    match = ADMIN_HASH_FORMAT.fullmatch(value)
    if match is None or not 1 <= len(password) <= 64:
        return False
    salt, digest = (bytes.fromhex(part) for part in match.groups())
    return hmac.compare_digest(digest, _password_digest(password, salt))


class AuthManager:
    def __init__(self, admin_password_hash: str = "", *, database: Store, field_trial=None):
        self.field_trial = field_trial
        configured_hash = admin_password_hash.strip()
        self.sessions = SessionStore(database, hashlib.sha256(configured_hash.encode()).hexdigest())
        self.signing_key = self.sessions.signing_key
        self.members = MemberStore(database)
        # Accept an explicitly configured second password for the same account.
        # A single-hash configuration keeps its original session fingerprint.
        configured_hashes = configured_hash.split(",")
        matches = [ADMIN_HASH_FORMAT.fullmatch(value.strip()) for value in configured_hashes]
        self.password_hashes = (
            [tuple(bytes.fromhex(part) for part in match.groups()) for match in matches]
            if 1 <= len(matches) <= 2 and all(matches) else []
        )

    def login(self, username, password, remember=False):
        if self.field_trial and self.field_trial.enabled:
            result = self.field_trial.login(username, password, remember, verify_password_hash)
            if result is not None:
                return result
        if not self.password_hashes:
            raise RuntimeError("管理员登录尚未配置，请联系维护人员")
        valid_password = False
        # Check every configured hash, without revealing which password matched.
        for salt, digest in self.password_hashes:
            valid_password |= hmac.compare_digest(digest, _password_digest(password, salt))
        if username.strip().lower() != ADMIN_USER["username"] or not valid_password:
            raise ValueError("账号或密码不正确，请重新输入")

        token = secrets.token_urlsafe(40)
        expires = time.time() + (7 * 86400 if remember else 8 * 3600)
        self.sessions.issue(hashlib.sha256(token.encode()).hexdigest(), expires, remember=remember)
        return {
            "user": dict(ADMIN_USER),
            "access_token": token,
            "expires_at": expires,
            "account_provider": ACCOUNT_PROVIDER,
        }

    def verify(self, token):
        key = hashlib.sha256(token.encode()).hexdigest()
        return self.verify_digest(key)

    def verify_digest(self, key):
        user = dict(ADMIN_USER) if self.sessions.active(key) else self.members.active_user(key)
        return user or (self.field_trial.verify(key) if self.field_trial else None)

    def logout(self, token):
        key = hashlib.sha256(token.encode()).hexdigest()
        self.sessions.revoke(key)
        self.members.revoke(key)
        if self.field_trial and self.field_trial.enabled:
            self.field_trial.logout(key)

    def member_login(self, user, remember=False):
        token = secrets.token_urlsafe(40)
        expires = time.time() + (7 * 86400 if remember else 8 * 3600)
        self.members.issue(user["id"], hashlib.sha256(token.encode()).hexdigest(), expires, remember)
        return {"user": self.format_user(user, token), "access_token": token,
                "expires_at": expires, "account_provider": "wechat-mini-program"}

    @staticmethod
    def account_provider(user):
        if user["role"] == "tester":
            return "field-trial"
        return "wechat-mini-program" if user["role"] == "member" else ACCOUNT_PROVIDER

    def format_user(self, user, token):
        result = dict(user)
        if result.get("avatar_url") and result["role"] == "member":
            grant = self.image_token("u_" + user["id"], "avatar", "profile", token)
            result["avatar_url"] = "/api/auth/me/avatar?access_token=" + grant
        return result

    def guest_owner(self, client_id):
        if not re.fullmatch(r"[A-Za-z0-9_-]{8,80}", client_id):
            return ""
        digest = hmac.new(
            self.signing_key, b"guest-owner:" + client_id.encode(), hashlib.sha256
        ).hexdigest()
        return "g_" + digest

    def image_token(self, owner, case_id, image_id, session_token):
        # 原生 image 组件不能附加 Authorization；短期、单图授权绑定登录会话。
        session_key = hashlib.sha256(session_token.encode()).hexdigest()
        content = json.dumps(
            [owner, case_id, image_id, int(time.time() + 900), session_key], separators=(",", ":")
        ).encode()
        body = base64.urlsafe_b64encode(content).decode().rstrip("=")
        signature = hmac.new(
            self.signing_key, body.encode(), hashlib.sha256
        ).hexdigest()
        return body + "." + signature

    def image_owner(self, token, case_id, image_id):
        try:
            body, signature = token.split(".")
            expected = hmac.new(
                self.signing_key, body.encode(), hashlib.sha256
            ).hexdigest()
            if not hmac.compare_digest(signature, expected):
                return None
            owner, stored_case, stored_image, expires, session_key = json.loads(
                base64.urlsafe_b64decode(body + "=" * (-len(body) % 4))
            )
            user = self.verify_digest(session_key)
            return (
                owner
                if user is not None
                and owner == "u_" + user["id"]
                and stored_case == case_id
                and stored_image == image_id
                and expires > time.time()
                else None
            )
        except (ValueError, TypeError, UnicodeError):
            return None
