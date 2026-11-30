"""微信成员账户与会话；与管理员凭据及其会话表保持独立。"""
import hashlib
import hmac
import json
import secrets
import sqlite3
import time
from uuid import uuid4

from .store import Store


class ReplayedCredential(ValueError):
    pass


class MemberStore:
    columns = "id, seq, name, phone_masked, avatar IS NOT NULL AS has_avatar"

    def __init__(self, database: Store):
        self.database = database
        self.temporary = {}
        with database.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS member_state (
                    id INTEGER PRIMARY KEY CHECK(id=1), identity_key BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS member_users (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    id TEXT NOT NULL UNIQUE,
                    appid TEXT NOT NULL, openid TEXT NOT NULL,
                    phone_digest TEXT NOT NULL, phone_masked TEXT NOT NULL,
                    name TEXT NOT NULL, avatar BLOB,
                    UNIQUE(appid, openid)
                );
                CREATE TABLE IF NOT EXISTS member_sessions (
                    token_digest TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES member_users(id),
                    expires_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS wechat_credential_claims (
                    digest TEXT PRIMARY KEY, expires_at REAL NOT NULL
                );
            """)
            db.execute("INSERT OR IGNORE INTO member_state VALUES(1,?)", (secrets.token_bytes(32),))
            self.identity_key = bytes(db.execute("SELECT identity_key FROM member_state WHERE id=1").fetchone()[0])

    @staticmethod
    def public(row):
        if row is None:
            return None
        return {"id": row["id"], "username": "wx_" + row["id"].replace("-", "")[:12],
                "name": row["name"], "role": "member", "phone_masked": row["phone_masked"],
                "avatar_url": "/api/auth/me/avatar" if row["has_avatar"] else None}

    def by_openid(self, appid, openid):
        with self.database.connection() as db:
            return self.public(db.execute(f"SELECT {self.columns} FROM member_users WHERE appid=? AND openid=?", (appid, openid)).fetchone())

    def profile(self, user_id):
        with self.database.connection() as db:
            return self.public(db.execute(f"SELECT {self.columns} FROM member_users WHERE id=?", (user_id,)).fetchone())

    def create(self, appid, openid, country, phone):
        phone_digest = hmac.new(self.identity_key, (country + ":" + phone).encode(), hashlib.sha256).hexdigest()
        masked = phone[:3] + "****" + phone[-4:] if len(phone) >= 8 else "****" + phone[-2:]
        with self.database.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(f"SELECT {self.columns} FROM member_users WHERE appid=? AND openid=?", (appid, openid)).fetchone()
            if row is None:
                user_id = str(uuid4())
                cursor = db.execute("INSERT INTO member_users(id,appid,openid,phone_digest,phone_masked,name) VALUES(?,?,?,?,?,?)",
                                    (user_id, appid, openid, phone_digest, masked, ""))
                db.execute("UPDATE member_users SET name=? WHERE id=?", (f"用户{cursor.lastrowid:06d}", user_id))
                row = db.execute(f"SELECT {self.columns} FROM member_users WHERE id=?", (user_id,)).fetchone()
            return self.public(row)

    def claim(self, kind, appid, code):
        raw = json.dumps([kind, appid, code], separators=(",", ":")).encode()
        digest = hmac.new(self.identity_key, raw, hashlib.sha256).hexdigest()
        with self.database.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM wechat_credential_claims WHERE expires_at<=?", (time.time(),))
            try:
                db.execute("INSERT INTO wechat_credential_claims VALUES(?,?)", (digest, time.time()+900))
            except sqlite3.IntegrityError:
                raise ReplayedCredential("微信凭证已使用，请重新发起登录") from None

    def issue(self, user_id, digest, expires, remember):
        with self.database.connection() as db:
            now = time.time()
            db.execute("DELETE FROM member_sessions WHERE expires_at<=?", (now,))
            self.temporary = {key: value for key, value in self.temporary.items() if value[1] > now}
            if remember:
                db.execute("INSERT INTO member_sessions VALUES(?,?,?)", (digest, user_id, expires))
            else:
                self.temporary[digest] = (user_id, expires)

    def active_user(self, digest):
        with self.database.connection() as db:
            value = self.temporary.get(digest)
            if value and value[1] <= time.time():
                self.temporary.pop(digest, None)
                value = None
            if value:
                user_id = value[0]
            else:
                row = db.execute("SELECT user_id,expires_at FROM member_sessions WHERE token_digest=?", (digest,)).fetchone()
                if row is None or row["expires_at"] <= time.time():
                    if row:
                        db.execute("DELETE FROM member_sessions WHERE token_digest=?", (digest,))
                    return None
                user_id = row["user_id"]
            return self.public(db.execute(f"SELECT {self.columns} FROM member_users WHERE id=?", (user_id,)).fetchone())

    def revoke(self, digest):
        with self.database.connection() as db:
            self.temporary.pop(digest, None)
            db.execute("DELETE FROM member_sessions WHERE token_digest=?", (digest,))

    def update_name(self, user_id, name):
        with self.database.connection() as db:
            db.execute("UPDATE member_users SET name=? WHERE id=?", (name, user_id))

    def update_avatar(self, user_id, jpeg):
        with self.database.connection() as db:
            db.execute("UPDATE member_users SET avatar=? WHERE id=?", (jpeg, user_id))

    def avatar(self, user_id):
        with self.database.connection() as db:
            row = db.execute("SELECT avatar FROM member_users WHERE id=?", (user_id,)).fetchone()
            return bytes(row["avatar"]) if row and row["avatar"] is not None else None
