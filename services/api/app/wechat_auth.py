"""固定微信官方端点的服务端凭证交换，不记录请求URL、代码或上游响应。"""
import http.client
import json
import re
from threading import RLock
import time
from urllib.parse import urlencode

from .member_store import ReplayedCredential

WECHAT_PROVIDER = "wechat-mini-program"


class WechatError(ValueError):
    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message
        super().__init__(message)


class WechatProvider:
    def __init__(self, appid, secret):
        self.appid, self._secret = appid, secret
        self._token, self._expires = "", 0
        self._lock = RLock()

    def _request(self, method, path, *, query=None, body=None):
        # http.client does not emit HTTPX's INFO request-URL logs containing GET secrets.
        connection = http.client.HTTPSConnection("api.weixin.qq.com", timeout=8)
        try:
            target = path + ("?" + urlencode(query) if query else "")
            content = json.dumps(body).encode() if body is not None else None
            connection.request(method, target, body=content,
                               headers={"Content-Type": "application/json"} if content else {})
            response = connection.getresponse()
            raw = response.read(65537)
            if response.status != 200 or len(raw) > 65536:
                raise ValueError("unexpected provider response")
            result = json.loads(raw)
            if not isinstance(result, dict):
                raise ValueError("unexpected provider payload")
            return result
        except (OSError, http.client.HTTPException, ValueError):
            raise WechatError(503, "wechat_unavailable", "微信服务暂不可用，请稍后重试") from None
        finally:
            connection.close()

    @staticmethod
    def _success(result):
        if result.get("errcode", 0) != 0:
            raise WechatError(401, "wechat_credential_invalid", "微信授权已失效，请重新发起登录")

    def openid(self, code):
        result = self._request("GET", "/sns/jscode2session", query={"appid": self.appid, "secret": self._secret,
                               "js_code": code, "grant_type": "authorization_code"})
        self._success(result)
        openid = result.get("openid", "")
        if not isinstance(openid, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", openid):
            raise WechatError(503, "wechat_unavailable", "微信身份暂不可用，请重新登录")
        return openid

    def _access_token(self):
        with self._lock:
            if self._token and self._expires > time.monotonic():
                return self._token
            result = self._request("GET", "/cgi-bin/token", query={"grant_type": "client_credential", "appid": self.appid, "secret": self._secret})
            self._success(result)
            token, expiry = result.get("access_token"), result.get("expires_in")
            if not isinstance(token, str) or not token or len(token) > 4096 or type(expiry) is not int or expiry <= 60:
                raise WechatError(503, "wechat_unavailable", "微信服务暂不可用，请稍后重试")
            self._token, self._expires = token, time.monotonic()+min(expiry, 7200)-60
            return token

    def phone(self, code):
        result = self._request("POST", "/wxa/business/getuserphonenumber", query={"access_token": self._access_token()}, body={"code": code})
        if result.get("errcode") in {40001, 40014, 42001}:
            with self._lock:
                self._token, self._expires = "", 0
        self._success(result)
        info = result.get("phone_info", {})
        if not isinstance(info, dict) or not isinstance(info.get("watermark"), dict) or info["watermark"].get("appid") != self.appid:
            raise WechatError(401, "wechat_phone_invalid", "手机号授权不匹配，请重新授权")
        country, phone = info.get("countryCode"), info.get("purePhoneNumber")
        if not isinstance(country, str) or not isinstance(phone, str) or not re.fullmatch(r"[1-9][0-9]{0,3}", country) or not re.fullmatch(r"[0-9]{6,15}", phone) or len(country+phone) > 15:
            raise WechatError(401, "wechat_phone_invalid", "手机号授权无效，请重新授权")
        return country, phone


class WechatLogin:
    def __init__(self, auth, provider=None):
        self.auth, self.provider = auth, provider

    @property
    def ready(self):
        return self.provider is not None

    def login(self, code, phone_code=None, remember=False):
        if not self.ready:
            raise WechatError(503, "wechat_not_configured", "微信登录尚未配置，请联系维护人员")
        try:
            self.auth.members.claim("login", self.provider.appid, code)
            openid = self.provider.openid(code)
            user = self.auth.members.by_openid(self.provider.appid, openid)
            if user is None:
                if not phone_code:
                    raise WechatError(409, "phone_required", "请授权手机号后继续登录")
                self.auth.members.claim("phone", self.provider.appid, phone_code)
                country, phone = self.provider.phone(phone_code)
                user = self.auth.members.create(self.provider.appid, openid, country, phone)
            return self.auth.member_login(user, remember)
        except ReplayedCredential:
            raise WechatError(409, "wechat_credential_replayed", "微信凭证已使用，请重新发起登录") from None
