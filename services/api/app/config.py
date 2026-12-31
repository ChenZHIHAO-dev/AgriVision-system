from dataclasses import dataclass, field
from pathlib import Path
import os

from dotenv import load_dotenv, dotenv_values

ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Settings:
    root: Path
    runtime: Path
    models: Path
    device: str = "auto"
    deepseek_key: str = field(default="", repr=False)
    secret_file: Path | None = field(default=None, repr=False)
    deepseek_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-flash"
    cors: tuple[str, ...] = ("http://127.0.0.1:5173", "http://localhost:5173")
    max_upload: int = 8 * 1024 * 1024
    allow_experimental_models: bool = False
    allow_experimental_leaf_gate: bool = False
    allow_owner_local_trial: bool = False
    # Independent, opt-in team collection. This grants neither administrator
    # privileges nor permission to load an unapproved model package.
    field_trial_enabled: bool = False
    field_trial_accounts_file: Path | None = field(default=None, repr=False)
    field_trial_tester_ids: tuple[str, ...] = field(default=(), repr=False)
    field_trial_hosts: tuple[str, ...] = ()
    field_trial_trust_loopback_proxy: bool = False
    admin_field_trial_enabled: bool = False
    admin_field_trial_admin_ids: tuple[str, ...] = field(default=(), repr=False)
    admin_field_trial_hosts: tuple[str, ...] = ()
    admin_field_trial_trust_loopback_proxy: bool = False
    # 用户确认作物是正式路径；未经确认自动调用病害专家须显式开启。
    # 尚未覆盖（有意延后）：自动调用的准入门槛（专家正确率、未知作物误送比例、
    # 联合覆盖率）没有接入，所以默认保持关闭。
    auto_routing: bool = False
    allow_external_vision: bool = False
    admin_password_hash: str = field(default="", repr=False)
    serve_web: bool = True
    build_commit: str = ""
    login_attempts: int = 5
    login_window_seconds: int = 300
    recognition_per_minute: int = 30
    recognition_concurrency: int = 2
    inference_mode: str = 'local'
    inference_remote_enabled: bool = False
    inference_endpoint: str = field(default='', repr=False)
    inference_allowed_hosts: tuple[str, ...] = ()
    inference_revision: str = ''
    inference_token_file: Path | None = field(default=None, repr=False)
    inference_ca_file: Path | None = field(default=None, repr=False)
    inference_timeout_seconds: float = 30.0
    inference_node_allow_leaf_declaration: bool = False
    # Node-native bundle verification; does not change local gateway defaults.
    inference_verify_packages: bool = False
    speech_model_dir: Path | None = None
    speech_threads: int = 2
    chat_per_hour: int = 30
    chat_per_day: int = 100
    chat_concurrency: int = 2
    wechat_login_enabled: bool = False
    wechat_app_id: str = field(default="", repr=False)
    wechat_app_secret: str = field(default="", repr=False)
    wechat_secret_file: Path | None = field(default=None, repr=False)

    def get_wechat_credentials(self):
        """Read backend-only configuration without exposing credentials in Settings repr."""
        if not self.wechat_login_enabled:
            return None
        values = {}
        if self.wechat_secret_file is not None:
            try:
                values = dotenv_values(self.wechat_secret_file, interpolate=False)
            except (OSError, UnicodeError):
                pass
        appid = (self.wechat_app_id or values.get("AGRIVISION_WECHAT_APP_ID") or "").strip()
        secret = (self.wechat_app_secret or values.get("AGRIVISION_WECHAT_APP_SECRET") or "").strip()
        import re
        if not re.fullmatch(r"wx[0-9a-fA-F]{16}", appid) or not 16 <= len(secret) <= 256 or any(c.isspace() for c in secret):
            return None
        return appid, secret

    def get_deepseek_key(self):
        """Only the application runtime reads the user-owned, git-ignored file."""
        key = self.deepseek_key
        if not key and self.secret_file is not None:
            try:
                key = dotenv_values(self.secret_file, interpolate=False).get("DEEPSEEK_API_KEY") or ""
            except (OSError, UnicodeError):
                return ""
        key = key.strip()
        return key if key and len(key) <= 4096 and not any(c.isspace() for c in key) else ""

    @classmethod
    def from_env(cls):
        load_dotenv(ROOT / ".env", override=False)
        return cls(
            root=ROOT,
            runtime=ROOT / os.getenv("AGRIVISION_RUNTIME_DIR", "runtime"),
            models=ROOT / os.getenv("AGRIVISION_MODEL_DIR", "artifacts/models"),
            device=os.getenv("AGRIVISION_DEVICE", "auto"),
            deepseek_key=os.getenv("DEEPSEEK_API_KEY", ""),
            secret_file=ROOT / "secrets/deepseek.env",
            deepseek_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/"),
            deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
            cors=tuple(os.getenv("AGRIVISION_CORS_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173").split(",")),
            allow_experimental_models=os.getenv("AGRIVISION_ALLOW_EXPERIMENTAL_MODELS", "0") == "1",
            allow_experimental_leaf_gate=os.getenv("AGRIVISION_ALLOW_EXPERIMENTAL_LEAF_GATE", "0") == "1",
            allow_owner_local_trial=os.getenv("AGRIVISION_ALLOW_OWNER_LOCAL_TRIAL", "0") == "1",
            field_trial_enabled=os.getenv("AGRIVISION_FIELD_TRIAL_ENABLED", "0") == "1",
            admin_field_trial_enabled=os.getenv("AGRIVISION_ADMIN_FIELD_TRIAL_ENABLED", "0") == "1",
            admin_field_trial_admin_ids=tuple(filter(None, os.getenv("AGRIVISION_ADMIN_FIELD_TRIAL_ADMIN_IDS", "").split(","))),
            admin_field_trial_hosts=tuple(filter(None, os.getenv("AGRIVISION_ADMIN_FIELD_TRIAL_HOSTS", "").lower().split(","))),
            admin_field_trial_trust_loopback_proxy=os.getenv("AGRIVISION_ADMIN_FIELD_TRIAL_TRUST_LOOPBACK_PROXY", "0") == "1",
            field_trial_accounts_file=Path(os.environ["AGRIVISION_FIELD_TRIAL_ACCOUNTS_FILE"]) if os.getenv("AGRIVISION_FIELD_TRIAL_ACCOUNTS_FILE") else None,
            field_trial_tester_ids=tuple(filter(None, os.getenv("AGRIVISION_FIELD_TRIAL_TESTER_IDS", "").split(","))),
            field_trial_hosts=tuple(filter(None, os.getenv("AGRIVISION_FIELD_TRIAL_HOSTS", "").lower().split(","))),
            field_trial_trust_loopback_proxy=os.getenv("AGRIVISION_FIELD_TRIAL_TRUST_LOOPBACK_PROXY", "0") == "1",
            auto_routing=os.getenv("AGRIVISION_AUTO_ROUTING", "0") == "1",
            allow_external_vision=os.getenv("AGRIVISION_ALLOW_EXTERNAL_VISION", "0") == "1",
            admin_password_hash=os.getenv("AGRIVISION_ADMIN_PASSWORD_HASH", ""),
            serve_web=os.getenv("AGRIVISION_SERVE_WEB", "1") == "1",
            build_commit=os.getenv("AGRIVISION_BUILD_COMMIT", ""),
            login_attempts=max(1, int(os.getenv("AGRIVISION_LOGIN_ATTEMPTS", "5"))),
            login_window_seconds=max(1, int(os.getenv("AGRIVISION_LOGIN_WINDOW_SECONDS", "300"))),
            recognition_per_minute=max(1, int(os.getenv("AGRIVISION_RECOGNITION_PER_MINUTE", "30"))),
            recognition_concurrency=max(1, int(os.getenv("AGRIVISION_RECOGNITION_CONCURRENCY", "2"))),
            inference_mode=os.getenv('AGRIVISION_INFERENCE_MODE', 'local'),
            inference_remote_enabled=os.getenv('AGRIVISION_INFERENCE_REMOTE_ENABLED', '0') == '1',
            inference_endpoint=os.getenv('AGRIVISION_INFERENCE_ENDPOINT', ''),
            inference_allowed_hosts=tuple(filter(None, os.getenv('AGRIVISION_INFERENCE_ALLOWED_HOSTS', '').lower().split(','))),
            inference_revision=os.getenv('AGRIVISION_INFERENCE_REVISION', ''),
            inference_token_file=Path(os.environ['AGRIVISION_INFERENCE_TOKEN_FILE']) if os.getenv('AGRIVISION_INFERENCE_TOKEN_FILE') else None,
            inference_ca_file=Path(os.environ['AGRIVISION_INFERENCE_CA_FILE']) if os.getenv('AGRIVISION_INFERENCE_CA_FILE') else None,
            inference_timeout_seconds=float(os.getenv('AGRIVISION_INFERENCE_TIMEOUT_SECONDS', '30')),
            inference_node_allow_leaf_declaration=os.getenv('AGRIVISION_INFERENCE_NODE_ALLOW_LEAF_DECLARATION', '0') == '1',
            speech_model_dir=ROOT / os.environ["AGRIVISION_SPEECH_MODEL_DIR"] if os.getenv("AGRIVISION_SPEECH_MODEL_DIR") else None,
            speech_threads=max(1, min(4, int(os.getenv("AGRIVISION_SPEECH_THREADS", "2")))),
            chat_per_hour=max(1, int(os.getenv("AGRIVISION_CHAT_PER_HOUR", "30"))),
            chat_per_day=max(1, int(os.getenv("AGRIVISION_CHAT_PER_DAY", "100"))),
            chat_concurrency=max(1, int(os.getenv("AGRIVISION_CHAT_CONCURRENCY", "2"))),
            wechat_login_enabled=os.getenv("AGRIVISION_WECHAT_LOGIN_ENABLED", "0") == "1",
            wechat_app_id=os.getenv("AGRIVISION_WECHAT_APP_ID", ""),
            wechat_app_secret=os.getenv("AGRIVISION_WECHAT_APP_SECRET", ""),
            wechat_secret_file=ROOT / "secrets/wechat.env",
        )
