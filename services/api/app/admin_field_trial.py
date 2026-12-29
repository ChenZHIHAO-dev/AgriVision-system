"""Explicit authenticated-admin collection; no model-admission or runtime grant."""
from dataclasses import replace
from contextlib import contextmanager
from contextvars import ContextVar

from .auth import ADMIN_USER, ADMIN_HASH_FORMAT
from .field_trial import FieldTrial, active

_BOUND=ContextVar('admin_trial_bound_models',default=())


class AdminFieldTrial(FieldTrial):
    def __init__(self, settings):
        if settings.field_trial_enabled or settings.allow_owner_local_trial or settings.allow_experimental_leaf_gate:
            raise ValueError("Administrator field trial is a separate authorization scope")
        if (not settings.admin_field_trial_admin_ids
                or set(settings.admin_field_trial_admin_ids) != {ADMIN_USER['id']}):
            raise ValueError("Explicit native administrator identity allowlist required")
        if (not settings.admin_password_hash or not 1 <= len(settings.admin_password_hash.split(',')) <= 2 or not all(ADMIN_HASH_FORMAT.fullmatch(v.strip())
                for v in settings.admin_password_hash.split(','))):
            raise ValueError("Configured administrator credentials required")
        if settings.recognition_concurrency != 1:
            raise ValueError("Administrator field trial requires bounded inference concurrency=1")
        self.source_settings = settings
        effective = replace(settings, field_trial_enabled=True, field_trial_accounts_file=None,
            field_trial_tester_ids=(), field_trial_hosts=settings.admin_field_trial_hosts,
            field_trial_trust_loopback_proxy=settings.admin_field_trial_trust_loopback_proxy)
        super().__init__(effective)

    def accounts(self):
        return []

    def login(self, username, password, remember, verifier):
        # AuthManager must verify the existing native administrator credential.
        return None

    def authorized_id(self, user_id):
        return bool(self.enabled and user_id == ADMIN_USER['id']
                    and user_id in self.source_settings.admin_field_trial_admin_ids)

    def authorized(self, user):
        return bool(user and user.get('role') == 'admin' and self.authorized_id(user.get('id')))

    def bound_settings(self):return _BOUND.get()

    @contextmanager
    def bind_models(self,settings):
        original=self.source_settings
        keys=('root','runtime','admin_field_trial_enabled','admin_field_trial_admin_ids',
              'admin_field_trial_hosts','admin_field_trial_trust_loopback_proxy','admin_password_hash',
              'allow_owner_local_trial','allow_experimental_leaf_gate','allow_experimental_models','device')
        if active(original) is not self or any(getattr(settings,k)!=getattr(original,k) for k in keys):
            raise ValueError('Controlled models cannot cross administrator or application authority')
        token=_BOUND.set((*_BOUND.get(),settings))
        try:yield
        finally:_BOUND.reset(token)


def admin_trial_active(settings):
    value = active(settings)
    return isinstance(value, AdminFieldTrial) and value.enabled
