"""One inference boundary; remote never falls back or contacts another provider."""
import base64
import hashlib
import hmac
import json
import os
import re
import stat
import ssl
import threading
import time
import uuid
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit

import httpx

from .inference_contract import (InferenceRequest, InferenceResponse, InferenceUnavailable,
                                 MAX_RESPONSE_BYTES, score_rows)


class InferenceClient(Protocol):
    def predict(self, request: InferenceRequest) -> dict: ...
    def health(self) -> dict: ...


def request_for(image, **options):
    content = (bytes(image) if isinstance(image, (bytes, bytearray)) else
               image.getvalue() if hasattr(image, 'getvalue') else Path(image).read_bytes())
    request = InferenceRequest(request_id=uuid.uuid4().hex, image=base64.b64encode(content).decode('ascii'),
                            image_sha256=hashlib.sha256(content).hexdigest(),
                            deadline_unix_ms=int(time.time() * 1000) + 30_000, **options)
    request._local_input = image if not isinstance(image, (bytes, bytearray)) else None
    return request


class LocalInferenceClient:
    """No new admission/cache/score policy: delegate to the existing engine."""
    mode = 'local'
    def __init__(self, engine):
        self.engine = engine

    def health(self):
        return self.engine.health()

    def predict(self, request):
        return self.engine.predict(request)

    def close(self):
        pass


def read_service_token(path):
    path = Path(path)
    for member in (path, *path.parents):
        if member.is_symlink() or (hasattr(member, 'is_junction') and member.is_junction()):
            raise ValueError('Inference credential must not use linked paths')
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
    with os.fdopen(os.open(path, flags), 'r', encoding='utf8') as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 4098
                or (os.name == 'posix' and (info.st_mode & 0o077 or info.st_uid not in {0, os.geteuid()}))):
            raise ValueError('Inference credential requires a private regular file')
        value = stream.read(4099).strip()
    if not 32 <= len(value) <= 4096 or re.fullmatch(r'[A-Za-z0-9._~-]+', value) is None:
        raise ValueError('Invalid inference service credential')
    return value


class RemoteInferenceClient:
    mode = 'remote'
    def __init__(self, settings, *, transport=None, clock=time.monotonic, wall=time.time):
        endpoint = settings.inference_endpoint.rstrip('/')
        url = urlsplit(endpoint)
        if (not settings.inference_remote_enabled or url.scheme != 'https' or not url.hostname
                or url.username or url.password or url.query or url.fragment or url.path
                or url.hostname not in settings.inference_allowed_hosts):
            raise ValueError('Remote inference requires an explicitly allowed HTTPS origin')
        if settings.inference_token_file is None:
            raise ValueError('Remote inference requires a private service credential')
        if re.fullmatch(r'[0-9a-f]{64}', settings.inference_revision) is None:
            raise ValueError('An exact inference-node revision is required')
        if not 0.1 <= settings.inference_timeout_seconds <= 120:
            raise ValueError('Inference timeout must be between 0.1 and 120 seconds')
        self.settings, self.endpoint = settings, endpoint
        self.clock, self.wall = clock, wall
        self.lock = threading.RLock()
        self.open_until = 0.0
        self.capabilities = None
        context = ssl.create_default_context(cafile=str(settings.inference_ca_file)
                                             if settings.inference_ca_file else None)
        self.http = httpx.Client(verify=context, trust_env=False, follow_redirects=False,
                                 timeout=settings.inference_timeout_seconds, transport=transport)
        self.authority = hashlib.sha256(read_service_token(settings.inference_token_file).encode()).hexdigest()

    def authority_identity(self):
        return (self.endpoint, self.settings.inference_revision,
                hashlib.sha256(read_service_token(self.settings.inference_token_file).encode()).hexdigest())

    def _call(self, method, path, *, payload=None):
        expires = self.clock() + self.settings.inference_timeout_seconds
        with self.lock:
            if self.clock() < self.open_until:
                raise InferenceUnavailable('circuit_open')
        try:
            token = read_service_token(self.settings.inference_token_file)
            if not hmac.compare_digest(hashlib.sha256(token.encode()).hexdigest(), self.authority):
                raise InferenceUnavailable('authority_changed')
            with self.http.stream(method, self.endpoint + path, json=payload,
                                  headers={'Authorization': 'Bearer ' + token}) as response:
                if response.status_code != 200:
                    raise InferenceUnavailable('node_refused' if response.status_code < 500 else 'node_error')
                content = bytearray()
                for chunk in response.iter_bytes():
                    if self.clock() > expires:
                        raise InferenceUnavailable('timeout')
                    content.extend(chunk)
                    if len(content) > MAX_RESPONSE_BYTES:
                        raise InferenceUnavailable('invalid_response')
                if self.clock() > expires:
                    raise InferenceUnavailable('timeout')
                value = json.loads(content)
                return value
        except (httpx.HTTPError, ValueError, OSError, RecursionError, InferenceUnavailable) as error:
            with self.lock:
                self.open_until = self.clock() + 5
                self.capabilities = None
            if isinstance(error, InferenceUnavailable):
                raise error from None
            raise InferenceUnavailable('timeout' if isinstance(error, httpx.TimeoutException) else 'transport') from None

    def health(self):
        value = self._call('GET', '/v1/inference/health')
        if not isinstance(value, dict) or value.get('schema_version') != '1' or value.get('node_revision') != self.settings.inference_revision:
            self.capabilities = None
            self._reject('version_mismatch')
        if not isinstance(value.get('models'), list) or not isinstance(value.get('crop_recognition'), dict):
            self._reject('invalid_response')
        if len(value['models']) > 128:
            self._reject('invalid_response')
        for model in [*value['models'], value['crop_recognition']]:
            if not isinstance(model, dict) or type(model.get('ready')) is not bool:
                self._reject('invalid_response')
            if model['ready'] and (not isinstance(model.get('version'), str)
                    or not isinstance(model.get('sha256'), str)
                    or re.fullmatch(r'[0-9a-f]{64}', model['sha256']) is None):
                self._reject('invalid_response')
        for model in value['models']:
            if (not isinstance(model.get('crop'), str) or not isinstance(model.get('labels'), list)
                    or not isinstance(model.get('label_names'), dict)
                    or (model.get('metadata') is not None and not isinstance(model['metadata'], dict))):
                self._reject('invalid_response')
        self.capabilities = value
        return value

    def _reject(self, reason):
        with self.lock:
            self.open_until = self.clock() + 5
            self.capabilities = None
        raise InferenceUnavailable(reason)

    def predict(self, request):
        capabilities = self.health()
        deadline = min(request.deadline_unix_ms,
                       int((self.wall() + self.settings.inference_timeout_seconds) * 1000))
        request = request.model_copy(update={'expected_node_revision': self.settings.inference_revision,
                                             'deadline_unix_ms': deadline})
        value = self._call('POST', '/v1/inference/predict', payload=request.model_dump())
        try:
            result = InferenceResponse.model_validate(value)
        except ValueError:
            self._reject('invalid_response')
        if (result.request_id != request.request_id or result.image_sha256 != request.image_sha256
                or not hmac.compare_digest(result.request_binding, request.binding())
                or result.node_revision != self.settings.inference_revision
                or self.wall() * 1000 > deadline):
            self._reject('late_or_unbound_response')
        if result.model_version != result.prediction.get('model_version'):
            self._reject('version_mismatch')
        crop = (result.prediction.get('routing') or {}).get('crop_id')
        model = (capabilities['crop_recognition'] if request.operation == 'crop' else
                 next((m for m in capabilities['models'] if m['crop'] == crop), {}))
        requires_identity = (result.accepted or bool(result.prediction.get('candidates'))
                             or result.prediction.get('expert_called') is True
                             or result.prediction.get('disease_id') is not None)
        if requires_identity and (not result.model_version or result.model_sha256 is None):
            self._reject('version_mismatch')
        if result.model_version is None and result.model_sha256 is not None:
            self._reject('version_mismatch')
        if result.model_version is not None and (not result.model_version or model.get('ready') is not True
                or model.get('version') != result.model_version or model.get('sha256') != result.model_sha256):
            self._reject('version_mismatch')
        if (result.accepted != (result.prediction['status'] in {'identified', 'recognized'})
                or result.reject_reason != result.prediction.get('rejection_reason')
                or [r.model_dump() for r in result.top3] != [r.model_dump() for r in score_rows(result.prediction)]):
            self._reject('invalid_response')
        prediction = dict(result.prediction)
        prediction['request_id'] = request.request_id
        return prediction

    def close(self):
        self.http.close()
