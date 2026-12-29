"""Opt-in local-trial candidate: reuse a pure, checkpoint-bound photo observation."""
from collections import OrderedDict
import hashlib
import importlib.util
from io import BytesIO
import json
from pathlib import Path
from threading import RLock
from contextlib import contextmanager
from contextvars import ContextVar
from .admin_field_trial import admin_trial_active

_SCOPE=ContextVar('raw_crop_observation_scope',default=None)

@contextmanager
def observation_scope(value):
    if not isinstance(value,tuple) or len(value)!=4 or any(not isinstance(v,str) or not v for v in value):
        raise ValueError('Owner, session, case and image scope required')
    token=_SCOPE.set(value)
    try:yield
    finally:_SCOPE.reset(token)

from .crop_recognition import CropRecognizer as BaselineCropRecognizer
from .owner_trial import is_owner_trial


class CropRecognizer(BaselineCropRecognizer):
    def __init__(self, settings, *, cache_size=32, identity_provider=None,scoped_only=False):
        super().__init__(settings)
        if type(cache_size) is not int or not 1 <= cache_size <= 256:
            raise ValueError("Explicit bounded observation cache size required")
        self._observation_limit = cache_size
        if identity_provider is not None and not callable(identity_provider):
            raise ValueError("Generation identity provider must be callable")
        self._generation_identity = identity_provider
        self.scoped_only=scoped_only
        self._observations = OrderedDict()
        self._observation_lock = RLock()
        self.cache_hits = 0
        self.cache_misses = 0

    def _identity(self, metadata):
        content = {"metadata": metadata, "device": self.settings.device,
                   "generation": self._generation_identity() if self._generation_identity else None,
                   "bundle": str(self.bundle.resolve()),
                   "experimental_leaf_gate": self.settings.allow_experimental_leaf_gate}
        return hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False,
                                         separators=(",", ":"), allow_nan=False).encode()).hexdigest()

    def clear_observations(self):
        with self._observation_lock:
            self._observations.clear()

    def predict(self, image):
        scoped=bool(self.scoped_only and _SCOPE.get() is not None and self._generation_identity
                    and self._generation_identity() and admin_trial_active(self.settings))
        if (self.scoped_only and not scoped) or (not self.scoped_only and not self.settings.allow_owner_local_trial):
            return super().predict(image)
        try:
            if isinstance(image, BytesIO):
                content = image.getvalue()
            elif isinstance(image, (str, Path)):
                content = Path(image).read_bytes()
            else:
                return super().predict(image)
        except (OSError, ValueError):
            return super().predict(image)
        photo_sha = hashlib.sha256(content).hexdigest()
        key=(_SCOPE.get(),photo_sha) if self.scoped_only else photo_sha
        # Serialize this pure predictor cache, not case records or user choices.
        # Native predictor execution is already serialized by its inference lock.
        with self._observation_lock:
            saved = self._observations.get(key)
            if saved is not None:
                # metadata() performs the ORIGINAL full bundle/weights/index and
                # review-byte validation on every hit. No mtime shortcut replaces it.
                metadata = self.metadata()
                if (isinstance(metadata, dict) and (scoped or is_owner_trial(metadata))
                        and importlib.util.find_spec("torch") is not None
                        and saved[0] == self._identity(metadata)):
                    self._observations.move_to_end(key)
                    self.cache_hits += 1
                    if self.scoped_only:self._observations.pop(key)
                    return saved[1].model_copy(deep=True)
            self.cache_misses += 1
            # A miss executes the unchanged native validation, organ and OOD path.
            # Use the exact bytes just hashed, not a second mutable file read.
            result = super().predict(BytesIO(content))
            predictor = self._cache[1] if self._cache is not None else None
            metadata = getattr(predictor, "metadata", None)
            if (result.status in {"recognized", "uncertain"} and isinstance(metadata, dict)
                    and (scoped or is_owner_trial(metadata)) and metadata.get("version") == result.model_version):
                self._observations[key] = (self._identity(metadata), result.model_copy(deep=True))
                self._observations.move_to_end(key)
                while len(self._observations) > self._observation_limit:
                    self._observations.popitem(last=False)
            return result
