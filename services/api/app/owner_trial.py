"""Default-off, administrator-local model loadability; never quality acceptance."""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import math
from pathlib import Path
import re
from urllib.parse import urlsplit

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from .access import PUBLIC_ENDPOINTS
from .auth import ADMIN_USER
from ml.agrivision_ml.review import has_accepted_reviewer


STAGE = "owner_local_trial"
_CONTEXT = ContextVar("agrivision_owner_trial", default=None)
_BOUND_MODELS = ContextVar('agrivision_bound_model_generations', default=())
_MUTABLE = frozenset({"version", "release_stage", "experimental", "validated", "field_verified",
    "quality_gate_passed", "internal_acceptance_passed", "development_only", "development_ready",
    "owner_local_trial", "leaf_gate"})
_FLAGS = {"experimental": True, "validated": False, "field_verified": False,
    "quality_gate_passed": False, "internal_acceptance_passed": False,
    "development_only": False, "development_ready": True}


def runtime_sha256(metadata):
    """Bind all source fields except explicit release controls and reviewed leaf evidence."""
    body = {key: value for key, value in metadata.items() if key not in _MUTABLE}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _no_links(path, boundary):
    current = Path(path)
    while current.is_relative_to(boundary):
        if current.is_symlink() or (hasattr(current, "is_junction") and current.is_junction()):
            raise ValueError("Owner trial paths cannot contain links or junctions")
        if current == boundary:
            break
        current = current.parent


def validate_trial_settings(settings):
    if not getattr(settings, "allow_owner_local_trial", False):
        return
    if settings.allow_owner_local_trial is not True or settings.wechat_login_enabled:
        raise ValueError("Owner trial requires explicit opt-in and administrator-only authentication")
    root = Path(settings.root).resolve()
    local = root / "docs/local"
    directories = [Path(settings.runtime), Path(settings.models)]
    for path in directories:
        if not path.is_absolute():
            raise ValueError("Owner trial paths must be explicit absolute paths")
        _no_links(path, root)
        resolved = path.resolve()
        if resolved == local or not resolved.is_relative_to(local):
            raise ValueError("Owner trial runtime and models must be isolated inside docs/local")
    runtime, models = (path.resolve() for path in directories)
    if runtime.is_relative_to(models) or models.is_relative_to(runtime):
        raise ValueError("Owner trial runtime and models must not overlap")


def _context_key(settings):
    return tuple(str(Path(path).resolve()) for path in (settings.root, settings.models, settings.runtime))


@contextmanager
def owner_trial_context(settings, *, purpose="manual"):
    """Trusted local caller only; HTTP authorization is enforced by the middleware."""
    if not getattr(settings, "allow_owner_local_trial", False) or purpose not in {"manual", "joint-evaluation"}:
        raise ValueError("Explicit owner trial context/purpose required")
    validate_trial_settings(settings)
    token = _CONTEXT.set((_context_key(settings), purpose))
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def trial_context_active(settings):
    current = _CONTEXT.get()
    return bool(getattr(settings, "allow_owner_local_trial", False) and current
                and (current[0] == _context_key(settings) or _context_key(settings) in _BOUND_MODELS.get()))


@contextmanager
def owner_trial_binding(settings):
    """Bind one controlled model directory to the already authenticated runtime."""
    current=_CONTEXT.get()
    validate_trial_settings(settings)
    key=_context_key(settings)
    if not current or (current[0][0],current[0][2])!=(key[0],key[2]):
        raise ValueError('A model binding cannot cross application or runtime scope')
    token=_BOUND_MODELS.set((*_BOUND_MODELS.get(),key))
    try:yield
    finally:_BOUND_MODELS.reset(token)


def is_owner_trial(metadata):
    return metadata.get("release_stage") == STAGE or "owner_local_trial" in metadata


def _sha(value):
    if not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError("Owner trial requires an exact SHA256")
    return value


def _file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _bound_file(bundle, declaration, suffix, limit):
    if not isinstance(declaration, dict) or set(declaration) != {"file", "sha256"}:
        raise ValueError("Owner trial sidecar needs an exact file and SHA")
    name = declaration["file"]
    if (not isinstance(name, str) or not name or Path(name).is_absolute() or Path(name).drive
            or "\\" in name or ":" in name):
        raise ValueError("Owner trial sidecar must be relative")
    path = bundle / name
    _no_links(path, bundle)
    path = path.resolve(strict=True)
    if not path.is_relative_to(bundle) or path.suffix != suffix or not path.is_file():
        raise ValueError("Owner trial sidecar escapes its bundle")
    if not 0 < path.stat().st_size <= limit or _file_sha(path) != _sha(declaration["sha256"]):
        raise ValueError("Owner trial file size/SHA differs")
    return path


def _read_json(bundle, declaration):
    path = _bound_file(bundle, declaration, ".json", 4 * 1024 * 1024)
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("Duplicate owner trial JSON key")
            value[key] = item
        return value
    def invalid(value):
        raise ValueError("Nonfinite owner trial JSON: " + value)
    value = json.loads(path.read_bytes(), object_pairs_hook=unique, parse_constant=invalid)
    if not isinstance(value, dict):
        raise ValueError("Owner trial evidence must be a JSON object")
    return value


def validate_trial_bundle(bundle, metadata, bundle_id):
    """Verify bytes/evidence only. Does not construct a network or grant context."""
    bundle = Path(bundle)
    _no_links(bundle, bundle.parent)
    bundle = bundle.resolve(strict=True)
    if metadata.get("release_stage") != STAGE or any(metadata.get(k) is not v for k, v in _FLAGS.items()):
        raise ValueError("Owner trial flags cannot imply scientific acceptance")
    spec = metadata["owner_local_trial"]
    if spec.get("schema_version") != 1 or spec.get("scope") != "loopback_admin_functional_trial":
        raise ValueError("Owner trial scope/schema differs")
    report = _read_json(bundle, spec["report"])
    review = _read_json(bundle, spec["review"])
    if (report.get("schema_version") != 1 or report.get("scope") != "owner_local_trial_loadability_only"
            or report.get("bundle_id") != bundle_id or report.get("trial_version") != metadata.get("version")
            or report.get("purpose") != "owner_local_manual_functional_validation"
            or any(report.get(k) is not False for k in ("quality_gate_passed", "internal_acceptance_passed", "scientific_acceptance_passed"))):
        raise ValueError("Owner trial report does not preserve failed quality gates")
    source = _read_json(bundle, report["source_metadata"])
    if is_owner_trial(source) or runtime_sha256(source) != runtime_sha256(metadata):
        raise ValueError("Owner trial changed source labels, preprocessing, organ or OOD")
    _bound_file(bundle, {"file": "weights.pt", "sha256": report["source_weights_sha256"]}, ".pt", 2 * 1024**3)
    weight_sha = report["source_weights_sha256"]
    if source.get("weights_sha256") != weight_sha or metadata.get("weights_sha256") != weight_sha:
        raise ValueError("Owner trial checkpoint is not bound to its source")
    runtime_sha = runtime_sha256(metadata)
    if report.get("runtime_sha256") != runtime_sha:
        raise ValueError("Owner trial runtime fingerprint differs")
    binding = review.get("identity", {}).get("trial_bindings", {}).get(bundle_id, {})
    if (not has_accepted_reviewer(review)
            or review.get("decision") not in {"approved", "conditionally_approved"}
            or review.get("conditions_satisfied") is not True
            or review.get("identity", {}).get("scope") != "owner_local_trial_export"
            or any(binding.get(k) != v for k, v in {"report_sha256": spec["report"]["sha256"],
                "runtime_sha256": runtime_sha, "weights_sha256": weight_sha}.items())):
        raise ValueError("Owner trial independent approval does not bind these exact files")
    ood = metadata["ood"]
    if (not isinstance(ood, dict) or ood.get("schema_version") != 1
            or ood.get("method") not in {"msp", "energy", "knn", "vim"}
            or ood.get("calibrated") is not True or ood.get("calibration_split") != "val"
            or ood.get("score_direction") != "higher_is_unknown"
            or ood.get("model_weights_sha256") != weight_sha
            or type(ood.get("threshold")) not in {int, float} or not math.isfinite(ood["threshold"])
            or type(ood.get("temperature")) not in {int, float} or not math.isfinite(ood["temperature"])
            or ood["temperature"] <= 0 or not isinstance(ood.get("feature_layer"), str) or not ood["feature_layer"]):
        raise ValueError("Owner trial needs actual checkpoint-bound calibrated OOD")
    if ood["method"] in {"knn", "vim"}:
        if ood["temperature"] != 1.:
            raise ValueError("Feature OOD requires raw final-affine coordinates")
        _bound_file(bundle, {"file": ood["index_file"], "sha256": ood["index_sha256"]}, ".npz", 1024**3)
    failed = _read_json(bundle, report["ood_final_report"])
    attachment = source.get("ood_attachment", {})
    if (report["ood_final_report"]["sha256"] != attachment.get("final_report_sha256")
            or failed.get("selection_lock_sha256") != attachment.get("selection_lock_sha256")
            or failed.get("method_count") != 1 or failed.get("final_used_for_selection") is not False
            or failed.get("method") != ood["method"] or failed.get("locked_threshold") != ood["threshold"]
            or not isinstance(failed.get("unknown_final"), dict) or not failed["unknown_final"]):
        raise ValueError("Owner trial must bind the immutable failed final OOD report")
    return True


def deployment_eligible(settings, bundle, metadata, bundle_id):
    if is_owner_trial(metadata):
        if not trial_context_active(settings):
            return False
        try:
            return validate_trial_bundle(bundle, metadata, bundle_id)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return False
    return ((metadata.get("validated") is True or (settings.allow_experimental_models
             and metadata.get("development_ready") is True)) and not metadata.get("development_only"))


class OwnerTrialMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, *, auth, settings):
        super().__init__(app)
        self.auth, self.settings = auth, settings

    async def dispatch(self, request, call_next):
        server, client = request.scope.get("server"), request.scope.get("client")
        forwarded = any(key == "forwarded" or key.startswith("x-forwarded-") for key in request.headers)
        try:
            hosts = request.headers.getlist("host")
            host = urlsplit("//" + hosts[0])
            host_ok = (len(hosts) == 1 and host.hostname in {"127.0.0.1", "localhost"} and not host.username and not host.password
                and not host.path and not host.query and not host.fragment
                and (host.port or (443 if request.scope.get("scheme") == "https" else 80)) == server[1])
        except (ValueError, TypeError, IndexError):
            host_ok = False
        if (not server or server[0] != "127.0.0.1" or not client or client[0] != "127.0.0.1"
                or forwarded or not host_ok):
            return JSONResponse({"detail": "Owner trial requires a direct isolated loopback connection"}, 403)
        path, method = request.url.path, request.method
        header = request.headers.get("authorization", "")
        viewer = self.auth.verify(header[7:]) if header.startswith("Bearer ") else None
        admin = bool(viewer and viewer.get("role") == "admin" and viewer.get("id") == ADMIN_USER["id"])
        public = (method, path) in PUBLIC_ENDPOINTS or (method == "GET" and re.fullmatch(r"/api/knowledge/[^/]+", path))
        image_admin = False
        image = re.fullmatch(r"/api/cases/([^/]+)/images/([^/]+)", path)
        if method == "GET" and image:
            image_admin = self.auth.image_owner(request.query_params.get("access_token", ""), *image.groups()) == "u_" + ADMIN_USER["id"]
        if path.startswith("/api/") and method != "OPTIONS" and not public and not admin and not image_admin:
            return JSONResponse({"detail": "Owner trial requires the existing administrator session"},
                403 if viewer else 401, headers={"Cache-Control": "private, no-store", "WWW-Authenticate": "Bearer"})
        if admin:
            with owner_trial_context(self.settings):
                runtime = getattr(request.app.state, 'verified_runtime', None)
                response = (await runtime.dispatch(request, call_next) if runtime is not None
                            else await call_next(request))
        else:
            response = await call_next(request)
        response.headers["Cache-Control"] = "private, no-store"
        return response
