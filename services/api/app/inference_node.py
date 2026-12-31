"""Independent authenticated visual node; no user database or image retention."""
from dataclasses import replace
import asyncio
import hmac
import re
import threading
import time

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from .config import Settings
from .imaging import prepare_image
from .inference_client import read_service_token
from .inference_contract import (InferenceRequest, InferenceResponse, InferenceUnavailable,
                                 score_rows)
from .security import RequestBodyLimit


def create_inference_app(settings=None, *, engine=None, clock=time.time):
    settings = settings or Settings.from_env()
    if settings.inference_token_file is None:
        raise ValueError('Inference node requires a private service credential')
    initial_token = read_service_token(settings.inference_token_file)
    if engine is None:
        if re.fullmatch(r'[0-9a-f]{40}', settings.build_commit) is None:
            raise ValueError('Native inference node requires its approved build commit')
        # Native scientific admission remains independent of the service token.
        from .models import ModelRegistry
        from .crop_recognition import CropRecognizer
        from .inference_engine import NativeInferenceEngine, ModelLabelNamespace
        native = replace(settings, inference_verify_packages=True, allow_owner_local_trial=False,
                         admin_field_trial_enabled=False, field_trial_enabled=False,
                         allow_experimental_leaf_gate=False, allow_external_vision=False)
        engine = NativeInferenceEngine(native, ModelRegistry(native, ModelLabelNamespace(native.models)),
                                       CropRecognizer(native))
    app = FastAPI(title='AgriVision Inference API', version='1')
    app.add_middleware(RequestBodyLimit, max_upload=12 * 1024 * 1024)
    lock = threading.RLock()
    calls = {}  # Request bindings, never image bytes, results or user identities.
    gate = asyncio.Lock()
    app.state.engine = engine

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request, _error):
        # Framework validation details may echo a supplied base64 image.
        return JSONResponse({'detail': 'Invalid inference request'}, status_code=422)

    @app.middleware('http')
    async def authenticate(request, call_next):
        # Terminate TLS here; do not manufacture security from forwarding headers.
        if request.url.scheme != 'https':
            return JSONResponse({'detail': 'TLS required'}, status_code=403)
        bearer = request.headers.get('authorization', '')
        try:
            current = read_service_token(settings.inference_token_file)
        except (OSError, ValueError):
            return JSONResponse({'detail': 'Inference authority unavailable'}, status_code=503)
        if (not hmac.compare_digest(current, initial_token) or not bearer.startswith('Bearer ')
                or not hmac.compare_digest(bearer[7:], current)):
            return JSONResponse({'detail': 'Inference authorization required'}, status_code=401)
        if request.method == 'POST' and request.url.path == '/v1/inference/predict':
            if gate.locked():
                return JSONResponse({'detail': {'code': 'inference_busy', 'retryable': True}}, status_code=429)
            async with gate:
                return await call_next(request)
        return await call_next(request)

    @app.get('/v1/inference/health')
    def health():
        try:
            return engine.health()
        except (RuntimeError, OSError, ValueError):
            return JSONResponse({'detail': InferenceUnavailable('node_unavailable').detail()}, status_code=503)

    @app.post('/v1/inference/predict')
    async def predict(body: InferenceRequest):
        started = time.monotonic()
        if body.deadline_unix_ms <= clock() * 1000:
            return JSONResponse({'detail': InferenceUnavailable('deadline').detail()}, status_code=504)
        if body.leaf_confirmed and (not settings.inference_node_allow_leaf_declaration or not body.experimental):
            return JSONResponse({'detail': 'Leaf declaration is not authorized for this node'}, status_code=403)
        try:
            content = body.image_bytes()
        except ValueError:
            return JSONResponse({'detail': 'Invalid bound inference image'}, status_code=422)
        binding = body.binding()
        with lock:
            if body.request_id in calls:
                return JSONResponse({'detail': {'code': 'inference_request_consumed', 'retryable': False}}, status_code=409)
            if len(calls) >= 4096:
                return JSONResponse({'detail': InferenceUnavailable('request_capacity').detail()}, status_code=503)
            calls[body.request_id] = binding
        try:
            before = await run_in_threadpool(engine.health)
            if body.expected_node_revision != before['node_revision']:
                return JSONResponse({'detail': 'Inference version changed'}, status_code=409)
            # Validate format/quality without re-encoding the gateway's normalized
            # bytes as a second model input. Tensor preprocessing stays native.
            _normalized, quality = await run_in_threadpool(prepare_image, content)
            if quality['issues']:
                prediction = {'status': 'needs_retake', 'title': '需要一张更清晰的症状照片',
                    'candidates': [], 'disease_id': None, 'model_version': None,
                    'expert_called': False, 'rejection_reason': 'quality', 'quality_issues': quality['issues']}
            else:
                prediction = await run_in_threadpool(engine.predict, body)
            after = await run_in_threadpool(engine.health)
            current_token = read_service_token(settings.inference_token_file)
            if (after['node_revision'] != before['node_revision']
                    or not hmac.compare_digest(current_token, initial_token)
                    or clock() * 1000 > body.deadline_unix_ms):
                return JSONResponse({'detail': InferenceUnavailable('late_or_changed').detail()}, status_code=504)
            prediction = dict(prediction)
            prediction['request_id'] = body.request_id
            rows = score_rows(prediction)
            crop = (prediction.get('routing') or {}).get('crop_id')
            model = (before['crop_recognition'] if body.operation == 'crop' else
                     next((m for m in before['models'] if m['crop'] == crop), {}))
            ood = prediction.get('ood') or (prediction.get('routing') or {}).get('crop_ood') or {}
            response = InferenceResponse(request_id=body.request_id, image_sha256=body.image_sha256,
                request_binding=binding, node_revision=before['node_revision'], prediction=prediction,
                top3=rows, accepted=prediction.get('status') in {'identified', 'recognized'},
                reject_reason=prediction.get('rejection_reason'), ood_score=ood.get('score'),
                model_version=prediction.get('model_version'),
                model_sha256=model.get('sha256') if prediction.get('model_version') else None,
                node_latency_ms=(time.monotonic() - started) * 1000)
            return response.model_dump()
        except (RuntimeError, OSError, ValueError, KeyError, TypeError):
            return JSONResponse({'detail': InferenceUnavailable('node_error').detail()}, status_code=503)
        finally:
            # Only request-id/binding tombstones survive; no original or result cache.
            del content
    return app
