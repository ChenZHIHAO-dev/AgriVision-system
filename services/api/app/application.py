import re
import logging
import importlib.util
import uuid
from contextlib import contextmanager, nullcontext
from io import BytesIO
from threading import Lock

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .access import AccountScopeMiddleware, require_account
from .auto_routing import ORGAN_NAMES
from .attachments import extract_document
from .account_routes import create_account_router
from .auth import ADMIN_USER, AuthManager
from .profile_routes import create_profile_router
from .wechat_auth import WechatLogin, WechatProvider
from .case_views import now, seed_photo_transcript, serialize_case, supersede_receipts
from .chat import Chat, vision_receipt
from .config import Settings
from .context import STAGES, fill_explicit_context, is_general_question
from .crop_feedback import CropFeedback, correction_event
from .conversation_policy import apply_context_choices, conversation_scope
from .crop_recognition import UNRECOGNIZED_LABELS
from .evidence import aggregate_images
from .field_trial import FieldTrial, CONSENT_VERSION, NOTICE
from .admin_field_trial import AdminFieldTrial, admin_trial_active
from .field_feedback_routes import create_feedback_router
from .imaging import prepare_image
from .intake import optional_context_response
from .crops import DEMO_CARDS
from .knowledge import CROP_NAMES, Knowledge, crop_scope_conflicts, query_crop_scope
from .inference_client import LocalInferenceClient, RemoteInferenceClient, request_for
from .inference_contract import InferenceUnavailable
from .owner_trial import OwnerTrialMiddleware, trial_context_active, validate_trial_settings
from .photo_scope import organ_rejection
from .recognition import recognition_state
from .repository import CaseRepository
from .security import RequestBodyLimit
from .speech import SpeechTranscriber
from .speech_routes import create_speech_router
from .schemas import (
    CaseUpdate,
    ConsultationRequest,
    Crop,
    CropRecognitionResponse,
    CropConfirmation,
    DemoRequest,
    MessageRequest,
    VisionRequest,
    PhotoOrgan,
    ResumeRequest,
)


OWNER_MANUAL_LEAF_CROPS = frozenset({"wheat", "maize", "peanut", "tomato", "cucumber"})
# A later result replaces every field of the earlier one instead of leaving
# disease evidence of the superseded crop choice on the record. Detection
# fields are listed too, so a detector's boxes never survive a classifier.
RESULT_KEYS = ("status", "title", "candidates", "disease_id", "model_version", "routing", "organ",
               "organ_source", "rejection_reason", "ood", "decision_policy", "confidence_passed",
               "expert_called", "validation_scope", "quality_gate_passed", "experimental",
               "prediction_type", "detections", "box_format", "image_width", "image_height",
               "request_id", "reference_only", "field_verified", "inference_error")
# Fields a correction or a retry clears from one photo, so a manual trial and an
# ordinary confirmation do not leave each other's marks behind.
IMAGE_RESULT_KEYS = ("manual_trial", "leaf_confirmation")


def leaf_expert(metadata):
    return bool(metadata and metadata.get("task", "disease_classification") == "disease_classification"
                and metadata.get("organ", "leaf") == "leaf")


def replace_result(case, prediction):
    for key in RESULT_KEYS:
        case.pop(key, None)
    case.update(prediction)


def same_choice(image, body):
    """The photo already carries exactly this crop choice and leaf confirmation."""
    routing = image.get("routing") or {}
    return (routing.get("crop_source") == "user_confirmed" and routing.get("crop_id") == body.crop
            and bool(image.get("leaf_confirmation")) == body.leaf_confirmed)


def latest_request_id(case, image_id):
    """The inference request that produced a photo's current result."""
    return next((item.get("request_id") for item in reversed(case["versions"])
                 if item.get("image_id") == image_id), None)


def append_prediction_version(case, image_id, prediction, *, trigger=None):
    version = {
        **prediction,
        "request_id": prediction.get("request_id") or uuid.uuid4().hex,
        "image_id": image_id,
        "created_at": now(),
        "crop": case["crop"],
        "stage": case["stage"],
    }
    if trigger is not None:
        version["trigger"] = trigger
    case["versions"].append(version)


def vision_audit(event_id, status, answer=None):
    """Never log identities, photos, prompts, answers, credentials or raw responses."""
    receipt = vision_receipt({"id": (answer or {}).get("provider_response_id"),
                              "usage": (answer or {}).get("usage")})
    logging.getLogger(__name__).info("vision_request", extra={"vision_audit": {
        "event_id": event_id, "status": status, **receipt}})


def create_app(settings=None, *, inference_client=None):
    settings = settings or Settings.from_env()
    if settings.inference_mode not in {'local', 'remote'}:
        raise ValueError('Unknown inference mode')
    if settings.inference_mode == 'remote' and (settings.allow_owner_local_trial or settings.allow_experimental_leaf_gate):
        raise ValueError('Remote inference does not inherit legacy loopback model authority')
    validate_trial_settings(settings)
    if getattr(settings, "allow_experimental_leaf_gate", False) and not settings.allow_experimental_models:
        raise ValueError("Selective leaf routing requires explicit experimental-model opt-in")
    field_trial = AdminFieldTrial(settings) if settings.admin_field_trial_enabled else FieldTrial(settings)
    store = CaseRepository(settings.runtime / "agrivision.sqlite3")
    auth = AuthManager(settings.admin_password_hash, database=store.persistent, field_trial=field_trial)
    credentials = settings.get_wechat_credentials()
    wechat = WechatLogin(auth, WechatProvider(*credentials) if credentials else None)
    knowledge = Knowledge(settings.root)
    if settings.inference_mode == 'local':
        from .models import ModelRegistry
        from .crop_recognition import CropRecognizer
        from .inference_engine import NativeInferenceEngine
        registry = ModelRegistry(settings, knowledge)
        crop_recognizer = CropRecognizer(settings)
        inference_client = inference_client or LocalInferenceClient(NativeInferenceEngine(settings, registry, crop_recognizer))
    else:
        from .inference_gateway import RemoteModelRegistry, RemoteCropRecognizer
        inference_client = inference_client or RemoteInferenceClient(settings)
        registry, crop_recognizer = RemoteModelRegistry(inference_client), RemoteCropRecognizer(inference_client)
    crop_feedback = CropFeedback()
    speech = SpeechTranscriber(settings.speech_model_dir or settings.models / "speech" / "sensevoice-small-int8", settings.speech_threads)
    chat = Chat(settings, knowledge)
    case_locks = {}
    lock_guard = Lock()

    app = FastAPI(title="AgriVision API", version="1.5.0-beta.9")
    app.add_middleware(RequestBodyLimit, max_upload=settings.max_upload)
    # 注册顺序与原实现一致：CORS 在最外层，其次鉴权/额度，再检查请求体。
    app.add_middleware(AccountScopeMiddleware, auth=auth, settings=settings)
    app.state.registry = registry
    app.state.field_trial = field_trial
    if getattr(settings, "allow_experimental_leaf_gate", False):
        @app.middleware("http")
        async def isolate_selective_leaf_service(request, call_next):
            server, client = request.scope.get("server"), request.scope.get("client")
            forwarded = any(key == "forwarded" or key.startswith("x-forwarded-") for key in request.headers)
            if (not server or server[0] not in {"127.0.0.1", "::1"}
                    or not client or client[0] not in {"127.0.0.1", "::1"} or forwarded):
                return JSONResponse({"detail": "Selective leaf preview requires an isolated loopback connection"}, status_code=403)
            return await call_next(request)
    app.state.crop_recognizer = crop_recognizer
    app.state.crop_feedback = crop_feedback
    app.state.speech = speech
    app.include_router(create_speech_router(speech))
    app.state.store = store
    field_trial.reconcile_retention(store, include_quarantined=True)
    app.state.chat = chat
    app.state.auth = auth
    app.state.inference_client = inference_client
    if settings.inference_mode == 'remote':
        from .inference_gateway import RemoteGatewayRuntime
        app.state.verified_runtime = RemoteGatewayRuntime(app, settings, inference_client)
        app.router.add_event_handler('shutdown', app.state.verified_runtime.close)
    app.state.wechat = wechat
    app.include_router(create_profile_router(auth))

    @contextmanager
    def mutation(case_id):
        with lock_guard:
            lock = case_locks.setdefault(case_id, Lock())
            if not lock.acquire(blocking=False):
                # Nothing was applied. The code lets the client tell this apart from a
                # result that changed underneath the caller, which is also a 409.
                raise HTTPException(409, {"code": "case_busy", "message": "这条记录正在处理，请稍后重试"})
        try:
            yield
        finally:
            with lock_guard:
                lock.release()
                case_locks.pop(case_id, None)

    app.include_router(create_account_router(
        auth=auth,
        store=store,
        mutation=mutation,
        version=app.version,
        model_status=registry.status,
        deepseek_configured=lambda: bool(settings.get_deepseek_key()),
        wechat=wechat,
    ))

    def owner(value):
        if not value or not re.fullmatch(r"[A-Za-z0-9_-]{8,80}", value):
            raise HTTPException(400, "缺少有效的本地会话标识")
        return value

    def get_case(client, case_id):
        case = store.get(owner(client), case_id)
        if case is None:
            raise HTTPException(404, "这条记录不存在")
        case.update(aggregate_images(case))
        return case

    def save_case(client, case):
        try:
            store.save(client, case)
            field_trial.save_predictions(client, case)
            field_trial.reconcile_retention(store, owner=client)
        except Exception as error:
            if not field_trial.enabled:
                raise
            persisted=None
            try:
                durable=getattr(store,'persistent',store)
                persisted=durable.get(client,case['id']) is not None
                field_trial.reconcile_retention(store, owner=client)
            except Exception:
                pass
            raise HTTPException(503, {"message":"保存或留存索引待核对；请读取病例，不要重复上传",
                                     "case_id":case['id'],"case_persisted":persisted}) from error

    app.include_router(create_feedback_router(
        policy=field_trial, get_case=get_case, mutation=mutation, knowledge=knowledge,
        crop_ids=lambda: set(CROP_NAMES) | set((crop_recognizer.status().get('label_names') or {})),
    ))

    def serialize(case, request):
        result = serialize_case(
            case, store=store, auth=auth, knowledge=knowledge,
            session_token=request.state.token,
        )
        if field_trial.enabled:
            result.update(experimental=True, field_verified=False, trial_notice=NOTICE)
        if settings.inference_mode == 'remote' and result.get('inference_error'):
            persisted = field_trial.result_original_is_retained(request.state.owner, case)
            result['inference_error'] = {**result['inference_error'], 'image_persisted': persisted}
            result['title'] = ('推理服务暂不可用，原图已保留，请稍后重试' if persisted
                               else '推理服务暂不可用，记录已保存，请稍后重试')
        return result

    def base_case(crop, location="", stage="不清楚", note=""):
        timestamp = now()
        return {
            "id": uuid.uuid4().hex,
            "crop": crop,
            "crop_name": CROP_NAMES.get(crop, "作物待补充"),
            "location": location,
            "stage": stage,
            "note": note,
            "variety": "",
            "created_at": timestamp,
            "updated_at": timestamp,
            "is_demo": False,
            "images": [],
            "documents": [],
            "versions": [],
            "status": "needs_model",
            "title": "图片已保存，识别模型准备中",
            "candidates": [],
            "disease_id": None,
            "model_version": None,
        }

    async def read_processed_photo(upload, *, original=False):
        try:
            content = await upload.read(settings.max_upload + 1)
        finally:
            await upload.close()
        if len(content) > settings.max_upload:
            raise HTTPException(413, "图片不能超过 8MB，请压缩后重试")
        try:
            normalized, quality = await run_in_threadpool(prepare_image, content)
            return (normalized, quality, content) if original else (normalized, quality)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    async def classify_photo(case, model_input, *, automatic=False, organ="unknown", override=None, expected_crop=None,
                            leaf_confirmed=False,image_id=None):
        if not automatic:
            # A photo declared as a non-leaf organ is stopped before any model runs.
            rejected = organ_rejection(organ)
            if rejected is not None:
                return rejected
            # An explicit crop replaces only the crop judgement, like a correction
            # does. The organ check below still runs on the server: a crop or an
            # organ declared by the client never verifies that the photo is a leaf.
            override = override or case["crop"]
        controlled=getattr(app.state,'verified_runtime',None)
        scope=controlled.observation_scope(case['id'],image_id) if controlled is not None else nullcontext()
        if controlled is not None and controlled.linux and controlled.reuse_observations:
            content=model_input.getvalue() if isinstance(model_input,BytesIO) else model_input.read_bytes()
            _normalized,current_quality=await run_in_threadpool(prepare_image,content)
            if current_quality['issues']:
                return {'status':'needs_retake','title':'需要一张更清晰的症状照片','candidates':[],
                    'disease_id':None,'model_version':None,'expert_called':False,'rejection_reason':'quality',
                    'routing':{'crop_id':override,'crop_name':CROP_NAMES.get(override,'作物待确认'),
                        'crop_source':'user_confirmed' if override else 'model','organ':'unknown',
                        'organ_source':'unavailable','organ_status':'unavailable','decision':'quality_rejected','stop_reason':'quality'},
                    'organ':'unknown','organ_source':'unavailable',
                    'request_id':uuid.uuid4().hex,'experimental':True,'field_verified':False}
            # Quality is re-evaluated; inference still consumes the original
            # normalized bytes, not a second JPEG encoding.
            model_input=BytesIO(content)
        body = request_for(model_input, automatic=automatic, organ=organ, crop_hint=override,
                           expected_crop=expected_crop, leaf_confirmed=leaf_confirmed,
                           preserve_crop_rejection=admin_trial_active(settings), experimental=admin_trial_active(settings))
        try:
            with scope:
                prediction = await run_in_threadpool(inference_client.predict, body)
        except InferenceUnavailable as error:
            prediction = {'status': 'model_error', 'title': '推理服务暂不可用，请稍后重试',
                'candidates': [], 'disease_id': None, 'model_version': None, 'expert_called': False,
                'rejection_reason': 'inference_unavailable', 'inference_error': error.detail(image_persisted=False)}
        if admin_trial_active(settings):
            prediction.update(experimental=True, field_verified=False)
        prediction["request_id"] = uuid.uuid4().hex
        return prediction

    def update_photo_scope(case, image, prediction):
        routing = prediction.get("routing")
        if routing is None:
            return
        image.update(routing=routing, crop=routing["crop_id"], organ=routing["organ"], organ_source=routing["organ_source"])
        if routing.get("crop_source") == "model" and "model_routing" not in image:
            # Kept for feedback: a later manual choice must not overwrite the model's own first prediction.
            image["model_routing"] = routing
        if routing["crop_id"] and len(case["images"]) == 1:
            case.update(crop=routing["crop_id"] if routing["crop_id"] in CROP_NAMES else None,
                        crop_name=routing["crop_name"])

    def stored_photo(case, image, client):
        if store.temporary_owner(client):
            content = store.get_image(client, case["id"], image["id"])
            if content is None:
                raise HTTPException(410, "照片已过期，请重新上传")
            return BytesIO(content)
        path = settings.runtime / "images" / case["id"] / (image["id"] + ".jpg")
        if not path.is_file():
            raise HTTPException(410, "原始照片已不可用，请重新上传")
        return path

    async def apply_upload(case, upload, client, organ="unknown", *, automatic=False, retention_consent=None):
        if field_trial.enabled and retention_consent != CONSENT_VERSION:
            await upload.close()
            raise HTTPException(422, '上传前须明确同意内测原图及独立纠错留存用途')
        processed = await read_processed_photo(upload, original=field_trial.enabled)
        normalized, quality = processed[:2]
        image_id = uuid.uuid4().hex
        folder = settings.runtime / "images" / case["id"]
        path = folder / (image_id + ".jpg")
        retention = (field_trial.retain_original(client,case['id'],image_id,processed[2])
                     if field_trial.enabled else None)
        if store.temporary_owner(client):
            store.put_image(client, case["id"], image_id, normalized)
            model_input = BytesIO(normalized)
        else:
            from .request_transaction import image_input
            model_input = image_input(path, normalized)
        case["images"].append(
            {
                "id": image_id,
                "quality": quality,
                "created_at": now(),
                "crop": case["crop"],
                "stage": case["stage"],
                "organ": organ,
                "organ_source": "user_confirmed" if organ != "unknown" else "unspecified",
                "automatic_routing": automatic,
            }
        )
        if field_trial.enabled:
            case['images'][-1]['retention'] = retention
            case.update(experimental=True, field_verified=False, field_trial=True)
        if quality["issues"]:
            prediction = {
                "status": "needs_retake",
                "title": "需要一张更清晰的症状照片",
                "candidates": [],
                "disease_id": None,
                "model_version": None,
            }
        else:
            prediction = await classify_photo(case, model_input, automatic=automatic, organ=organ,
                expected_crop=case["crop"] if len(case["images"]) > 1 else None,image_id=image_id)
        prediction.setdefault("organ", organ)
        if field_trial.enabled:
            prediction.update(experimental=True, field_verified=False, field_trial=True)
        update_photo_scope(case, case["images"][-1], prediction)
        # The record shows the latest photo's result, not a mix with the earlier photos' fields.
        replace_result(case, prediction)
        append_prediction_version(case, image_id, prediction)
        case.update(aggregate_images(case))
        case["updated_at"] = now()
        return case

    def store_feedback(case, image, previous_routing, crop_id, *, original_request_id, prediction=None):
        """Keep the choice as unverified feedback; no photo, account or record id is copied."""
        crop_metadata = crop_recognizer.metadata() or {}
        expert_metadata = (registry.metadata(crop_id) or {}) if crop_id else {}
        crop_feedback.add(correction_event(
            previous_routing=previous_routing, new_crop=crop_id,
            original_routing=image.get("model_routing"),
            original_request_id=original_request_id,
            new_request_id=(prediction or {}).get("request_id"),
            created_at=now(),
            crop_thresholds={key: crop_metadata.get(key) for key in ("version", "threshold", "margin")}
            | {"ood_method": (crop_metadata.get("ood") or {}).get("method"),
               "ood_threshold": (crop_metadata.get("ood") or {}).get("threshold")},
            expert_thresholds={key: expert_metadata.get(key) for key in
                               ("version", "threshold", "margin", "decision_policy")},
            prediction=prediction,
        ))

    @app.get("/api/health")
    def health():
        return {"application": "agrivision", "status": "ok", "version": app.version,
                "build_commit": settings.build_commit}

    @app.get("/api/meta")
    def meta(request: Request):
        model_statuses = registry.status()
        admin_authorized = bool(isinstance(field_trial, AdminFieldTrial)
                                and field_trial.authorized(request.state.viewer))
        # This is a capability list from the same native admission function used
        # by confirmation, not a promise inferred from a generic ready flag.
        declaration_crops = []
        if admin_authorized:
            for crop_id, crop_name in CROP_NAMES.items():
                metadata = registry.metadata(crop_id)
                if (leaf_expert(metadata) and metadata.get("version")
                        and (settings.inference_mode != 'remote' or (inference_client.capabilities or {}).get('leaf_declaration_allowed') is True)
                        and (settings.inference_mode == 'remote' or importlib.util.find_spec("torch") is not None)):
                    declaration_crops.append({"crop": crop_id, "name": crop_name,
                        "version": metadata["version"], "organ": "leaf",
                        "declaration_source": "admin_declaration",
                        "model_organ_verified": False})
        result = {
            "version": app.version,
            "build_commit": settings.build_commit,
            "models": model_statuses,
            "deepseek_configured": bool(settings.get_deepseek_key()),
            "knowledge_count": len(knowledge.cards),
            "crop_recognition": crop_recognizer.status(),
            "auto_routing": settings.auto_routing,
            "vision": {"enabled": bool(settings.allow_external_vision and leaf_declarer(request)), "configured": bool(settings.get_deepseek_key()),
                       "requires_explicit_consent": True, "model": "deepseek-flash",
                       "notice": "AI 视觉辅助参考，非确诊"},
            "speech": speech.status(),
            "product_count": len([p for p in knowledge.products if p.approved]),
            "max_upload_mb": 8,
            "mode": "local-development",
            "field_trial": {"enabled": field_trial.enabled, "authorized": field_trial.authorized(request.state.viewer),
                            "experimental": True, "field_verified": False,
                            "retention_consent_version": CONSENT_VERSION, "notice": NOTICE},
            "admin_field_trial": {"schema_version": 1, "enabled": settings.admin_field_trial_enabled,
                "authorized": admin_authorized,
                "leaf_declaration_allowed": bool(declaration_crops),
                "crops": declaration_crops,
                "scope": "authenticated-admin-field-trial"},
            "chat_models": ["deepseek-flash", "deepseek-v4-pro"],
            "thinking_supported": True,
            "document_types": ["txt", "md", "pdf", "docx"],
            "stages": STAGES,
        }
        if trial_context_active(settings):
            trial_models = [{"crop": item["crop"], "name": item["name"], "version": item["version"]}
                for item in model_statuses if item["ready"] and item["crop"] in OWNER_MANUAL_LEAF_CROPS
                and leaf_expert(registry.metadata(item["crop"]))]
            result["owner_local_trial"] = {"manual_leaf_trial": bool(trial_models), "crops": trial_models}
        return result

    @app.get("/api/knowledge")
    def list_knowledge(q: str = "", crop: Crop | None = None):
        return {"items": knowledge.search(q[:200], crop)}

    @app.get("/api/knowledge/{card_id}")
    def knowledge_detail(card_id: str):
        card = knowledge.get(card_id)
        if card is None:
            raise HTTPException(404, "资料不存在")
        return card

    @app.get("/api/cases")
    def cases(request: Request, x_client_id: str = Header(default="")):
        return {
            "items": [
                serialize(case, request)
                for case in store.list(owner(x_client_id))
                if case.get("images")
                or case.get("is_demo")
                or store.messages(case["id"])
            ]
        }

    @app.post("/api/cases/demo", status_code=201)
    def demo(request: Request, body: DemoRequest, x_client_id: str = Header(default="")):
        client = owner(x_client_id)
        # 没有核验资料卡的作物只演示记录流程，不借用其他作物的病名。
        disease = DEMO_CARDS[body.crop]
        card = knowledge.get(disease) if disease else None
        case = base_case(
            body.crop,
            stage="演示阶段",
            note="此记录为功能演示，不是对用户照片的识别结果",
        )
        case.update(
            {
                "is_demo": True,
                "status": "demo",
                "title": (card["title"] if card else CROP_NAMES[body.crop] + "田间观察") + " · 演示样例",
                "disease_id": disease,
            }
        )
        save_case(client, case)
        return serialize(case, request)

    @app.post("/api/crop-recognition", response_model=CropRecognitionResponse)
    async def identify_crop(file: UploadFile = File(...)):
        normalized, quality = await read_processed_photo(file)
        if quality["issues"]:
            return CropRecognitionResponse(status="needs_retake", quality_issues=quality["issues"])
        result = await run_in_threadpool(inference_client.predict, request_for(BytesIO(normalized), operation='crop'))
        return CropRecognitionResponse.model_validate(result)

    @app.post("/api/cases", status_code=201)
    async def create_case(request: Request,
        file: UploadFile = File(...),
        crop: Crop | None = Form(default=None),
        location: str = Form(default="", max_length=120),
        stage: str = Form(default="不清楚", max_length=40),
        note: str = Form(default="", max_length=2000),
        organ: PhotoOrgan = Form(default="unknown"),
        retention_consent: str | None = Form(default=None),
        x_client_id: str = Header(default=""),
    ):
        client = owner(x_client_id)
        case = await apply_upload(base_case(crop, location, stage, note), file, client, organ,
                                  automatic=crop is None, retention_consent=retention_consent)
        save_case(client, case)
        seed_photo_transcript(case, store=store, knowledge=knowledge)
        return serialize(case, request)

    @app.post(
        "/api/consultations", status_code=201, dependencies=[Depends(require_account)]
    )
    def consultation(request: Request, body: ConsultationRequest, x_client_id: str = Header(default="")):
        client = owner(x_client_id)
        case = base_case(body.crop, body.location, body.stage)
        case.update(
            {
                "status": "awaiting_image",
                "title": CROP_NAMES.get(body.crop, "作物") + "种植问答",
                "variety": body.variety,
            }
        )
        save_case(client, case)
        return serialize(case, request)

    @app.get("/api/cases/{case_id}")
    def case_detail(request: Request, case_id: str, x_client_id: str = Header(default="")):
        return serialize(get_case(x_client_id, case_id), request)

    @app.post("/api/cases/{case_id}/context")
    def update_case(request: Request,
        case_id: str, body: CaseUpdate, x_client_id: str = Header(default="")
    ):
        with mutation(case_id):
            case = get_case(x_client_id, case_id)
            if body.crop is not None:
                if case["images"] and case["crop"] != body.crop:
                    raise HTTPException(409, "更换照片对应作物时，请重新添加图片并识别")
                case["crop_name"] = CROP_NAMES[body.crop]
                if not case["images"]:
                    case["title"] = CROP_NAMES[body.crop] + "种植问答"
            fields = body.model_dump(exclude_none=True)
            if body.conversation_title is not None:
                fields["conversation_title"] = " ".join(body.conversation_title.split())
            apply_context_choices(case, fields)
            case["updated_at"] = now()
            save_case(x_client_id, case)
            return serialize(case, request)

    @app.post("/api/cases/{case_id}/images")
    async def supplement(request: Request,
        case_id: str,
        file: UploadFile = File(...),
        crop: Crop | None = Form(default=None),
        stage: str | None = Form(default=None, max_length=40),
        variety: str | None = Form(default=None, max_length=80),
        organ: PhotoOrgan = Form(default="unknown"),
        retention_consent: str | None = Form(default=None),
        x_client_id: str = Header(default=""),
    ):
        with mutation(case_id):
            case = get_case(x_client_id, case_id)
            if case["is_demo"]:
                raise HTTPException(409, "演示记录不接收照片。请新建一条识别记录")
            if len(case["images"]) >= 6:
                raise HTTPException(422, "每条识别记录最多保存 6 张照片")
            changed_crop = crop is not None and crop != case.get("crop")
            if changed_crop and case["images"]:
                raise HTTPException(
                    409, "一条识别记录只对应一种作物。识别其他作物时，请新建记录"
                )
            if crop is not None:
                case.update({"crop": crop, "crop_name": CROP_NAMES[crop]})
            if changed_crop:
                case["stage"] = "不清楚"
            # An upload's placeholder must not erase a stage already supplied in chat.
            if stage is not None and (
                stage not in ("", "不清楚") or case["stage"] in ("", "不清楚")
            ):
                case["stage"] = stage
            if variety is not None:
                case["variety"] = variety
            case = await apply_upload(case, file, owner(x_client_id), organ, automatic=crop is None,
                                      retention_consent=retention_consent)
            save_case(x_client_id, case)
            return serialize(case, request)

    def trial_admin(request):
        """The one identity that may confirm a leaf or run the manual trial."""
        viewer = request.state.viewer
        return bool(trial_context_active(settings) and viewer and viewer.get("role") == "admin"
                    and viewer.get("id") == ADMIN_USER["id"])

    def leaf_trial_ready(crop_id):
        return (crop_id in OWNER_MANUAL_LEAF_CROPS and leaf_expert(registry.metadata(crop_id))
                and importlib.util.find_spec("torch") is not None)

    def leaf_declarer(request):
        return trial_admin(request) or (isinstance(field_trial, AdminFieldTrial)
                                       and field_trial.authorized(request.state.viewer))

    def declaration_ready(crop_id):
        if isinstance(field_trial, AdminFieldTrial):
            return (leaf_expert(registry.metadata(crop_id))
                and (settings.inference_mode != 'remote' or (inference_client.capabilities or {}).get('leaf_declaration_allowed') is True)
                and (settings.inference_mode == 'remote' or importlib.util.find_spec("torch") is not None))
        return leaf_trial_ready(crop_id)

    def declined_result(image):
        """The user could not confirm a crop: no crop is assumed and no model runs."""
        routing = {**(image.get("routing") or {}), "crop_id": None, "crop_name": "作物待确认",
                   "crop_source": "user_declined", "decision": "crop_declined", "stop_reason": "crop_not_confirmed"}
        for key in ("expert_ready", "disease_crop_id", "crop_ood_skipped", "crop_score"):
            routing.pop(key, None)
        return {"routing": routing, "organ": routing.get("organ", "unknown"), "status": "needs_crop_confirmation",
                "title": "暂不能确认作物，请从列表中选择照片中的作物", "candidates": [], "disease_id": None,
                "model_version": None, "expert_called": False, "rejection_reason": "crop_declined",
                "experimental": False, "request_id": uuid.uuid4().hex}

    def withdrawn_organ(image, routing):
        """The organ evidence a photo keeps once a confirmed leaf is withdrawn.

        The confirmation stood in for the crop model's organ answer, which stays
        traceable on the photo. That answer returns; without any, the organ is
        unknown and its source unavailable.

        The routing of a photo saved the old way with a named crop carries no
        organ answer at all, so every organ field is filled in here.
        """
        if routing.get("organ_source") not in (None, "user_confirmed"):
            # Not a manual declaration: the routing's organ answer is the model's own and stays.
            return {}
        model = image.get("model_routing") or {}
        status = model.get("organ_status", routing.get("model_organ_status", "unavailable"))
        source = model.get("organ_source", "unavailable")
        certified = status == "recognized" and source == "model"
        organ = model.get("organ", "unknown") if certified else "unknown"
        return {"organ": organ, "organ_name": ORGAN_NAMES.get(organ, "部位待判断"), "organ_status": status,
                "organ_source": source, "organ_score": model.get("organ_score"),
                "organ_verified": certified}

    @app.post("/api/cases/{case_id}/images/{image_id}/crop")
    async def confirm_photo_crop(request: Request, case_id: str, image_id: str, body: CropConfirmation,
                                 x_client_id: str = Header(default="")):
        # Permission comes before every branch, so no later early return can skip it.
        if body.manual_trial:
            if not trial_admin(request):
                raise HTTPException(403, "手动实验仅供本机管理员试用")
            if not body.leaf_confirmed:
                raise HTTPException(422, "请先明确确认照片主体是清晰叶片")
            if body.crop in UNRECOGNIZED_LABELS:
                raise HTTPException(422, "不确定/其他不能用于手动试用，请先选择作物")
        if body.leaf_confirmed and not leaf_declarer(request):
            raise HTTPException(403, "叶片确认仅供本机管理员试用")
        with mutation(case_id):
            case = get_case(x_client_id, case_id)
            image = next((item for item in case["images"] if item["id"] == image_id), None)
            if image is None:
                raise HTTPException(404, "照片不存在")
            if image.get("quality", {}).get("issues"):
                raise HTTPException(422, "请先补拍清晰照片，再核对作物")
            if (body.leaf_confirmed and admin_trial_active(settings)
                    and image.get('organ') in {'edible_organ','whole_plant'}
                    and image.get('organ_source') in {'user_confirmed','model'}):
                raise HTTPException(422, "已有明确非叶记录，不能用叶片声明覆盖；请建立正确的照片记录")
            # A photo that already has a result may only be changed against the result
            # the caller saw; a missing id is as stale as a superseded one.
            latest = latest_request_id(case, image_id)
            if latest is not None and body.expected_request_id != latest:
                raise HTTPException(409, "这张照片的结果已更新，请查看最新结果后再操作"
                                    if body.expected_request_id is not None else
                                    "这张照片已有识别结果，请基于最新结果再次确认")
            if body.crop in UNRECOGNIZED_LABELS:
                # "不确定/其他" records the choice only. No crop is assumed, no model runs,
                # and the earlier disease conclusion of this photo does not stay current.
                for key in IMAGE_RESULT_KEYS:
                    image.pop(key, None)
                image["automatic_routing"] = True
                previous_routing = image.get("routing")
                original_request_id = latest_request_id(case, image_id)
                prediction = declined_result(image)
                # The withdrawn confirmation takes its leaf declaration with it: the
                # model's own organ evidence returns to the routing and the photo.
                for key in ("model_organ", "model_organ_status"):
                    prediction["routing"].pop(key, None)
                prediction["routing"].update(withdrawn_organ(image, image.get("routing") or {}))
                prediction["organ"] = prediction["routing"]["organ"]
                prediction["organ_source"] = prediction["routing"]["organ_source"]
                if len(case["images"]) == 1:
                    case.update(crop=None, crop_name="作物待补充")
                update_photo_scope(case, image, prediction)
                append_prediction_version(case, image_id, prediction, trigger="crop_declined")
                replace_result(case, prediction)
                supersede_receipts(store, case_id, [image_id], superseded_by=prediction["request_id"], created_at=now())
                store_feedback(case, image, previous_routing, None,
                               original_request_id=original_request_id, prediction=prediction)
            elif body.crop not in (OWNER_MANUAL_LEAF_CROPS if body.manual_trial else
                                   (set(CROP_NAMES) | set(crop_recognizer.status().get("labels", []))) - {"other", "unknown"}):
                raise HTTPException(422, "该作物不在本版可核对范围内")
            elif any(item["id"] != image_id and item.get("crop") not in {None, body.crop} for item in case["images"]):
                raise HTTPException(409, "不同作物请分别建立识别记录")
            elif body.manual_trial:
                if case["is_demo"] or image.get("quality", {}).get("issues") != []:
                    raise HTTPException(422, "请先上传并通过画质检查的真实叶片照片")
                if not leaf_trial_ready(body.crop):
                    raise HTTPException(422, "该作物的叶病专家尚未就绪")
                previous_routing = image.get("routing")
                limits = request.state.request_limits
                with limits.slot("recognition", settings.recognition_concurrency):
                    limits.reserve(("recognition", x_client_id), settings.recognition_per_minute, 60)
                    model_input = stored_photo(case, image, owner(x_client_id))
                    try:
                        content = model_input.getvalue() if isinstance(model_input, BytesIO) else model_input.read_bytes()
                        _unused, quality = await run_in_threadpool(prepare_image, content)
                    except (OSError, ValueError) as error:
                        raise HTTPException(422, "照片无法读取，请重新上传清晰叶片") from error
                    if quality["issues"]:
                        raise HTTPException(422, "当前照片未通过画质检查，请补拍清晰叶片")
                    # The trial takes the same routing decision as a leaf confirmation:
                    # the model's judgement that the photo is not a leaf stands here too.
                    prediction = await classify_photo(case, model_input, automatic=True,
                                                     override=body.crop, leaf_confirmed=True)
                # A named crop leaves the organ check as the only stop, so no expert call means it stopped there.
                if not prediction.get("expert_called"):
                    raise HTTPException(422, "模型判断这张照片的主体不是叶片，不能用于手动试用，请换用清晰的叶片照片")
                for key in IMAGE_RESULT_KEYS:
                    image.pop(key, None)
                manual = {"source": "user_manual_trial", "crop_id": body.crop, "leaf_confirmed": True,
                    "model_version": prediction.get("model_version"), "created_at": now(), "m1_quality": quality,
                    "original_organ": image.get("organ", "unknown"),
                    "original_organ_status": previous_routing.get("organ_status", "unavailable") if previous_routing else "unavailable"}
                routing = {**(previous_routing or {}), "crop_id": body.crop, "crop_name": CROP_NAMES[body.crop],
                    "crop_source": "user_manual_trial", "crop_candidates": (previous_routing or {}).get("crop_candidates", []),
                    "crop_model_version": (previous_routing or {}).get("crop_model_version"),
                    "organ": image.get("organ", "unknown"), "organ_name": (previous_routing or {}).get("organ_name", "部位待判断"),
                    "organ_source": image.get("organ_source", "unspecified"),
                    "organ_status": (previous_routing or {}).get("organ_status", "unavailable"),
                    "decision": "user_manual_trial", "disease_crop_id": body.crop}
                routing.pop("stop_reason", None)
                prediction.update(manual_trial=manual, routing=routing, experimental=True,
                                  validation_scope="owner-local-manual-leaf-trial", quality_gate_passed=False)
                prediction["request_id"] = uuid.uuid4().hex
                image.update(crop=body.crop, routing=routing, manual_trial=manual)
                case.update(crop=body.crop, crop_name=CROP_NAMES[body.crop])
                append_prediction_version(case, image_id, prediction, trigger="owner_manual_trial")
                replace_result(case, {key: value for key, value in prediction.items() if key != "manual_trial"})
                supersede_receipts(store, case_id, [image_id], superseded_by=prediction["request_id"], created_at=now())
            else:
                previous_routing = image.get("routing")
                if same_choice(image, body):
                    # Repeating the unchanged choice neither runs a model nor adds a record.
                    return serialize(case, request)
                original_request_id = latest_request_id(case, image_id)
                if body.leaf_confirmed and not declaration_ready(body.crop):
                    raise HTTPException(422, "该作物的叶病专家尚未就绪")
                limits = request.state.request_limits
                # A confirmed-leaf trial runs the expert, so it shares the upload inference quota.
                quota = (limits.slot("recognition", settings.recognition_concurrency) if body.leaf_confirmed
                         else nullcontext())
                with quota:
                    if body.leaf_confirmed:
                        limits.reserve(("recognition", x_client_id), settings.recognition_per_minute, 60)
                    prediction = await classify_photo(case, stored_photo(case, image, owner(x_client_id)),
                                                      automatic=True, override=body.crop, leaf_confirmed=body.leaf_confirmed,image_id=image_id)
                for key in IMAGE_RESULT_KEYS:
                    image.pop(key, None)
                # The confirmation belongs to this photo and this crop only, and is
                # kept only where the routing actually relied on it.
                if prediction["routing"].get("organ_source") == "user_confirmed":
                    image["leaf_confirmation"] = {"crop": body.crop, "image_id": image_id, "created_at": now()}
                    if admin_trial_active(settings):
                        image["leaf_confirmation"].update(source="admin_declaration",
                            declared_by=request.state.viewer['id'], model_organ_verified=False)
                image["automatic_routing"] = True
                update_photo_scope(case, image, prediction)
                append_prediction_version(case, image_id, prediction, trigger="crop_confirmation")
                replace_result(case, prediction)
                supersede_receipts(store, case_id, [image_id], superseded_by=prediction["request_id"], created_at=now())
                store_feedback(case, image, previous_routing, body.crop, prediction=prediction,
                               original_request_id=original_request_id)
            case.update(aggregate_images(case))
            case["updated_at"] = now()
            save_case(x_client_id, case)
            return serialize(case, request)

    @app.delete("/api/cases/{case_id}/images/{image_id}")
    def remove_unsent_image(request: Request,
        case_id: str, image_id: str, x_client_id: str = Header(default="")
    ):
        with mutation(case_id):
            case = get_case(x_client_id, case_id)
            if not any(image["id"] == image_id for image in case["images"]):
                raise HTTPException(404, "照片不存在")
            for message in store.messages(case_id):
                references = message.get("attachments", []) + (
                    message.get("recognition") or {}
                ).get("image_results", [])
                if any(
                    item.get("id", item.get("image_id")) == image_id
                    for item in references
                ):
                    raise HTTPException(
                        409, "这张照片已用于对话。要调整图片范围，请新建一条识别记录"
                    )
            case["images"] = [
                image for image in case["images"] if image["id"] != image_id
            ]
            case["versions"] = [
                version
                for version in case["versions"]
                if version.get("image_id") != image_id
            ]
            if store.temporary_owner(x_client_id):
                store.remove_image(case_id, image_id)
            else:
                (settings.runtime / "images" / case_id / (image_id + ".jpg")).unlink(
                    missing_ok=True
                )
            if case["images"]:
                case.update(aggregate_images(case))
            else:
                case.update(
                    status="awaiting_image",
                    title=CROP_NAMES.get(case["crop"], "作物") + "种植问答",
                    candidates=[],
                    disease_id=None,
                    model_version=None,
                    experimental=False,
                )
                case.pop("evidence", None)
            case["updated_at"] = now()
            save_case(x_client_id, case)
            if field_trial.enabled:
                field_trial.erase_image(x_client_id, case_id, image_id)
            return serialize(case, request)

    @app.post("/api/cases/{case_id}/retry")
    async def retry_recognition(request: Request, case_id: str, x_client_id: str = Header(default="")):
        with mutation(case_id):
            case = get_case(x_client_id, case_id)
            if case["is_demo"] or not case["images"]:
                raise HTTPException(409, "请先添加真实症状照片")
            inputs = []
            for image in case["images"]:
                if image.get("quality", {}).get("issues"):
                    continue
                model_input = stored_photo(case, image, x_client_id)
                inputs.append((image, model_input))
            if not inputs:
                raise HTTPException(422, "现有照片均需要补拍，请上传更清晰的照片")
            for image, model_input in inputs:
                routing = image.get("routing") or {}
                confirmed = image.get("leaf_confirmation") or {}
                # A retry reuses a leaf confirmation only while it still matches this
                # photo and crop, and the crop may still carry a trial expert.
                reuse = bool(confirmed and trial_context_active(settings)
                             and confirmed.get("crop") == routing.get("crop_id")
                             and confirmed.get("image_id") == image["id"]
                             and leaf_trial_ready(confirmed.get("crop")))
                # The retry result is a new result: an earlier manual trial's mark
                # does not survive it, and a leaf confirmation only while it is reused.
                image.pop("manual_trial", None)
                if not reuse:
                    image.pop("leaf_confirmation", None)
                prediction = await classify_photo(case, model_input, automatic=image.get("automatic_routing", False),
                    organ=image.get("organ", "unknown"),
                    override=routing.get("crop_id") if routing.get("crop_source") == "user_confirmed" else None,
                    leaf_confirmed=reuse,
                    expected_crop=case["crop"] if len(case["images"]) > 1 else None)
                prediction.setdefault("organ", image.get("organ", "unknown"))
                # The retried result replaces the earlier one whole, on the photo and on the record.
                update_photo_scope(case, image, prediction)
                append_prediction_version(case, image["id"], prediction, trigger="retry")
                replace_result(case, prediction)
            case.update(aggregate_images(case))
            case["updated_at"] = now()
            save_case(x_client_id, case)
            return serialize(case, request)

    @app.post(
        "/api/cases/{case_id}/attachments",
        status_code=201,
        dependencies=[Depends(require_account)],
    )
    async def document(request: Request,
        case_id: str,
        file: UploadFile = File(...),
        filename: str | None = Form(default=None, max_length=160),
        x_client_id: str = Header(default=""),
    ):
        with mutation(case_id):
            case = get_case(x_client_id, case_id)
            if len(case.get("documents", [])) >= 6:
                raise HTTPException(422, "每条对话最多添加 6 份资料")
            try:
                content = await file.read(settings.max_upload + 1)
            finally:
                await file.close()
            if len(content) > settings.max_upload:
                raise HTTPException(413, "资料文件过大，请拆分后上传")
            try:
                item = await run_in_threadpool(
                    extract_document, filename or file.filename or "document", content
                )
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            item.update({"id": uuid.uuid4().hex, "created_at": now()})
            case.setdefault("documents", []).append(item)
            case["updated_at"] = now()
            save_case(x_client_id, case)
            return serialize(case, request)

    @app.delete(
        "/api/cases/{case_id}/attachments/{attachment_id}",
        status_code=204,
        dependencies=[Depends(require_account)],
    )
    def remove_document(
        case_id: str, attachment_id: str, x_client_id: str = Header(default="")
    ):
        with mutation(case_id):
            case = get_case(x_client_id, case_id)
            if not any(
                document["id"] == attachment_id
                for document in case.get("documents", [])
            ):
                raise HTTPException(404, "资料附件不存在")
            case["documents"] = [
                document
                for document in case["documents"]
                if document["id"] != attachment_id
            ]
            case["updated_at"] = now()
            save_case(x_client_id, case)

    @app.get("/api/cases/{case_id}/images/{image_id}")
    def image(request: Request, case_id: str, image_id: str, access_token: str = ""):
        image_owner = request.state.owner
        if not image_owner:
            raise HTTPException(404, "图片链接已失效，请刷新记录")
        case = get_case(image_owner, case_id)
        if not any(img["id"] == image_id for img in case["images"]):
            raise HTTPException(404, "图片不存在")
        if store.temporary_owner(image_owner):
            content = store.get_image(image_owner, case_id, image_id)
            if content is None:
                raise HTTPException(404, "临时图片已过期，请重新上传")
            return Response(
                content,
                media_type="image/jpeg",
                headers={"Cache-Control": "private, no-store"},
            )
        return FileResponse(
            settings.runtime / "images" / case_id / (image_id + ".jpg"),
            media_type="image/jpeg",
            headers={"Cache-Control": "private, no-store"},
        )

    def validate_options(model, web_search):
        if web_search and (model or settings.deepseek_model) != "deepseek-flash":
            raise HTTPException(422, "联网检索请选择 DeepSeek Flash")

    def add_receipt(answer, case, text, image_ids, history):
        scope = conversation_scope(text, history)
        if scope is not None and scope != frozenset({case.get("crop")}):
            return
        if case.get("images") and (
            image_ids or re.search(r"识别|图片|照片|结果|病害", text)
        ):
            answer["recognition"] = recognition_state(case)

    @app.post("/api/cases/{case_id}/resume", dependencies=[Depends(require_account)])
    async def resume(
        case_id: str, body: ResumeRequest, x_client_id: str = Header(default="")
    ):
        with mutation(case_id):
            case = get_case(x_client_id, case_id)
            history = store.messages(case_id)
            completed = next(
                (
                    message
                    for message in reversed(history)
                    if message.get("resolved_question_id") == body.question_id
                ),
                None,
            )
            if completed:
                return completed
            pending = case.get("pending_question")
            if not pending or pending["id"] != body.question_id:
                raise HTTPException(409, "待回答问题已更新，请刷新当前对话")
            options = {
                key: getattr(body, key)
                if getattr(body, key) is not None
                else pending.get(key)
                for key in ("model", "thinking", "web_search")
            }
            validate_options(options["model"], options["web_search"])
            answer = await chat.answer(case, pending["text"], history, **options)
            add_receipt(answer, case, pending["text"], pending.get("image_ids", []), history)
            assistant = {
                "role": "assistant",
                "created_at": now(),
                "resolved_question_id": pending["id"],
                **answer,
            }
            if answer.get("provider") != "clarification":
                case.pop("pending_question", None)
                store.add_message(case_id, assistant)
            case["updated_at"] = now()
            save_case(x_client_id, case)
            return assistant

    @app.post(
        "/api/cases/{case_id}/messages",
        status_code=201,
        dependencies=[Depends(require_account)],
    )
    async def message(
        case_id: str, body: MessageRequest, x_client_id: str = Header(default="")
    ):
        text = body.text.strip()
        if not text:
            raise HTTPException(422, "请输入问题")
        with mutation(case_id):
            case = get_case(x_client_id, case_id)
            history = store.messages(case_id)
            if body.request_id:
                existing = next(
                    (
                        message
                        for message in reversed(history)
                        if message.get("request_id") == body.request_id
                        and message["role"] == "assistant"
                    ),
                    None,
                )
                if existing:
                    return existing
            crop_changed = crop_scope_conflicts(case.get("crop"), query_crop_scope(text))
            if not crop_changed and not is_general_question(text):
                fill_explicit_context(case, text)
            documents = [
                document
                for document in case.get("documents", [])
                if document["id"] in body.attachment_ids
            ]
            images = [
                image for image in case["images"] if image["id"] in body.image_ids
            ]
            if len(documents) != len(set(body.attachment_ids)) or len(images) != len(
                set(body.image_ids)
            ):
                raise HTTPException(422, "附件不属于这条对话")
            if not crop_changed and case.get("stage") in ("", "不清楚"):
                for previous in reversed(history):
                    if (
                        previous["role"] == "user"
                        and not is_general_question(previous["text"])
                        and not crop_scope_conflicts(
                            case.get("crop"), query_crop_scope(previous["text"])
                        )
                    ):
                        fill_explicit_context(case, previous["text"])
                    if case.get("stage") not in ("", "不清楚"):
                        break
            validate_options(body.model, body.web_search)
            # 资料更新只确认保存；新问题直接回答。旧待答问题仅由 /resume 主动接续。
            context_answer = (
                optional_context_response(case, text, history)
                if not body.image_ids and not body.attachment_ids and not crop_changed
                else None
            )
            answer = context_answer or await chat.answer(
                case, text, history, body.model, body.thinking, web_search=body.web_search
            )
            add_receipt(answer, case, text, body.image_ids, history)
            if context_answer is None and answer.get("notice_code") != "crop_mismatch":
                case.pop("pending_question", None)
            user_message = {
                "role": "user",
                "text": text,
                "created_at": now(),
                "sources": [],
                "provider": "user",
                "products": [],
                "attachments": [
                    {"id": document["id"], "name": document["name"], "kind": "document"}
                    for document in documents
                ]
                + [
                    {"id": image["id"], "name": "症状照片", "kind": "image"}
                    for image in images
                ],
            }
            assistant = {"role": "assistant", "created_at": now(), **answer}
            if body.request_id:
                user_message["request_id"] = body.request_id
                assistant["request_id"] = body.request_id
            store.add_exchange(case_id, user_message, assistant)
            case["updated_at"] = now()
            save_case(x_client_id, case)
            return assistant

    @app.post("/api/cases/{case_id}/vision", status_code=201, dependencies=[Depends(require_account)])
    async def vision_assistance(request: Request, case_id: str, body: VisionRequest, x_client_id: str = Header(default="")):
        event_id = uuid.uuid4().hex
        try:
            if not settings.allow_external_vision or body.allow_external is not True:
                raise HTTPException(403, "请先明确同意将本张脱敏图片发送至视觉服务；可能产生费用")
            if not leaf_declarer(request):
                raise HTTPException(403, "视觉付费试用仅供显式获准管理员，未外发图片")
            if not settings.get_deepseek_key():
                raise HTTPException(503, "视觉提供商尚未配置，未外发图片")
            with mutation(case_id):
                case = get_case(x_client_id, case_id)
                if case.get("is_demo"):
                    raise HTTPException(422, "演示记录不能作为真实视觉联调")
                image = next((item for item in case["images"] if item["id"] == body.image_id), None)
                if image is None:
                    raise HTTPException(404, "照片不属于当前记录")
                model_input = stored_photo(case, image, owner(x_client_id))
                content = model_input.getvalue() if isinstance(model_input, BytesIO) else model_input.read_bytes()
                limits = request.state.request_limits
                try:
                    with limits.slot("chat", settings.chat_concurrency):
                        limits.reserve(("chat-hour", x_client_id), settings.chat_per_hour, 3600)
                        limits.reserve(("chat-day", x_client_id), settings.chat_per_day, 86400)
                        answer = await chat.answer_image(case, content, allow_external=body.allow_external, text=body.text)
                except Exception as error:
                    import httpx
                    if isinstance(error, httpx.HTTPStatusError):
                        status = error.response.status_code
                        raise HTTPException(502, "视觉服务未完成（提供商HTTP " + str(status) + "），未产生诊断；可继续使用本地资料") from None
                    if isinstance(error, (httpx.HTTPError, ValueError, KeyError, OSError)):
                        raise HTTPException(502, "视觉服务未完成，未产生诊断；可继续使用本地资料") from None
                    raise
                assistant = {"role": "assistant", "created_at": now(), **answer, "vision_request_id": event_id}
                store.add_exchange(case_id, {"role": "user", "text": body.text, "created_at": now(), "provider": "user",
                                            "sources": [], "products": [], "attachments": [{"id": image["id"], "name": "已授权视觉参考图片", "kind": "image"}]}, assistant)
                # Persist the auxiliary conversation only; do not replace classifier
                # crop/status/disease, confidence, admission or quality-gate fields.
                case["updated_at"] = now()
                save_case(x_client_id, case)
                vision_audit(event_id, "completed", answer)
                return assistant
        except HTTPException as error:
            vision_audit(event_id, "rejected" if error.status_code < 500 else "failed")
            raise
        except Exception:
            vision_audit(event_id, "failed")
            raise

    @app.delete("/api/cases/{case_id}", status_code=204)
    def delete_case(case_id: str, x_client_id: str = Header(default="")):
        with mutation(case_id):
            case = get_case(x_client_id, case_id)
            store.delete(x_client_id, case_id)
            folder = settings.runtime / "images" / case_id
            # Only generated image paths referenced by this owned case are removed.
            for img in case["images"]:
                (folder / (img["id"] + ".jpg")).unlink(missing_ok=True)
                if field_trial.enabled:
                    field_trial.erase_image(x_client_id, case_id, img['id'])
            if folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()
            return

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors),
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["Content-Type", "X-Client-ID", "Authorization", "Idempotency-Key"],
    )
    if getattr(settings, "allow_owner_local_trial", False):
        app.add_middleware(OwnerTrialMiddleware, auth=auth, settings=settings)

    web = settings.root / "apps/client/dist/build/h5"
    if settings.serve_web and web.is_dir():
        app.mount("/", StaticFiles(directory=web, html=True), name="web")
    return app
