"""Versioned, data-minimal contract shared by local and authenticated nodes."""
import base64
import binascii
import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, StrictBool, field_validator

VERSION = '1'
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_RESPONSE_BYTES = 1024 * 1024


class InferenceUnavailable(RuntimeError):
    """Safe public failure; never includes a URL, credential or upstream body."""
    def __init__(self, reason='unavailable'):
        self.reason = reason
        super().__init__('Inference service unavailable')

    def detail(self, *, image_persisted=False):
        return {'code': 'inference_unavailable', 'reason': self.reason, 'retryable': True,
                'image_persisted': image_persisted,
                'message': ('推理服务暂不可用，原图已保留，请稍后重试' if image_persisted
                            else '推理服务暂不可用，本次未提交，请重试')}


class InferenceRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    _local_input: Any = PrivateAttr(default=None)
    schema_version: Literal['1'] = VERSION
    request_id: str = Field(pattern=r'^[0-9a-f]{32}$')
    operation: Literal['classify', 'crop'] = 'classify'
    image: str = Field(repr=False, max_length=12 * 1024 * 1024)
    image_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    crop_hint: str | None = Field(default=None, max_length=40, pattern=r'^[a-z][a-z0-9_]*$')
    leaf_confirmed: StrictBool = False
    automatic: StrictBool = True
    organ: Literal['unknown', 'leaf', 'whole_plant', 'edible_organ'] = 'unknown'
    expected_crop: str | None = Field(default=None, max_length=40, pattern=r'^[a-z][a-z0-9_]*$')
    preserve_crop_rejection: StrictBool = False
    experimental: StrictBool = False
    expected_node_revision: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    deadline_unix_ms: int = Field(gt=0)

    def image_bytes(self):
        try:
            content = base64.b64decode(self.image, validate=True)
        except (binascii.Error, ValueError):
            raise ValueError('Invalid image encoding') from None
        if not 0 < len(content) <= MAX_IMAGE_BYTES:
            raise ValueError('Image exceeds inference bound')
        if hashlib.sha256(content).hexdigest() != self.image_sha256:
            raise ValueError('Image identity mismatch')
        return content

    def binding(self):
        # No user, session, case, path, location, note or knowledge is transferred.
        value = self.model_dump(exclude={'image'})
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class InferenceScore(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    id: str = Field(min_length=1, max_length=120)
    name: str = Field(min_length=1, max_length=240)
    score: float = Field(ge=0, le=1, allow_inf_nan=False)
    raw_score: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    calibrated_score: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    score_semantics: Literal['model_score_not_diagnosis_probability'] = 'model_score_not_diagnosis_probability'


# Never merge arbitrary remote dictionaries into a case. These are prediction
# fields, not ownership, record identity, images, history or consultation data.
PREDICTION_FIELDS = frozenset({
    'status', 'title', 'candidates', 'disease_id', 'model_version', 'routing', 'organ',
    'organ_source', 'organ_status', 'organ_score', 'organ_candidates', 'rejection_reason',
    'ood', 'decision_policy', 'confidence_passed', 'expert_called', 'validation_scope',
    'quality_gate_passed', 'experimental', 'prediction_type', 'detections', 'box_format',
    'image_width', 'image_height', 'request_id', 'reference_only', 'field_verified',
    'crop_id', 'quality_issues',
})


class InferenceResponse(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    schema_version: Literal['1'] = VERSION
    request_id: str = Field(pattern=r'^[0-9a-f]{32}$')
    image_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    request_binding: str = Field(pattern=r'^[0-9a-f]{64}$')
    node_revision: str = Field(pattern=r'^[0-9a-f]{64}$')
    prediction: dict[str, Any]
    top3: list[InferenceScore] = Field(max_length=3)
    accepted: StrictBool
    reject_reason: str | None = Field(default=None, max_length=120)
    ood_score: float | None = Field(default=None, allow_inf_nan=False)
    model_version: str | None = Field(default=None, max_length=240)
    model_sha256: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    node_latency_ms: float = Field(ge=0, allow_inf_nan=False)

    @field_validator('prediction')
    @classmethod
    def prediction_only(cls, value):
        if set(value) - PREDICTION_FIELDS:
            raise ValueError('Unexpected inference prediction fields')
        if not isinstance(value.get('status'), str):
            raise ValueError('Prediction requires a state')
        if not isinstance(value.get('candidates', []), list) or len(value.get('candidates', [])) > 20:
            raise ValueError('Invalid inference candidates')
        routing = value.get('routing')
        if routing is not None and (not isinstance(routing, dict)
                or not {'crop_id', 'crop_name', 'crop_source', 'organ', 'organ_source'} <= set(routing)):
            raise ValueError('Invalid inference routing')
        if routing is not None:
            if (routing['crop_id'] is not None and not isinstance(routing['crop_id'], str)) or any(
                    not isinstance(routing[key], str) for key in ('crop_name', 'crop_source', 'organ', 'organ_source')):
                raise ValueError('Invalid inference routing values')
        for key in ('model_version', 'disease_id', 'crop_id', 'title', 'rejection_reason'):
            if value.get(key) is not None and not isinstance(value[key], str):
                raise ValueError('Invalid inference text field')
        if value.get('ood') is not None and not isinstance(value['ood'], dict):
            raise ValueError('Invalid OOD evidence')
        for item in value.get('candidates', []):
            InferenceScore.model_validate(item)
        return value


def score_rows(prediction):
    return [InferenceScore(id=row['id'], name=row['name'], score=float(row['score']))
            for row in prediction.get('candidates', [])[:3]]
