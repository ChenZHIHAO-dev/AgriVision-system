from typing import Annotated, Literal

from pydantic import BaseModel, Field, StrictBool, StringConstraints, model_serializer

from .crops import Crop

PhotoOrgan = Literal["leaf", "edible_organ", "whole_plant", "unknown"]


class CropCandidate(BaseModel):
    id: str
    name: str
    score: float = Field(ge=0, le=1)


class OrganCandidate(BaseModel):
    id: Literal["leaf", "edible_organ", "whole_plant"]
    score: float = Field(ge=0, le=1)


class CropOODEvidence(BaseModel):
    status: Literal["calibrated", "uncalibrated", "unavailable"]
    method: Literal["msp", "energy", "knn", "vim"] | None = None
    score: float | None = Field(default=None, allow_inf_nan=False, strict=True)
    score_direction: Literal["higher_is_unknown"] | None = None
    threshold: float | None = Field(default=None, allow_inf_nan=False, strict=True)
    rejected: bool | None = Field(default=None, strict=True)


class CropRecognitionResponse(BaseModel):
    status: Literal["recognized", "uncertain", "needs_retake", "model_unavailable", "service_error"]
    crop_id: str | None = None
    candidates: list[CropCandidate] = Field(default_factory=list)
    model_version: str | None = None
    quality_issues: list[str] = Field(default_factory=list)
    experimental: bool = False
    organ: PhotoOrgan = "unknown"
    organ_source: Literal["model", "unavailable"] = "unavailable"
    organ_status: Literal["recognized", "uncertain", "unvalidated", "unavailable"] = "unavailable"
    organ_score: float | None = Field(default=None, ge=0, le=1)
    organ_candidates: list[OrganCandidate] = Field(default_factory=list)
    ood: CropOODEvidence | None = None
    rejection_reason: Literal["ood", "ood_uncalibrated"] | None = None

    @model_serializer(mode="wrap")
    def serialize_optional_ood(self, handler):
        result = handler(self)
        # A legacy bundle keeps its existing public response shape. Configured
        # OOD is explicit rather than a fabricated default score or rejection.
        for name in ("ood", "rejection_reason"):
            if result.get(name) is None:
                result.pop(name, None)
        return result


class CropConfirmation(BaseModel):
    crop: str = Field(min_length=2, max_length=40, pattern=r"^[a-z][a-z0-9_]*$")
    manual_trial: StrictBool = False
    leaf_confirmed: StrictBool = False
    # The inference request the caller saw for this photo. Once the photo has a
    # result the field is required: a correction based on a superseded result, or
    # on an unnamed one, is refused (409) instead of overwriting the newer one.
    # The caller then reads the latest record and confirms again; it never replays.
    expected_request_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")


class DemoRequest(BaseModel):
    crop: Crop = "wheat"


class ResumeRequest(BaseModel):
    question_id: str = Field(min_length=1, max_length=80)
    model: Literal["deepseek-flash", "deepseek-v4-pro"] | None = None
    thinking: bool | None = None
    web_search: bool | None = None


class VisionRequest(BaseModel):
    model_config = {"extra": "forbid"}
    image_id: str = Field(min_length=1, max_length=80)
    allow_external: bool = Field(default=False, strict=True)
    text: str = Field(default="请描述可见症状、可能的鉴别方向及需核对的信息。", max_length=2000)


class MessageRequest(BaseModel):
    request_id: str | None = Field(default=None, max_length=80)
    text: str = Field(min_length=1, max_length=12000)
    model: Literal["deepseek-flash", "deepseek-v4-pro"] | None = None
    thinking: bool = False
    web_search: bool = False
    attachment_ids: list[str] = Field(default_factory=list, max_length=6)
    image_ids: list[str] = Field(default_factory=list, max_length=6)


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=24)
    password: str = Field(min_length=1, max_length=64, repr=False)
    remember: bool = False
    continue_case_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")


class GuestEndRequest(BaseModel):
    client_id: str = Field(default="", max_length=80)


class WechatLoginRequest(BaseModel):
    model_config = {"extra": "forbid"}
    code: str = Field(min_length=1, max_length=256, repr=False)
    phone_code: str | None = Field(default=None, min_length=1, max_length=256, repr=False)
    remember: bool = False
    continue_case_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")


class ProfileRequest(BaseModel):
    model_config = {"extra": "forbid"}
    name: str = Field(min_length=1, max_length=32)


class ConsultationRequest(BaseModel):
    crop: Crop | None = None
    location: str = Field(default="", max_length=120)
    stage: str = Field(default="不清楚", max_length=40)
    variety: str = Field(default="", max_length=80)


class CaseUpdate(BaseModel):
    skip_context_fields: list[Literal["crop", "stage", "location"]] = Field(default_factory=list, max_length=3)
    conversation_title: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=50)]
        | None
    ) = None
    crop: Crop | None = None
    variety: str | None = Field(default=None, max_length=80)
    stage: str | None = Field(default=None, max_length=40)
    location: str | None = Field(default=None, max_length=120)
    note: str | None = Field(default=None, max_length=2000)


class Product(BaseModel):
    id: str
    name: str
    registration: str
    ingredient: str
    formulation: str
    crops: list[Crop]
    disease_ids: list[str]
    label_url: str
    instructions: str
    reviewed_by: str
    reviewed_at: str
    valid_until: str
    approved: bool = False
