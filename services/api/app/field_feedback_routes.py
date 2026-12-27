"""Owner-scoped, version-bound corrections for explicit team collection."""
from typing import Literal

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, Field, StrictBool


class FeedbackInput(BaseModel):
    model_config = {'extra': 'forbid'}
    submission_id: str = Field(pattern=r'^[0-9a-f]{32}$')
    expected_request_id: str = Field(pattern=r'^[0-9a-f]{32}$')
    expected_revision: int = Field(ge=0)
    retain_consent: StrictBool
    crop: str | None = Field(default=None, max_length=40, pattern=r'^[a-z][a-z0-9_]*$')
    diagnosis: Literal['disease', 'healthy', 'other', 'uncertain'] = 'uncertain'
    disease_id: str | None = Field(default=None, max_length=100, pattern=r'^[a-z][a-z0-9_]*$')
    note: str = Field(default='', max_length=1000)
    withdrawn: StrictBool = False


def create_feedback_router(*, policy, get_case, mutation, knowledge, crop_ids):
    router = APIRouter()

    def context(request, owner, case_id, image_id):
        policy.require(request)
        case = get_case(owner, case_id)
        if not any(image['id'] == image_id for image in case['images']):
            raise HTTPException(404, '照片不存在')
        if not policy.original(owner, case_id, image_id):
            raise HTTPException(409, '此照片未按内测留存协议采集；不能事后推定同意')
        prediction = next((v for v in reversed(case['versions']) if v.get('image_id') == image_id), None)
        if not prediction:
            raise HTTPException(409, '此照片尚无可关联的预测版本')
        return prediction

    @router.get('/api/cases/{case_id}/images/{image_id}/feedback')
    def read(request: Request, case_id: str, image_id: str, x_client_id: str = Header(default='')):
        prediction = context(request, x_client_id, case_id, image_id)
        return {'feedback': policy.feedback(x_client_id, case_id, image_id),
                'expected_request_id': prediction['request_id']}

    @router.post('/api/cases/{case_id}/images/{image_id}/feedback')
    def save(request: Request, case_id: str, image_id: str, body: FeedbackInput,
             x_client_id: str = Header(default='')):
        with mutation(case_id):
            prediction = context(request, x_client_id, case_id, image_id)
            if prediction['request_id'] != body.expected_request_id:
                raise HTTPException(409, '本张预测已更新，请重新核对后提交纠错')
            if not body.withdrawn and not body.retain_consent:
                raise HTTPException(422, '请明确同意本次纠错留存用途')
            if body.crop is not None and body.crop not in crop_ids():
                raise HTTPException(422, '请选择列表中作物，或选择不确定')
            if body.diagnosis == 'disease':
                card = knowledge.get(body.disease_id) if body.disease_id else None
                if not card or not body.crop or card['crop'] != body.crop:
                    raise HTTPException(422, '病名必须属于所选作物')
            elif body.disease_id is not None:
                raise HTTPException(422, '健康、其他或不确定不能同时提供病名')
            return policy.save_feedback(x_client_id, case_id, image_id, body, prediction)

    @router.get('/api/cases/{case_id}/feedback-export')
    def export(request: Request, case_id: str, x_client_id: str = Header(default='')):
        policy.require(request)
        get_case(x_client_id, case_id)
        return policy.export(x_client_id, case_id)

    return router
