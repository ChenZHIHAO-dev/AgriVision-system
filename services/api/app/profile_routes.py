"""可选成员资料；头像只接收校验后重新编码的上传图片。"""
from io import BytesIO
import unicodedata

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from PIL import Image, ImageOps
from starlette.responses import Response
from starlette.concurrency import run_in_threadpool

from .imaging import prepare_image
from .schemas import ProfileRequest

AVATAR_LIMIT = 2 * 1024 * 1024


def avatar_jpeg(content):
    """Decode/resize outside the event loop, using the same bounded image checks."""
    jpeg, _ = prepare_image(content)
    with Image.open(BytesIO(jpeg)) as image:
        avatar = ImageOps.fit(image, (256, 256), method=Image.Resampling.LANCZOS)
        output = BytesIO()
        avatar.save(output, "JPEG", quality=90)
    return output.getvalue()


def create_profile_router(auth):
    router = APIRouter(prefix="/api/auth/me")

    def member(request):
        user = request.state.viewer
        if not user or user["role"] != "member":
            raise HTTPException(403, "此资料接口仅用于成员账户")
        return user

    def result(request, user_id):
        user = auth.members.profile(user_id)
        return {"user": auth.format_user(user, request.state.token),
                "account_provider": auth.account_provider(user)}

    @router.patch("")
    @router.post("")
    def update_name(request: Request, body: ProfileRequest):
        user = member(request)
        name = unicodedata.normalize("NFC", body.name.strip())
        if not 1 <= len(name) <= 32 or any(unicodedata.category(c) in {"Cc", "Cs"} for c in name):
            raise HTTPException(422, "昵称需为1–32个字符，不能包含控制字符")
        auth.members.update_name(user["id"], name)
        return result(request, user["id"])

    @router.post("/avatar")
    async def upload_avatar(request: Request, file: UploadFile = File(...)):
        user = member(request)
        content = await file.read(AVATAR_LIMIT + 1)
        if len(content) > AVATAR_LIMIT:
            raise HTTPException(413, "头像不能超过2MiB")
        try:
            jpeg = await run_in_threadpool(avatar_jpeg, content)
        except ValueError as exc:
            raise HTTPException(422, str(exc).replace("作物照片", "头像图片")) from None
        auth.members.update_avatar(user["id"], jpeg)
        return result(request, user["id"])

    @router.get("/avatar")
    def avatar(request: Request):
        owner = request.state.owner
        jpeg = auth.members.avatar(owner[2:]) if owner.startswith("u_") else None
        if jpeg is None:
            raise HTTPException(404, "头像不存在")
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})

    return router
