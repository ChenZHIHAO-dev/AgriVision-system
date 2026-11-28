"""Authenticated audio-to-draft endpoint; no case, document, or image is created."""
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from .access import require_account
from .speech import MAX_AUDIO_BYTES, SpeechUnavailable


def create_speech_router(speech):
    router = APIRouter(prefix="/api/speech", dependencies=[Depends(require_account)])

    @router.post("/transcriptions")
    async def transcribe(file: UploadFile = File(...)):
        # Framework spooling may use a temporary file for larger uploads. Closing
        # in finally releases it; audio never becomes a case or long-term asset.
        try:
            content = await file.read(MAX_AUDIO_BYTES + 1)
        finally:
            await file.close()
        if len(content) > MAX_AUDIO_BYTES:
            raise HTTPException(413, "录音不能超过 8MB，请缩短后重试")
        try:
            return await run_in_threadpool(speech.transcribe, content)
        except SpeechUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except (RuntimeError, OSError) as exc:
            # Native runtime details can contain paths; do not expose them to clients.
            raise HTTPException(503, "本地语音识别暂不可用，请稍后重试") from exc

    return router
