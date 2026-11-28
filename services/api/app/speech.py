"""Local, optional SenseVoice ASR. Uploaded audio lasts only for its request."""
import importlib.util
import re
import time
import wave
from io import BytesIO
from pathlib import Path
from threading import Lock

import numpy as np

MAX_DURATION_SECONDS = 60
MIN_DURATION_SECONDS = 0.3
MAX_AUDIO_BYTES = 8 * 1024 * 1024
MODEL_NAME = "sensevoice-small-int8"
MODEL_VERSION = "2024-07-17-int8"


class SpeechUnavailable(RuntimeError):
    pass


def decode_wav(content: bytes):
    """Validate bounded PCM16 WAV before giving any samples to native ASR code."""
    if len(content) > MAX_AUDIO_BYTES:
        raise ValueError("录音不能超过 8MB，请缩短后重试")
    try:
        with wave.open(BytesIO(content), "rb") as audio:
            channels, width, rate = audio.getnchannels(), audio.getsampwidth(), audio.getframerate()
            frames = audio.getnframes()
            if audio.getcomptype() != "NONE" or width != 2 or channels not in (1, 2):
                raise ValueError("请使用单声道或双声道的 16 位 PCM WAV 录音")
            if not 8000 <= rate <= 48000:
                raise ValueError("录音采样率需在 8000–48000Hz 之间")
            duration = frames / rate
            if not MIN_DURATION_SECONDS <= duration <= MAX_DURATION_SECONDS:
                raise ValueError("请录制 0.3–60 秒的语音")
            pcm = audio.readframes(frames)
            if len(pcm) != frames * channels * width:
                raise ValueError("录音文件不完整，请重新录制")
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError("暂只支持 PCM WAV 录音，请重新录制") from exc
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32).reshape(-1, channels).mean(axis=1)
    samples /= 32768.0
    if float(np.sqrt(np.mean(samples * samples))) < 0.002:
        raise ValueError("没有听清语音，请靠近麦克风重新录制")
    return samples, rate, duration


class SpeechTranscriber:
    """Load only on first use; every stream is private, and no sound is persisted."""

    def __init__(self, model_dir: Path, num_threads: int = 2):
        self.model_dir = model_dir
        self.num_threads = max(1, min(4, num_threads))
        self._recognizer = None
        self._lock = Lock()
        self._load_failed = False

    def status(self):
        reason = ""
        if not (self.model_dir / "model.int8.onnx").is_file() or not (self.model_dir / "tokens.txt").is_file():
            reason = "本地语音模型尚未准备好"
        elif importlib.util.find_spec("sherpa_onnx") is None:
            reason = "本地语音识别依赖尚未安装"
        elif self._load_failed:
            reason = "本地语音模型加载失败，请检查服务配置"
        return {"ready": not reason, "reason": reason, "model": MODEL_NAME,
                "model_version": MODEL_VERSION, "language": "zh", "formats": ["wav"],
                "max_duration_seconds": MAX_DURATION_SECONDS, "max_upload_mb": 8,
                "audio_retention": "request-only"}

    def _load(self):
        if self._recognizer is None:
            try:
                import sherpa_onnx
                self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                    model=str(self.model_dir / "model.int8.onnx"),
                    tokens=str(self.model_dir / "tokens.txt"),
                    num_threads=self.num_threads, provider="cpu", language="zh", use_itn=True,
                    debug=False,
                )
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                self._load_failed = True
                raise SpeechUnavailable("本地语音识别暂不可用，请稍后重试") from exc
        return self._recognizer

    def transcribe(self, content: bytes):
        samples, rate, duration = decode_wav(content)
        if not self.status()["ready"]:
            raise SpeechUnavailable(self.status()["reason"])
        started = time.monotonic()
        # The HTTP middleware shares CPU slots with vision; this lock also prevents
        # two streams entering this optional native recognizer at the same time.
        with self._lock:
            recognizer = self._load()
            stream = recognizer.create_stream()
            # sherpa-onnx resamples supported input rates to the model's 16kHz.
            stream.accept_waveform(rate, samples)
            recognizer.decode_stream(stream)
            text = re.sub(r"<\|[^|]+\|>", "", stream.result.text).strip()
        if not text:
            raise ValueError("没有识别出文字，请重新录制或直接输入")
        return {"text": text, "duration_seconds": round(duration, 3), "language": "zh",
                "model": MODEL_NAME, "model_version": MODEL_VERSION,
                "processing_seconds": round(time.monotonic() - started, 3)}
