"""Real HTTP boundaries and bounded WAV parsing; no ASR download needed for unit tests."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from threading import Event
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.application import create_app
from app.config import Settings
from app.speech import decode_wav

ROOT = Path(__file__).resolve().parents[2]


def wav(seconds=1, rate=16000, channels=1, width=2, silent=False):
    samples = np.zeros(round(rate * seconds), dtype=np.int16) if silent else (
        np.sin(np.arange(round(rate * seconds)) * 2 * np.pi * 180 / rate) * 4000
    ).astype('<i2')
    raw = BytesIO()
    with wave.open(raw, 'wb') as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(width)
        audio.setframerate(rate)
        payload = np.repeat(samples[:, None], channels, axis=1).tobytes()
        if width != 2:
            payload = b'\x20' * (len(samples) * channels * width)
        audio.writeframes(payload)
    return raw.getvalue()


@pytest.fixture
def speech_app(tmp_path, admin_hash):
    return create_app(Settings(root=ROOT, runtime=tmp_path / 'runtime', models=tmp_path / 'models',
                               admin_password_hash=admin_hash, recognition_concurrency=1))


def test_voice_is_authenticated_and_missing_model_is_explicit(speech_app, account_headers):
    with TestClient(speech_app) as client:
        public = client.get('/api/meta').json()['speech']
        assert public['ready'] is False
        assert public['reason']
        assert public['formats'] == ['wav']
        assert public['max_duration_seconds'] == 60
        assert client.post('/api/speech/transcriptions', content=b'invalid').status_code == 401
        response = client.post('/api/speech/transcriptions', headers=account_headers(client),
                               files={'file': ('voice.wav', wav(), 'audio/wav')})
        assert response.status_code == 503
        assert response.headers['cache-control'] == 'private, no-store'
        assert '本地语音模型' in response.json()['detail']


def test_transcription_only_returns_draft_and_never_creates_case_or_audio_file(speech_app, tmp_path, account_headers, monkeypatch):
    captured = []
    def transcribe(content):
        captured.append(content)
        return {'text': '小麦叶片发黄，该怎么办？', 'duration_seconds': 1,
                'language': 'zh', 'model': 'sensevoice-small-int8', 'model_version': 'test',
                'processing_seconds': 0.1}
    monkeypatch.setattr(speech_app.state.speech, 'transcribe', transcribe)
    payload = wav()
    with TestClient(speech_app) as client:
        headers = account_headers(client)
        response = client.post('/api/speech/transcriptions', headers=headers,
                               files={'file': ('voice.wav', payload, 'audio/wav')})
        assert response.status_code == 200
        assert response.json()['text'] == '小麦叶片发黄，该怎么办？'
        assert captured == [payload]
        assert client.get('/api/cases', headers=headers).json() == {'items': []}
        assert not list(tmp_path.rglob('*.wav'))
        assert not list(tmp_path.rglob('*.mp3'))


@pytest.mark.parametrize('payload', [b'', b'ID3not-a-wave', wav(0.2), wav(60.1), wav(silent=True),
                                      wav(width=3), wav(rate=4000), wav(channels=3), wav()[:-20]])
def test_invalid_or_unbounded_audio_rejected_before_model(speech_app, account_headers, payload):
    with TestClient(speech_app) as client:
        response = client.post('/api/speech/transcriptions', headers=account_headers(client),
                               files={'file': ('voice.wav', payload, 'audio/wav')})
        assert response.status_code == 422


def test_audio_upload_limit_cannot_be_bypassed_with_multipart(speech_app, account_headers):
    with TestClient(speech_app) as client:
        response = client.post('/api/speech/transcriptions', headers=account_headers(client),
                               files={'file': ('voice.wav', b'x' * (8 * 1024 * 1024 + 1), 'audio/wav')})
        assert response.status_code == 413


@pytest.mark.parametrize('rate,channels', [(8000, 1), (16000, 1), (44100, 2), (48000, 2)])
def test_wav_parser_preserves_rate_for_sherpa_resampler(rate, channels):
    samples, parsed_rate, duration = decode_wav(wav(rate=rate, channels=channels))
    assert parsed_rate == rate
    assert duration == 1
    assert samples.shape == (rate,)
    assert samples.dtype == np.float32
    assert np.max(np.abs(samples)) <= 1


def test_speech_and_vision_share_one_cpu_slot(speech_app, account_headers, monkeypatch):
    entered, release = Event(), Event()
    def blocking(content):
        entered.set()
        assert release.wait(10)
        return {'text': '测试语音'}
    monkeypatch.setattr(speech_app.state.speech, 'transcribe', blocking)
    with TestClient(speech_app) as client:
        headers = account_headers(client)
        with ThreadPoolExecutor() as pool:
            first = pool.submit(client.post, '/api/speech/transcriptions', headers=headers,
                                files={'file': ('voice.wav', wav(), 'audio/wav')})
            assert entered.wait(5)
            try:
                for path in ['/api/crop-recognition', '/api/speech/transcriptions']:
                    denied = client.post(path, headers=headers, content=b'invalid')
                    assert denied.status_code == 429
                    assert denied.headers['retry-after'] == '2'
                assert client.get('/api/meta').status_code == 200
            finally:
                release.set()
            assert first.result().status_code == 200
        assert client.post('/api/speech/transcriptions', headers=headers,
                           files={'file': ('voice.wav', wav())}).status_code == 200
