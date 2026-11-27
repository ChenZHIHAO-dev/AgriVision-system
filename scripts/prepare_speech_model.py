"""Prepare the optional, CPU-only SenseVoice bundle from its publisher's release."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
URL = ('https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/'
       'sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2')
ARCHIVE_SHA256 = '7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e'
MODEL_SHA256 = 'c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51'
TOKENS_SHA256 = 'f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc'
LICENSE_URL = 'https://raw.githubusercontent.com/modelscope/FunASR/main/MODEL_LICENSE'


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=Path, default=ROOT / 'artifacts/models/speech/sensevoice-small-int8')
    args = parser.parse_args()
    target = args.target.resolve()
    target.mkdir(parents=True, exist_ok=True)
    if ((target / 'model.int8.onnx').is_file() and (target / 'tokens.txt').is_file()
            and (target / 'FUNASR_MODEL_LICENSE').is_file() and (target / 'source.json').is_file()
            and sha256(target / 'model.int8.onnx') == MODEL_SHA256
            and sha256(target / 'tokens.txt') == TOKENS_SHA256):
        print('Existing optional speech bundle verified:', target)
        return
    cache = ROOT / '.cache/speech-models'
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / 'sensevoice-small-int8.tar.bz2'
    if not archive.is_file() or sha256(archive) != ARCHIVE_SHA256:
        temporary = archive.with_suffix('.part')
        with urllib.request.urlopen(URL, timeout=60) as response, temporary.open('wb') as f:
            while block := response.read(1024 * 1024):
                f.write(block)
        if sha256(temporary) != ARCHIVE_SHA256:
            raise RuntimeError('The downloaded model archive did not match the pinned SHA256')
        temporary.replace(archive)
    with tarfile.open(archive) as tar:
        # Do not extract member paths, links, code, or arbitrary files from the archive.
        selected = {}
        for member in tar.getmembers():
            name = Path(member.name).name
            if member.isfile() and (name in {'model.int8.onnx', 'tokens.txt', 'LICENSE', 'README.md'}
                                    or '/test_wavs/' in member.name and name == 'zh.wav'):
                if name in selected:
                    raise RuntimeError('Duplicate filename in model archive')
                selected[name] = member
        for name, expected in [('model.int8.onnx', MODEL_SHA256), ('tokens.txt', TOKENS_SHA256)]:
            content = tar.extractfile(selected[name]).read()
            if hashlib.sha256(content).hexdigest() != expected:
                raise RuntimeError('Model bundle content did not match its publisher checksum')
        for name, member in selected.items():
            temporary = target / (name + '.part')
            temporary.write_bytes(tar.extractfile(member).read())
            temporary.replace(target / name)
    with urllib.request.urlopen(LICENSE_URL, timeout=30) as response:
        license_text = response.read()
    (target / 'FUNASR_MODEL_LICENSE').write_bytes(license_text)
    metadata = {'source': URL, 'archive_sha256': ARCHIVE_SHA256, 'model_sha256': MODEL_SHA256,
                'tokens_sha256': TOKENS_SHA256, 'version': '2024-07-17-int8',
                'license_url': LICENSE_URL, 'license_sha256': hashlib.sha256(license_text).hexdigest(),
                'author': 'FunAudioLLM / Alibaba; ONNX conversion by sherpa-onnx / Fangjun Kuang'}
    (target / 'source.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print('Prepared optional speech model:', target)
    print('Weights SHA256:', MODEL_SHA256)


if __name__ == '__main__':
    main()
