"""Optional v2 descriptors; legacy metadata and release controls remain authoritative."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re


def artifact_sha256(path):
    """Full verification by default; an immutable generation may supply proof."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _linked(path):
    return path.is_symlink() or (hasattr(path, 'is_junction') and path.is_junction())


def _directory(directory):
    path = Path(directory).absolute()
    if any(_linked(parent) for parent in (path, *path.parents)):
        raise ValueError('ModelBundle directories cannot contain links or junctions')
    return path.resolve()


def _file(directory, name):
    path = directory / name
    if _linked(path) or path.resolve().parent != directory:
        raise ValueError('ModelBundle file escapes its package or is linked')
    if path.exists() and not path.is_file():
        raise ValueError('ModelBundle requires a regular package file')
    return path


def _sha(value):
    if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}', value) is None:
        raise ValueError('ModelBundle requires a complete SHA256')
    return value


@dataclass(frozen=True)
class ModelBundle:
    metadata: dict
    weights_sha256: str
    schema_version: int = 2

    def __post_init__(self):
        if type(self.schema_version) is not int or self.schema_version != 2 or not isinstance(self.metadata, dict):
            raise ValueError('Unsupported ModelBundle schema/metadata')
        _sha(self.weights_sha256)

    def to_dict(self):
        return {'schema_version': 2, 'kind': 'ModelBundle', 'metadata': self.metadata,
                'artifacts': {'weights': {'file': 'weights.pt', 'sha256': self.weights_sha256}},
                'quality_gate_passed': self.metadata.get('quality_gate_passed') is True}

    @classmethod
    def from_directory(cls, directory):
        read = read_bundle(directory)
        if read.identity is not None:
            return cls(read.metadata, read.identity[2])
        weights = _file(read.directory, 'weights.pt')
        with weights.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        return cls(read.metadata, digest)


@dataclass(frozen=True)
class BundleRead:
    """One verified read, optionally retaining immutable bytes for this load only."""
    directory: Path
    metadata_content: bytes
    identity: tuple | None
    weights_content: bytes | None = None

    @property
    def metadata(self):
        return json.loads(self.metadata_content)


def read_bundle_metadata(directory):
    return read_bundle(directory).metadata


def read_bundle(directory, *, previous_identity=None, for_prediction=False, verify_legacy=False):
    directory = _directory(directory)
    legacy = _file(directory, 'metadata.json')
    weights = _file(directory, 'weights.pt')
    if legacy.exists():
        content = legacy.read_bytes()
        if not isinstance(json.loads(content.decode('utf-8')), dict):
            raise ValueError('Legacy model metadata must be an object')
        if verify_legacy:
            weight_content=weights.read_bytes() if for_prediction else None
            actual=(hashlib.sha256(weight_content).hexdigest() if weight_content is not None
                    else artifact_sha256(weights))
            identity=('legacy-full-sha',hashlib.sha256(content).hexdigest(),actual)
            return BundleRead(directory,content,identity,weight_content if identity!=previous_identity else None)
        return BundleRead(directory, content, None)
    descriptor = _file(directory, 'bundle.json')
    descriptor_content = descriptor.read_bytes()
    envelope = json.loads(descriptor_content.decode('utf-8'))
    if (not isinstance(envelope, dict) or type(envelope.get('schema_version')) is not int
            or envelope['schema_version'] != 2 or envelope.get('kind') != 'ModelBundle'):
        raise ValueError('Unsupported ModelBundle schema')
    artifacts = envelope.get('artifacts')
    artifact = artifacts.get('weights') if isinstance(artifacts, dict) else None
    if not isinstance(artifact, dict) or artifact.get('file') != 'weights.pt':
        raise ValueError('ModelBundle weights must be the local weights.pt')
    expected = _sha(artifact.get('sha256'))
    metadata = envelope.get('metadata')
    if not isinstance(metadata, dict):
        raise ValueError('ModelBundle metadata must be an object')
    identity = ('v2', hashlib.sha256(descriptor_content).hexdigest(), expected)
    content = None
    if for_prediction and identity != previous_identity:
        # A new predictor consumes exactly these verified bytes, not a reopened path.
        content = weights.read_bytes()
        actual = hashlib.sha256(content).hexdigest()
    else:
        # Timestamp/size never substitute for checking the current actual bytes.
        with weights.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError('ModelBundle weights identity mismatch')
    return BundleRead(directory, json.dumps(metadata).encode('utf8'), identity, content)


def prediction_read(directory, read=None):
    """Internal handoff from the registry; immutable bytes are required for a v2 rebuild."""
    read = read_bundle(directory, for_prediction=True) if read is None else read
    if (not isinstance(read, BundleRead) or read.directory != _directory(directory)
            or type(read.metadata_content) is not bytes
            or (read.identity is not None and type(read.weights_content) is not bytes)):
        raise ValueError('A matching immutable ModelBundle read is required')
    return read
