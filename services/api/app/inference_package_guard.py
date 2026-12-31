"""Node-local fixed deployment identity, independent from gateway accounts."""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
from pathlib import Path

CURRENT = ContextVar('inference_node_packages', default=None)


class NodePackagePins:
    def __init__(self, root, packages=None):
        self.root = Path(root).absolute()
        self.packages = tuple(packages) if packages is not None else None
        self.pins = self.scan()
        self.invalid = False

    def scan(self):
        for member in (self.root, *self.root.parents):
            if member.is_symlink() or (hasattr(member, 'is_junction') and member.is_junction()):
                raise ValueError('Inference packages must not use linked paths')
        values = {}
        roots = ([self.root / name for name in self.packages] if self.packages is not None else [self.root])
        paths = set()
        for root in roots:
            paths.add(root)
            paths.update(root.rglob('*'))
        for path in sorted(paths):
            if path.is_symlink() or (hasattr(path, 'is_junction') and path.is_junction()):
                raise ValueError('Linked inference artifact')
            if path.is_file():
                with path.open('rb') as stream:
                    values[path.relative_to(self.root).as_posix()] = hashlib.file_digest(stream, 'sha256').hexdigest()
        return values

    def check(self):
        if self.invalid:
            raise ValueError('Inference package deployment changed; restart with a newly approved revision')
        try:
            current = self.scan()
        except (OSError, ValueError):
            self.invalid = True
            raise
        if current != self.pins:
            self.invalid = True
            raise ValueError('Inference package deployment changed; restart with a newly approved revision')

    def verify_read(self, read):
        folder = read.directory.relative_to(self.root).as_posix()
        descriptor = 'metadata.json' if read.identity and read.identity[0] == 'legacy-full-sha' else 'bundle.json'
        if (self.invalid or read.identity is None
                or read.identity[1] != self.pins.get(folder + '/' + descriptor)
                or read.identity[2] != self.pins.get(folder + '/weights.pt')):
            self.invalid = True
            raise ValueError('Loaded inference bytes do not match the fixed node revision')

    @contextmanager
    def context(self):
        self.check()
        token = CURRENT.set(self)
        try:
            yield
            self.check()
        finally:
            CURRENT.reset(token)


def verify_node_read(read):
    pins = CURRENT.get()
    if pins is not None:
        pins.verify_read(read)
