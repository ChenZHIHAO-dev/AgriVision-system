"""Opt-in immutable package generations; no authorization or scientific admission.

Integration stages work inside ``manager.use()`` and commits only after its exit
through ``manager.commit(generation, callback)``. All package
writers must publish a different directory; the held Windows handles reject any
in-place mutation. Unsupported platforms reject activation, preserving the
caller's original complete-verification path.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
import re
from threading import Event, RLock

if __package__:
    from .owner_trial_integrity_lease import IntegrityLease
else:
    from owner_trial_integrity_lease import IntegrityLease

CURRENT = ContextVar("verified_package_generation", default=None)


class Generation:
    def __init__(self, root, pins, *, scope, bundle_module):
        if os.name != "nt":
            raise RuntimeError("Immutable path leases unsupported; use full verification")
        self.root = bundle_module._directory(root).resolve(strict=True)
        if not scope or not isinstance(scope, str) or not pins:
            raise ValueError("Explicit scope and complete content pins required")
        self.scope, self.bundle_module = scope, bundle_module
        self.pins = dict(pins)
        self.contents, self.reads = {}, {}
        self.lock, self.revoked = RLock(), Event()
        self.users = 0
        self.closed = False
        self.controller = None
        self.lease = IntegrityLease(self.root)
        try:
            # Pin every selected artifact BEFORE a validator/loader can see it.
            for name, expected in sorted(self.pins.items()):
                path = self.root / name
                if (not isinstance(name, str) or "\\" in name or ":" in name
                        or not name or any(p in {"", ".", ".."} for p in name.split("/"))
                        or not isinstance(expected, str) or re.fullmatch("[0-9a-f]{64}", expected) is None):
                    raise ValueError("Canonical relative artifact path and full SHA required")
                self._no_links(path)
                def capture(file):
                    content = Path(file).read_bytes()
                    self.contents[name] = content
                    return hashlib.sha256(content).hexdigest()
                if self.lease.digest(path, capture) != expected:
                    raise ValueError("Generation content pin mismatch: " + name)
            self._check_namespace()
            identity = {"scope": scope, "pins": self.pins}
            self.identity = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        except BaseException:
            self._release()
            raise

    def _no_links(self, path):
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("Artifact escapes generation")
        for current in (path, *path.parents):
            if current.is_symlink() or (hasattr(current, "is_junction") and current.is_junction()):
                raise ValueError("Linked generation artifact")

    def _check_namespace(self):
        # Detect addition of metadata.json that would otherwise switch v2 to
        # legacy. Selected package directories contain exactly pinned files.
        packages = {str(Path(name).parent) for name in self.pins if Path(name).name in {"metadata.json", "bundle.json"}}
        for folder in packages:
            actual = {path.relative_to(self.root).as_posix() for path in (self.root / folder).rglob("*") if path.is_file()}
            expected = {name for name in self.pins if Path(name).is_relative_to(Path(folder))}
            if actual != expected:
                raise ValueError("Package membership/format changed")

    def check(self, *, namespace=True):
        if self.revoked.is_set() or self.closed:
            raise RuntimeError("Generation revoked or released")
        if namespace:self._check_namespace()

    def digest(self, path):
        self.check(namespace=False)
        path = Path(path).resolve(strict=True)
        name = path.relative_to(self.root).as_posix()
        if name not in self.pins:
            raise ValueError("Unpinned artifact cannot use generation")
        return self.lease.digest(path, lambda _: (_ for _ in ()).throw(RuntimeError("Unexpected rehash")))

    def read_bundle(self, directory):
        self.check(namespace=CURRENT.get() is not self)
        directory = self.bundle_module._directory(directory)
        relative = directory.relative_to(self.root)
        key = relative.as_posix()
        with self.lock:
            if key not in self.reads:
                def name(file):
                    return (relative / file).as_posix()
                if name("metadata.json") in self.contents:
                    metadata = self.contents[name("metadata.json")]
                    format_id = "legacy"
                    expected = self.pins[name("weights.pt")]
                else:
                    descriptor = json.loads(self.contents[name("bundle.json")])
                    if (type(descriptor.get("schema_version")) is not int or descriptor["schema_version"] != 2
                            or descriptor.get("kind") != "ModelBundle"
                            or descriptor.get("artifacts", {}).get("weights", {}).get("file") != "weights.pt"):
                        raise ValueError("Invalid descriptor")
                    expected = self.bundle_module._sha(descriptor["artifacts"]["weights"]["sha256"])
                    if expected != self.pins[name("weights.pt")]:
                        raise ValueError("Descriptor weights differ from generation pin")
                    metadata = json.dumps(descriptor["metadata"]).encode()
                    format_id = "v2"
                if not isinstance(json.loads(metadata), dict):
                    raise ValueError("Metadata must be an object")
                identity = (format_id, self.identity, expected)
                self.reads[key] = self.bundle_module.BundleRead(directory, metadata, identity,
                                                               self.contents[name("weights.pt")])
            return self.reads[key]

    @contextmanager
    def context(self):
        with self.lock:
            self.check()
            self.users += 1
        token = CURRENT.set(self)
        try:
            yield self
            # A revoke arriving during native inference invalidates the result,
            # even if no more file lookup occurs before the response commit.
            self.check()
        finally:
            CURRENT.reset(token)
            with self.lock:
                self.users -= 1
                if self.revoked.is_set() and self.users == 0:
                    self._release()

    def revoke(self):
        if self.controller is not None:
            return self.controller.revoke(self)
        return self._revoke()

    def _revoke(self):
        self.revoked.set()  # Immediately visible; never waits for an inference lock.
        with self.lock:
            if self.users == 0:
                self._release()

    def _release(self):
        if self.closed:
            return
        for entry in self.lease.files.values():
            self.lease.kernel.CloseHandle(entry["handle"])
        for handle in reversed(list(self.lease.directories.values())):
            self.lease.kernel.CloseHandle(handle)
        self.lease.files.clear()
        self.lease.directories.clear()
        self.contents.clear()
        self.reads.clear()
        if hasattr(self,'components'):self.components=None
        self.closed = True


class GenerationManager:
    def __init__(self, scope):
        self.scope, self.active, self.lock = scope, None, RLock()

    def activate(self, candidate, validate_and_load):
        with self.lock:
            # A failed publication is unavailable, never a silent old fallback.
            self.active = None
            if candidate.scope != self.scope:
                raise ValueError("Generation scope mismatch")
            if candidate.controller is not None and candidate.controller is not self:
                raise ValueError("Generation already belongs to another controller")
            candidate.controller = self
            with candidate.context():
                validate_and_load(candidate)
            candidate.check()
            self.active = candidate

    def rollback(self, generation, validate_and_load):
        # Reuses the full matched generation only if still explicitly permitted.
        return self.activate(generation, validate_and_load)

    def revoke(self, generation):
        with self.lock:
            generation._revoke()
            if self.active is generation:
                self.active = None

    def commit(self, generation, callback):
        """Commit staged work AFTER use(), atomically ordered against revoke.

        The callback must be synchronous and must not invoke lifecycle methods.
        An admitted commit linearizes before a later revoke obtains this lock;
        a revoke that wins the lock prevents the callback entirely. Services
        Bound generation.revoke() delegates here as well.
        """
        if CURRENT.get() is not None:
            raise RuntimeError("Exit manager.use() before committing staged results")
        with self.lock:
            if self.active is not generation:
                raise RuntimeError("Staged result belongs to an inactive generation")
            generation.check()
            return callback()

    @contextmanager
    def use(self):
        with self.lock:
            selected = self.active
            if selected is None:
                raise RuntimeError("No active verified generation")
        with selected.context():
            yield selected


def install(bundle_module, owner_trial_module, *consumers):
    """Explicit candidate wiring only. Outside context, original code is unchanged."""
    original_read, original_sha = bundle_module.read_bundle, owner_trial_module._file_sha
    original_artifact_sha = getattr(bundle_module, 'artifact_sha256', original_sha)
    def read(directory, **kwargs):
        generation = CURRENT.get()
        return original_read(directory, **kwargs) if generation is None else generation.read_bundle(directory)
    def digest(path):
        generation = CURRENT.get()
        return original_sha(path) if generation is None else generation.digest(path)
    bundle_module.read_bundle = read
    owner_trial_module._file_sha = digest
    def artifact_digest(path):
        generation = CURRENT.get()
        return original_artifact_sha(path) if generation is None else generation.digest(path)
    bundle_module.artifact_sha256 = artifact_digest
    for module in consumers:
        module.read_bundle = read
