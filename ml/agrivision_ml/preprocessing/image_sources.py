"""Read pinned image files or ZIP members without extracting another image tree.

``sha256`` always identifies the original encoded image, including when a row
declares a crop. ``crop_box`` is an optional JSON/list of integer pixel edges
``[left, top, right, bottom]`` in the original encoded frame, before EXIF
orientation. Dataset producers must retain parent identities and split groups.
"""

import hashlib
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
from threading import RLock
import zipfile

from PIL import Image

from .images import decode_rgb


def _positive_integer(value, name):
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(name + " must be a positive integer")
    return value


def _crop_box(value, width, height):
    if isinstance(value, str):
        value = json.loads(value)
    if (not isinstance(value, (list, tuple)) or len(value) != 4
            or any(isinstance(x, bool) or not isinstance(x, int) for x in value)):
        raise ValueError("crop_box requires four integer pixel edges")
    left, top, right, bottom = value
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("crop_box must be nonempty and inside the encoded frame")
    return left, top, right, bottom


def _oriented_box(box, width, height, orientation):
    left, top, right, bottom = box
    boxes = {
        1: (left, top, right, bottom),
        2: (width - right, top, width - left, bottom),
        3: (width - right, height - bottom, width - left, height - top),
        4: (left, height - bottom, right, height - top),
        5: (top, left, bottom, right),
        6: (height - bottom, left, height - top, right),
        7: (height - bottom, width - right, height - top, width - left),
        8: (top, width - right, bottom, width - left),
    }
    if orientation not in boxes:
        raise ValueError("Unsupported EXIF orientation for a crop")
    return boxes[orientation]


class ImageSourceReader:
    """A bounded, process-local reader shared by archive-aware data consumers.

    ZIP handles and member indexes are reused within a process. The caller pins
    the archive once in its execution identity; individual reads check member
    length, CRC and the original image SHA rather than rehashing the whole ZIP.
    ``verify_sha256=False`` is reserved for initial fingerprint collection or
    consumers that already performed an explicit source preflight.
    """

    def __init__(self, root, *, max_image_bytes=64 * 1024 * 1024, max_pixels=25_000_000):
        self.root = Path(root).resolve()
        self.max_image_bytes = _positive_integer(max_image_bytes, "max_image_bytes")
        self.max_pixels = _positive_integer(max_pixels, "max_pixels")
        self._pid = os.getpid()
        self._archives = {}
        self._lock = RLock()

    def __getstate__(self):
        return {**self.__dict__, "_archives": {}, "_lock": None}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._pid, self._lock = os.getpid(), RLock()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()

    def close(self):
        with self._lock:
            for archive, _stamp, _duplicates in self._archives.values():
                archive.close()
            self._archives.clear()

    def _path(self, value):
        if not isinstance(value, str) or not value:
            raise ValueError("An explicit image/archive path is required")
        path = (self.root / value).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Image/archive path escapes dataset root")
        return path

    @staticmethod
    def _stamp(path):
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

    def _zip_bytes(self, row):
        member = row.get("member")
        if (not isinstance(member, str) or not member or "\\" in member
                or ":" in member or "\x00" in member
                or PurePosixPath(member).is_absolute() or ".." in PurePosixPath(member).parts):
            raise ValueError("Unsafe ZIP member")
        path = self._path(row["archive"])
        with self._lock:
            stamp = self._stamp(path)
            cached = self._archives.get(path)
            if cached is None:
                archive = zipfile.ZipFile(path)
                seen, duplicates = set(), set()
                for info in archive.infolist():
                    if info.filename in seen:
                        duplicates.add(info.filename)
                    seen.add(info.filename)
                cached = self._archives[path] = archive, stamp, duplicates
            archive, previous_stamp, duplicates = cached
            if stamp != previous_stamp:
                raise ValueError("Archive changed after opening")
            if member in duplicates:
                raise ValueError("Ambiguous duplicate ZIP member")
            try:
                info = archive.getinfo(member)
            except KeyError as exc:
                raise ValueError("Missing ZIP member") from exc
            if info.is_dir() or info.flag_bits & 1 or info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
                raise ValueError("Unsupported ZIP image member")
            self._check_size(info.file_size, row)
            content = archive.read(info)  # ZipFile checks the member CRC before returning.
            if self._stamp(path) != stamp:
                raise ValueError("Archive changed during image read")
            return content

    def _check_size(self, size, row):
        if not 0 < size <= self.max_image_bytes:
            raise ValueError("Image exceeds the declared byte limit or is empty")
        expected = row.get("bytes")
        if expected not in (None, "") and _positive_integer(expected, "bytes") != size:
            raise ValueError("Image/member byte length differs from manifest")

    def read_bytes(self, row, *, verify_sha256=True):
        if type(verify_sha256) is not bool:
            raise ValueError("verify_sha256 must be a boolean")
        if self._pid != os.getpid():
            self._lock = RLock()
            self.close()
            self._pid = os.getpid()
        if row.get("archive"):
            content = self._zip_bytes(row)
        else:
            path = self._path(row.get("path"))
            stamp = self._stamp(path)
            self._check_size(stamp[2], row)
            with path.open("rb") as stream:
                content = stream.read(self.max_image_bytes + 1)
            if self._stamp(path) != stamp:
                raise ValueError("Image changed during read")
        self._check_size(len(content), row)
        if verify_sha256:
            expected = row.get("sha256")
            if (not isinstance(expected, str) or len(expected) != 64
                    or any(c not in "0123456789abcdef" for c in expected)
                    or hashlib.sha256(content).hexdigest() != expected):
                raise ValueError("Original image SHA256 differs from manifest")
        return content

    def image(self, row, *, verify_sha256=True):
        content = self.read_bytes(row, verify_sha256=verify_sha256)
        crop = row.get("crop_box")
        with Image.open(BytesIO(content)) as original:
            width, height = original.size
            if width * height > self.max_pixels or getattr(original, "n_frames", 1) != 1:
                raise ValueError("Image pixel/frame limit exceeded")
            if crop not in (None, ""):
                crop = _oriented_box(_crop_box(crop, width, height), width, height,
                                     original.getexif().get(274, 1))
        image = decode_rgb(content)
        if crop not in (None, ""):
            try:
                return image.crop(crop)
            finally:
                image.close()
        return image
