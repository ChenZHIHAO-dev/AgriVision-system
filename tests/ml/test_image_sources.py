import hashlib
from io import BytesIO
import json
import pickle
import struct
import warnings
import zipfile

import numpy as np
from PIL import Image
import pytest

from ml.agrivision_ml.preprocessing.image_sources import ImageSourceReader
from ml.agrivision_ml.preprocessing.images import decode_rgb
from ml.agrivision_ml.teacher_features import checked_rows


def photo(orientation=1):
    pixels = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)
    image = Image.fromarray(pixels)
    exif = Image.Exif()
    exif[274] = orientation
    stream = BytesIO()
    image.save(stream, "PNG", exif=exif)
    return stream.getvalue(), pixels


def sources(tmp_path, orientation=1):
    content, pixels = photo(orientation)
    (tmp_path / "image.png").write_bytes(content)
    with zipfile.ZipFile(tmp_path / "images.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("photos/image.png", content)
    identity = {"sha256": hashlib.sha256(content).hexdigest(), "bytes": str(len(content))}
    return (dict(identity, path="image.png"),
            dict(identity, archive="images.zip", member="photos/image.png"), pixels)


def test_archive_and_file_preserve_original_bytes_and_shared_rgb(tmp_path):
    file_row, zip_row, _ = sources(tmp_path, orientation=6)
    before = sorted(path.name for path in tmp_path.iterdir())
    with ImageSourceReader(tmp_path) as reader:
        content = reader.read_bytes(file_row)
        assert reader.read_bytes(zip_row) == content
        with reader.image(file_row) as ordinary, reader.image(zip_row) as zipped, decode_rgb(content) as expected:
            np.testing.assert_array_equal(ordinary, expected)
            np.testing.assert_array_equal(zipped, expected)
        assert len(reader._archives) == 1
        reader.read_bytes(zip_row)
        assert len(reader._archives) == 1
    assert not reader._archives
    assert sorted(path.name for path in tmp_path.iterdir()) == before


@pytest.mark.parametrize("orientation", range(1, 9))
def test_encoded_crop_coordinates_follow_exif_orientation(tmp_path, orientation):
    _file, row, pixels = sources(tmp_path, orientation)
    row["crop_box"] = json.dumps([1, 0, 6, 3])
    expected = pixels[0:3, 1:6]
    transforms = {
        1: lambda x: x, 2: np.fliplr, 3: lambda x: np.rot90(x, 2), 4: np.flipud,
        5: lambda x: x.transpose(1, 0, 2), 6: lambda x: np.rot90(x, -1),
        7: lambda x: np.flipud(np.fliplr(x.transpose(1, 0, 2))), 8: lambda x: np.rot90(x, 1),
    }
    with ImageSourceReader(tmp_path) as reader, reader.image(row) as actual:
        np.testing.assert_array_equal(actual, transforms[orientation](expected))


@pytest.mark.parametrize("crop", [[-1, 0, 2, 2], [0, 0, 8, 2], [1, 1, 1, 2],
                                  [0, 0, 2.5, 2], [False, 0, 2, 2], [0, 0, 2]])
def test_crop_rejects_out_of_bounds_or_ambiguous_edges(tmp_path, crop):
    file_row, _zip, _ = sources(tmp_path)
    with ImageSourceReader(tmp_path) as reader, pytest.raises(ValueError, match="crop_box"):
        reader.image(dict(file_row, crop_box=crop))


@pytest.mark.parametrize("changes", [{"sha256": "0" * 64}, {"bytes": 1}, {"path": "../image.png"}])
def test_file_identity_and_root_boundary_are_enforced(tmp_path, changes):
    file_row, _zip, _ = sources(tmp_path)
    with ImageSourceReader(tmp_path) as reader, pytest.raises(ValueError):
        reader.read_bytes({**file_row, **changes})


@pytest.mark.parametrize("changes", [{"sha256": "0" * 64}, {"bytes": 1},
                                     {"member": "../image.png"}, {"member": "photos\\image.png"},
                                     {"member": "/image.png"}, {"archive": "../images.zip"},
                                     {"member": "missing.png"}])
def test_archive_identity_member_and_root_boundary_are_enforced(tmp_path, changes):
    _file, zip_row, _ = sources(tmp_path)
    with ImageSourceReader(tmp_path) as reader, pytest.raises(ValueError):
        reader.read_bytes({**zip_row, **changes})


def test_byte_and_pixel_limits_apply_before_unbounded_decoding(tmp_path):
    file_row, zip_row, _ = sources(tmp_path)
    for row in [file_row, zip_row]:
        with ImageSourceReader(tmp_path, max_image_bytes=1) as reader, pytest.raises(ValueError, match="byte limit"):
            reader.read_bytes(row)
        with ImageSourceReader(tmp_path, max_pixels=1) as reader, pytest.raises(ValueError, match="pixel/frame"):
            reader.image(row)


def test_duplicate_archive_members_are_never_silently_selected(tmp_path):
    content, _pixels = photo()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(tmp_path / "duplicate.zip", "w") as archive:
            archive.writestr("image.png", content)
            archive.writestr("image.png", content)
    row = {"archive": "duplicate.zip", "member": "image.png", "sha256": hashlib.sha256(content).hexdigest()}
    with ImageSourceReader(tmp_path) as reader, pytest.raises(ValueError, match="duplicate ZIP member"):
        reader.read_bytes(row)


def test_corrupted_archive_member_fails_crc(tmp_path):
    content, _pixels = photo()
    path = tmp_path / "corrupt.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr("image.png", content)
    payload = bytearray(path.read_bytes())
    name_length, extra_length = struct.unpack_from("<HH", payload, 26)
    payload[30 + name_length + extra_length + 12] ^= 1
    path.write_bytes(payload)
    row = {"archive": path.name, "member": "image.png", "sha256": hashlib.sha256(content).hexdigest()}
    with ImageSourceReader(tmp_path) as reader, pytest.raises(zipfile.BadZipFile, match="CRC"):
        reader.read_bytes(row, verify_sha256=False)


def test_cached_handles_do_not_survive_process_serialization_or_archive_changes(tmp_path):
    _file, row, _ = sources(tmp_path)
    with ImageSourceReader(tmp_path) as reader:
        original = reader.read_bytes(row)
        with pickle.loads(pickle.dumps(reader)) as clone:
            assert not clone._archives
            assert clone.read_bytes(row) == original
        with (tmp_path / row["archive"]).open("ab") as stream:
            stream.write(b"changed")
        with pytest.raises(ValueError, match="Archive changed"):
            reader.read_bytes(row)


def test_teacher_producer_rejects_two_views_of_one_original_sha(tmp_path):
    rows = [dict(path="unused", archive="unused.zip", member="image.png", label="healthy",
                 split="train", group="parent-frame", sha256="a" * 64, crop_box=box)
            for box in ["[0,0,10,10]", "[10,10,20,20]"]]
    with pytest.raises(ValueError, match="Unique lowercase SHA256 per original"):
        checked_rows(tmp_path, {"data_root": ".", "labels": ["healthy", "disease"]}, rows)
