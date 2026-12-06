"""Audit source ZIP images in memory; write reports only, never extract or label data."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from io import BytesIO
import json
import ntpath
from pathlib import Path, PurePosixPath
import stat
import zipfile
import zlib

from PIL import Image, ImageOps


IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff', '.gif'}
FIELDS = ('member', 'source_directory', 'source_label', 'bytes', 'crc32', 'crc_ok',
          'byte_sha256', 'rgb_pixel_sha256', 'width', 'height', 'format', 'frames',
          'oversized', 'status', 'error')


def file_identity(path):
    value = path.stat()
    return {'bytes': value.st_size, 'mtime_ns': value.st_mtime_ns,
            'device': value.st_dev, 'inode': value.st_ino}


def archive_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def checked_images(stream):
    """Check all member names before any report writes; directories are never extracted."""
    seen, images = set(), []
    for info in stream.infolist():
        name = info.filename.replace('\\', '/')
        parts = name.rstrip('/').split('/')
        if ('\x00' in info.orig_filename or name.startswith('/') or ntpath.splitdrive(name)[0]
                or '..' in parts or not name.rstrip('/')):
            raise ValueError(f'Unsafe ZIP member path: {info.filename!r}')
        key = str(PurePosixPath(name))
        if key in seen:
            raise ValueError(f'Duplicate ZIP member name: {info.filename!r}')
        seen.add(key)
        if stat.S_ISLNK(info.external_attr >> 16):
            raise ValueError(f'Symlink ZIP member is not an image file: {info.filename!r}')
        if not info.is_dir() and PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES:
            images.append(info)
    if not images:
        raise ValueError('ZIP contains no recognized image members')
    return images


def inspect_image(stream, info, label_depth, max_pixels=25_000_000):
    member = PurePosixPath(info.filename.replace('\\', '/'))
    parents = member.parent.parts
    row = dict.fromkeys(FIELDS, '')
    row.update(member=info.filename, source_directory=str(member.parent),
               source_label='/'.join(parents[-label_depth:]) or '.',
               bytes=info.file_size, crc32=f'{info.CRC:08x}', crc_ok=False,
               oversized=False, status='bad')
    try:
        # Reading through EOF triggers ZipExtFile's CRC verification. Hold only this
        # member's compressed-source bytes, not an extracted tree or the whole ZIP.
        digest = hashlib.sha256()
        with stream.open(info) as source, BytesIO() as content:
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                digest.update(chunk)
                content.write(chunk)
            row.update(crc_ok=True, byte_sha256=digest.hexdigest())
            content.seek(0)
            with Image.open(content) as image:
                row.update(format=image.format, frames=getattr(image, 'n_frames', 1),
                           width=image.width, height=image.height)
                if image.width * image.height > max_pixels:
                    row.update(oversized=True, status='needs_review',
                               error=f'Pixel limit: {image.width}x{image.height} exceeds {max_pixels}; not decoded')
                    return row
                image.load()  # force decoding instead of accepting a readable header
                if row['frames'] != 1:
                    raise ValueError('Multi-frame image requires separate source review')
                with ImageOps.exif_transpose(image) as oriented:
                    with oriented.convert('RGB') as rgb:
                        row.update(width=rgb.width, height=rgb.height)
                        # Include dimensions/mode so equal flattened bytes in differently
                        # shaped images cannot masquerade as identical pixels.
                        pixels = hashlib.sha256(f'RGB:{rgb.width}x{rgb.height}\0'.encode())
                        for top in range(0, rgb.height, 64):
                            with rgb.crop((0, top, rgb.width, min(top + 64, rgb.height))) as strip:
                                pixels.update(strip.tobytes())
                        row.update(rgb_pixel_sha256=pixels.hexdigest(), status='ok')
    except Image.DecompressionBombError as error:
        row.update(oversized=True, status='needs_review',
                   error=f'DecompressionBombError: {error}; Pillow protection retained, not decoded')
    except (OSError, ValueError, SyntaxError, EOFError, zipfile.BadZipFile, RuntimeError,
            zlib.error) as error:
        row['error'] = f'{type(error).__name__}: {error}'
    return row


def duplicate_summary(rows, field):
    buckets = defaultdict(list)
    for row in rows:
        if row[field]:
            buckets[row[field]].append(row)
    repeated = [items for items in buckets.values() if len(items) > 1]
    cross = [items for items in repeated if len({r['source_label'] for r in items}) > 1]
    return {
        'duplicate_sets': len(repeated),
        'extra_member_copies': sum(len(items) - 1 for items in repeated),
        'cross_source_label_sets': len(cross),
        'sets': [{'sha256': items[0][field], 'members': [r['member'] for r in items],
                  'source_labels': sorted({r['source_label'] for r in items})} for items in repeated],
    }


def normalized_prefixes(values):
    result = []
    for value in values or []:
        name = value.replace('\\', '/')
        if (not name or name.startswith('/') or ntpath.splitdrive(name)[0]
                or '\x00' in name or '..' in name.split('/')):
            raise ValueError(f'Unsafe or empty include-prefix: {value!r}')
        normalized = str(PurePosixPath(name))
        if normalized == '.':
            raise ValueError(f'Unsafe or empty include-prefix: {value!r}')
        prefix = normalized.rstrip('/') + '/'
        if prefix not in result:
            result.append(prefix)
    return result


def audit_archive(archive, output, *, workers=1, label_depth=1, hash_archive=False,
                  include_prefixes=None, max_pixels=25_000_000):
    archive, output = Path(archive).resolve(), Path(output).resolve()
    if not 1 <= workers <= 4 or label_depth < 1:
        raise ValueError('workers must be 1-4 and label-depth must be positive')
    if max_pixels < 1:
        raise ValueError('max-pixels must be positive')
    if archive.name.endswith('.part'):
        raise ValueError('Archive is a partial download; wait for the final ZIP')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError('Audit output must be a new or empty directory')
    identity = file_identity(archive)
    digest = archive_sha256(archive) if hash_archive else None
    rows = []  # Metadata only; image objects/bytes do not escape a worker.
    with zipfile.ZipFile(archive) as stream:
        members = checked_images(stream)
        all_image_members = len(members)
        prefixes = normalized_prefixes(include_prefixes)
        if prefixes:
            members = [info for info in members if any(
                str(PurePosixPath(info.filename.replace('\\', '/'))).startswith(prefix)
                for prefix in prefixes)]
        if not members:
            raise ValueError('Include-prefix selection contains no image members')
        output.mkdir(parents=True, exist_ok=True)
        with (output / 'images.csv').open('x', newline='', encoding='utf-8') as destination:
            writer = csv.DictWriter(destination, fieldnames=FIELDS)
            writer.writeheader()
            with ThreadPoolExecutor(max_workers=workers) as pool:
                # Submit at most workers images at once; bounded memory and output order.
                for offset in range(0, len(members), workers):
                    batch = members[offset:offset + workers]
                    for row in pool.map(lambda info: inspect_image(stream, info, label_depth, max_pixels), batch):
                        writer.writerow(row)
                        rows.append(row)
    if file_identity(archive) != identity:
        raise RuntimeError('Archive changed during audit; partial CSV is not a completed report')
    directories = defaultdict(Counter)
    labels = defaultdict(Counter)
    for row in rows:
        for bucket, key in ((directories, 'source_directory'), (labels, 'source_label')):
            bucket[row[key]]['images'] += 1
            bucket[row[key]][row['status']] += 1
    summary = {
        'schema_version': 1, 'archive': str(archive), 'archive_identity': identity,
        'archive_sha256': digest, 'archive_hash_mode': 'computed_once_at_start' if hash_archive else 'not_computed',
        'archive_unchanged_during_audit': True, 'workers': workers, 'label_depth': label_depth,
        'max_pixels': max_pixels,
        'independent_groups': 'unknown; author folders are not plant or observation groups',
        'all_image_members': all_image_members, 'include_prefixes': prefixes,
        'excluded_image_members': all_image_members - len(rows),
        'selected_image_members': len(rows),
        'image_members': len(rows), 'decoded_images': sum(r['status'] == 'ok' for r in rows),
        'bad_images': sum(r['status'] == 'bad' for r in rows),
        'needs_review_images': sum(r['status'] == 'needs_review' for r in rows),
        'oversized_images': sum(r['oversized'] for r in rows),
        'crc_failures': sum(not r['crc_ok'] for r in rows),
        'source_directories': dict(directories), 'source_labels': dict(labels),
        'exact_byte_duplicates': duplicate_summary(rows, 'byte_sha256'),
        'exif_rgb_pixel_duplicates': duplicate_summary(rows, 'rgb_pixel_sha256'),
        'pixel_hash_definition': 'SHA256(RGB:<width>x<height> + NUL + row-major RGB uint8 bytes after EXIF transpose)',
        'limits': [
            'Author directory names are source labels only, not verified crop, pathogen or health truth.',
            'No extraction, image rewrite, label assignment, splitting, independent-group inference or training was performed.',
            'Byte-identical and EXIF/RGB-identical files are duplicates, not new independent observations.',
            'CRC and decoding cover recognized image extensions only; non-image members are not content-audited.',
            'CRC, decoding, hashes and duplicate results cover selected images only; excluded images were checked for safe member names, not content integrity.',
            'Multi-frame files are flagged for separate review; no implicit first-frame training sample.',
            'Oversized images need separate review, are not declared damaged, and have no decoded pixel hash. Pillow decompression-bomb protection remains enabled.',
        ],
    }
    with (output / 'summary.json').open('x', encoding='utf-8') as destination:
        json.dump(summary, destination, ensure_ascii=False, indent=2)
        destination.write('\n')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1, choices=range(1, 5))
    parser.add_argument('--label-depth', '--group-depth', dest='label_depth', type=int, default=1,
                        help='Trailing folder levels for folder-derived source_label only; default immediate parent. Does not define physical observation groups.')
    parser.add_argument('--hash-archive', action='store_true', help='Stream whole-archive SHA256 once at start; omitted skips this costly hash')
    parser.add_argument('--include-prefix', action='append', default=[],
                        help='Audit only images under this relative member directory (repeatable); default all images. All ZIP names are still prechecked.')
    parser.add_argument('--max-pixels', type=int, default=25_000_000,
                        help='Positive per-image pixel limit before decoding (default 25000000); oversized images need review, Pillow bomb protection remains enabled')
    args = parser.parse_args(argv)
    result = audit_archive(args.archive, args.output, workers=args.workers,
                           label_depth=args.label_depth, hash_archive=args.hash_archive,
                           include_prefixes=args.include_prefix, max_pixels=args.max_pixels)
    print(json.dumps({k: result[k] for k in ('image_members', 'decoded_images', 'bad_images', 'crc_failures', 'oversized_images')}))
    return int(result['bad_images'] != 0 or result['needs_review_images'] != 0)


if __name__ == '__main__':
    raise SystemExit(main())
