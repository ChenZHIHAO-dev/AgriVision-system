"""p01 audit proxies only. Default plan mode never decodes source image pixels.

RSS/file limits are polled every 50ms, not hard operating-system resource caps;
short-lived overshoots are possible. -maxmemory is a decoder kbytes parameter,
not a claim about total process memory. No training labels or splits are emitted.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
from ctypes import wintypes
import hashlib
from io import BytesIO
import json
import ntpath
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import tempfile
import time
import zipfile

from PIL import Image, ImageOps, __version__ as PILLOW_VERSION

REPO = Path(__file__).resolve().parents[1]
SOURCE = Path('data/crop-identification/sources/mendeley-dc5r4jhbd3-v1')
ARCHIVE = SOURCE / 'archives/Vegetable identification dataset.zip'
AUDIT = Path('data/crop-identification/review/mendeley-dc5r4jhbd3-v1/archive-qc/images.csv')
ORIGINAL = 'Vegetable identification dataset/Original dataset/'
EXPECTED_SHA = 'e65f3f9ee1f947620cd0bd4d7cb59fac8cc2382619b67aead5ea702aa98255df'
DJPEG = Path('F:/texlive/2026/bin/windows/djpeg.exe')
MIB = 1024 * 1024
RECIPE = {'purpose': 'review_proxy_only', 'large_idct_scale': '1/8', 'normal_idct_scale': '1/1',
          'pillow_version': PILLOW_VERSION,
          'max_edge': 1536, 'resample': 'Pillow.Resampling.LANCZOS',
          'jpeg': {'quality': 95, 'subsampling': 0, 'optimize': False, 'progressive': False},
          'color': 'RGB; no ICC transform; original ICC not carried into proxy',
          'orientation': 'EXIF only; absent means identity, never inferred from filename'}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(MIB), b''):
            h.update(block)
    return h.hexdigest()


def contained(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError(f'Path is not strictly under declared root: {path}')
    return path


def cleanup_owned(path, cache_root):
    """Only remove an explicitly owned unique immediate-child temporary directory."""
    checked = contained(path, cache_root)
    if checked.parent != Path(cache_root).resolve() or not checked.name.startswith('jpeg-review-'):
        raise ValueError('Refusing cleanup outside unique review temporary directory')
    if Path(path).is_symlink():
        raise ValueError('Refusing cleanup of symlink')
    shutil.rmtree(checked)


def safe_member(name):
    if ('\x00' in name or '\\' in name or ntpath.splitdrive(name)[0]
            or name.startswith('/') or '..' in name.split('/')
            or str(PurePosixPath(name.rstrip('/'))) != name.rstrip('/')):
        raise ValueError(f'Unsafe/noncanonical ZIP path: {name!r}')
    return name


def jpeg_header(data):
    """Bounded marker scan, no Image.open and no pixel allocation."""
    f = BytesIO(data)
    if f.read(2) != b'\xff\xd8':
        raise ValueError('Not JPEG SOI')
    result = {'exif_orientation': None, 'exif_present': False}
    sof = None
    while f.tell() < 2 * MIB:
        if f.read(1) != b'\xff':
            raise ValueError('Invalid JPEG marker')
        token = f.read(1)
        while token == b'\xff':
            token = f.read(1)
        if not token:
            raise ValueError('Truncated JPEG header')
        marker = token[0]
        if marker in (0xda, 0xd9):
            break
        length = int.from_bytes(f.read(2), 'big')
        if length < 2 or f.tell() + length - 2 > 2 * MIB:
            raise ValueError('Invalid/over-budget JPEG segment')
        body = f.read(length - 2)
        if len(body) != length - 2:
            raise ValueError('Truncated JPEG segment')
        if marker in (0xc0, 0xc1, 0xc2, 0xc3, 0xc5, 0xc6, 0xc7,
                      0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf):
            if sof is not None or len(body) < 6:
                raise ValueError('Multiple/invalid JPEG SOF')
            sof = {'sof': marker, 'precision': body[0],
                   'height': int.from_bytes(body[1:3], 'big'),
                   'width': int.from_bytes(body[3:5], 'big'), 'components': body[5]}
            if len(body) != 6 + 3 * body[5]:
                raise ValueError('SOF component length mismatch')
        if marker == 0xe1 and body.startswith(b'Exif\0\0'):
            result['exif_present'] = True
            exif = Image.Exif()
            exif.load(body)
            orientation = exif.get(274)
            if orientation is not None and orientation not in range(1, 9):
                raise ValueError('Unsupported EXIF orientation')
            result['exif_orientation'] = orientation
    else:
        raise ValueError('JPEG header budget exceeded')
    if sof is None or not sof['width'] or not sof['height']:
        raise ValueError('Missing/zero JPEG SOF dimensions')
    if sof['sof'] != 0xc0 or sof['precision'] != 8 or sof['components'] != 3:
        raise ValueError('Only baseline SOF0, 8-bit, three-component JPEG allowed')
    result.update(sof)
    return result


def read_member(z, info, expected_sha):
    if info.file_size > 16 * MIB:
        raise ValueError('Compressed JPEG member exceeds 16MiB')
    # ZIP compression is separate from the JPEG compressed-byte budget.
    with z.open(info) as f:
        data = f.read(16 * MIB + 1)
    if len(data) != info.file_size or len(data) > 16 * MIB:
        raise ValueError('ZIP member byte length mismatch')
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError('Original JPEG SHA mismatch')
    # ZipExtFile verifies CRC at EOF; reading full member above is required.
    return data


def make_plan(archive, audit, expected_archive_sha=EXPECTED_SHA,
              expected_count=4800, expected_large=556):
    archive = Path(archive)
    before = (archive.stat().st_size, archive.stat().st_mtime_ns)
    actual_sha = sha256(archive)
    if actual_sha != expected_archive_sha:
        raise ValueError('Archive SHA mismatch')
    with Path(audit).open(encoding='utf-8-sig', newline='') as f:
        audit_rows = list(csv.DictReader(f))
    expected = {r['member']: r for r in audit_rows}
    if len(expected) != expected_count or len(audit_rows) != expected_count:
        raise ValueError('Audit member cardinality mismatch')
    rows = []
    with zipfile.ZipFile(archive) as z:
        names = set()
        for info in z.infolist():
            safe_member(info.filename)
            if info.filename in names or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError('Duplicate or symlink archive member')
            names.add(info.filename)
        selected = {i.filename for i in z.infolist() if not i.is_dir()
                    and i.filename.startswith(ORIGINAL)}
        if selected != set(expected):
            raise ValueError('Original-only archive/audit membership mismatch')
        for member, old in expected.items():
            safe_member(member)
            if not member.startswith(ORIGINAL):
                raise ValueError('Audit includes member outside original directory')
            info = z.getinfo(member)
            row = {'member': member, 'original_sha256': old['byte_sha256'],
                   'archive_sha256': actual_sha,
                   'source_label': old['source_label'], 'jpeg_bytes': info.file_size,
                   'zip_crc32': f'{info.CRC:08x}', 'route': 'needs_review'}
            try:
                if str(info.file_size) != old['bytes'] or f'{info.CRC:08x}' != old['crc32']:
                    raise ValueError('Archive/audit size or CRC metadata mismatch')
                header = jpeg_header(read_member(z, info, old['byte_sha256']))
                row.update(header)
                pixels = header['width'] * header['height']
                reduced = [(header['width'] + 7) // 8, (header['height'] + 7) // 8]
                row['reduced_dimensions'] = reduced
                row['large'] = pixels > 25_000_000
                if pixels > 512_000_000 or reduced[0] * reduced[1] > 8_000_000:
                    raise ValueError('Declared raw/reduced pixel budget exceeded')
                if old['width'] and (int(old['width']), int(old['height'])) != (header['width'], header['height']):
                    raise ValueError('Header dimensions disagree with existing audit')
                row['route'] = 'djpeg_1_8' if row['large'] else 'pillow_guarded'
                row['integrity'] = 'ZIP CRC and original SHA verified'
            except Exception as e:
                row['error'] = f'{type(e).__name__}: {e}'
            rows.append(row)
    large = {r['member'] for r in rows if r.get('large')}
    old_large = {r['member'] for r in audit_rows if r['oversized'] == 'True'}
    if large != old_large or len(large) != expected_large:
        raise ValueError('Large member set differs from exact audited set')
    if before != (archive.stat().st_size, archive.stat().st_mtime_ns):
        raise ValueError('Archive changed during plan')
    return {'schema_version': 1, 'purpose': 'review_only_not_training_admission',
            'archive': str(archive.resolve()), 'archive_sha256': actual_sha,
            'member_count': len(rows), 'large_member_count': len(large),
            'recipe': RECIPE, 'members': rows}


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
        'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
        'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]


def process_rss(process):
    if os.name != 'nt':
        raise RuntimeError('Production decoder monitoring requires Windows GetProcessMemoryInfo')
    api = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
    api.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
    api.restype = wintypes.BOOL
    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    if not api(wintypes.HANDLE(int(process._handle)), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return max(counters.WorkingSetSize, counters.PeakWorkingSetSize)


def run_monitored(args, output, stderr, *, timeout=60, rss_limit=512*MIB,
                  output_limit=32*MIB, stderr_limit=256*1024, interval=.05,
                  rss_reader=process_rss, stdout_path=None):
    """Own only this Popen PID. Any error kills and waits only for that process."""
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise ValueError('Executable invocation must be an argument array')
    started = time.monotonic()
    peak = 0
    failure = None
    process = None
    output, stderr = Path(output), Path(stderr)
    with stderr.open('xb') as log:
        with (Path(stdout_path).open('xb') if stdout_path else open(os.devnull, 'wb')) as stdout:
            process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=stdout,
                stderr=log, shell=False,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            try:
                while True:
                    elapsed = time.monotonic() - started
                    peak = max(peak, rss_reader(process))
                    if elapsed >= timeout:
                        failure = 'timeout'
                    elif peak > rss_limit:
                        failure = 'rss_threshold_exceeded'
                    elif output.exists() and output.stat().st_size > output_limit:
                        failure = 'output_threshold_exceeded'
                    elif stderr.stat().st_size > stderr_limit:
                        failure = 'stderr_threshold_exceeded'
                    if failure or process.poll() is not None:
                        break
                    time.sleep(interval)
            except BaseException:
                if process.poll() is None:
                    process.kill()
                process.wait()
                raise
            if failure and process.poll() is None:
                process.kill()
            code = process.wait()
    with stderr.open('rb') as f:
        message = f.read(stderr_limit).decode('utf-8', errors='replace')
    return {'pid': process.pid, 'exit_code': code, 'failure': failure,
            'elapsed_seconds': time.monotonic()-started, 'peak_rss_observed_bytes': peak,
            'poll_interval_seconds': interval, 'rss_threshold_bytes': rss_limit,
            'limits_are_polled_not_hard_caps': True, 'stderr': message,
            'stderr_bytes': stderr.stat().st_size, 'argv': args}


def decoder_identity(directory):
    if not DJPEG.is_file():
        raise ValueError(f'Fixed decoder not found: {DJPEG}')
    digest = sha256(DJPEG)
    help_path = Path(directory)/'djpeg-help.txt'
    log = Path(directory)/'djpeg-help-stderr.txt'
    result = run_monitored([str(DJPEG), '-help'], help_path, log, timeout=10,
                           output_limit=256*1024, stdout_path=help_path)
    with help_path.open('rb') as f:
        text = f.read(256*1024).decode(errors='replace') + result['stderr']
    if result['failure'] or not all(option in text for option in ('-scale', '-maxmemory', '-pnm', '-outfile', 'kbytes')):
        raise ValueError('Local decoder help does not confirm required options')
    return {'executable': str(DJPEG.resolve()), 'sha256': digest, 'version': 'unknown',
            'help_sha256': hashlib.sha256(text.encode()).hexdigest(), 'help_text': text,
            'help_process': result, 'maxmemory': {'argument': '65536', 'help_units': 'kbytes',
            'meaning': 'decoder parameter, not verified total RSS hard cap'}}


def validate_ppm(path, expected, limit=32*MIB):
    path = Path(path)
    size = path.stat().st_size
    if size > limit:
        raise ValueError('PPM exceeds output byte budget')
    with path.open('rb') as f:
        def token():
            value = bytearray()
            while f.tell() <= 4096:
                c = f.read(1)
                if not c:
                    raise ValueError('Truncated PPM header')
                if c == b'#' and not value:
                    while c not in (b'\n', b'') and f.tell() <= 4096:
                        c = f.read(1)
                    continue
                if c in b' \t\r\n':
                    if value:
                        return bytes(value), c
                    continue
                value.extend(c)
            raise ValueError('PPM header exceeds 4096 bytes')
        magic, _ = token()
        w, _ = token()
        h, _ = token()
        maximum, delimiter = token()
        if magic != b'P6' or maximum != b'255' or not w.isdigit() or not h.isdigit():
            raise ValueError('Only 8-bit RGB P6 PPM allowed')
        width, height = int(w), int(h)
        if (width, height) != tuple(expected):
            raise ValueError('PPM dimensions differ from ceil(raw/8)')
        # Accept CRLF as one separator; do not skip arbitrary whitespace pixels.
        if delimiter == b'\r':
            if f.read(1) != b'\n':
                f.seek(-1, 1)
        offset = f.tell()
        if size != offset + width * height * 3:
            raise ValueError('PPM payload is truncated or has trailing bytes')
    return {'width': width, 'height': height, 'pixel_bytes': width*height*3,
            'header_bytes': offset}


def output_paths(working, row):
    safe_member(row['member'])
    identity = hashlib.sha256((row['member']+'\0'+row['original_sha256']).encode()).hexdigest()
    return (contained(Path(working)/(identity+'.jpg'), working),
            contained(Path(working)/(identity+'.json'), working))


def existing_proxy(image, metadata, row, decoder):
    if not image.exists() and not metadata.exists():
        return None
    if not image.is_file() or not metadata.is_file():
        raise ValueError('Incomplete existing cache identity; refusing overwrite')
    old = json.loads(metadata.read_text(encoding='utf-8'))
    if (old['member'] != row['member'] or old['original_sha256'] != row['original_sha256']
            or old.get('archive_sha256') != row['archive_sha256']
            or old['recipe'] != RECIPE or old['working_sha256'] != sha256(image)
            or old['decoder']['sha256'] != decoder['sha256']):
        raise ValueError('Incompatible existing cache; refusing overwrite')
    return {**old, 'reused': True}


def decode_one(archive, row, working, cache_root, decoder):
    image_path, metadata_path = output_paths(working, row)
    reused = existing_proxy(image_path, metadata_path, row, decoder)
    if reused:
        return reused
    if row['route'] not in ('djpeg_1_8', 'pillow_guarded'):
        raise ValueError('Member is not eligible for decode')
    temp = Path(tempfile.mkdtemp(prefix='jpeg-review-', dir=cache_root))
    result = {'member': row['member'], 'original_sha256': row['original_sha256'],
              'recipe': RECIPE, 'decoder': decoder, 'raw_dimensions': [row['width'], row['height']],
              'archive': str(Path(archive).resolve()), 'zip_crc32': row['zip_crc32'],
              'archive_sha256': row['archive_sha256'],
              'jpeg_bytes': row['jpeg_bytes'], 'route': row['route'],
              'reduced_dimensions': row['reduced_dimensions'] if row['route'] == 'djpeg_1_8' else None,
              'exif_orientation': row['exif_orientation'], 'exif_present': row['exif_present'],
              'status': 'needs_review'}
    try:
        with zipfile.ZipFile(archive) as z:
            data = read_member(z, z.getinfo(row['member']), row['original_sha256'])
        header = jpeg_header(data)
        if any(header[k] != row[k] for k in header):
            raise ValueError('Member header changed after plan')
        if row['route'] == 'djpeg_1_8':
            if sha256(DJPEG) != decoder['sha256']:
                raise ValueError('Decoder changed after identity capture')
            input_path, ppm = temp/'input.jpg', temp/'output.ppm'
            input_path.write_bytes(data)
            args = [str(DJPEG), '-scale', '1/8', '-maxmemory', '65536', '-pnm',
                    '-outfile', str(ppm), str(input_path)]
            result['command'] = args
            monitored = run_monitored(args, ppm, temp/'stderr.txt')
            result['process'] = monitored
            if monitored['failure'] or monitored['exit_code'] or monitored['stderr'].strip():
                raise ValueError('Decoder failure or warning; retain needs_review')
            result['ppm'] = validate_ppm(ppm, row['reduced_dimensions'])
            with Image.open(ppm) as opened:
                opened.load()
                image = opened.convert('RGB')
            orientation = row['exif_orientation']
            op = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
                  4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
                  6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
                  8: Image.Transpose.ROTATE_90}.get(orientation)
            if op is not None:
                image = image.transpose(op)
        else:
            if row['width']*row['height'] > 25_000_000:
                raise ValueError('Oversized member cannot enter Pillow route')
            with Image.open(BytesIO(data)) as opened:
                if opened.size != (row['width'], row['height']) or opened.mode != 'RGB':
                    raise ValueError('Pillow header/mode mismatch')
                opened.load()
                image = ImageOps.exif_transpose(opened).convert('RGB')
        result['proxy_input_dimensions'] = list(image.size)
        image.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
        candidate = temp/'proxy.jpg'
        image.save(candidate, 'JPEG', **RECIPE['jpeg'])
        with Image.open(candidate) as check:
            check.load()
            if check.size != image.size:
                raise ValueError('Encoded proxy dimensions mismatch')
        result.update(status='review_proxy_ready_not_visual_approved',
                      working_dimensions=list(image.size), working_sha256=sha256(candidate),
                      working_path=str(image_path), source_label=row['source_label'])
        # Exclusive creations: no existing cache can be silently replaced.
        with candidate.open('rb') as src, image_path.open('xb') as dest:
            shutil.copyfileobj(src, dest)
        with metadata_path.open('x', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    except Exception as e:
        result.update(status='needs_review', error=f'{type(e).__name__}: {e}')
    finally:
        cleanup_owned(temp, cache_root)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='Explicit small-batch decoding')
    parser.add_argument('--members-file', type=Path, help='JSON array of 1..16 exact original members')
    parser.add_argument('--output', type=Path, required=True, help='New report path under docs/local')
    args = parser.parse_args(argv)
    output = contained(REPO/args.output, REPO/'docs/local')
    if output.exists():
        raise ValueError('Refusing to overwrite existing report')
    if args.run != bool(args.members_file):
        raise ValueError('--run and --members-file must be supplied together')
    members = None
    if args.run:
        members = json.loads(args.members_file.read_text(encoding='utf-8-sig'))
        if (not isinstance(members, list) or not 1 <= len(members) <= 16
                or not all(isinstance(m, str) for m in members) or len(set(members)) != len(members)):
            raise ValueError('Explicit member batch must contain 1..16 unique strings')
    plan = make_plan(REPO/ARCHIVE, REPO/AUDIT)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Identity capture invokes only decoder help, never a source JPEG.
    with tempfile.TemporaryDirectory(prefix='decoder-identity-', dir=output.parent) as temp:
        decoder = decoder_identity(temp)
    plan['decoder'] = decoder
    if args.run:
        by_member = {r['member']: r for r in plan['members']}
        if not set(members) <= set(by_member):
            raise ValueError('Batch contains unknown/non-original members')
        cache_root = contained(REPO/'.cache/jpeg-review', REPO/'.cache')
        working = contained(REPO/SOURCE/'working', REPO/SOURCE)
        cache_root.mkdir(parents=True, exist_ok=True)
        working.mkdir(parents=True, exist_ok=True)
        lock = contained(cache_root/'decode.lock', cache_root)
        # An exclusive source-wide invocation lock also prevents overlapping tools.
        with lock.open('x', encoding='ascii') as f:
            f.write(str(os.getpid()))
        try:
            plan['results'] = []
            # Flush each outcome separately, preserving failures even if a later member fails.
            result_log = contained(output.with_suffix('.members.jsonl'), REPO/'docs/local')
            with result_log.open('x', encoding='utf-8') as log:
                for member in members:
                    try:
                        result = decode_one(REPO/ARCHIVE, by_member[member], working, cache_root, decoder)
                    except Exception as e:
                        result = {'member': member, 'status': 'needs_review',
                                  'original_sha256': by_member[member]['original_sha256'],
                                  'error': f'{type(e).__name__}: {e}'}
                    plan['results'].append(result)
                    log.write(json.dumps(result, ensure_ascii=False)+'\n')
                    log.flush()
                    os.fsync(log.fileno())
        finally:
            lock.unlink()
    with output.open('x', encoding='utf-8') as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)
    print(json.dumps({'report': str(output), 'member_count': plan['member_count'],
                      'large_member_count': plan['large_member_count'], 'run': args.run}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
