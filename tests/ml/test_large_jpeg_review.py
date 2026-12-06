"""Synthetic headers/processes only; never decode real dataset images."""
import csv
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from PIL import Image
import pytest

from scripts import review_large_jpegs as review


def jpeg(width=17, height=9, marker=0xc0, components=3, bits=8):
    body = bytes([bits])+height.to_bytes(2, 'big')+width.to_bytes(2, 'big')+bytes([components])
    body += b'\x01\x11\x00' * components
    return b'\xff\xd8\xff'+bytes([marker])+(len(body)+2).to_bytes(2, 'big')+body+b'\xff\xda'


def synthetic_archive(tmp_path):
    archive, audit = tmp_path/'source.zip', tmp_path/'audit.csv'
    small, large = jpeg(), jpeg(16320, 12288)
    items = {review.ORIGINAL+'a/one.jpg': small, review.ORIGINAL+'b/one.jpg': large,
             'Vegetable identification dataset/Augmented dataset/a/one.jpg': small}
    with zipfile.ZipFile(archive, 'w') as z:
        for name, content in items.items():
            z.writestr(name, content)
    with zipfile.ZipFile(archive) as z, audit.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['member','byte_sha256','source_label','bytes',
                                         'crc32','width','height','oversized'])
        w.writeheader()
        for i, (name, content) in enumerate(list(items.items())[:2]):
            w.writerow({'member': name, 'byte_sha256': hashlib.sha256(content).hexdigest(),
                        'source_label': 'author-label', 'bytes': len(content),
                        'crc32': f'{z.getinfo(name).CRC:08x}', 'width': '' if i else 17,
                        'height': '' if i else 9, 'oversized': str(bool(i))})
    return archive, audit


def test_plan_parses_huge_header_without_pillow_open_and_preserves_archive(tmp_path, monkeypatch):
    archive, audit = synthetic_archive(tmp_path)
    original = archive.read_bytes()
    monkeypatch.setattr(review.Image, 'open', lambda *a, **k: pytest.fail('Plan decoded pixels'))
    result = review.make_plan(archive, audit, review.sha256(archive), 2, 1)
    assert result['member_count'] == 2 and result['large_member_count'] == 1
    assert [r['route'] for r in result['members']] == ['pillow_guarded', 'djpeg_1_8']
    assert result['members'][1]['reduced_dimensions'] == [2040,1536]
    assert archive.read_bytes() == original
    assert not any('split' in row for row in result['members'])
    assert not list(tmp_path.glob('*.jpg'))


def test_plan_refuses_archive_identity_and_large_membership_drift(tmp_path):
    archive, audit = synthetic_archive(tmp_path)
    with pytest.raises(ValueError, match='Archive SHA'):
        review.make_plan(archive, audit, '0'*64, 2, 1)
    with pytest.raises(ValueError, match='Large member set'):
        review.make_plan(archive, audit, review.sha256(archive), 2, 0)


@pytest.mark.parametrize('data', [jpeg(marker=0xc2), jpeg(components=4), jpeg(bits=12),
                               jpeg()[:-5], b'not jpeg', jpeg(0,2)])
def test_header_rejects_unsupported_or_broken_images(data):
    with pytest.raises(ValueError):
        review.jpeg_header(data)


@pytest.mark.parametrize('name', ['../escape.jpg', '/x.jpg', 'C:/x.jpg', 'a/../x.jpg',
                               'a\\x.jpg', 'a//x.jpg'])
def test_zip_and_storage_path_guards(tmp_path, name):
    with pytest.raises(ValueError):
        review.safe_member(name)
    with pytest.raises(ValueError):
        review.contained(tmp_path/'working/../outside.jpg', tmp_path/'working')


def test_cleanup_removes_only_owned_unique_cache_directory(tmp_path):
    cache = tmp_path/'cache'
    cache.mkdir()
    owned = cache/'jpeg-review-unique'
    owned.mkdir()
    (owned/'ppm').write_bytes(b'temporary')
    other = cache/'resident-data'
    other.mkdir()
    (other/'keep').write_bytes(b'original')
    with pytest.raises(ValueError):
        review.cleanup_owned(other, cache)
    with pytest.raises(ValueError):
        review.cleanup_owned(cache, cache)
    review.cleanup_owned(owned, cache)
    assert (other/'keep').read_bytes() == b'original'
    assert not owned.exists()


def monitor(tmp_path, code, **kwargs):
    return review.run_monitored([sys.executable, '-c', code], tmp_path/'output',
        tmp_path/'stderr', timeout=3, interval=.01, rss_reader=lambda p: 1, **kwargs)


def test_timeout_kills_and_waits_only_owned_process(tmp_path):
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    unrelated = subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'], creationflags=flags)
    try:
        result = review.run_monitored([sys.executable,'-c','import time;time.sleep(60)'],
            tmp_path/'output', tmp_path/'stderr', timeout=.15, interval=.01,
            rss_reader=lambda p: 1)
        assert result['failure'] == 'timeout' and result['exit_code'] is not None
        assert result['pid'] != unrelated.pid and unrelated.poll() is None
        assert result['elapsed_seconds'] < 5
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=5)


def test_output_is_checked_during_running_process(tmp_path):
    result = monitor(tmp_path,
        f"from pathlib import Path;import time;Path({str(tmp_path/'output')!r}).write_bytes(b'x'*5000);time.sleep(60)",
        output_limit=1000)
    assert result['failure'] == 'output_threshold_exceeded'
    assert result['elapsed_seconds'] < 3 and result['exit_code'] is not None


def test_stderr_is_monitored_and_return_value_is_bounded(tmp_path):
    result = monitor(tmp_path, "import os,time;os.write(2,b'x'*5000);time.sleep(60)", stderr_limit=1000)
    assert result['failure'] == 'stderr_threshold_exceeded'
    assert len(result['stderr']) == 1000 and result['stderr_bytes'] >= 5000


def test_memory_watchdog_uses_only_owned_popen_and_waits(tmp_path):
    observed = []
    def rss(process):
        observed.append(process)
        return 513*review.MIB
    result = review.run_monitored([sys.executable,'-c','import time;time.sleep(60)'],
        tmp_path/'output', tmp_path/'stderr', rss_reader=rss)
    assert result['failure'] == 'rss_threshold_exceeded'
    assert observed and all(p.pid == result['pid'] for p in observed)
    assert observed[0].poll() is not None


@pytest.mark.skipif(os.name != 'nt', reason='Windows-only production RSS API')
def test_windows_process_memory_query(tmp_path):
    result = review.run_monitored([sys.executable, '-c', 'import time;time.sleep(.1)'],
                                  tmp_path/'output', tmp_path/'stderr')
    assert result['failure'] is None and result['peak_rss_observed_bytes'] > 0


@pytest.mark.parametrize('ppm', [b'P3\n3 2\n255\n'+b'x'*18,
                              b'P6\n3 2\n65535\n'+b'x'*18,
                              b'P6\n2 2\n255\n'+b'x'*12,
                              b'P6\n3 2\n255\n'+b'x'*17,
                              b'P6\n3 2\n255\n'+b'x'*19,
                              b'P6\n#'+b'x'*5000+b'\n3 2\n255\n'+b'x'*18])
def test_ppm_rejects_bad_header_size_or_payload_before_pillow(tmp_path, ppm, monkeypatch):
    p = tmp_path/'test.ppm'
    p.write_bytes(ppm)
    monkeypatch.setattr(review.Image,'open',lambda *a,**k: pytest.fail('Invalid PPM reached Pillow'))
    with pytest.raises(ValueError):
        review.validate_ppm(p,(3,2))


def test_ppm_accepts_exact_rgb_payload_and_checks_file_cap(tmp_path):
    p = tmp_path/'test.ppm'
    p.write_bytes(b'P6\n# decoder note\n3 2\n255\n'+b'\n'*18)
    assert review.validate_ppm(p,(3,2))['pixel_bytes'] == 18
    with pytest.raises(ValueError, match='budget'):
        review.validate_ppm(p,(3,2),limit=10)


def test_same_basename_different_member_or_raw_hash_has_distinct_storage(tmp_path):
    a = {'member': review.ORIGINAL+'a/one.jpg', 'original_sha256': 'a'*64}
    b = {**a, 'member': review.ORIGINAL+'b/one.jpg'}
    c = {**a, 'original_sha256':'b'*64}
    assert len({review.output_paths(tmp_path,r)[0] for r in (a,b,c)}) == 3


def test_small_fake_large_decode_cache_provenance_reuse_and_source_unchanged(tmp_path, monkeypatch):
    # Synthetic 17x9 header routed through fake scaled decoder; no actual huge image.
    archive, audit = synthetic_archive(tmp_path)
    plan = review.make_plan(archive, audit, review.sha256(archive), 2, 1)
    row = {**plan['members'][0], 'route':'djpeg_1_8'}
    working, cache = tmp_path/'working',tmp_path/'cache'
    working.mkdir();cache.mkdir()
    executable = tmp_path/'fake-djpeg.exe';executable.write_bytes(b'identity')
    monkeypatch.setattr(review,'DJPEG',executable)
    decoder = {'sha256':review.sha256(executable),'version':'unknown'}
    calls = []
    def fake(args, output, stderr):
        calls.append(args)
        output.write_bytes(b'P6\n3 2\n255\n'+bytes(range(18)))
        stderr.write_bytes(b'')
        return {'failure':None,'exit_code':0,'stderr':'','argv':args}
    monkeypatch.setattr(review,'run_monitored',fake)
    before = archive.read_bytes()
    first = review.decode_one(archive,row,working,cache,decoder)
    assert first['status'] == 'review_proxy_ready_not_visual_approved'
    assert first['working_dimensions'] == [3,2] and first['raw_dimensions'] == [17,9]
    assert calls[0][1:6] == ['-scale','1/8','-maxmemory','65536','-pnm']
    assert not list(cache.iterdir()) and archive.read_bytes() == before
    second = review.decode_one(archive,row,working,cache,decoder)
    assert second['reused'] and len(calls) == 1
    image, meta = review.output_paths(working,row)
    original_meta = meta.read_bytes()
    image.write_bytes(b'conflicting identity')
    with pytest.raises(ValueError,match='Incompatible'):
        review.decode_one(archive,row,working,cache,decoder)
    assert meta.read_bytes() == original_meta and image.read_bytes() == b'conflicting identity'


def test_decoder_warning_is_pending_and_temp_removed(tmp_path,monkeypatch):
    archive,audit = synthetic_archive(tmp_path)
    row=review.make_plan(archive,audit,review.sha256(archive),2,1)['members'][0]
    row['route']='djpeg_1_8'
    working,cache=tmp_path/'working',tmp_path/'cache'
    working.mkdir();cache.mkdir()
    exe=tmp_path/'fake.exe';exe.write_bytes(b'fake');monkeypatch.setattr(review,'DJPEG',exe)
    monkeypatch.setattr(review,'run_monitored',lambda *a,**k:{'failure':None,'exit_code':0,'stderr':'warning'})
    result=review.decode_one(archive,row,working,cache,{'sha256':review.sha256(exe)})
    assert result['status']=='needs_review' and 'warning' in result['error']
    assert not list(working.iterdir()) and not list(cache.iterdir())


def test_cli_requires_explicit_small_batch_and_local_report(tmp_path):
    with pytest.raises(ValueError,match='declared root'):
        review.main(['--output',str(tmp_path/'not-local.json')])
    with pytest.raises(ValueError,match='supplied together'):
        review.main(['--output','docs/local/test-never-created.json','--run'])
