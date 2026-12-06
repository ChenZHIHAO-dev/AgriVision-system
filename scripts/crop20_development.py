"""Isolated crop20 metadata preparation and gated runtime primitives.

Import and preflight are standard-library only. No implicit model/GPU/image work.
The CLI deliberately exposes metadata preparation only; runtime needs a later
independently reviewed execution entry point and resource authorization.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import random
import zipfile

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / 'docs/local/r07-2026-12-06'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def norm(value):
    return str(value).replace('\\', '/').strip().lower()


def safe_member(member):
    p = PurePosixPath(member)
    if ('\\' in member or p.is_absolute() or '..' in p.parts
            or ':' in member or not p.parts):
        raise ValueError('Unsafe ZIP member')
    return member


def image_tokens(row):
    """Only explicit image aliases; never collection URL or arbitrary SHA fields."""
    out = set()
    for key in ('sha256', 'byte_sha256', 'original_sha256', 'source_sha256',
                'expected_sha256', 'parent_sha256'):
        if row.get(key):
            out.add(('byte', norm(row[key])))
    for key in ('rgb_pixel_sha256', 'rgb_sha256'):
        if row.get(key):
            out.add(('pixel', norm(row[key])))
    for key in ('path', 'member', 'original_source_path', 'original_path', 'parent_path'):
        if row.get(key):
            out.add(('path', norm(row[key])))
    for key in ('uuid', 'provider_file_id'):
        if row.get(key):
            out.add(('uuid', norm(row[key])))
    for key in ('source_url', 'permanent_url'):
        value = row.get(key, '')
        # Explicit provider photo/file identity, not a collection landing page.
        if '/files/' in value and 'file_downloaded' in value:
            out.add(('photo_url', norm(value)))
    # Same token spelling in unrelated sources is not a biological relation.
    if row.get('group') and row.get('source'):
        out.add(('declared_group', norm(row['source']) + '::' + norm(row['group'])))
    return out


def relation_components(records):
    parent = list(range(len(records)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    index, edges = {}, []
    for i, row in enumerate(records):
        for token in sorted(image_tokens(row)):
            if token in index:
                j = index[token]
                parent[find(i)] = find(j)
                edges.append({'a': j, 'b': i, 'kind': token[0], 'value': token[1]})
            else:
                index[token] = i
    groups = collections.defaultdict(list)
    for i in range(len(records)):
        groups[find(i)].append(i)
    return list(groups.values()), edges


def sampling_weights(records):
    """Equal class -> source -> declared containment group -> image."""
    tree = {}
    for i, r in enumerate(records):
        tree.setdefault(r['label'], {}).setdefault(r['source'], {}).setdefault(r['group'], []).append(i)
    result = [0.0] * len(records)
    for sources in tree.values():
        for groups in sources.values():
            for ids in groups.values():
                for i in ids:
                    result[i] = 1 / (len(tree) * len(sources) * len(groups) * len(ids))
    return result


class ZipDataset:
    """Lazy per-process source reader; no extraction, fallback or skipped rows.

    Returns transformed image and row. Tests exercise only opaque fake members.
    Real decoding and shared transforms are imported only inside __getitem__.
    """
    def __init__(self, records, root=ROOT):
        self.records, self.root = records, Path(root).resolve()
        self.handles = {}
        self.member_counts = {}

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        return {**self.__dict__, 'handles': {}, 'member_counts': {}}

    def close(self):
        for z in self.handles.values():
            z.close()
        self.handles.clear()
        self.member_counts.clear()

    def read_bytes(self, row):
        if row.get('archive'):
            member = safe_member(row['member'])
            archive = (self.root / row['archive']).resolve()
            if not archive.is_relative_to(self.root):
                raise ValueError('Archive outside root')
            key = (os.getpid(), str(archive))
            if key not in self.handles:
                self.handles[key] = zipfile.ZipFile(archive)
                self.member_counts[key] = collections.Counter(x.filename for x in self.handles[key].infolist())
            z = self.handles[key]
            if self.member_counts[key][member] != 1:
                raise ValueError('Missing or ambiguous member')
            info = z.getinfo(member)
            if info.file_size != int(row['bytes']):
                raise ValueError('ZIP size mismatch')
            data = z.read(member)  # zipfile verifies CRC before return
        else:
            path = (self.root / row['path']).resolve()
            if not path.is_relative_to(self.root):
                raise ValueError('Photo outside root')
            data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row['sha256']:
            raise ValueError('Image SHA mismatch')
        return data

    def __getitem__(self, i):
        from PIL import Image, ImageOps
        from ml.agrivision_ml.augmentation import preprocessing
        row = self.records[i]
        data = self.read_bytes(row)
        with Image.open(io.BytesIO(data)) as image:
            if image.width * image.height > 25_000_000:
                raise ValueError('Image exceeds approved pixel guard')
            if getattr(image, 'n_frames', 1) != 1:
                raise ValueError('Multiframe not approved')
            image = ImageOps.exif_transpose(image).convert('RGB')
            return preprocessing(224, training=False, resize='letterbox')(image), row


def prepare(config_path, destination):
    config = load(config_path)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError('Fresh immutable preparation directory required')
    proposal = load(LOCAL / 'crop20-method-proposal.json')
    judgment = load(LOCAL / 'crop20-method-judgment.json')
    if digest(LOCAL / 'crop20-method-proposal.json') != judgment['proposal_sha256']:
        raise ValueError('Proposal identity changed')
    if digest(LOCAL / 'crop20-method-judgment.json') != config['judgment_sha256']:
        raise ValueError('Judgment identity changed')
    bindings = []
    def bind(p):
        p = Path(p)
        bindings.append({'path': p.relative_to(ROOT).as_posix(), 'sha256': digest(p)})
        return p
    bind(Path(config_path).resolve())
    bind(Path(__file__).resolve())
    for e in judgment['evidence']:
        if digest(bind(ROOT / e['path'])) != e['sha256']:
            raise ValueError('Judgment evidence changed')
    old = ROOT / 'data/crop-identification/expansion/round2/prepared'
    for e in (proposal['baseline']['round2_manifest'], proposal['baseline']['round2_sources'], proposal['baseline']['round2_labels']):
        if digest(bind(ROOT / e['path'])) != e['sha256']:
            raise ValueError('Old parent changed')
    sources = {r['path']: r for r in rows(old / 'sources.csv')}
    records, protected = [], []
    for r in rows(old / 'manifest.csv'):
        x = {**sources[r['path']], **r}
        x['path'] = 'data/' + r['path'].replace('\\', '/')
        x['role'] = {'train': 'old_train', 'val': 'old_val', 'test': 'protected_final'}[r['split']]
        x['parent_manifest_sha256'] = proposal['baseline']['round2_manifest']['sha256']
        (protected if r['split'] == 'test' else records).append(x)
    # Include original779, seen217 and current disease finals as metadata only.
    cohorts = [('data/crop-identification/prepared', 'protected_final')]
    cohorts += [(f'data/{c}/prepared', 'protected_final') for c in ['maize','peanut','wheat','tomato','cucumber','radish']]
    gaps = []
    for directory, role in cohorts:
        m, s = ROOT / directory / 'manifest.csv', ROOT / directory / 'sources.csv'
        if not m.exists():
            gaps.append(str(m)); continue
        bind(m)
        ss = {r['path']: r for r in rows(bind(s))} if s.exists() else {}
        if not ss:
            gaps.append('missing source companions: ' + directory)
        for r in rows(m):
            if r.get('split') == 'test':
                protected.append({**ss.get(r['path'], {}), **r, 'role': role})
    car = bind(ROOT / 'data/carrot/optima-detection/prepared/manifest.json')
    protected += [{**r, 'role': 'protected_final'} for r in load(car) if r.get('split') == 'test']
    seenpath = bind(ROOT / 'data/crop-identification/expansion/prepared/external-manifest.csv')
    seen = [{**r, 'role': 'seen217'} for r in rows(seenpath)]
    qcpath = bind(ROOT / 'data/crop-identification/review/mendeley-dc5r4jhbd3-v1/archive-qc/images.csv')
    qc = {r['member']: r for r in rows(qcpath)}
    dcmeta = load(bind(ROOT / 'data/crop-identification/sources/mendeley-dc5r4jhbd3-v1/metadata-intake.json'))
    rtxrights = load(bind(ROOT / load(LOCAL / 'quarantine-final-verification.json')['source_rights_receipt']['path']))
    source_credits = {'dc5': dcmeta['metadata'], 'rtx': rtxrights['source']}
    candidates = proposal['source_dc5_facts']['normal_candidate_inventory']
    rejected, kept_sha = [], set()
    for r in sorted(candidates, key=lambda x: (' - Copy' in x['member'], x['member'])):
        reason = 'visual_flag_hold' if r['existing_visual_flags'] else ('byte_duplicate_sibling' if r['sha256'] in kept_sha else None)
        if reason:
            rejected.append({**r, 'reason': reason}); continue
        kept_sha.add(r['sha256'])
        q = qc[r['member']]
        records.append({**q, **r, 'label': r['candidate_label'], 'source': 'mendeley-dc5r4jhbd3-v1', 'group': 'whole-source-' + r['candidate_label'], 'archive': proposal['source_dc5_facts']['archive'], 'path': r['member'], 'role': 'new_train', 'split': 'train', 'license': 'https://creativecommons.org/licenses/by/4.0/', 'organ': proposal['source_dc5_facts']['class_counts'][r['candidate_label']]['organ_scope'], 'parent_manifest_sha256': judgment['proposal_sha256']})
    render = load(LOCAL / 'four-raw-review/render-receipt.json')
    facts = load(LOCAL / 'four-raw-review/visual-facts-v1.json')
    flagged = set(judgment['rtx77']['flag_ids'])
    for r in render['records']:
        records.append({**r, 'label': r['author_label'], 'source': 'mendeley-42class-v2', 'group': 'whole-source-' + r['author_label'], 'role': 'rtx_stress' if r['id'] in flagged else 'rtx_descriptive', 'split': 'development_seen', 'license': 'https://creativecommons.org/licenses/by/4.0/', 'parent_manifest_sha256': digest(LOCAL / 'four-raw-review/render-receipt.json')})
    teacher = ROOT / proposal['baseline']['teacher']['bundle']
    bind(teacher / 'metadata.json')
    # No model/weight reads during metadata preparation. Runtime must hash weights.
    meta = load(teacher / 'metadata.json')
    old_labels = meta['labels']
    if old_labels != proposal['baseline']['teacher']['labels']:
        raise ValueError('Label order changed')
    components, edges = relation_components(records + protected + seen)
    conflicts, seenlinks = [], []
    for component in components:
        roles = { (records + protected + seen)[i]['role'] for i in component }
        candidates_in = [i for i in component if i < len(records)]
        if candidates_in and 'protected_final' in roles:
            conflicts.append({'indices': component, 'roles': sorted(roles)})
        if candidates_in and 'seen217' in roles:
            seenlinks.append({'indices': component, 'roles': sorted(roles)})
        if roles & {'new_train', 'old_train'} and roles & {'old_val', 'rtx_stress', 'rtx_descriptive'}:
            conflicts.append({'indices': component, 'roles': sorted(roles)})
    name = config['run_name']
    with zipfile.ZipFile(ROOT / 'artifacts/history.zip') as z:
        collisions = [p for p in z.namelist() if name in p]
    if collisions or (ROOT / config['output']).exists():
        raise FileExistsError('Run name already used')
    for file in config['runtime_dependencies']:
        bind(ROOT / file)
    inventory = collections.Counter(r['role'] for r in records)
    if inventory != {'old_train':3416,'old_val':749,'new_train':2635,'rtx_descriptive':60,'rtx_stress':17}:
        raise ValueError(dict(inventory))
    destination.mkdir(parents=True)
    def write(name, data):
        (destination / name).write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    write('manifest.json', records)
    write('labels.json', {'labels': old_labels + ['eggplant','onion','potato','okra']})
    write('exclusions.json', {'normal_exclusions': rejected, 'large_hold_count':550, 'excluded_author_taxa':['Beans','Pointed gourd'], 'augmentation_excluded':24996})
    write('relations.json', {'edges': edges, 'records':records+protected+seen, 'conflicts':conflicts,'seen217_links':seenlinks,'candidate_scene_lists_not_confirmed':facts['possible_same_object_or_scene_to_check'], 'gaps':gaps + ['legacy wheat-v1 manifest missing','undocumented same-object relations unknown','no new biological identities inferred']})
    write('credits.json', source_credits)
    write('preflight.json', {'counts':dict(inventory), 'parents':bindings, 'conflicts':len(conflicts), 'execution_authorized':False,'resource_gate_closed':False,'teacher_weights_expected':proposal['baseline']['teacher']['weight_file']['declared_metadata_sha256'], 'history_name_collisions':collisions,'protected_photos_or_weights_read':False, 'no_gpu_probe':True, 'relation_status':'typed-direct-transitive closure over bound cohorts; broad source graph audit pending independent reconciliation'})
    return {'destination':str(destination),'counts':dict(inventory),'conflicts':len(conflicts)}


def restore_encoder(teacher, expected_sha, labels):
    """Future authorized runtime only: exact adapted16, never pretrained init.

    timm head=Identity preserves forward_head's pooling/norm/pre_logits pipeline,
    unlike taking the raw CLS token from forward_features.
    """
    import torch
    from torch import nn
    from ml.agrivision_ml.model import build_model
    teacher = Path(teacher)
    meta = load(teacher / 'metadata.json')
    if meta['labels'] != labels[:16] or meta['architecture'] != 'dinov2_vitb14_reg4':
        raise ValueError('Teacher architecture/labels changed')
    if digest(teacher / 'weights.pt') != expected_sha:
        raise ValueError('Adapted teacher weight identity changed')
    model = build_model('dinov2_vitb14_reg4', 16, pretrained=False, input_size=224)
    model.load_state_dict(torch.load(teacher / 'weights.pt', map_location='cpu', weights_only=True), strict=True)
    model.eval().requires_grad_(False)
    head = model.head
    if not isinstance(head, nn.Linear) or head.out_features != 16:
        raise ValueError('Unexpected pre-logit/head semantics')
    model.head = nn.Identity()
    return model, head, meta


def cache_key(teacher_sha, code_identity, ordered_manifest, dtype='float32'):
    payload = {'teacher':teacher_sha,'code':code_identity,'rows':ordered_manifest,
               'dtype':dtype,'transform':'shared preprocessing224 letterbox EXIF/RGB ImageNet eval'}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def graph_audit(database, manifest):
    """Typed image closure against retained acquisition/source graph, read-only.

    SQLite's broad tokens only retrieve possible rows. Recheck typed image
    fields before accepting an edge; arbitrary model/manifest SHA and collection
    URLs must not propagate. Historical `protected` flag is recorded, not
    silently treated as a current final image.
    """
    import sqlite3
    con = sqlite3.connect(Path(database).resolve().as_uri() + '?mode=ro', uri=True)
    queue = collections.deque(set().union(*(image_tokens(r) for r in manifest)))
    queried, matched = set(), {}
    mapping = {'byte':'sha','pixel':'sha','path':'path','uuid':'uuid','photo_url':'url'}
    try:
        while queue:
            token = queue.popleft()
            if token in queried or token[0] not in mapping:
                continue
            queried.add(token)
            for rid, doc, locator, protected, fields in con.execute(
                'SELECT r.id,r.doc,r.locator,r.protected,r.fields FROM tokens t JOIN records r ON t.record=r.id WHERE t.kind=? AND t.value=?',
                (mapping[token[0]],token[1])):
                if rid in matched:
                    continue
                data = json.loads(fields)
                if token not in image_tokens(data):
                    continue
                matched[rid] = {'graph_record':rid,'doc':doc,'locator':locator,'historical_protected_flag':protected,'image_fields':data}
                queue.extend(image_tokens(data) - queried)
    finally:
        con.close()
    combined = manifest + [{**r['image_fields'],'role':'graph_evidence'} for r in matched.values()]
    components, edges = relation_components(combined)
    return {'queried_image_tokens':len(queried),'matched_records':list(matched.values()),
            'components':components,'edges':edges,'graph_parent_sha256':digest(database),
            'semantics':'Only typed image identities propagate; historical protected flag is exposure metadata, not proof of current-final membership.',
            'limits':['Source graph was frozen before latest acquisition; bound render/raw receipt supplies current77 identities.','Missing wheat mapping, undocumented same-object and missing pixel hashes remain unknown.']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default=str(ROOT / 'configs/experiments/crop20-20261206.json'))
    p.add_argument('--prepare', type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(prepare(args.config, args.prepare)))


if __name__ == '__main__':
    main()
