"""Read dataset lineage and reuse from manifests; never move images or alter splits."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path


def relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def read_rows(path: Path):
    if path.suffix == '.jsonl':
        return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if path.suffix == '.json':
        return json.loads(path.read_text(encoding='utf-8-sig'))
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


MANIFEST_COVERAGE = {
    'formats': ['prepared*/manifest.csv', 'prepared*/manifest.json (detection)',
                'datasets/**/manifest.jsonl (3.0)'],
    'excluded_trees': ['sources','raw','raw_data','images','archive','_downloads','cache','.cache',
                       'review','reviews','quarantine'],
    'limits': 'Metadata manifests only; no image byte scan. Unregistered source/evaluation trees and history ZIP are outside this discovery.'}


def discover_manifests(data):
    """Shared metadata discovery, pruning original/image/cache trees before descent."""
    def linked(path):
        return path.is_symlink() or (hasattr(path,'is_junction') and path.is_junction())
    if linked(data):
        return []
    found=[]
    for directory, dirs, files in os.walk(data, followlinks=False):
        parent=Path(directory)
        dirs[:]=sorted(d for d in dirs if d.casefold() not in MANIFEST_COVERAGE['excluded_trees']
                       and not linked(parent/d))
        if parent.name.startswith('prepared'):
            found.extend(parent/n for n in ('manifest.csv','manifest.json') if n in files and not linked(parent/n))
        if ('datasets' in parent.relative_to(data).parts and 'manifest.jsonl' in files
                and not linked(parent/'manifest.jsonl')):
            found.append(parent/'manifest.jsonl')
    return sorted(found)


def manifest_catalog(root):
    """Small common index; declared groups never imply verified independence."""
    items=[]
    for path in discover_manifests(root/'data'):
        rows=read_rows(path)
        items.append(dict(path=relative(path,root),format=path.suffix,
            manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=len(rows),
            labels=dict(Counter(r.get('label',r.get('disease','unknown')) for r in rows)),
            sources=dict(Counter(r.get('source_version',r.get('source','unknown')) for r in rows)),
            splits=dict(Counter(r.get('split','unknown') for r in rows)),
            uses=dict(Counter(r.get('usage','unknown') for r in rows)),
            independent_collection_groups=None))
    return {'coverage':MANIFEST_COVERAGE,'manifests':items}


def audit(root: Path):
    root = root.resolve()
    data = root / 'data'
    manifests = discover_manifests(data)
    workspaces, errors = [], []
    physical = defaultdict(list)
    hashes = defaultdict(set)
    path_hashes = defaultdict(set)
    for manifest in manifests:
        workspace = relative(manifest.parent, root)
        if manifest.suffix == '.jsonl':
            workspaces.append({'workspace':workspace,'task':'declared_3_0_metadata',
                'manifest':relative(manifest,root),'rows':len(read_rows(manifest)),
                'physical_checks':'not performed; 3.0 paths require explicitly bound data roots',
                'independent_collection_groups':None})
            continue
        report_path = manifest.with_name('manifest.report.json')
        report = json.loads(report_path.read_text(encoding='utf-8-sig')) if report_path.exists() else {}
        if manifest.suffix == '.json':
            image_root = data
        elif 'data_root' in report:
            image_root = (root / report['data_root']).resolve()
        elif (manifest.parent / 'images').is_dir():
            image_root = manifest.parent / 'images'
        else:
            errors.append({'workspace': workspace, 'kind': 'data_root_not_declared'})
            continue
        image_root = image_root.resolve()
        if not image_root.is_relative_to(root):
            errors.append({'workspace': workspace, 'kind': 'data_root_outside_project'})
            continue
        rows = read_rows(manifest)
        split_ids = defaultdict(set)
        stores = Counter()
        groups = defaultdict(set)
        class_splits = defaultdict(lambda: defaultdict(list))
        sources = manifest.with_name('sources.csv')
        source_rows = read_rows(sources) if sources.exists() else []
        origins = Counter(r.get('source') or 'unspecified' for r in source_rows)
        source_links = sum(bool(r.get('source_path') or r.get('source_filename') or r.get('source_url'))
                           for r in source_rows)
        for row in rows:
            path = (image_root / row['path']).resolve()
            if not path.is_relative_to(image_root):
                errors.append({'workspace': workspace, 'kind': 'image_path_escape', 'path': row['path']})
                continue
            path_id = relative(path, root)
            if not path.is_file():
                errors.append({'workspace': workspace, 'kind': 'missing_image', 'path': path_id})
            sha = row['sha256']
            split = row['split']
            group = row.get('group', row.get('group_id'))
            # Namespaced identities: a group name must never collide with an unrelated hash.
            for identity in [('group', group), ('sha256', sha), ('path', path_id)]:
                split_ids[identity].add(split)
            groups[row['label']].add(group)
            class_splits[row['label']][split].append((group, sha))
            physical[path_id].append((workspace, split))
            hashes[sha].add(path_id)
            path_hashes[path_id].add(sha)
            parts = path.relative_to(data).parts if path.is_relative_to(data) else path.parts
            if 'sources' in parts:
                index = parts.index('sources')
                store = '/'.join(parts[:index + 2])
            elif 'images' in parts:
                store = '/'.join(parts[:parts.index('images') + 1])
            else:
                store = '/'.join(parts[:-1])
            stores[store] += 1
        leaks = [kind for (kind, _), splits in split_ids.items() if len(splits) > 1]
        if leaks:
            errors.append({'workspace': workspace, 'kind': 'within_workspace_split_leak',
                           'identities': dict(Counter(leaks))})
        task = 'crop_identification' if manifest.relative_to(data).parts[0] == 'crop-identification' else (
            'disease_detection' if manifest.suffix == '.json' else 'disease_classification')
        workspaces.append({'workspace': workspace, 'task': task,
                           'manifest': relative(manifest, root),
                           'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
                           'data_root': relative(image_root, root) or '.', 'rows': len(rows),
                           'class_count': len(groups), 'groups_per_class': {k: len(v) for k,v in groups.items()},
                           'class_distribution': {
                               label: {split: {
                                   'images': len(items),
                                   'declared_groups': len({g for g, _ in items if g}),
                                   'declared_unique_bytes': len({sha for _, sha in items if sha}),
                               } for split, items in sorted(splits.items())}
                               for label, splits in sorted(class_splits.items())
                           },
                           'splits': dict(Counter(r['split'] for r in rows)),
                           'image_stores_referenced': dict(stores), 'source_ids': dict(origins),
                           'source_rows_with_lineage': source_links,
                           'policy': 'manifests reference these stores; no images copied by this audit'})
    reused = {p: rows for p, rows in physical.items() if len({r[0] for r in rows}) > 1}
    cross = {p: rows for p, rows in reused.items() if len({r[1] for r in rows}) > 1}
    copies = {sha: sorted(paths) for sha,paths in hashes.items() if len(paths) > 1}
    for path, identities in path_hashes.items():
        if len(identities) > 1:
            errors.append({'kind': 'conflicting_image_identity', 'path': path})
    return {'schema_version': 1, 'read_only': True, 'workspaces': workspaces, 'errors': errors,
            'manifest_coverage':MANIFEST_COVERAGE,
            'shared_image_paths': len(reused), 'cross_workspace_split_reuse': len(cross),
            'cross_workspace_split_examples': dict(list(cross.items())[:10]),
            'declared_identical_bytes_in_multiple_paths': len(copies),
            'duplicate_path_examples': dict(list(copies.items())[:10]),
            'limits': ['SHA values come from existing manifests, not rehashed image bytes.',
                       'Cross-workspace reuse is lineage evidence, not an automatic deletion instruction.',
                       'Cross-task split reuse requires explicit evaluation roles; it is not fresh end-to-end evidence.',
                       'Class/group/SHA counts are original manifest records; online views never increase them.',
                       'A declared group is not automatically a verified independent plant or leaf.',
                       'Original source trees, archives and unregistered evaluation sets are not exhaustively deduplicated.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--report', type=Path, help='Optional local JSON report; otherwise print summary only.')
    args = parser.parse_args()
    result = audit(args.root)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    print(json.dumps({key: value for key, value in result.items() if key not in {
        'workspaces', 'cross_workspace_split_examples', 'duplicate_path_examples', 'limits'}}))
    return 1 if result['errors'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
