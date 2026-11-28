"""Resize three reviewed, licensed TRAIN-only radish photos for the knowledge gallery."""
import csv
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SELECTION = {
    'radish_black_leaf_spot': 'c9f29c3f43d33e66d5d507e50047678cd346bce167bb3c0b12abaceb2627d2a3',
    'radish_downy_mildew': 'b428205b51c520538120d719df8ab5b67affc305f5508e0ad3c238014c597826',
    'radish_flea_beetle': '0709bcd5b57f99664c26123a525eb7a1b135e45d4eda93c0f9fae870c1f04a95',
}


def main():
    manifest = ROOT / 'data/radish/prepared/manifest.csv'
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != '4ab60c64d38f39f51b8cf57baab6130ea93e35715cb1b8938aeee4fa9b99bced':
        raise ValueError('Reviewed training manifest differs')
    rows = {r['sha256']: r for r in csv.DictReader(manifest.open(encoding='utf-8-sig'))}
    original = json.loads((ROOT / 'data/radish/sources/mendeley-s973cz2jcd-v1/collection.json').read_text(encoding='utf-8'))
    sources = {r['sha256']: r for r in original['records']}
    catalog_path = ROOT / 'docs/disease-example-sources.json'
    catalog = json.loads(catalog_path.read_text(encoding='utf-8'))
    catalog['images'] = [r for r in catalog['images'] if r['card_id'] not in SELECTION]
    for label, digest in SELECTION.items():
        row = rows[digest]
        if row['label'] != label or row['split'] != 'train':
            raise ValueError('Gallery source must be a reviewed training photo')
        source = ROOT / row['path']
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError('Original photo changed')
        info = sources[digest]
        image = ImageOps.exif_transpose(Image.open(source)).convert('RGB')
        original_size = list(image.size)
        image.thumbnail((480, 480), Image.Resampling.LANCZOS)
        destination = ROOT / f'apps/client/src/static/diseases/{label}.jpg'
        image.save(destination, quality=78, optimize=True, progressive=True)
        catalog['images'].append({
            'card_id': label, 'crop': 'radish',
            'frontend_path': destination.relative_to(ROOT).as_posix(),
            'dataset_url': info['source_url'], 'source_url': info['source_url'],
            'authors': [name.strip() for name in info['author'].split(';')],
            'license': 'CC BY 4.0', 'license_url': info['license'],
            'source_label': info['source_label'], 'source_filename': info['source_filename'],
            'source_local_path': row['path'], 'source_sha256': digest,
            'frontend_sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
            'source_size': original_size, 'frontend_size': list(image.size),
            'frontend_bytes': destination.stat().st_size, 'dataset_split': 'train',
            'processing': 'EXIF orientation, proportional resize to max480px, JPEG78; no crop, retouching or generated lesions.',
            'review': 'Visible spots/yellowing/holes checked; author-labelled appearance reference, not independent pathogen confirmation. Not validation/test evidence.',
        })
    catalog['scope'] = 'Reviewed real-photo knowledge examples; original tomato files retained. Radish examples use TRAIN only.'
    catalog_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'added': len(SELECTION), 'bytes': sum(r['frontend_bytes'] for r in catalog['images'] if r['card_id'] in SELECTION)}))


if __name__ == '__main__':
    main()
