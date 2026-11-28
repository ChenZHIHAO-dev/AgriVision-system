"""Build the two root-crop atlas entries from licensed, already-reviewed real photos."""
from pathlib import Path
import csv, hashlib, json
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/crop-identification/expansion/round2/root-challenge-v2/sources.csv'
OUTPUT = ROOT / 'apps/client/src/static/crop-photos'
SELECTION = {'carrot': {'plant': '37797213', 'detail': '62136385'},
             'radish': {'plant': '30841390', 'detail': '158207181'}}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    with SOURCE.open(encoding='utf-8-sig', newline='') as stream:
        sources = {row['id'].removeprefix('commons-'): row for row in csv.DictReader(stream)}
    manifest_path = ROOT / 'docs/crop-photo-sources.json'
    manifest = [row for row in json.loads(manifest_path.read_text(encoding='utf-8'))
                if not any(row['key'].startswith(crop+'-') for crop in SELECTION)]
    entries = {}
    for crop, parts in SELECTION.items():
        photos, entry = {}, {}
        for part, identifier in parts.items():
            row = sources[identifier]; source = ROOT/'data'/row['path']
            if digest(source) != row['sha256']:
                raise ValueError('Frozen source bytes changed: '+identifier)
            image = ImageOps.exif_transpose(Image.open(source)).convert('RGB')
            photos[part] = image
            dest = OUTPUT/f'{crop}-{part}.jpg'
            ImageOps.fit(image,(360,360),method=Image.Resampling.LANCZOS).save(dest,quality=73,optimize=True,progressive=True)
            url = row['license']; license_name = ('CC0 1.0' if 'publicdomain' in url else
                'CC BY-SA '+('3.0' if '/3.0' in url else '4.0'))
            entry[part] = f'crop-photos/{crop}-{part}.jpg'
            credit = {'author':row['author'],'license':license_name,'licenseUrl':url,
                      'sourceUrl':row['source_url'],'title':row['source_label'].removeprefix('File:')}
            entry[part+'Credit'] = credit
            manifest.append({'key':f'{crop}-{part}',**credit,'page':row['source_url'],
                'url':row['download_url'],'checked':'2026-11-28','download_sha256':row['sha256'],
                'file':dest.relative_to(ROOT).as_posix(),'sha256':digest(dest),
                'processing':'Official source preview; EXIF orientation, square crop, 360x360, JPEG73; no generated edits',
                'derivative_license':license_name,'original_file_bytes_verified':False})
        size=(560,360)
        left=ImageOps.fit(photos['plant'],size,method=Image.Resampling.LANCZOS)
        right=ImageOps.fit(photos['detail'],size,method=Image.Resampling.LANCZOS)
        if crop=='radish':
            # Keep the whole white roots inside the visible right-hand portion.
            band=ImageOps.fit(photos['detail'],(332,360),method=Image.Resampling.LANCZOS)
            right.paste(band,(228,0))
        mask=Image.new('L',size,0);ImageDraw.Draw(mask).polygon([(332,0),(560,0),(560,360),(228,360)],fill=255)
        left.paste(right,(0,0),mask);ImageDraw.Draw(left).line([(332,0),(228,360)],fill='white',width=5)
        dest=OUTPUT/f'{crop}-atlas.jpg';left.save(dest,quality=76,optimize=True,progressive=True)
        entry['collage']=f'crop-photos/{crop}-atlas.jpg';entries[crop]=entry
        license_version='4.0' if crop=='carrot' else '3.0'
        manifest.append({'key':f'{crop}-atlas','file':dest.relative_to(ROOT).as_posix(),'sha256':digest(dest),
            'sources':[f'{crop}-plant',f'{crop}-detail'],'license':'CC BY-SA '+license_version,
            'licenseUrl':'https://creativecommons.org/licenses/by-sa/'+license_version+'/',
            'processing':'Two real photographs cropped and combined at the existing diagonal seam; no generated content'})
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    typescript=ROOT/'apps/client/src/lib/cropPhotos.ts';text=typescript.read_text(encoding='utf-8')
    existing=[('  '+crop+':') in text or ('  "'+crop+'":') in text for crop in entries]
    if any(existing) and not all(existing):raise ValueError('Partial root atlas catalogue requires review')
    insertion='\n'.join('  '+json.dumps(crop)+': '+json.dumps(entry,ensure_ascii=False,indent=2)+',' for crop,entry in entries.items())
    marker='\n}\nexport function getCropPhoto'
    if text.count(marker)!=1:raise ValueError('Unexpected crop photo catalogue format')
    if not all(existing):typescript.write_text(text.replace(marker,'\n'+insertion+marker),encoding='utf-8')
    print(json.dumps({'new_crops':list(entries),'new_photos':6,'no_generative_edits':True}))

if __name__=='__main__':main()
