"""Recorded pre-prediction whole-proposal visual decisions. Only species/organ visibility is reviewed."""
from pathlib import Path
import csv,json,hashlib
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'data/crop-identification/leaf-expansion/review'
DROPS={
 'carrot':set([16,22,31,39,48,60,66,88,90,102,107,110,111,115,122,124,129,135,136,138,140,143,144,150,152,156,160,165,168,170,172,174,176,177,179,180,183,185,187,188,190,194,195,196,198,199]),
 'tomato':{15,362},
 'wheat':{0,32,36,73,93,147,196,197,200,201,202,205,206,207,210,211,215,217,218,219,220,222,226,233,240,243,244,245,247,252,255,256,264,266,272,273,274,276,279,282,292,298,299,302,303,304,338,391,410,420,439,443,454,460,467},
}

def main():
 proposal=BASE/'leaf-additions-proposal.csv';rows=list(csv.DictReader(proposal.open(encoding='utf-8-sig')));drops=[];overrides={};decisions=[]
 for crop in sorted({r['label']for r in rows}):
  selected=[r for r in rows if r['label']==crop]
  for index,row in enumerate(selected):
   if index in DROPS.get(crop,set()):
    reason='Severe focus blur hides leaflet boundaries'if crop=='carrot'else'Fruit-only image under source leaf label'if crop=='tomato'and index==15 else'Leaf occupies only tiny part of frame'if crop=='tomato'else'Spikes dominate instead of leaf; or prominent field identifier tag'
    drops.append(row['path']);decisions.append({'path':row['path'],'crop':crop,'index':index,'decision':'drop','reason':reason})
   elif crop=='wheat':overrides[row['path']]='leaf_context';decisions.append({'path':row['path'],'crop':crop,'index':index,'decision':'keep_context','reason':'Visible wheat leaf with stem/field/ear context; not counted as pure detached leaf.'})
   elif crop=='cucumber'and(index in range(21,42)or index in range(401,406)):overrides[row['path']]='plant_context';decisions.append({'path':row['path'],'crop':crop,'index':index,'decision':'keep_context','reason':'Author cucumber wilt field context/multiple plant parts; do not count as leaf-only.'})
 document={'completed':True,'predictions_consulted':False,'proposal_sha256':hashlib.sha256(proposal.read_bytes()).hexdigest(),'reviewed_images':len(rows),'reviewed_contact_sheets':35,'scope':'All selected proposal frames visually checked at contact-sheet resolution for crop/leaf subject, obvious fruit/ear-only, severe focus blur, text collage. Author crop identity retained; no new disease/healthy diagnosis inferred.','drop_paths':drops,'domain_overrides':overrides,'decisions':decisions,'limitations':['Crop identity is author labelled, not genetic testing.','Carrot images are author lesion ROIs with leaf context and industrial-camera colour; not guaranteed isolated whole compound leaves.','Cucumber and wheat mixed context is explicitly separated; not pure-leaf evidence.']}
 (BASE/'leaf-species-qc.json').write_text(json.dumps(document,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print('QC',len(rows),'drop',len(drops),'context',len(overrides))
if __name__=='__main__':main()
