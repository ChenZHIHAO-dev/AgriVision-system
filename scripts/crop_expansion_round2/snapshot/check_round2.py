import importlib.util,unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
spec=importlib.util.spec_from_file_location('round2',Path(__file__).with_name('run_finetune.py'))
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
class Tests(unittest.TestCase):
 def test_sampler_preserves_equal_class_and_source_mass(self):
  rows=[dict(label='a',source='s1',group='g1')]*8+[dict(label='a',source='s1',group='g2')]+[dict(label='a',source='s2',group='g3')]*3+[dict(label='b',source='s3',group='g4')]
  w=mod.sampling_weights(rows)
  self.assertAlmostEqual(float(w[:12].sum()),float(w[12:].sum()))
  self.assertAlmostEqual(float(w[:9].sum()),float(w[9:12].sum()))
  self.assertAlmostEqual(float(w[:8].sum()),float(w[8]))
 def test_frozen_overlap_protects_each_identity(self):
  final=[dict(path='f',sha256='h',group='g')]
  for key in ['path','sha256','group']:
   row=dict(path='other',sha256='other',group='other');row[key]=final[0][key]
   with self.assertRaises(ValueError):mod.assert_isolated([row],final)
  self.assertEqual(mod.assert_isolated([dict(path='a',sha256='b',group='c')],final)['overlap_path_sha_group'],0)
 def test_current_bundles_expand_both_real_head_layouts(self):
  torch.set_num_threads(2)
  for recipe in mod.RECIPES.values():
   bundle=Path(recipe['initial_bundle']);meta=json.loads((bundle/'metadata.json').read_text(encoding='utf-8'))
   labels=meta['labels']+['carrot','radish']
   model,_=mod.initialize(recipe,labels)
   state=torch.load(bundle/'weights.pt',map_location='cpu',weights_only=True)
   name='head'if recipe['architecture'].startswith('dinov2')else'classifier.2'
   self.assertTrue(torch.equal(model.state_dict()[name+'.weight'][:14],state[name+'.weight']))
   self.assertTrue(torch.equal(model.state_dict()[name+'.bias'][:14],state[name+'.bias']))
   self.assertEqual(model.state_dict()[name+'.weight'].shape[0],16)
   with self.assertRaises(ValueError):mod.initialize(recipe,list(reversed(labels)))
if __name__=='__main__':unittest.main()
