import importlib.util,json,tempfile,unittest
from pathlib import Path
spec=importlib.util.spec_from_file_location('identity',Path(__file__).with_name('final_identity.py'));identity=importlib.util.module_from_spec(spec);spec.loader.exec_module(identity)
class IdentityGuard(unittest.TestCase):
 def test_accepts_fixed_receipts_and_rejects_metadata_and_policy_drift(self):
  with tempfile.TemporaryDirectory()as directory:
   base=Path(directory);implementation=base/'calibrate.py';implementation.write_text('fixed implementation')
   policy={'calibration_code':str(implementation),'calibration_code_sha256':identity.digest(implementation)}
   (base/'calibration-policy.json').write_text(json.dumps(policy));policy_sha=identity.digest(base/'calibration-policy.json')
   receipts={};weights={}
   for name in identity.CANDIDATES:
    folder=base/name;bundle=folder/'bundle';bundle.mkdir(parents=True)
    (bundle/'weights.pt').write_bytes(name.encode());weights[name]=identity.digest(bundle/'weights.pt')
    report={'temperature':1.5,'threshold':.95,'margin':.1,'images':749}
    (bundle/'metadata.json').write_text(json.dumps({'calibration':report,'manifest_sha256':'manifest'}))
    receipt={'weights_sha256':weights[name],'metadata_after_sha256':identity.digest(bundle/'metadata.json'),'calibration_policy_sha256':policy_sha,'report':report}
    (folder/'val-calibration-receipt.json').write_text(json.dumps(receipt));receipts[name]=receipt
   (base/'val-calibration-complete.json').write_text(json.dumps(receipts));(base/'selection-lock-before-calibration.json').write_text(json.dumps({'candidate_sha256':weights,'calibration_policy_sha256':policy_sha,'manifest_sha256':'manifest'}))
   identity.assert_calibration_locked(base)
   metadata=base/identity.CANDIDATES[0]/'bundle/metadata.json';before=metadata.read_text();metadata.write_text(before+' ')
   with self.assertRaisesRegex(RuntimeError,'metadata changed'):identity.assert_calibration_locked(base)
   metadata.write_text(before);implementation.write_text('changed implementation')
   with self.assertRaisesRegex(RuntimeError,'implementation changed'):identity.assert_calibration_locked(base)
if __name__=='__main__':unittest.main()
