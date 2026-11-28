"""Fail closed if a fixed candidate calibration or the active baseline has drifted."""
import hashlib,json
from pathlib import Path
CANDIDATES=['dinov2-retain-ft','convnext-retain-ft','dinov2-padded-retain-ft']
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def assert_calibration_locked(base):
 base=Path(base);lock=read(base/'selection-lock-before-calibration.json');complete=read(base/'val-calibration-complete.json');policy_sha=digest(base/'calibration-policy.json')
 if lock['calibration_policy_sha256']!=policy_sha:raise RuntimeError('Fixed calibration policy changed')
 policy=read(base/'calibration-policy.json')
 if digest(policy['calibration_code'])!=policy['calibration_code_sha256']:raise RuntimeError('Fixed calibration implementation changed')
 for candidate in CANDIDATES:
  receipt=read(base/candidate/'val-calibration-receipt.json');bundle=base/candidate/'bundle'
  if complete.get(candidate)!=receipt:raise RuntimeError('Calibration completion and per-candidate receipts differ')
  if receipt['calibration_policy_sha256']!=policy_sha:raise RuntimeError('Candidate calibration policy identity differs')
  if receipt['weights_sha256']!=lock['candidate_sha256'][candidate]or digest(bundle/'weights.pt')!=receipt['weights_sha256']:raise RuntimeError('Calibrated weights changed: '+candidate)
  if digest(bundle/'metadata.json')!=receipt['metadata_after_sha256']:raise RuntimeError('Calibrated metadata changed: '+candidate)
  metadata=read(bundle/'metadata.json')
  if metadata.get('calibration')!=receipt['report']:raise RuntimeError('Calibrated settings report differs: '+candidate)
  if metadata['manifest_sha256']!=lock['manifest_sha256']:raise RuntimeError('Calibrated manifest identity differs: '+candidate)
 return lock

def assert_active_locked(base):
 for name,expected in read(Path(base)/'active-integrity-before-report.json').items():
  if digest(name)!=expected:raise RuntimeError('Active baseline changed before comparison: '+name)


def assert_cohorts_locked(base, argv, role):
 lock=read(Path(base)/'final-cohorts-lock.json')
 for name,expected in lock['files'].items():
  if digest(name)!=expected:raise RuntimeError('Fixed final cohort changed: '+name)
 arguments=lock[role+'_arguments']
 for option,name in arguments.items():
  if option not in argv or argv.index(option)+1>=len(argv):raise RuntimeError('Missing fixed final cohort option: '+option)
  given=Path(argv[argv.index(option)+1])
  if given.resolve()!=Path(name).resolve()or digest(given)!=lock['files'][name]:raise RuntimeError('Different final cohort supplied: '+option)
 if '--data-root'in argv and Path(argv[argv.index('--data-root')+1]).resolve()!=Path(lock['data_root']).resolve():raise RuntimeError('Different final data root supplied')
 return lock
