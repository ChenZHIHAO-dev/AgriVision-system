# Authenticated administrator field trial

This optional mode is disabled by default. It is separate from the local-owner
trial and the tester-account collection mode. It uses the existing configured
administrator credential, requires an explicit stable administrator ID allowlist
and exact host allowlist, and requires recognition concurrency of one.

Configure `AGRIVISION_ADMIN_FIELD_TRIAL_ENABLED=1`,
`AGRIVISION_ADMIN_FIELD_TRIAL_ADMIN_IDS=dev-admin`, and
`AGRIVISION_ADMIN_FIELD_TRIAL_HOSTS` with the exact private entry hostname.
Keep `AGRIVISION_ADMIN_FIELD_TRIAL_TRUST_LOOPBACK_PROXY=0` unless the existing
trusted loopback HTTPS proxy contract is satisfied. Keep automatic proxy-header
trust disabled. Use a dedicated restricted runtime outside static and model
directories. Do not share administrator credentials with ordinary testers.

After login, clients must check `admin_field_trial.schema_version=1`, `enabled`,
`authorized`, `leaf_declaration_allowed`, and
`scope=authenticated-admin-field-trial`. Only `admin_field_trial.crops` names the
current eligible leaf experts and versions. A model's `ready` flag and the
local-owner capability list do not grant this permission. The server rechecks
eligibility for each confirmation.

Each photo requires `retention_consent=field-trial-retention-v1` before upload.
After upload, choose the crop and explicitly declare that this particular photo
shows a clear leaf. Send `crop`, `expected_request_id`, and `leaf_confirmed` to
the existing per-image crop confirmation endpoint. Do not send `manual_trial`.
Changing the photo or crop requires a new declaration. A human declaration is
recorded separately from model evidence: `organ_source=user_confirmed`,
`organ_verified=false`, `source=admin_declaration`. Existing known nonleaf,
quality, unknown and OOD stops remain enforced.

Predictions remain experimental, with `field_verified=false`. Read the latest
matching `image_id` in `versions`, not an aggregate case result. A rejected
low-score expert result has `status=uncertain`, `rejection_reason=low_confidence`,
`reference_only=true`, and `disease_id=null`; its candidates and scores remain
reference information. Other rejection reasons must not be presented as a
low-confidence disease diagnosis. External vision still requires separate
explicit consent for each image and never starts automatically.

Originals, immutable predictions and independent correction revisions use the
restricted collection database. A durable retention reservation precedes file
creation. Failed operations keep managed quarantine records for reconciliation;
they do not erase originals. A persistence failure returns HTTP 503 with
`case_id` and `case_persisted` (true, false or null). Read the owned case before
retrying; do not automatically reupload after an uncertain commit outcome.
Withdrawing a correction creates another correction revision and neither
deletes the original nor rewrites the prediction.

With this mode disabled, no collection database is created and the original
account mechanism is retained. Enabling it intentionally limits business
access to authorized administrators. Existing case and authentication schemas
are not migrated by this increment. Keep runtime data, new originals and the
collection database during application rollback; an older API may not expose
the new collection interface. Do not restore an old database over newer data.

This increment does not admit development-only models, certify organs, change
package flags or thresholds, enable Linux generation reuse, or establish a
latency or quality acceptance result. Linux continues complete package
verification. Deployment and model changes require their separate review.

Targeted regression from the repository root, using the existing environment:

```sh
python -B -m pytest tests/api/test_admin_field_trial.py tests/api/test_field_collection.py tests/api/test_owner_local_trial.py tests/api/test_leaf_routing.py tests/api/test_auto_routing.py tests/api/test_model_bundle_loading.py -q -p no:cacheprovider
```

The boundary and failure tests use synthetic inputs and do not establish model
quality. Genuine model smoke receipts and deployment resource checks are
separate evidence.
