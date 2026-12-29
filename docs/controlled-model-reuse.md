# Explicit controlled model reuse

This candidate adds an opt-in Linux backend to the existing verified HTTP
controller. Application startup does not enable it. It does not grant model
admission, field verification, administrator membership or deployment authority.
The existing Windows backend and its defaults remain separate.

The private runner must explicitly construct `VerifiedHTTPRuntime` with
`platform_backend='linux-sealed'`, `trusted_control=True`, `worker_count=1`,
`model_reuse=True` and, separately, `reuse_observations=True` if requested.
It requires the independent administrator field-trial policy, one inference
slot, one worker and an owned private runtime. A process lock is bound to that
runtime across model-directory changes. Unsupported platforms or missing
trust do not enable reuse. No public package-control endpoint is added.

The trusted controller supplies complete SHA-256 pins for M2 and at most one
expert. It verifies all selected files and native package admission before
publication. Weight streams are copied into kernel-sealed temporary descriptors,
fully hashed and consumed by the native restricted Torch loader. The descriptors
are released after loading. The live generation retains loaded predictors,
small metadata and full content identities, rather than original weight bytes.
Packages requiring external OOD artifacts are unsupported by this adapter and
must use the existing complete-verification path; their metadata is not edited.

Active source directories are controlled preparation inputs, not immutable-path
caches. Direct writes are forbidden. Namespace, inode and inotify checks are
additional fail-closed alarms, including same-size/same-time writes and lost
event channels. They do not replace sealed content verification. A deployment
without exclusive, trusted publication and revocation control must keep reuse
disabled and perform full verification. Root or other privileged writers remain
outside this process's security boundary.

New generations cannot coexist as loaded models. Required replacement retires
the previous generation first and may therefore make inference temporarily
unavailable. Optional construction failure preserves an independently valid,
authorized generation. Required target failure, revocation, disabled packages
or lost proof close the path. Explicit rollback rechecks current authorization
and fully reloads its complete pinned package; revoked versions cannot revive.
Stop and publication use the existing serialized controller and durable private
revocation ledger. Configuration and qualification are rechecked before commit.

Each HTTP request receives a clean transaction/generation context before account
middleware. Native account checks remain mandatory. Logout and result commit
share controller ordering: revocation first prevents persistence and returning
the stale result; commit first preserves a completed result. Case SQL staging
is limited to a 32 MiB snapshot and 16 MiB of staged images. These limits are
explicit capacity boundaries, not a replacement for production transaction design.
Collection predictions are archived after case commit. An archive failure
returns a truthful persisted-but-pending response and keeps the original record
and recovery journal, rather than deleting committed photos or reporting rollback.

Optional M2 observation reuse is scoped to the authenticated administrator,
session, case, image, exact normalized-image bytes, generation, metadata,
preprocessing and device. One confirmation consumes one cached raw observation.
New images never reuse the previous image's observation. Each confirmation still
checks current authorization, quality, organ evidence or an explicitly recorded
human declaration, unknown/OOD policy, route and expert result, then persists
under the current commit gate. Final decisions and feedback are not cached.
Original predictions remain separate from revisable, withdrawable feedback.

Memory limits and shared-host reserve must be measured for the actual deployment.
Use one worker and one inference slot, retain M2 plus one expert, stop isolated
load before resource exhaustion, and report first-load cost separately from
warm inference. Compare cap-only, model-only and model-plus-observation phases
using identical inputs and HTTP boundaries. Performance evidence does not confer
scientific quality or field-verification status.

Reproducible synthetic regression (from an isolated source checkout):

```powershell
python -B -m pytest tests/api/test_linux_controlled_http.py tests/api/test_linux_sealed_artifact.py tests/api/test_admin_field_trial.py tests/api/test_field_collection.py tests/api/test_verified_http.py tests/api/test_verified_generation.py tests/api/test_request_transaction.py tests/api/test_crop_cache.py -q -p no:cacheprovider
```

Synthetic tests use tiny fixture packages and loader substitutes. Genuine Linux
sealing/event tests and real-model HTTP measurements must be reported separately.
