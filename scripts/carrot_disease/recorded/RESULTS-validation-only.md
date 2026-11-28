# Carrot Alternaria lesion detection: completed validation-only experiments

No final-date prediction or metric was computed. Final-date data underwent pre-prediction source/identity review only. No active model or registry was replaced.

| Candidate | Epochs / best | Validation AP50 | Validation AP50:95 | Eligible P>=.80 and TP>=20 |
| --- | --- | --- | --- | --- |
| A: fasterrcnn_mobilenet_v3_large_320_fpn | 9 / 4 | 0.075594 | 0.032762 | False |
| B: fasterrcnn_resnet50_fpn_v2 | 8 / 3 | 0.093183 | 0.032671 | False |

Decision: no_eligible_validation_candidate. The score .99 used when no validation threshold qualifies is a hold placeholder, not a calibrated operating point.

The fixed localization gate remains AP50>=.50, AP50:95>=.25, precision>=.80 and recall>=.50. No90%classification accuracy is claimed for a detector.

TRAIN291frames/1520boxes, validation197/577, reserved final151/378; only one conservative date group in each partition. Industrial colour/exposure and target-size shifts are documented observations, not proven causal explanations of low AP.

See comparison-validation-only.json and scripts/carrot_disease/SOURCE_AUDIT.md for hashes, exclusions and boundaries.
