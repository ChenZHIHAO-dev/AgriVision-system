# Leaf-species experiment: rejected, no deployment

The fixed validation winner was H, a current16 DINOv2 frozen backbone with anchored head (lambda0.1, epoch1). T last-two-block fine-tuning stopped after2 ineligible validation epochs. No T replacement, final-based reselection or threshold change was made.

| Frozen regression | Baseline accuracy | H accuracy | Baseline present-F1 | H present-F1 | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| old779 | 94.7368% | 93.7099% | 94.9485% | 93.8630% | FAIL |
| root82 | 97.5610% | 97.5610% | 98.1481% | 98.1481% | pass |
| dev915 | 93.7705% | 93.1148% | 94.3912% | 93.4719% | FAIL |

| Independent observation/source cohort / domain / crop | n / groups | Baseline top1 | H top1 | H accepted / coverage | H accepted accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| new-observer-leaf / foliage_only / tomato | 40 / 36 | 90.00% | 97.50% | 35 / 87.50% | 100.00% |
| new-observer-leaf / foliage_only / radish | 8 / 8 | 37.50% | 37.50% | 2 / 25.00% | 50.00% |
| new-observer-leaf / leaf_single / tomato | 11 / 11 | 100.00% | 100.00% | 11 / 100.00% | 100.00% |
| new-observer-leaf / leaf_single / radish | 5 / 5 | 40.00% | 40.00% | 0 / 0.00% | N/A(no accepted) |
| manual-radish-leaf-roi / manual_leaf_roi / radish | 16 / 16 | 56.25% | 62.50% | 5 / 31.25% | 80.00% |
| taiwan-tomato-leaf / leaf_single / tomato | 313 / 1 | 65.18% | 78.27% | 196 / 62.62% | 94.39% |

Tomato foliage-only40/36groups improved to39/40 correct, with35 accepted/35 correct, but this local result cannot override the overall regression or Taiwan single-leaf failure. Radish single5/5groups, foliage8/8groups and manual ROI16/16groups are each below the20-image support requirement and show inadequate predictions; do not pool them or claim leaf completion/white-skin identification.

Same-source radish species transfer checks (prior disease test/mosaic, not disease diagnosis):
- radish-held-leaf: n=678, groups=4, H top1=94.54%, accepted=499 (73.60%), accepted accuracy=100.00%.
- radish-prior-mosaic: n=548, groups=2, H top1=80.84%, accepted=209 (38.14%), accepted accuracy=98.09%.

All image-level logits, probabilities, predictions and errors remain in artifacts/experiments/crop-leaf/retention-20261128/final. This recorded folder contains only code/locks/aggregate statistics, not images, weights or personal metadata.

The original H export receipt failed on relative_to(absolute_ROOT) after weights/metadata/calibration were saved. The explicit repair resolved the path and resumed T only; original recipe-lock and completed H cache/weights were preserved. train-before-export-path-fix.py exactly matches the original H runner SHA; executed-train.py matches the amended T runner. Snapshot files are evidence, not separate runnable entry points.

No active local/cloud model was changed. Future use of these final errors for development requires a new independent final source.
