# Isolated carrot Alternaria lesion detection

This is a new detection experiment. It does not replace the species16 bundle, any existing crop disease classifier, or any production registry. Background class0 is detection background, never a healthy-carrot label. Read SOURCE_AUDIT.md for original creators, licenses, organ boundaries and source exclusions.

The environment used is torch2.7.1+cu126, torchvision0.22.1+cu126, Python3.12, NumPy and Pillow, plus the pinned small training dependencies in requirements-training.txt. CPU deployment uses the same torch/vision base versions; pycocotools is only for offline evaluation.

## Input retrieval

`scripts/collect_carrot_disease_sources.py` reads the pinned official Zenodo metadata and ZIP directory, selectively retrieves only original carrot RGB images and annotation members, checks HTTP Content-Range, original ZIP CRC32/size and records local SHA256. It uses at most two in-flight requests and persistent TLS sessions. Transport errors receive finite retries; every non206 HTTP response, including429 with Retry-After, stops the transfer rather than bypassing a restriction. The public record-file route and API content route refer to the identical official file. A complete-archive MD5 is not claimed for a partial retrieval.

## Frozen experiment order

From repository root, after all639 original PNGs and639 annotation files are present:

```powershell
.venv/Scripts/python.exe scripts/carrot_disease/prepare_optima.py
.venv/Scripts/python.exe scripts/carrot_disease/test_detection_metrics.py
.venv/Scripts/python.exe scripts/carrot_disease/train_optima_detector.py --stage lock
.venv/Scripts/python.exe scripts/carrot_disease/train_optima_detector.py --stage train
.venv/Scripts/python.exe scripts/carrot_disease/train_optima_detector.py --stage final
```

Reserve the6GB GPU with the other agent before training. Maximum20epochs, patience5, SGD. Entire acquisition dates are held apart: November4training, September24validation, September2final. The code and prepared manifest/COCO files are hashed before training. FrozenBatchNorm and the19M-parameter MobileNetV3/FPN architecture match the separately audited runtime source snapshot.

Only validation AP50 chooses the checkpoint. Only validation predictions choose the score threshold: grid.05 through.99 in.01 steps, precision>=.80 and at least20matched boxes, maximum recall then precision then threshold. No eligible validation threshold blocks promotion. The final151-frame date is forwarded once after weights, metadata, selection, operating point and recipe receipts are frozen. The predictions cache is preserved; reporting failures should be repaired offline against that cache, without another final forward.

AP uses low-score candidates(.001), outputcap50, NMS IoU.5 and standard COCOeval maxDets1/10/100. Operating-point P/R uses the locked validation score threshold and one-to-one IoU>=.5 matching. Final gates are AP50>=.50, AP50:95>=.25, P>=.80 and R>=.50. These are detection metrics, not90%classification accuracy.

A passing numeric gate can be copied through `agrivision_ml.detection.export_detection_preview`; it does not establish healthy-carrot diagnosis, Henan performance, independent-farm validation, Cercospora differentiation or root-disease diagnosis. Parent agent owns API integration, pressure checks and any deployment decision. All source/experiment directories remain separate from active models.

## Independent stronger candidate B

The completed MobileNet trial stopped by patience at epoch9, best validation epoch4, AP50=.07559367 and AP50:95=.03276187. It had no validation threshold satisfying P>=.80 with20matched boxes, so its final date was not forwarded. The original trial and receipts remain unchanged.

B is an explicit validation-informed independent architecture/resolution experiment: `fasterrcnn_resnet50_fpn_v2`, full1280x960 input (min960/max1280), FrozenBatchNorm including v2heads, all43.20M parameters trainable, officialCOCO initialization. TRAIN-only batch1 and batch2 probes used6training frames, discarded all optimized weights, and selected batch2 from measured throughput and memory. Formal training restarts the seed and original COCO weights. The measured batch2 peak was4.743GB and steady.22675s/image, compared with2.592GB/.3435s for batch1. Batch2 uses no gradient accumulation.

B uses `train_optima_resnet_detector.py --stage lock/train/final`, its own artifact directory, and the same date split, AP50 epoch selection, precision/recall threshold rule and final numeric gates. Its recorded recipe is under recorded/resnet50-v2. A and B changes jointly affect backbone, pyramid resolution, proposal count and image resolution; any gain is not an isolated causal architecture estimate. The sole held-out date stays unseen until a selected candidate is ready for one final evaluation.
