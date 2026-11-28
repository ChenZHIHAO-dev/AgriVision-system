# Carrot leaf disease sources

This directory is separate from crop-species data and the species frozen final cohorts. No species photograph is relabelled as a healthy or diseased carrot leaf.

## OPTIMA: selected training and date-held-out detection source

- Original creators: Pieter M. Blok, Gerrit Polder, Joseph Peller and Tim van Daalen, Wageningen University & Research.
- Official dataset: https://research.wur.nl/en/datasets/optima-rgb-colour-images-and-multispectral-images-including-label/
- Concept DOI: https://doi.org/10.5281/zenodo.6778646 ; pinned record: https://zenodo.org/records/8339572 . The concept API currently resolves to this record.
- License: CC BY 4.0, as recorded in the official Zenodo JSON preserved under `sources/audit/optima-6778646.json`.
- Actual original RGB data: 639 PNG frames, 2475 author-provided YOLO disease boxes. `classes.txt` contains only `alternaria`. It maps to `carrot_alternaria_leaf_blight`, a foreground detector label; background index0 is not a healthy diagnosis.
- Acquisition: French carrot fields, 2 September2021 (151frames/378boxes), 24September2021 (197/577), 4November2021 (291/1520). These are three acquisition-date groups from one provider, not639 independent plants or2475 independent lesions.
- Fixed split before training: November4 train; September24 validation; September2 final test. The author's existing train/val/test folders interleave adjacent frames and are preserved only as provenance, not reused as our split.
- 503 extra annotated visualization JPG copies are not additional photographs and are excluded. Multispectral bands and other crops are excluded.
- Retrieval: selected original ZIP members through exact HTTP206 Content-Range; every member is checked against the official ZIP directory CRC32 and byte count and given a local SHA256. The complete5.4GB archive was not downloaded and its declared MD5 is not claimed verified.
- Author boxes identify disease symptoms. Unlabelled regions are detector background under the author's annotation protocol, never relabelled as a healthy leaf class.
- Representative visual audit: real field foliage, industrial-camera colour cast, variable brightness and repeated consecutive viewpoints; original lesion boxes overlay the photos. This is a stronger source match for field symptom localization than harvested-root classification, but does not establish phone-close-up or Henan performance.
- Related primary paper: https://doi.org/10.1002/rob.22510 explicitly reports severe field-domain performance drops. Its results are not reused as our experiment results.

## PlantSeg: source audit only, not training or final gate data

- Primary repository https://github.com/tqwei05/PlantSeg ; article https://doi.org/10.1038/s41597-025-06513-4 ; pinned data https://zenodo.org/records/17719108 .
- Current data record license is CC BY-NC4.0. The105 carrot metadata entries all say CC-BY-NC:45 Alternaria leaf blight,18 Cercospora leaf blight and42 cavity spot.
- The source is web collected and metadata includes original remote image URLs. The aggregate declaration does not independently verify each original image holder's rights. Only metadata has been downloaded at this stage; these photos remain excluded from model training, validation, final gates and downloadable app assets.
- Cavity spot is a root symptom. It must not become a carrot leaf disease or a healthy-leaf counterexample. The18 Cercospora images do not by themselves meet20-per-class independent test support.

## Carrot Cure: paper available, reusable original data not located

- Primary paper https://arxiv.org/abs/2304.03511 . The downloaded author PDF is preserved in `sources/audit/carrot-cure.pdf`.
- It describes Bangladesh and web collection, rotations/shear/shift augmentation and cavity spot, leaf blight and fresh/healthy categories. Organ/category descriptions and totals differ within the paper; augmented counts are not independent plants.
- No original public dataset download with a reusable image license was located in the paper or primary-source search. No images or claimed99.8% accuracy are imported.

## Rejected category shortcuts

- Roboflow `plant-disease-detection-leaf-blight/carrot-leaves-6xkrk` has2427 images but only a `carrot leaf` detection class. It supplies neither a disease diagnosis nor verified healthy labels.
- Carrot crop/weed segmentation, species seedlings and fresh/rotten harvested-root collections do not provide leaf disease/healthy labels.
- Existing species779, root82, greenhouse ROI801 and unsupported400 cohorts remain untouched and are not disease cohorts.

## Experiment boundary

The independent experiment in `scripts/carrot_disease` uses a legitimate one-foreground-class object detector, not a one-class disease softmax. Validation chooses an epoch by AP50 and a score threshold by precision/recall. Final disease localization metrics are COCO AP and IoU=.5 precision/recall, not classification accuracy. If fixed final gates fail, the weights remain experimental. No detections means insufficient localized evidence, not healthy. No Cercospora, cavity-spot, root-disease or healthy-carrot model is implied.

## Additional excluded root-only classification source

Roboflow primary project https://universe.roboflow.com/carrot-with-disease/carrot-with-disease lists71original images and only `pre_rotten_carrots` / `rotten_carrots` classes underCC BY4.0. These are root-quality categories, not leaf-blight, verified healthy-leaf or pathogen labels. No images from this project were downloaded or used in the leaf-disease experiment.
