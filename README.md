# XM-ViT: Explainable Multi-Task Palm Soft-Biometric Pipeline

This project follows the supplied workflow:

**RGB palm image → preprocessing → palm ROI → 16×16 ViT patches → positional encoding → transformer encoder → shared representation → gender/age/ethnicity heads → confidence outputs → saliency explanation.**

## Important dataset limitation

The supplied images are usable as **raw acquisition samples**, but they are not yet a trainable demographic dataset because:

1. The true gender, age, age-group, and ethnicity labels were not supplied.
2. The current filenames appear to represent only a very small number of subjects.
3. A research-grade model needs many consenting subjects and subject-disjoint train/validation/test splits.
4. Demographic labels must come from participant-provided ground truth, not visual guessing.
5. Ethnicity prediction is especially sensitive and must be handled with informed consent, transparent class definitions, fairness evaluation, and institutional approval where applicable.

The generated `data/metadata.csv` therefore leaves demographic labels blank. Fill them using verified participant records.

## Label format

`gender`, `age_group`, and `ethnicity` must be integer class IDs.

Example:

```csv
image_name,subject_id,hand,camera,gender,age,age_group,ethnicity
sample.jpg,S001,left,front,1,24,0,2
```

Default class maps are in `config/config.yaml`.

## Setup on macOS

```bash
cd XM_ViT_Palm_Project
python3 -m venv venv
source venv/bin/activate
python3 -m pip install --upgrade pip
pip install -r requirements.txt
```

## Step 1 — Inspect and label metadata

Open:

```text
data/metadata.csv
```

Fill every blank demographic field with verified labels.

## Step 2 — Preprocess all images

```bash
python3 preprocess_dataset.py
```

This performs hand detection, alignment, ROI extraction, CLAHE enhancement, denoising, resizing to 224×224, and image-quality scoring.

## Step 3 — Create subject-disjoint splits

```bash
python3 prepare_splits.py
```

The script prevents photographs of the same subject from appearing in multiple splits.

## Step 4 — Train XM-ViT

```bash
python3 train.py
```

Best checkpoint:

```text
outputs/checkpoints/best.pt
```

## Step 5 — Evaluate

```bash
python3 evaluate.py --checkpoint outputs/checkpoints/best.pt
```

## Step 6 — Predict one image

```bash
python3 -m inference.predict   --image "data/raw/left_hand_front_cam_1(2).jpg"   --checkpoint outputs/checkpoints/best.pt
```

## Step 7 — Generate an explainability map

```bash
python3 -m xai.saliency   --image "data/raw/left_hand_front_cam_1(2).jpg"   --checkpoint outputs/checkpoints/best.pt   --task gender
```

## Recommended minimum data design

For a credible experiment, collect a substantially larger cohort with balanced classes, multiple sessions, both hands, varied devices and illumination, and participant-level splits. Report per-task macro-F1, balanced accuracy, confusion matrices, calibration, subgroup performance, and age MAE. Do not report training-set accuracy as model performance.

## Key files

- `datasets/preprocessing.py` — detection, alignment, ROI, enhancement
- `datasets/palm_dataset.py` — multi-task dataset loader
- `models/xmvit.py` — ViT backbone and four task heads
- `losses/multitask_loss.py` — uncertainty-weighted multi-task objective
- `training/trainer.py` — AMP training, clipping, checkpointing, early stopping
- `inference/predict.py` — confidence-scored predictions
- `xai/saliency.py` — gradient saliency heatmap
