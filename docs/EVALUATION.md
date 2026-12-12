# Evaluation

`derma-eval` scores the models on your labelled images and writes `reports/<task>_<time>.md`, `.json` and a per-image `.csv` for reviewing failures. It warns when fewer than `--min-images` (default 2000) images were scored.

## Tasks

### `wound`: bedsore classifier (YOLO)

```
data/
  not_pressure_sore/   healthy skin (folder name contains not / no_ / normal / healthy / intact)
  stage_1/ stage_2/ stage_3/ stage_4/ unstageable/ dti/
  surgical/ burn/ diabetic_foot_ulcer/ ...   other wounds, scored as "not a bedsore" (hard negatives)
```

```bash
derma-eval wound --data data/ --all-weights          # all 3 binary + 3 stage models, flip TTA
derma-eval wound --data data/ --masks masks/ --outline  # also Gemma outline IoU / Dice
derma-eval wound --csv labels.csv                     # columns: path,label[,stage][,mask]
```

Reports: sensitivity, specificity, PPV, NPV, F1, AUC with bootstrap 95% CIs, at the 0.5 threshold and at the threshold that keeps 95% sensitivity (a screening operating point). Also stage accuracy, per-stage recall and precision, quadratic-weighted kappa and the confusion matrix.

### `wound-type`: open-wound typing (Gemma)

```
wounds/
  pressure_injury/ surgical/ diabetic_foot_ulcer/ venous_leg_ulcer/ arterial_ulcer/
  burn/ laceration/ abrasion/ skin_tear/ normal/
```

```bash
derma-eval wound-type --data wounds/
```

Reports per-type recall and precision, the confusion matrix, and "any wound" sensitivity and specificity. Needs Ollama running.

### `posture`

```
posture_data/
  supine/ prone/ left/ right/ sitting/
```

```bash
derma-eval posture --data posture_data/
```

Use photos taken from the same overhead angle as the bedside rig.

## Good practice

- Keep test images out of any training data, and patients' images on one side of the split.
- Report results per skin tone (for example Fitzpatrick I–II, III–IV, V–VI), per camera and per lighting condition.
- Read the per-image CSV: look at the false negatives first.
- These numbers describe your dataset only. They are not clinical validation.
