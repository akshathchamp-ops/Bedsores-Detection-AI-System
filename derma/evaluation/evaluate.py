"""Evaluate the bedsore, open-wound and posture models on labelled images (2000+ recommended).

Wound task (bedsore classifier): folder layout (sub-folder name = label), any depth below it:
    data/
      not_pressure_sore/  *.jpg     <- negatives: folder name contains not/no_/normal/healthy/intact
      stage_1/ stage_2/ stage_3/ stage_4/ unstageable/ dti/   <- positives (stage parsed from name)
      surgical/ diabetic_foot_ulcer/ venous/ burn/ ...        <- other open wounds: hard negatives
  or a CSV with columns: path,label[,stage][,mask]  (label 1 = pressure injury, 0 = none)
  Optional --masks DIR holds binary wound masks named like the image (any extension) for outline IoU/Dice.

Wound-type task (Gemma, open wounds): sub-folders named by type, e.g. pressure_injury/ surgical/
  diabetic_foot_ulcer/ venous_leg_ulcer/ arterial_ulcer/ burn/ laceration/ abrasion/ skin_tear/ normal/

Posture task: sub-folders supine/ prone/ left/ right/ sitting/ of photos of a person in bed.

Examples
    derma-eval wound --data data/ --all-weights
    derma-eval wound --data data/ --masks masks/ --outline     # also scores Gemma outlines
    derma-eval wound-type --data wounds/
    derma-eval posture --data posture_data/

Writes reports/<task>_<timestamp>.json, .md and a per-image predictions .csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from derma.evaluation import metrics
from derma.patient.posture import LEFT, POSTURES, PRONE, RIGHT, SITTING, SUPINE, UNKNOWN, classify_posture
from derma.wounds.prompts import WOUND_TYPES
from derma.wounds.detect import is_negative_label

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
STAGES = ["Stage I", "Stage II", "Stage III", "Stage IV", "Unstageable", "DTI"]


def parse_stage(name: str) -> str | None:
    n = name.lower().replace("_", " ").replace("-", " ")
    if "unstag" in n:
        return "Unstageable"
    if "dti" in n or "deep tissue" in n:
        return "DTI"
    m = re.search(r"(?:stage|grade|category|cat|s)\s*(iv|iii|ii|i|[1-4])\b", n) or re.fullmatch(r"\s*(iv|iii|ii|i|[1-4])\s*", n)
    if not m:
        return None
    v = m.group(1)
    return "Stage " + {"1": "I", "2": "II", "3": "III", "4": "IV"}.get(v, v.upper())


TYPE_KEYS = [("pressure", "pressure injury"), ("bedsore", "pressure injury"), ("decubit", "pressure injury"),
             ("stage", "pressure injury"), ("dti", "pressure injury"), ("unstag", "pressure injury"),
             ("surg", "surgical wound"), ("incision", "surgical wound"), ("diabet", "diabetic foot ulcer"),
             ("dfu", "diabetic foot ulcer"), ("foot", "diabetic foot ulcer"), ("venous", "venous leg ulcer"),
             ("arterial", "arterial ulcer"), ("burn", "burn"), ("lacer", "laceration"),
             ("abras", "abrasion"), ("tear", "skin tear")]


def parse_wound_type(name: str) -> str | None:
    """Folder name -> wound type; 'none' for healthy skin; None if unrecognised."""
    n = name.lower()
    if is_negative_label(n):
        return "none"
    for key, label in TYPE_KEYS:
        if key in n:
            return label
    return "other open wound" if "wound" in n or "ulcer" in n else None


def parse_posture(name: str) -> str | None:
    n = name.lower()
    for key, label in (("supine", SUPINE), ("back", SUPINE), ("prone", PRONE), ("front", PRONE),
                       ("left", LEFT), ("right", RIGHT), ("sit", SITTING), ("fowler", SITTING)):
        if key in n:
            return label
    return None


def list_folder(root: Path):
    """Yield (image path, top-level folder name)."""
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() in IMAGE_EXT and p.is_file():
            rel = p.relative_to(root)
            if len(rel.parts) >= 2:
                yield p, rel.parts[0]


def wound_items(args) -> list[dict]:
    items = []
    if args.csv:
        with open(args.csv) as f:
            for row in csv.DictReader(f):
                items.append({"path": Path(row["path"]), "label": int(row["label"]),
                              "stage": parse_stage(row.get("stage") or "") if row.get("stage") else None,
                              "mask": Path(row["mask"]) if row.get("mask") else None})
    else:
        for p, folder in list_folder(Path(args.data)):
            wtype = parse_wound_type(folder)
            stage = parse_stage(folder)
            positive = stage is not None or wtype == "pressure injury"
            if wtype is None and stage is None:
                positive = not is_negative_label(folder)  # unknown folder name: assume bedsore
            items.append({"path": p, "label": int(positive), "stage": stage if positive else None,
                          "mask": None})
    if args.masks:
        masks = {m.stem: m for m in Path(args.masks).rglob("*") if m.suffix.lower() in IMAGE_EXT}
        for it in items:
            it["mask"] = it["mask"] or masks.get(it["path"].stem)
    return items


def fmt(v):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}" if isinstance(v, float) else str(v)


def eval_wound(args, items):
    from derma.wounds.detect import ALL_BINARY, ALL_STAGE, BINARY_WEIGHTS, STAGE_WEIGHTS, YoloEnsemble
    binary = YoloEnsemble(ALL_BINARY if args.all_weights else BINARY_WEIGHTS, tta=not args.no_tta)
    stager = YoloEnsemble(ALL_STAGE if args.all_weights else STAGE_WEIGHTS, tta=not args.no_tta)
    rows, ious, dices = [], [], []
    for k, it in enumerate(items, 1):
        img = cv2.imread(str(it["path"]))
        if img is None:
            print(f"skip unreadable {it['path']}")
            continue
        score = binary.positive_score(img)
        st_name, st_conf, _ = stager.top(img)
        row = {"path": str(it["path"]), "label": it["label"], "score": round(score, 4),
               "true_stage": it["stage"] or "", "pred_stage": parse_stage(st_name) or st_name,
               "stage_conf": round(st_conf, 4)}
        if args.outline and it["mask"] is not None:
            from derma.wounds.detect import gemma_outline, refine
            gt = cv2.imread(str(it["mask"]), cv2.IMREAD_GRAYSCALE)
            pred = np.zeros(img.shape[:2], np.uint8)
            try:
                res = gemma_outline(img, min_area=0)
                if res:
                    cv2.fillPoly(pred, [refine(img, res.poly).astype(np.int32)], 255)
            except (Exception, SystemExit) as e:
                print(f"outline failed for {it['path']}: {e}")
            gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            row["iou"], row["dice"] = metrics.iou(pred, gt), metrics.dice(pred, gt)
            ious.append(row["iou"]), dices.append(row["dice"])
        rows.append(row)
        if k % 50 == 0 or k == len(items):
            print(f"{k}/{len(items)} images")

    y = np.array([r["label"] for r in rows])
    s = np.array([r["score"] for r in rows])
    thr95 = metrics.threshold_for_sensitivity(y, s, 0.95)
    report = {
        "binary@0.5": metrics.binary_report(y, s, 0.5),
        "binary@sens95": metrics.binary_report(y, s, thr95),
        "auc_95ci": metrics.bootstrap_ci(metrics.roc_auc, y, s, n_boot=args.bootstrap),
        "sensitivity_95ci@0.5": metrics.bootstrap_ci(
            lambda a, b: metrics.binary_report(a, b, 0.5)["sensitivity"], y, s, n_boot=args.bootstrap),
        "specificity_95ci@0.5": metrics.bootstrap_ci(
            lambda a, b: metrics.binary_report(a, b, 0.5)["specificity"], y, s, n_boot=args.bootstrap),
    }
    staged = [r for r in rows if r["true_stage"]]
    if staged:
        labels = [l for l in STAGES if any(r["true_stage"] == l or r["pred_stage"] == l for r in staged)]
        report["stage"] = metrics.multiclass_report([r["true_stage"] for r in staged],
                                                    [r["pred_stage"] for r in staged], labels)
    if ious:
        report["outline"] = {"n": len(ious), "mean_iou": float(np.mean(ious)), "mean_dice": float(np.mean(dices)),
                             "iou_95ci": metrics.bootstrap_ci(np.mean, np.array(ious), n_boot=args.bootstrap)}
    return rows, report


def eval_wound_type(args):
    from derma.wounds.llm import ask_ollama as ask_local
    items = [(p, parse_wound_type(f)) for p, f in list_folder(Path(args.data))]
    items = [(p, t) for p, t in items if t][: args.limit or None]
    rows = []
    for k, (p, truth) in enumerate(items, 1):
        img = cv2.imread(str(p))
        if img is None:
            continue
        try:
            res = ask_local(img)
            pred = res.get("wound_type", "unknown") if res.get("present") else "none"
        except (Exception, SystemExit) as e:
            print(f"Gemma failed on {p}: {e}")
            pred = "error"
        rows.append({"path": str(p), "true": truth, "pred": pred})
        if k % 25 == 0 or k == len(items):
            print(f"{k}/{len(items)} images")
    labels = ["none"] + WOUND_TYPES
    rep = metrics.multiclass_report([r["true"] for r in rows], [r["pred"] for r in rows], labels)
    y = [int(r["true"] != "none") for r in rows]
    s = [int(r["pred"] not in ("none", "error", "unknown")) for r in rows]
    return rows, {"wound_type": rep, "any_wound@detect": metrics.binary_report(y, s, 0.5)}


def eval_posture(args):
    from derma.vision import PoseSegmenter
    model = PoseSegmenter(args.pose_model, video=False)
    rows = []
    items = [(p, parse_posture(f)) for p, f in list_folder(Path(args.data))]
    items = [(p, l) for p, l in items if l][: args.limit or None]
    for k, (p, label) in enumerate(items, 1):
        img = cv2.imread(str(p))
        if img is None:
            continue
        res = model(img)
        r = classify_posture(res.landmarks, img.shape[1] / img.shape[0])
        rows.append({"path": str(p), "true": label, "pred": r.label, "conf": round(r.confidence, 3)})
        if k % 50 == 0 or k == len(items):
            print(f"{k}/{len(items)} images")
    model.close()
    labels = list(POSTURES) + [UNKNOWN]
    rep = metrics.multiclass_report([r["true"] for r in rows], [r["pred"] for r in rows], labels)
    rep["no_pose_found"] = sum(r["pred"] == UNKNOWN for r in rows)
    return rows, {"posture": rep}


def write_markdown(path: Path, task: str, meta: dict, report: dict):
    L = [f"# {task.title()} evaluation", "", f"- Date: {meta['date']}", f"- Images: {meta['n_images']}",
         f"- Minimum required: {meta['min_images']} -> {'met' if meta['meets_min_images'] else 'NOT met'}",
         f"- Runtime: {meta['seconds']:.0f} s", ""]
    for key in ("binary@0.5", "binary@sens95"):
        if key in report:
            b = report[key]
            L += [f"## Presence {key}", "", "| metric | value |", "|---|---|"]
            L += [f"| {k} | {fmt(b[k])} |" for k in ("threshold", "n", "positives", "accuracy", "sensitivity",
                                                     "specificity", "ppv", "npv", "f1", "auc", "tp", "fp", "tn", "fn")]
            L.append("")
    if "auc_95ci" in report:
        L += [f"- AUC 95% CI: {fmt(report['auc_95ci'][0])} - {fmt(report['auc_95ci'][1])}",
              f"- Sensitivity 95% CI: {fmt(report['sensitivity_95ci@0.5'][0])} - {fmt(report['sensitivity_95ci@0.5'][1])}",
              f"- Specificity 95% CI: {fmt(report['specificity_95ci@0.5'][0])} - {fmt(report['specificity_95ci@0.5'][1])}", ""]
    for key in ("any_wound@detect",):
        if key in report:
            b = report[key]
            L += ["## Any wound detected", "", f"- sensitivity {fmt(b['sensitivity'])}, specificity "
                  f"{fmt(b['specificity'])}, accuracy {fmt(b['accuracy'])}", ""]
    for key in ("stage", "wound_type", "posture"):
        if key in report:
            m = report[key]
            L += [f"## {key.title()}", "", f"- Accuracy: {fmt(m['accuracy'])}  Macro recall: {fmt(m['macro_recall'])}"
                  f"  Quadratic kappa: {fmt(m['quadratic_kappa'])}", "", "| class | support | recall | precision |",
                  "|---|---|---|---|"]
            L += [f"| {c} | {v['support']} | {fmt(v['recall'])} | {fmt(v['precision'])} |" for c, v in m["per_class"].items()]
            L += ["", "Confusion (rows = truth, columns = prediction): " + ", ".join(m["labels"]), "", "```"]
            L += ["  ".join(f"{x:5d}" for x in row) for row in m["confusion"]]
            L += ["```", ""]
    if "outline" in report:
        o = report["outline"]
        L += ["## Outline", "", f"- n={o['n']} mean IoU {fmt(o['mean_iou'])}, mean Dice {fmt(o['mean_dice'])}", ""]
    L += ["Research prototype. These numbers describe this dataset only and are not clinical validation."]
    path.write_text("\n".join(L))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=["wound", "wound-type", "posture"])
    p.add_argument("--data", help="dataset folder")
    p.add_argument("--csv", help="wound CSV instead of folders")
    p.add_argument("--masks", help="folder of ground-truth wound masks")
    p.add_argument("--outline", action="store_true", help="also score Gemma outlines (needs Ollama, slow)")
    p.add_argument("--all-weights", action="store_true", help="ensemble all 3 YOLO models per task")
    p.add_argument("--no-tta", action="store_true", help="disable flip test-time augmentation")
    p.add_argument("--pose-model", default="pose_full")
    p.add_argument("--min-images", type=int, default=2000)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--out", default="reports")
    args = p.parse_args()
    if not (args.data or args.csv):
        p.error("give --data or --csv")

    t0 = time.time()
    if args.task == "wound":
        items = wound_items(args)[: args.limit or None]
        if not items:
            sys.exit("No labelled images found. See the folder layout in --help.")
        print(f"{len(items)} images ({sum(i['label'] for i in items)} positive)")
        rows, report = eval_wound(args, items)
    elif args.task == "wound-type":
        rows, report = eval_wound_type(args)
    else:
        rows, report = eval_posture(args)

    n = len(rows)
    meta = {"task": args.task, "date": datetime.now().isoformat(timespec="seconds"), "n_images": n,
            "min_images": args.min_images, "meets_min_images": n >= args.min_images, "seconds": time.time() - t0}
    if n < args.min_images:
        print(f"WARNING: only {n} images evaluated; the target is at least {args.min_images}.")
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    stem = out / f"{args.task}_{datetime.now():%Y%m%d_%H%M%S}"
    stem.with_suffix(".json").write_text(json.dumps({"meta": meta, "report": report}, indent=2, default=float))
    with stem.with_suffix(".csv").open("w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)
    write_markdown(stem.with_suffix(".md"), args.task, meta, report)
    print(stem.with_suffix(".md").read_text())


if __name__ == "__main__":
    main()
