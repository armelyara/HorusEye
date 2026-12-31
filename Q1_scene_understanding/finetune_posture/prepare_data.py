"""
HorusEye posture fine-tune - data preparation.

Builds single-person posture crops from posture_dataset_unified.json across
clean/fog/smoke/THERMAL, so a VLM is trained to read posture THROUGH the veil AND
through thermal (the drone's real imagery).

Key choices:
- EXPANDED crop around the GT bbox (PAD margin) -> keeps the person's context.
  (RQ3 found tight-crop > full on CLEAN, but the 7B measurement showed the opposite
  under THERMAL: tight crop 54% << full 74%, because a tight thermal crop is an
  unreadable heat blob. An expanded crop keeps one unambiguous person AND context.)
- All 4 conditions (clean/fog/smoke/thermal) -> 220 scenes x 4 = 880 examples.
- Split by SCENE (not by crop) and STRATIFIED by posture, so val scenes are
  unseen and every posture is represented in val -> honest generalization.

Thermal images: the rq3_original_50 source already has thermal_0.5 in the
benchmark; the lying_candidates source only had clean/fog/smoke, so we generate
its thermal here with the SAME DegradationPipeline.add_thermal used for the
benchmark (verbatim, no reinvention).

Outputs (under finetune_posture/):
  crops/train/*.png, crops/val/*.png
  train.jsonl, val.jsonl   (records: {image, posture, condition, source})

Run locally (no GPU needed), then upload crops+manifests as a Kaggle dataset.
"""

import os
import sys
import json
import random
from collections import Counter, defaultdict

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))   # Horus_dev
UNIFIED = os.path.join(ROOT, "outputs/posture_dataset/posture_dataset_unified.json")
POSTURE_DEG = os.path.join(ROOT, "outputs/posture_dataset/posture_degraded")
CROPS = os.path.join(HERE, "crops")
VAL_FRACTION = 0.2
SEED = 42
CONDITIONS = ["clean", "fog", "smoke", "thermal"]
PAD = 0.15  # expanded-crop margin: each side grows by PAD * bbox size


def ensure_thermal_for_candidates():
    """Generate posture_degraded/thermal/ for the lying_candidates source, from its
    clean images, using the benchmark's own add_thermal (severity 0.5)."""
    src = os.path.join(POSTURE_DEG, "clean")
    dst = os.path.join(POSTURE_DEG, "thermal")
    if not os.path.isdir(src):
        print(f"(no {src}; skipping thermal generation)")
        return
    os.makedirs(dst, exist_ok=True)
    try:
        import cv2
        sys.path.insert(0, os.path.join(ROOT, "RQ1_visual_grouding"))
        from degradation_pipeline import DegradationPipeline
    except Exception as e:
        print(f"!! cannot import DegradationPipeline/cv2 ({e}). Generate thermal manually.")
        return
    deg = DegradationPipeline(severity=0.5)
    made = 0
    for fn in sorted(os.listdir(src)):
        out = os.path.join(dst, fn)
        if os.path.exists(out):
            continue
        img = cv2.imread(os.path.join(src, fn))
        if img is None:
            continue
        cv2.imwrite(out, deg.add_thermal(img))
        made += 1
    print(f"thermal generated for lying_candidates: {made} (dir: {dst})")


def img_path(sample, cond):
    """Route a sample+condition to its degraded image on disk."""
    if sample["source"] == "rq3_original_50":
        sub = {"clean": "clean", "fog": "fog_0.5", "smoke": "smoke_0.5",
               "thermal": "thermal_0.5"}[cond]
        return os.path.join(ROOT, "refcoco_degraded_benchmark/images", sub, sample["file_name"])
    return os.path.join(POSTURE_DEG, cond, sample["file_name"])


def expanded_box(x, y, w, h, W, H):
    """Grow [x,y,w,h] by PAD on each side, clamped to the image."""
    cx, cy = x + w / 2.0, y + h / 2.0
    w2, h2 = w * (1 + 2 * PAD), h * (1 + 2 * PAD)
    left = max(0, int(cx - w2 / 2)); top = max(0, int(cy - h2 / 2))
    right = min(W, int(cx + w2 / 2)); bottom = min(H, int(cy + h2 / 2))
    return left, top, right, bottom


def stem(file_name):
    return os.path.splitext(file_name)[0]


def main():
    random.seed(SEED)
    ensure_thermal_for_candidates()
    samples = json.load(open(UNIFIED))["samples"]

    # --- MD5 dedup on the CLEAN source image: drop exact-duplicate photos so the same
    #     image can never land in both train and val (file_name aliases exist, e.g.
    #     000021 == COCO_train2014_000000577583). ---
    import hashlib
    seen_md5, deduped, dropped = {}, [], []
    for s in samples:
        try:
            h = hashlib.md5(open(img_path(s, "clean"), "rb").read()).hexdigest()
        except OSError:
            h = None  # unreadable -> keep (never silently drop on a missing file)
        if h is not None and h in seen_md5:
            dropped.append((s["file_name"], seen_md5[h])); continue
        if h is not None:
            seen_md5[h] = s["file_name"]
        deduped.append(s)
    if dropped:
        print("MD5 dedup: dropped %d duplicate scene(s): %s"
              % (len(dropped), ", ".join("%s==%s" % (a, b) for a, b in dropped)))
    samples = deduped

    # --- stratified scene split: group scenes by posture, split each 80/20 ---
    by_posture = defaultdict(list)
    for s in samples:
        by_posture[s["posture"]].append(s)
    val_scenes = set()
    for posture, group in by_posture.items():
        random.shuffle(group)
        n_val = max(1, round(len(group) * VAL_FRACTION))
        for s in group[:n_val]:
            val_scenes.add(s["file_name"])

    for split in ("train", "val"):
        os.makedirs(os.path.join(CROPS, split), exist_ok=True)
    records = {"train": [], "val": []}
    missing = 0

    for s in samples:
        split = "val" if s["file_name"] in val_scenes else "train"
        posture = s["posture"].lower()
        x, y, w, h = s["bbox"]
        for cond in CONDITIONS:
            p = img_path(s, cond)
            if not os.path.exists(p):
                missing += 1
                continue
            img = Image.open(p).convert("RGB")
            W, H = img.size
            left, top, right, bottom = expanded_box(x, y, w, h, W, H)
            if right <= left or bottom <= top:
                continue
            crop = img.crop((left, top, right, bottom))
            name = f"{stem(s['file_name'])}_{cond}.png"
            rel = os.path.join("crops", split, name)
            crop.save(os.path.join(HERE, rel))
            records[split].append({"image": rel, "posture": posture,
                                    "condition": cond, "source": s["source"]})

    for split in ("train", "val"):
        with open(os.path.join(HERE, f"{split}.jsonl"), "w") as f:
            for r in records[split]:
                f.write(json.dumps(r) + "\n")

    print(f"missing images: {missing}")
    for split in ("train", "val"):
        recs = records[split]
        dist = Counter(r["posture"] for r in recs)
        by_cond = Counter(r["condition"] for r in recs)
        print(f"{split}: {len(recs)} crops | postures {dict(dist)} | conds {dict(by_cond)}")
    print(f"val scenes held out: {len(val_scenes)} / {len(samples)}")
    print(f"crops in: {CROPS}")
    print("manifests: train.jsonl, val.jsonl")


if __name__ == "__main__":
    main()
