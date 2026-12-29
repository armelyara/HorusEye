"""
HorusEye posture fine-tune - data preparation.

Builds single-person posture crops from posture_dataset_unified.json across
clean/fog/smoke, so a VLM is trained to read posture THROUGH the veil.

Key choices:
- Crop each person by GT bbox (cropped > full, per RQ3) -> 1 image = 1 label.
- All 3 conditions (clean/fog/smoke) -> 220 scenes x 3 = 660 examples.
- Split by SCENE (not by crop) and STRATIFIED by posture, so val scenes are
  unseen and every posture is represented in val -> honest generalization.

Outputs (under finetune_posture/):
  crops/train/*.png, crops/val/*.png
  train.jsonl, val.jsonl   (records: {image, posture, condition, source})

Run from anywhere; paths are resolved relative to the repo root.
"""

import os
import json
import random
from collections import Counter, defaultdict

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))   # Horus_dev
UNIFIED = os.path.join(ROOT, "outputs/posture_dataset/posture_dataset_unified.json")
CROPS = os.path.join(HERE, "crops")
VAL_FRACTION = 0.2
SEED = 42
CONDITIONS = ["clean", "fog", "smoke"]


def img_path(sample, cond):
    """Route a sample+condition to its degraded image on disk."""
    if sample["source"] == "rq3_original_50":
        sub = {"clean": "clean", "fog": "fog_0.5", "smoke": "smoke_0.5"}[cond]
        return os.path.join(ROOT, "refcoco_degraded_benchmark/images", sub, sample["file_name"])
    return os.path.join(ROOT, "outputs/posture_dataset/posture_degraded", cond, sample["file_name"])


def stem(file_name):
    return os.path.splitext(file_name)[0]


def main():
    random.seed(SEED)
    samples = json.load(open(UNIFIED))["samples"]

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

    # --- make crops + manifests ---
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
            left, top = max(0, int(x)), max(0, int(y))
            right, bottom = min(W, int(x + w)), min(H, int(y + h))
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

    # --- report ---
    print(f"missing images: {missing}")
    for split in ("train", "val"):
        recs = records[split]
        dist = Counter(r["posture"] for r in recs)
        scenes = len({r["image"].split("_")[0] for r in recs})
        print(f"{split}: {len(recs)} crops | postures {dict(dist)}")
    print(f"val scenes held out: {len(val_scenes)} / {len(samples)}")
    print(f"crops in: {CROPS}")
    print("manifests: train.jsonl, val.jsonl")


if __name__ == "__main__":
    main()
