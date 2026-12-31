# ============================================================
# DEPRECATED (2026-12-31): do NOT reuse as-is.
# Superseded by the Phase-1 bench (bench_phase1_lwir.py, to come).
# This file defaults to QUICK=True/N=10, uses device_map="auto"
# (4-bit CPU-offload risk), and runs on SYNTHETIC thermal (MAGMA),
# not real LWIR. Kept for reference only.
# ============================================================
"""
Baseline measurement of Qwen2.5-VL-7B UNDER THERMAL on the three victim bricks.

Goal: see which bricks break under thermal on the SHIP model (7B), before any
fine-tuning. The research measured these on Qwen2-VL-2B; the 7B is a different
family (Qwen2.5-VL) with a DIFFERENT box convention. Two things are handled here
that the 2B code did NOT need:
  - 7B boxes are ABSOLUTE PIXELS in the model's RESIZED input frame (not 0-1000,
    not the original image frame). We resize the image ourselves to the model's
    smart_resize frame, parse the box there, then RESCALE back to the original
    image frame before comparing to the ground-truth boxes.
  - bbox_2d / JSON output format.
Everything else (IoU, feedback text, crop, posture parsing) is reused verbatim.

Bricks: grounding (R1 IoU + detect), feedback (3-round gain), posture (full vs crop).
Conditions: clean (reference) vs thermal_0.5.
Run on Kaggle (T4, 4-bit). Keep QUICK=True first and READ THE DEBUG BLOCK to
confirm the predicted boxes line up with GT before trusting any number.
"""

# ---------------- Install (Kaggle) ----------------
import subprocess, sys
def _pip(*a): subprocess.run([sys.executable, "-m", "pip", "install", "-q", *a], check=False)
_pip("transformers", "accelerate", "bitsandbytes", "qwen-vl-utils", "pillow")

import os, re, json, math, torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info

# ---------------- CONFIG (adjust paths to your Kaggle dataset) ----------------
MODEL_ID    = "Qwen/Qwen2.5-VL-7B-Instruct"
DATA        = "/kaggle/input/refcoco-degraded/refcoco_degraded_benchmark"  # <-- upload this folder
ANNOT_CANDIDATES = [
    f"{DATA}/rq3_health_annotations.json",
    "/kaggle/input/refcoco-degraded/rq3_health_annotations.json",
    f"{DATA}/../rq3_health_annotations.json",
]
CONDITIONS  = ["clean", "thermal_0.5"]
NUM_ROUNDS  = 3
QUICK       = True          # True -> N=10 (fast format check). False -> full run.
N_GROUND    = 10 if QUICK else 150
N_POSTURE   = 10 if QUICK else 50
DEBUG_N     = 5             # per condition: print raw response / parsed box / GT / IoU

# 2B research reference (printed at the end for comparison)
REF_2B = {
    "grounding_iou": {"clean": 0.51, "thermal_0.5": 0.26},
    "feedback":      "thermal -5% (no gain) vs Gemini +47%",
    "posture_full":  {"clean": 94, "thermal_0.5": 94},
    "posture_crop":  {"clean": 98, "thermal_0.5": 68},
}

# ---------------- Load Qwen2.5-VL-7B (4-bit) ----------------
print(f"Loading {MODEL_ID} (4-bit)...")
_quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                            bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map="auto", quantization_config=_quant)
processor = AutoProcessor.from_pretrained(MODEL_ID)
model.eval()
print("Model loaded.")

# smart_resize params read from the processor (fallback to Qwen defaults)
_ip     = processor.image_processor
_PATCH  = getattr(_ip, "patch_size", 14)
_MERGE  = getattr(_ip, "merge_size", 2)
_FACTOR = _PATCH * _MERGE                       # 28
_MINP   = getattr(_ip, "min_pixels", 256 * 28 * 28)
_MAXP   = getattr(_ip, "max_pixels", 1280 * 28 * 28)

def smart_resize(h, w, factor=_FACTOR, min_pixels=_MINP, max_pixels=_MAXP):
    """Qwen smart_resize: nearest multiple of `factor`, within [min,max] pixels."""
    h_bar = max(factor, round(h / factor) * factor)
    w_bar = max(factor, round(w / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        h_bar = math.floor(h / beta / factor) * factor
        w_bar = math.floor(w / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        h_bar = math.ceil(h * beta / factor) * factor
        w_bar = math.ceil(w * beta / factor) * factor
    return h_bar, w_bar

def resize_for_model(image):
    """Return (resized_image, sx, sy) where sx,sy map model-frame -> original frame."""
    w, h = image.size
    rh, rw = smart_resize(h, w)
    return image.resize((rw, rh)), (w / rw), (h / rh)

# ---------------- Verbatim helpers (from RQ2/RQ3 research scripts) ----------------
def calculate_iou(bbox1, bbox2):
    """IoU between two [x, y, w, h] bboxes. (verbatim from RQ2)"""
    if not bbox1 or not bbox2:
        return 0.0
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2
    x1_max, y1_max = x1 + w1, y1 + h1
    x2_max, y2_max = x2 + w2, y2 + h2
    ix_min = max(x1, x2); iy_min = max(y1, y2)
    ix_max = min(x1_max, x2_max); iy_max = min(y1_max, y2_max)
    if ix_max <= ix_min or iy_max <= iy_min:
        return 0.0
    inter = (ix_max - ix_min) * (iy_max - iy_min)
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0.0

def generate_feedback(pred_bbox, gt_bbox, img_width, img_height):
    """Language feedback comparing pred to GT. (verbatim from RQ2)"""
    if not pred_bbox:
        return ("I couldn't detect the bounding box. Please look more carefully at the "
                "image and provide coordinates.")
    px, py, pw, ph = pred_bbox
    gx, gy, gw, gh = gt_bbox
    pred_cx, pred_cy = px + pw/2, py + ph/2
    gt_cx, gt_cy = gx + gw/2, gy + gh/2
    parts = []
    x_diff = gt_cx - pred_cx; t = img_width * 0.05
    if x_diff > t:    parts.append("The box should be more to the RIGHT")
    elif x_diff < -t: parts.append("The box should be more to the LEFT")
    y_diff = gt_cy - pred_cy; t = img_height * 0.05
    if y_diff > t:    parts.append("The box should be more DOWN")
    elif y_diff < -t: parts.append("The box should be more UP")
    area_ratio = (pw*ph) / (gw*gh) if gw*gh > 0 else 1
    if area_ratio < 0.7:   parts.append("The box should be LARGER")
    elif area_ratio > 1.4: parts.append("The box should be SMALLER")
    if not parts: parts.append("The box is close but can be more precise")
    return ". ".join(parts) + ". Please provide a corrected bounding box."

def crop_image(image, bbox):
    """Crop to [x, y, w, h]. (verbatim from RQ3)"""
    if bbox is None:
        return image
    x, y, w, h = [int(v) for v in bbox]
    img_w, img_h = image.size
    x = max(0, min(x, img_w - 1)); y = max(0, min(y, img_h - 1))
    w = min(w, img_w - x); h = min(h, img_h - y)
    if w <= 0 or h <= 0:
        return image
    return image.crop((x, y, x + w, y + h))

def parse_posture(text):
    """Parse posture from response. (verbatim from RQ3)"""
    text = text.upper().strip()
    if "LYING" in text or "LIE" in text or "DOWN" in text or "HORIZONTAL" in text:
        return "LYING"
    elif "SITTING" in text or "SIT" in text or "SEATED" in text:
        return "SITTING"
    elif "STANDING" in text or "STAND" in text or "UPRIGHT" in text:
        return "STANDING"
    else:
        return "UNCLEAR"

# ---------------- 7B generation + box parsing ----------------
def gen(messages, max_new_tokens=128):
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ii, vi = process_vision_info(messages)
    inputs = processor(text=[text], images=ii, videos=vi, padding=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
    return processor.batch_decode(trimmed, skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)[0].strip()

def parse_bbox_model_frame(response):
    """Parse a box from a 2.5-VL response, IN THE MODEL (resized) FRAME. Returns
    [x1, y1, x2, y2] or None. Rescaling to the original frame is done by caller."""
    m = re.search(r'"bbox_2d"\s*:\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)', response)
    if not m:
        m = re.search(r'\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]', response)
    if not m:
        m = re.search(r'\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)\s*,\s*\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)', response)
    if not m:
        return None
    x1, y1, x2, y2 = map(float, m.groups())
    if x2 < x1: x1, x2 = x2, x1
    if y2 < y1: y1, y2 = y2, y1
    return [x1, y1, x2, y2]

GROUND_PROMPT = ("Locate '{expr}' in the image. Output ONLY its bounding box as JSON "
                 "in absolute pixel coordinates: {{\"bbox_2d\": [x1, y1, x2, y2]}}.")

def ground_box(resized_img, sx, sy, expression, history=None):
    """Predict one box; return (bbox_xywh_original_frame, raw_response)."""
    base = GROUND_PROMPT.format(expr=expression)
    if history is None:
        messages = [{"role": "user", "content": [
            {"type": "image", "image": resized_img}, {"type": "text", "text": base}]}]
    else:
        messages = history
    resp = gen(messages, max_new_tokens=128)
    m = parse_bbox_model_frame(resp)
    if m is None:
        return None, resp
    x1, y1, x2, y2 = m
    # RESCALE model (resized) frame -> original image frame
    box = [x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy]
    return box, resp

def predict_with_feedback_7b(image_path, expression, gt_bbox, num_rounds=3,
                             iou_threshold=0.5, dbg=False):
    """3-round feedback loop (structure from RQ2). Boxes rescaled to original frame."""
    image = Image.open(image_path).convert('RGB')
    img_w, img_h = image.size
    rimg, sx, sy = resize_for_model(image)
    rounds = []; current = None; last_response = ""; base = GROUND_PROMPT.format(expr=expression)
    for r in range(num_rounds):
        if r == 0:
            history = None
        else:
            fb = generate_feedback(current, gt_bbox, img_w, img_h)
            history = [
                {"role": "user", "content": [
                    {"type": "image", "image": rimg}, {"type": "text", "text": base}]},
                {"role": "assistant", "content": [{"type": "text", "text": last_response}]},
                {"role": "user", "content": [{"type": "text", "text": fb}]},
            ]
        current, resp = ground_box(rimg, sx, sy, expression, history)
        last_response = resp
        iou = calculate_iou(current, gt_bbox) if current else 0.0
        rounds.append({"round": r + 1, "bbox": current, "iou": float(iou)})
        if dbg and r == 0:
            print(f"    [dbg] resp={resp[:90]!r}")
            print(f"    [dbg] pred(orig)={None if not current else [round(v,1) for v in current]} "
                  f"GT={[round(v,1) for v in gt_bbox]} img={img_w}x{img_h} "
                  f"model={rimg.size[0]}x{rimg.size[1]} IoU={iou:.3f}")
        if r == 0 and iou >= iou_threshold:
            return {"rounds": rounds, "skipped": True}
    return {"rounds": rounds, "skipped": False}

def ask_posture_7b(image, method="full"):
    if method == "full":
        prompt = ("Question: What is the posture of the person in this image? "
                  "Answer with one word: STANDING, SITTING, or LYING. Answer:")
    else:
        prompt = ("Question: What is this person's posture? "
                  "Answer with one word: STANDING, SITTING, or LYING. Answer:")
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    return parse_posture(gen(messages, max_new_tokens=24))   # 24: 7B is more verbose than 2B

# ---------------- Data loaders ----------------
def load_ground_samples(n):
    with open(os.path.join(DATA, "results", "rq1_with_bboxes.json")) as f:
        samples = json.load(f)["samples"]
    for s in samples:
        s["bbox"] = s.get("gt_bbox", s.get("bbox"))
    return samples[:n]

def load_posture_samples(n):
    path = next((p for p in ANNOT_CANDIDATES if os.path.exists(p)), None)
    if path is None:
        print("!! posture annotations not found; skipping posture. Looked in:", ANNOT_CANDIDATES)
        return []
    with open(path) as f:
        samples = json.load(f)["samples"]
    valid = [s for s in samples if s.get("posture") and s["posture"].strip() != ""]
    return valid[:n]

# ---------------- Measurements ----------------
def measure_grounding_feedback():
    samples = load_ground_samples(N_GROUND)
    print(f"\n=== GROUNDING + FEEDBACK  (n={len(samples)}, 7B) ===")
    out = {}
    for cond in CONDITIONS:
        cond_dir = os.path.join(DATA, "images", cond)
        if not os.path.isdir(cond_dir):
            print(f"!! [{cond}] image dir NOT found: {cond_dir} -- check DATA path.")
            continue
        ious_r1, detected, finals, gains_from, nproc = [], 0, [], [], 0
        for i, s in enumerate(samples):
            ip = os.path.join(cond_dir, s["filename"])
            if not os.path.exists(ip):
                continue
            try:
                res = predict_with_feedback_7b(ip, s["expression"], s["bbox"],
                                               NUM_ROUNDS, dbg=(i < DEBUG_N))
            except Exception as e:
                print("  err:", e); continue
            nproc += 1
            r1 = res["rounds"][0]
            ious_r1.append(r1["iou"])
            if r1["bbox"] is not None:
                detected += 1
            if not res["skipped"] and len(res["rounds"]) > 1:
                gains_from.append(r1["iou"]); finals.append(res["rounds"][-1]["iou"])
        if nproc == 0:
            print(f"!! [{cond}] 0 images processed (filenames not found in {cond_dir}). "
                  f"NOT a model result -- fix the data path.")
            continue
        n = len(ious_r1)
        mean_r1 = sum(ious_r1)/n
        acc50   = sum(1 for v in ious_r1 if v >= 0.5)/n
        detect  = detected/n
        fb_b = (sum(gains_from)/len(gains_from)) if gains_from else 0.0
        fb_a = (sum(finals)/len(finals)) if finals else 0.0
        pct  = (100*(fb_a-fb_b)/fb_b) if fb_b > 0 else 0.0
        out[cond] = dict(mean_r1=mean_r1, acc50=acc50, detect=detect, fb_b=fb_b, fb_a=fb_a,
                         n_fb=len(finals), pct=pct)
        print(f"[{cond:11}] grounding IoU(R1)={mean_r1:.3f}  acc@0.5={acc50:.2f}  detect={detect:.2f}  "
              f"| feedback {fb_b:.3f}->{fb_a:.3f} ({pct:+.0f}%, n={len(finals)})")
        if detect < 0.5:
            print("   !! LOW detect: the 7B isn't emitting a parseable box. Read the [dbg] lines above.")
        elif detect >= 0.5 and mean_r1 < 0.15:
            print("   !! detect high but IoU very low: likely a coordinate-SCALE issue, "
                  "not a model weakness. Compare pred(orig) vs GT in the [dbg] lines.")
    return out

def measure_posture():
    samples = load_posture_samples(N_POSTURE)
    if not samples:
        return {}
    print(f"\n=== POSTURE  (n={len(samples)}, 7B, full vs cropped) ===")
    out = {}
    for cond in CONDITIONS:
        cond_dir = os.path.join(DATA, "images", cond)
        if not os.path.isdir(cond_dir):
            print(f"!! [{cond}] image dir NOT found: {cond_dir}"); continue
        full_ok = crop_ok = total = 0
        for s in samples:
            ip = os.path.join(cond_dir, s["filename"])
            if not os.path.exists(ip):
                continue
            gt = s["posture"].upper().strip()
            bbox = s.get("gt_bbox") or s.get("rq2_final_bbox")
            try:
                img = Image.open(ip).convert("RGB")
                full = ask_posture_7b(img, "full")
                crop = ask_posture_7b(crop_image(img, bbox), "cropped")
            except Exception as e:
                print("  err:", e); continue
            total += 1
            full_ok += (full == gt); crop_ok += (crop == gt)
        if total == 0:
            print(f"!! [{cond}] 0 posture images processed -- fix data path."); continue
        out[cond] = dict(full=100*full_ok/total, cropped=100*crop_ok/total, n=total)
        print(f"[{cond:11}] posture full={100*full_ok/total:.0f}%  cropped={100*crop_ok/total:.0f}%  (n={total})")
    return out

# ---------------- Run ----------------
if __name__ == "__main__":
    g = measure_grounding_feedback()
    p = measure_posture()
    print("\n================= SUMMARY (7B measured vs 2B research) =================")
    for cond in CONDITIONS:
        if cond in g:
            print(f"{cond}: grounding 7B={g[cond]['mean_r1']:.3f} | 2B ref={REF_2B['grounding_iou'].get(cond)}")
    print(f"feedback 2B ref: {REF_2B['feedback']}  (7B %: see per-condition lines)")
    for cond in CONDITIONS:
        if cond in p:
            print(f"{cond}: posture 7B full={p[cond]['full']:.0f}/crop={p[cond]['cropped']:.0f} | "
                  f"2B ref full={REF_2B['posture_full'].get(cond)}/crop={REF_2B['posture_crop'].get(cond)}")
    print("=======================================================================")
