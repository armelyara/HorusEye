"""
HorusEye -- RQ1 grounding fine-tune on THERMAL (QLoRA, Qwen2-VL-2B). One Kaggle cell.

Goal: lift thermal referring-grounding IoU (measured ~0.26 @0.5) WITHOUT breaking
clean grounding. Reuses the research prompt + calculate_iou + parse_bbox_from_response
+ predict_bbox_qwen VERBATIM (copied from RQ1_visual_grouding/visual_grouding_Qwen2.py).

Stages (each prints, so a partial run is still useful):
  1. load annotations (3811 refs + GT boxes), split 90/10 by ref
  2. BASELINE eval: base model IoU on held-out thermal + clean   (BEFORE)
  3. QLoRA SFT on the thermal train split (teacher = GT box, research format)
  4. POST eval: fine-tuned IoU on the SAME held-out thermal + clean (AFTER)

Set DATASET_PATH, run in an interactive Kaggle GPU session.
"""
import os, re, json, random, shutil
import torch
from PIL import Image

# ===================== CONFIG (adjust the path) =====================
DATASET_PATH = "/kaggle/input/refcoco-degraded/refcoco_degraded_benchmark"  # <-- adjust
THERMAL_COND = "thermal_0.5"      # the measured collapse point
CLEAN_COND   = "clean"
# Eval across ALL thermal severities + clean (training stays on THERMAL_COND):
# shows whether an adapter trained on thermal_0.5 generalizes to other veils.
CONDITIONS_EVAL = ["thermal_0.25", "thermal_0.5", "thermal_0.75", "thermal_1.0", "clean"]
MODEL_NAME   = "Qwen/Qwen2-VL-2B-Instruct"
OUTPUT_DIR   = "/kaggle/working/grounding_thermal_lora"
VAL_FRAC     = 0.10
EPOCHS       = 1
LR           = 1e-4
TRAIN_BS     = 2
GRAD_ACCUM   = 4
EVAL_N       = 100          # held-out refs to score IoU on (keeps eval fast)
MAX_TRAIN    = None         # None = all; set e.g. 200 for a quick smoke test first
SEED         = 42
random.seed(SEED); torch.manual_seed(SEED)

GROUND_PROMPT = (
    'Locate the object: "{expr}"\n\n'
    'Output the bounding box in this format:\n'
    '<box>(x1, y1), (x2, y2)</box>\n\n'
    'Use coordinates from 0 to 1000.'
)

def img_path(cond, filename):
    return os.path.join(DATASET_PATH, "images", cond, filename)

def gt_box_string(bbox_xywh, W, H):
    """GT box -> the research answer format (<box>(x1,y1),(x2,y2)</box>, 0-1000)."""
    x, y, w, h = bbox_xywh
    f = lambda v, s: max(0, min(1000, int(round(v / s * 1000))))
    return "<box>(%d, %d), (%d, %d)</box>" % (f(x, W), f(y, H), f(x + w, W), f(y + h, H))

# ===================== VERBATIM from RQ1 (do not edit) =====================
def calculate_iou(box1, box2):
    """
    Calculate IoU between two boxes.
    Box format: [x, y, width, height]
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    # Convert to [x1, y1, x2, y2]
    box1_x2, box1_y2 = x1 + w1, y1 + h1
    box2_x2, box2_y2 = x2 + w2, y2 + h2

    # Intersection
    inter_x1 = max(x1, x2)
    inter_y1 = max(y1, y2)
    inter_x2 = min(box1_x2, box2_x2)
    inter_y2 = min(box1_y2, box2_y2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    # Union
    area1 = w1 * h1
    area2 = w2 * h2
    union_area = area1 + area2 - inter_area

    if union_area == 0:
        return 0.0

    return inter_area / union_area

def parse_bbox_from_response(response_text, image_width, image_height):
    """
    Parse bounding box from Qwen2-VL response.
    Handles multiple output formats.
    """

    # Pattern 1: <box>(x1, y1), (x2, y2)</box>
    box_pattern = r'<box>\s*\((\d+),\s*(\d+)\),\s*\((\d+),\s*(\d+)\)\s*</box>'
    match = re.search(box_pattern, response_text)

    if match:
        x1, y1, x2, y2 = map(int, match.groups())
        # Qwen uses 0-1000 normalized coordinates
        x1 = x1 / 1000 * image_width
        y1 = y1 / 1000 * image_height
        x2 = x2 / 1000 * image_width
        y2 = y2 / 1000 * image_height
        return [x1, y1, x2 - x1, y2 - y1]

    # Pattern 2: <ref>object</ref><box>(x1, y1), (x2, y2)</box>
    ref_box_pattern = r'<ref>.*?</ref>\s*<box>\s*\((\d+),\s*(\d+)\),\s*\((\d+),\s*(\d+)\)\s*</box>'
    match = re.search(ref_box_pattern, response_text)

    if match:
        x1, y1, x2, y2 = map(int, match.groups())
        x1 = x1 / 1000 * image_width
        y1 = y1 / 1000 * image_height
        x2 = x2 / 1000 * image_width
        y2 = y2 / 1000 * image_height
        return [x1, y1, x2 - x1, y2 - y1]

    # Pattern 3: [x1, y1, x2, y2]
    bracket_pattern = r'\[(\d+\.?\d*),\s*(\d+\.?\d*),\s*(\d+\.?\d*),\s*(\d+\.?\d*)\]'
    match = re.search(bracket_pattern, response_text)

    if match:
        x1, y1, x2, y2 = map(float, match.groups())
        if max(x1, y1, x2, y2) <= 1.0:
            x1 *= image_width
            y1 *= image_height
            x2 *= image_width
            y2 *= image_height
        elif max(x1, y1, x2, y2) <= 1000:
            x1 = x1 / 1000 * image_width
            y1 = y1 / 1000 * image_height
            x2 = x2 / 1000 * image_width
            y2 = y2 / 1000 * image_height
        return [x1, y1, x2 - x1, y2 - y1]

    # Pattern 4: Plain numbers (x1, y1, x2, y2)
    num_pattern = r'(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)'
    match = re.search(num_pattern, response_text)

    if match:
        x1, y1, x2, y2 = map(int, match.groups())
        if max(x1, y1, x2, y2) <= 1000:
            x1 = x1 / 1000 * image_width
            y1 = y1 / 1000 * image_height
            x2 = x2 / 1000 * image_width
            y2 = y2 / 1000 * image_height
        return [x1, y1, x2 - x1, y2 - y1]

    return None

def predict_bbox_qwen(image_path, expression, model, processor):
    """
    Use Qwen2-VL to predict bounding box for expression.
    """

    # Load image
    image = Image.open(image_path).convert('RGB')
    img_width, img_height = image.size

    # Create grounding prompt
    prompt = f"""Locate the object: "{expression}"

Output the bounding box in this format:
<box>(x1, y1), (x2, y2)</box>

Use coordinates from 0 to 1000."""

    # Prepare input
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt}
            ]
        }
    ]

    # Process
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = processor(
        text=[text],
        images=[image],
        padding=True,
        return_tensors="pt"
    ).to(model.device)

    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False
        )

    # Decode
    response = processor.batch_decode(outputs, skip_special_tokens=True)[0]

    # Extract assistant response
    if "assistant" in response.lower():
        response = response.split("assistant")[-1].strip()

    # Parse bbox
    bbox = parse_bbox_from_response(response, img_width, img_height)

    return bbox, response

# ===================== 1. load + split =====================
anns = json.load(open(os.path.join(DATASET_PATH, "annotations", "annotations.json")))["annotations"]
random.shuffle(anns)
n_val = max(1, int(len(anns) * VAL_FRAC))
val_refs, train_refs = anns[:n_val], anns[n_val:]
if MAX_TRAIN:
    train_refs = train_refs[:MAX_TRAIN]
print("refs: %d train, %d val" % (len(train_refs), len(val_refs)))

# ===================== model (4-bit) =====================
from transformers import (Qwen2VLForConditionalGeneration, AutoProcessor,
                          BitsAndBytesConfig, Trainer, TrainingArguments)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16,
                         bnb_4bit_use_double_quant=True)
processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)
processor.tokenizer.padding_side = "right"   # so the prompt prefix aligns for label masking
model = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_NAME, quantization_config=bnb, device_map="auto", trust_remote_code=True)

# ===================== 2. BASELINE eval (before) =====================
def eval_iou(mdl, refs, cond, n):
    """Returns overall IoU + acc, plus the two we must separate:
       detect = fraction whose box PARSED (format compliance),
       iou_det = mean IoU over ONLY the parsed ones (localization quality)."""
    mdl.eval()
    refs = refs[:n]
    ious = []
    ious_det = []
    for r in refs:
        p = img_path(cond, r["filename"])
        if not os.path.exists(p):
            continue
        try:
            pred, _ = predict_bbox_qwen(p, r["expression"], mdl, processor)  # verbatim
        except Exception:
            pred = None
        gt = r["bbox"]  # [x, y, w, h] in pixels, valid for every condition
        if pred:
            iou = calculate_iou(pred, gt)
            ious_det.append(iou)
        else:
            iou = 0.0
        ious.append(iou)
    n_all = len(ious)
    mean = sum(ious) / n_all if n_all else 0.0
    acc = sum(1 for i in ious if i >= 0.5) / n_all if n_all else 0.0
    detect = len(ious_det) / n_all if n_all else 0.0
    iou_det = sum(ious_det) / len(ious_det) if ious_det else 0.0
    return mean, acc, detect, iou_det, n_all

print("\n=== BASELINE (base model) ===")
for cond in CONDITIONS_EVAL:
    m, a, det, md, k = eval_iou(model, val_refs, cond, EVAL_N)
    print("  %-12s IoU %.3f | acc@0.5 %.3f | detect %.3f | IoU|detected %.3f | n=%d"
          % (cond, m, a, det, md, k))

# ===================== 3. QLoRA fine-tune (thermal) =====================
model = prepare_model_for_kbit_training(model)
model.enable_input_require_grads()
model.config.use_cache = False
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                  task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lora)
model.print_trainable_parameters()

class GroundingDS(torch.utils.data.Dataset):
    def __init__(self, refs): self.refs = [r for r in refs if os.path.exists(img_path(THERMAL_COND, r["filename"]))]
    def __len__(self): return len(self.refs)
    def __getitem__(self, i):
        r = self.refs[i]
        return {"image_path": img_path(THERMAL_COND, r["filename"]),
                "expr": r["expression"],
                "answer": gt_box_string(r["bbox"], r["image_width"], r["image_height"])}

def collate(batch):
    images, texts_full, texts_prompt = [], [], []
    for ex in batch:
        img = Image.open(ex["image_path"]).convert("RGB")
        images.append(img)
        user = [{"role": "user", "content": [{"type": "image", "image": img},
                 {"type": "text", "text": GROUND_PROMPT.format(expr=ex["expr"])}]}]
        full = user + [{"role": "assistant", "content": [{"type": "text", "text": ex["answer"]}]}]
        texts_full.append(processor.apply_chat_template(full, tokenize=False))
        texts_prompt.append(processor.apply_chat_template(user, tokenize=False, add_generation_prompt=True))
    enc = processor(text=texts_full, images=images, padding=True, return_tensors="pt")
    labels = enc["input_ids"].clone()
    pad_id = processor.tokenizer.pad_token_id
    for i, tp in enumerate(texts_prompt):
        pl = processor(text=[tp], images=[images[i]], return_tensors="pt")["input_ids"].shape[1]
        labels[i, :pl] = -100                 # supervise only the answer (the box)
    labels[enc["input_ids"] == pad_id] = -100
    enc["labels"] = labels
    return enc

args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=TRAIN_BS,
    gradient_accumulation_steps=GRAD_ACCUM,
    num_train_epochs=EPOCHS,
    learning_rate=LR,
    logging_steps=20,
    report_to="none",
    remove_unused_columns=False,
    fp16=True,
    gradient_checkpointing=True,
    optim="paged_adamw_8bit",
)
trainer = Trainer(model=model, args=args, data_collator=collate,
                  train_dataset=GroundingDS(train_refs))
trainer.train()

os.makedirs(OUTPUT_DIR, exist_ok=True)
model.save_pretrained(OUTPUT_DIR)
shutil.make_archive(OUTPUT_DIR, "zip", OUTPUT_DIR)   # download /kaggle/working/grounding_thermal_lora.zip
print("adapter saved + zipped")

# ===================== 4. POST eval (after) =====================
model.config.use_cache = True
print("\n=== AFTER fine-tune ===")
for cond in CONDITIONS_EVAL:
    m, a, det, md, k = eval_iou(model, val_refs, cond, EVAL_N)
    print("  %-12s IoU %.3f | acc@0.5 %.3f | detect %.3f | IoU|detected %.3f | n=%d"
          % (cond, m, a, det, md, k))
print("\nRead: thermal IoU should RISE vs baseline; clean IoU should NOT drop.")
