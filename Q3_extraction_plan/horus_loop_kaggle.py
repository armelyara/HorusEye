"""
HorusEye -- self-contained Qwen loop for a Kaggle notebook (ONE cell).

Paste this whole file into a Kaggle cell, set IMAGE at the bottom, run.
It REUSES Armel's measured research bricks VERBATIM (copied from the repo,
not reinvented):
  scene   -> Q1 (Qwen2.5-VL-7B): qwen_predict + parse_response
  locate  -> RQ1 (Qwen2-VL-2B): predict_bbox_qwen + parse_bbox_from_response
  posture -> RQ3 (Qwen2-VL-2B): crop_image + ask_posture_qwen + parse_posture
The 7B (scene) is loaded then freed before the 2B (locate+posture), to fit a T4.
This standalone file is only the Kaggle runner; the clean reusable source lives
in Q3_extraction_plan/nodes.py (imported by the local/Gemini loop).
"""

import re, json, gc
import torch
from PIL import Image
from transformers import (Qwen2_5_VLForConditionalGeneration,
                          Qwen2VLForConditionalGeneration, AutoProcessor)
from qwen_vl_utils import process_vision_info

# Globals that the research functions below use (set by load_7b / load_2b).
model = None
processor = None
import contextlib
# Optional: path to the unzipped grounding_thermal_lora dir. If set, the grounding
# QLoRA adapter is loaded on the 2B so LOCATE uses the fine-tuned model. The adapter
# is grounding-only, so posture/recommend run with it DISABLED (see base_weights()).
ADAPTER_PATH = ""   # e.g. "/kaggle/working/grounding_thermal_lora"
HAS_ADAPTER = False

# ================= Q1 scene brick (verbatim) =================

LABELS = ["fire","flood","collapsed_building","traffic_accident","normal"]

PROMPT=('You are analyzing a drone/aerial image of a potential emergency scene. '
        'Classify the emergency type as EXACTLY one of: '
        '[fire, flood, collapsed_building, traffic_accident, normal]. '
        'Give your confidence between 0.0 and 1.0 (how certain you are). '
        'Respond ONLY with valid JSON, no markdown:\n'
        '{"emergency_type": "<one of the 5>", "confidence": <float 0-1>}')

def parse_response(text):
    if not text: return None
    text=text.replace("```json","").replace("```","").strip()
    m=re.search(r"\{.*\}",text,re.DOTALL)
    if not m: return None
    try:
        o=json.loads(m.group(0)); e=str(o.get("emergency_type","")).lower().strip()
        if e not in LABELS:
            for l in LABELS:
                if l.split("_")[0] in e: e=l; break
        conf=float(o.get("confidence",0.0))
        conf=min(max(conf,0.0),1.0)
        return {"label": e if e in LABELS else "unknown", "confidence": conf}
    except: return None

def qwen_predict(pil, retries=1):
    msgs=[{"role":"user","content":[{"type":"image","image":pil},{"type":"text","text":PROMPT}]}]
    text=processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    ii,vi=process_vision_info(msgs)
    inp=processor(text=[text],images=ii,videos=vi,padding=True,return_tensors="pt").to(model.device)
    try:
        with torch.no_grad(): gen=model.generate(**inp,max_new_tokens=64,do_sample=False)
        tr=[o[len(i):] for i,o in zip(inp.input_ids,gen)]
        out=processor.batch_decode(tr,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
        del inp,gen,tr; return out
    except torch.cuda.OutOfMemoryError:
        del inp; gc.collect(); torch.cuda.empty_cache()
        return qwen_predict(pil,retries-1) if retries>0 else "ERROR: OOM"
    finally:
        gc.collect(); torch.cuda.empty_cache()

# ================= RQ1 grounding brick (verbatim) =================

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

# ================= RQ3 posture brick (verbatim) =================

def crop_image(image, bbox):
    """
    Crop image to bounding box.
    bbox format: [x, y, width, height]
    """
    if bbox is None:
        return image

    x, y, w, h = [int(v) for v in bbox]
    img_w, img_h = image.size

    # Clamp to image bounds
    x = max(0, min(x, img_w - 1))
    y = max(0, min(y, img_h - 1))
    w = min(w, img_w - x)
    h = min(h, img_h - y)

    if w <= 0 or h <= 0:
        return image

    return image.crop((x, y, x + w, y + h))

def ask_posture_qwen(image, method="full"):
    """
    Ask Qwen2-VL about person's posture.
    Uses VQA-style prompt for best results.

    Args:
        image: PIL Image
        method: "full" or "cropped"

    Returns:
        str: STANDING, SITTING, LYING, or UNCLEAR
    """

    # VQA-style prompt (critical for good results)
    if method == "full":
        prompt = "Question: What is the posture of the person in this image? Answer with one word: STANDING, SITTING, or LYING. Answer:"
    else:
        prompt = "Question: What is this person's posture? Answer with one word: STANDING, SITTING, or LYING. Answer:"

    # Prepare inputs for Qwen2-VL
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

    # Generate - decode ONLY new tokens (critical fix!)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=False,
            pad_token_id=processor.tokenizer.pad_token_id
        )

    # Decode only the NEW tokens (not the input)
    input_len = inputs['input_ids'].shape[1]
    new_tokens = outputs[0][input_len:]
    response = processor.decode(new_tokens, skip_special_tokens=True).strip()

    # Parse response
    return parse_posture(response)

def parse_posture(text):
    """Parse posture from model response."""
    text = text.upper().strip()

    if "LYING" in text or "LIE" in text or "DOWN" in text or "HORIZONTAL" in text:
        return "LYING"
    elif "SITTING" in text or "SIT" in text or "SEATED" in text:
        return "SITTING"
    elif "STANDING" in text or "STAND" in text or "UPRIGHT" in text:
        return "STANDING"
    else:
        return "UNCLEAR"


# ================= model loaders (swap to fit a T4) =================
def load_7b():
    """Scene model (Qwen2.5-VL-7B) into the globals qwen_predict uses."""
    global model, processor
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct", torch_dtype=torch.float16, device_map="auto")
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

def load_2b():
    """Grounding + posture + recommend model (Qwen2-VL-2B) into the same globals.
    If ADAPTER_PATH is set, the grounding QLoRA adapter is loaded on top; it is
    grounding-only, so posture/recommend disable it via base_weights()."""
    global model, processor, HAS_ADAPTER
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2-VL-2B-Instruct", torch_dtype=torch.float16,
        device_map="auto", trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen2-VL-2B-Instruct", trust_remote_code=True)
    HAS_ADAPTER = False
    if ADAPTER_PATH:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ADAPTER_PATH)
        HAS_ADAPTER = True
        print("grounding adapter loaded:", ADAPTER_PATH)

def free():
    global model, processor
    model = None; processor = None
    gc.collect(); torch.cuda.empty_cache()

# ================= Q3 synthesis (recommend) -- NOT a measured brick =================
def _extract_json(text):
    if not text:
        return {}
    text = text.replace("```json", "").replace("```", "").strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}

def recommend_qwen(image_path, scene_label, postures, feedback):
    """Grounded extraction recommendation on the already-loaded 2B VLM.
    Deliberately invents NO time window (separate deterministic module + veto).
    A responder correction in `feedback` is AUTHORITATIVE and regenerates this."""
    fb = ""
    if feedback:
        joined = "; ".join(str(x) for x in feedback)
        fb = ("The responder's corrections are AUTHORITATIVE and override your "
              "assessment -- follow them: " + joined + "\n")
    prompt = (
        "You are HorusEye, assisting a rescue team. Based ONLY on what is visible, "
        "give a brief grounded extraction recommendation. Prioritize victims lying "
        "on the ground. Do NOT invent a time estimate; the intervention window is "
        "computed by a separate module. State what is uncertain.\n"
        "Detected: emergency=" + str(scene_label) + ", victim postures=" + str(postures) + ".\n" + fb +
        'Respond ONLY with valid JSON, no markdown:\n'
        '{"recommendation": "<2-3 sentences>", "priority": "<which victims first>", '
        '"uncertainty": "<what you are unsure about>", "confidence": <float 0-1>}'
    )
    pil = Image.open(image_path).convert("RGB")
    messages = [{"role": "user", "content": [{"type": "image", "image": pil},
                                             {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ii, vi = process_vision_info(messages)
    inputs = processor(text=[text], images=ii, videos=vi, padding=True,
                       return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    tr = [o[len(i):] for i, o in zip(inputs.input_ids, outputs)]
    raw = processor.batch_decode(tr, skip_special_tokens=True)[0]
    return _extract_json(raw)

# ================= the FULL loop on one image =================
VICTIM_EXPRESSION = "an injured person lying on the ground who needs rescue"

def base_weights():
    """Context manager: run on the BASE 2B (grounding adapter OFF) for posture
    and recommend, which were NOT fine-tuned. No-op when no adapter is loaded."""
    if HAS_ADAPTER:
        return model.disable_adapter()
    return contextlib.nullcontext()


def run(image_path):
    pil = Image.open(image_path).convert("RGB")

    # 1) scene -- Q1 (7B), then free to make room for the 2B
    load_7b()
    scene = parse_response(qwen_predict(pil))
    free()

    # 2) locate victim (RQ1 grounding) + posture (RQ3) -- 2B, kept loaded for step 3
    load_2b()
    bbox, _ = predict_bbox_qwen(image_path, VICTIM_EXPRESSION, model, processor)
    postures = []
    if bbox:
        x, y, w, h = bbox
        crop = crop_image(pil, [x, y, w, h])
        with base_weights():                       # posture: base 2B, NOT the grounding adapter
            postures.append(ask_posture_qwen(crop, method="cropped"))

    # 3) recommend + human-in-the-loop correction (perception is NOT re-run;
    #    only the recommendation regenerates with the responder's correction)
    feedback = []
    while True:
        with base_weights():                       # recommend: base 2B synthesis
            plan = recommend_qwen(image_path, scene["label"], postures, feedback)
        print("=" * 60)
        print("Scene      :", scene)
        print("Victim bbox:", bbox, " posture:", postures)
        print("-" * 60)
        print("Reco       :", plan.get("recommendation", ""))
        print("Priorite   :", plan.get("priority", ""))
        print("Incertitude:", plan.get("uncertainty", ""))
        if feedback:
            print("Corrections:", feedback)
        print("=" * 60)
        ans = input("Secouriste -- 'ok' pour accepter, sinon tape une correction : ").strip()
        if ans.lower() in ("ok", "o", "oui", "yes", "y", ""):
            break
        feedback.append(ans)   # authoritative; regenerates the recommendation
    free()

    return {"scene": scene, "bbox": bbox, "postures": postures,
            "plan": plan, "feedback": feedback}

# ===== SET YOUR IMAGE, THEN THIS CELL RUNS THE FULL LOOP =====
# Note: the correction step uses input(), so run this in an INTERACTIVE Kaggle
# session (not "Save & Run All" batch). Type 'ok' to accept, or a correction.
IMAGE = "/kaggle/input/your-dataset/your_image.jpg"   # <-- change this
run(IMAGE)
