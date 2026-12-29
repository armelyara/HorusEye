"""
HorusEye - FULL LOOP with Qwen2.5-VL (base) on GPU. Run on Kaggle T4.

Mirrors Q3_extraction_plan/nodes.py (which uses Gemini) but with Qwen generation,
so the whole loop runs model-for-model comparable:
  classify_scene -> locate_victims (+roles, boxes) -> assess_posture -> recommend_plan -> veto
Posture uses CALIBRATED confidence (T=1.65, read from logits) -> the veto can CERTIFY,
which a hosted text-only API cannot do. Base Qwen (fine-tuning did not help; calibration did).

Upload your scene images to the Kaggle notebook and set IMAGES. GPU T4 ON, Internet ON.
  pip install -U "transformers>=4.49" peft bitsandbytes accelerate qwen-vl-utils
"""
import json, re
import torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info
try:
    from qwen_vl_utils import smart_resize
except Exception:
    smart_resize = None

MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
IMAGES = ["emerg.jpg"]                         # <- upload these to the notebook, set paths
LABELS = ["fire", "flood", "collapsed_building", "traffic_accident", "normal"]
ROLES = ["victim", "responder", "bystander"]
POSTURES = ["standing", "sitting", "lying"]
T_POSTURE, VETO_THRESHOLD = 1.65, 0.70
DEBUG = True   # print Qwen raw outputs to diagnose
MIN_PIXELS, MAX_PIXELS = 128 * 28 * 28, 768 * 28 * 28

CLASSIFY_PROMPT = ("You analyze a drone/aerial image of a potential emergency. Classify the "
    "emergency type as EXACTLY one of: [fire, flood, collapsed_building, traffic_accident, normal]. "
    'Respond ONLY with valid JSON: {"emergency_type": "<one>"}')
LOCATE_PROMPT = ("You analyze a drone image of an emergency. Detect EACH PERSON and give a TIGHT bounding box "
    "around that one person (not the whole scene). Label each: 'victim' (needs rescue: injured, trapped, lying "
    "or sitting helplessly), 'responder' (rescuer: helmet, hi-vis vest, equipment), 'bystander' (onlooker/camera). "
    'Respond ONLY as a JSON list, one object per person: [{"bbox_2d": [x1, y1, x2, y2], "label": "victim"}]')
RECOMMEND_PROMPT = ("You are HorusEye assisting a rescue team. From ONLY what is visible and the detected info, "
    "give a brief grounded extraction recommendation. Prioritize victims lying on the ground. Do NOT invent a "
    "time estimate. State what is uncertain. "
    'Respond ONLY with valid JSON (keys in English, ALL text VALUES in French): '
    '{"recommendation":"<2-3 phrases>","priority":"<qui en premier>","uncertainty":"<ce qui est incertain>"}')

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
print("loading Qwen2.5-VL (4-bit)...")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL, quantization_config=bnb, torch_dtype=torch.float16, device_map="auto").eval()
processor = AutoProcessor.from_pretrained(MODEL, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
DEV = next(model.parameters()).device


def _json(t):
    t = (t or "").replace("```json", "").replace("```", "")
    m = re.search(r"\{.*\}", t, re.DOTALL)
    try: return json.loads(m.group(0)) if m else {}
    except Exception: return {}


@torch.no_grad()
def gen(image, prompt, max_new=256):
    msgs = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    imgs, _ = process_vision_info(msgs)
    inp = processor(text=[text], images=imgs, return_tensors="pt").to(DEV)
    out = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
    return processor.decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=True)


@torch.no_grad()
def posture_calibrated(crop):
    """Posture via logit scoring over the 3 words, temperature T -> CALIBRATED confidence."""
    prompt = ("Classify the body posture of the person in this image as exactly one of: "
              "standing, sitting, lying. Answer with one word.")
    user = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": prompt}]}]
    pt = processor.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
    imgs, _ = process_vision_info(user)
    p_in = processor(text=[pt], images=imgs, return_tensors="pt").to(DEV)
    plen = p_in.input_ids.shape[1]
    scores = []
    for w in POSTURES:
        full = user + [{"role": "assistant", "content": [{"type": "text", "text": w}]}]
        ft = processor.apply_chat_template(full, tokenize=False, add_generation_prompt=False)
        f_in = processor(text=[ft], images=imgs, return_tensors="pt").to(DEV)
        ans = f_in.input_ids[0, plen:]
        logits = model(**f_in).logits[0]
        lp = torch.log_softmax(logits[plen - 1:-1].float(), dim=-1)
        scores.append(lp[torch.arange(len(ans)), ans].sum().item())
    probs = torch.softmax(torch.tensor(scores) / T_POSTURE, dim=0).tolist()
    i = int(torch.tensor(scores).argmax())
    return POSTURES[i], probs[i]


def _detections(t):
    """Qwen may return a JSON list, or {"people":[...]}, or a single object."""
    t = (t or "").replace("```json", "").replace("```", "")
    m = re.search(r"\[.*\]", t, re.DOTALL)
    if m:
        try:
            v = json.loads(m.group(0))
            if isinstance(v, list):
                return [x for x in v if isinstance(x, dict)]
        except Exception:
            pass
    o = _json(t)
    if isinstance(o, dict):
        if isinstance(o.get("people"), list):
            return o["people"]
        if o:
            return [o]
    return []


def _resized_wh(img):
    """Qwen outputs boxes in the processor-resized pixel space; get that size."""
    w, h = img.size
    if smart_resize:
        try:
            rh, rw = smart_resize(h, w, factor=28, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
            return rw, rh
        except Exception:
            pass
    return w, h


def classify_scene(img):
    raw = gen(img, CLASSIFY_PROMPT, 48)
    if DEBUG: print("  [raw classify]", repr(raw[:200]))
    o = _json(raw)
    e = str(o.get("emergency_type", "")).lower().strip()
    if e not in LABELS:
        e = next((l for l in LABELS if l.split("_")[0] in e), "unknown")
    return {"label": e}


def locate_victims(img):
    raw = gen(img, LOCATE_PROMPT, 512)
    if DEBUG: print("  [raw locate]", repr(raw[:700]))
    rw, rh = _resized_wh(img)
    people = []
    for d in _detections(raw):
        box = d.get("bbox_2d") or d.get("box_2d") or d.get("box") or d.get("bbox")
        role = str(d.get("label") or d.get("role") or "").lower().strip()
        if not (isinstance(box, list) and len(box) == 4):
            continue
        try:
            x1, y1, x2, y2 = [float(z) for z in box]
        except Exception:
            continue
        xmin, xmax = min(x1, x2) / rw * 1000, max(x1, x2) / rw * 1000   # resized px -> 0-1000
        ymin, ymax = min(y1, y2) / rh * 1000, max(y1, y2) / rh * 1000
        people.append({"box_2d": [round(ymin, 1), round(xmin, 1), round(ymax, 1), round(xmax, 1)],
                       "role": role if role in ROLES else "victim"})
    victims = [p for p in people if p["role"] == "victim"]
    counts = {r: sum(1 for p in people if p["role"] == r) for r in ROLES}
    if DEBUG: print("  [parsed people]", people)
    return {"victims": victims, "counts": counts, "count": len(victims)}


def assess_posture(img_pil, victims):
    w, h = img_pil.size
    out = []
    for v in victims:
        ymin, xmin, ymax, xmax = v["box_2d"]
        box = (max(0, xmin / 1000 * w), max(0, ymin / 1000 * h), min(w, xmax / 1000 * w), min(h, ymax / 1000 * h))
        if box[2] <= box[0] or box[3] <= box[1]:
            out.append({**v, "posture": "unknown", "posture_confidence": 0.0}); continue
        pred, conf = posture_calibrated(img_pil.crop(box))
        status = "proceed" if conf >= VETO_THRESHOLD else "suspend"
        out.append({**v, "posture": pred, "posture_confidence": round(conf, 3), "veto": status})
    return out


def recommend_plan(img, scene, victims, feedback=None):
    postures = [v.get("posture", "?") for v in victims]
    ctx = f"Detected: {scene}. Victims: {len(victims)} (postures: {postures or 'none'})."
    if feedback:
        ctx += " RESPONDER CORRECTION (authoritative, follow it): " + "; ".join(feedback)
    raw = gen(img, RECOMMEND_PROMPT + "\nInfo: " + ctx, 256)
    if DEBUG: print("  [raw recommend]", repr(raw[:400]))
    o = _json(raw)
    return {"recommendation": o.get("recommendation", ""), "priority": o.get("priority", ""),
            "uncertainty": o.get("uncertainty", "")}


def run(path):
    img = Image.open(path).convert("RGB")
    scene = classify_scene(img)
    loc = locate_victims(img)
    victims = assess_posture(img, loc["victims"]) if loc["count"] else []
    plan = recommend_plan(img, scene["label"], victims)
    print("\n" + "=" * 64 + f"\nQWEN2.5-VL  |  {path}\n" + "=" * 64)
    print(f"Emergency : {scene['label']}")
    c = loc["counts"]
    print(f"People    : {c['victim']} victim(s), {c['responder']} responder(s), {c['bystander']} bystander(s)")
    for i, v in enumerate(victims, 1):
        print(f"  victim {i}: {v['posture']}  calibrated_conf {v['posture_confidence']}  -> veto {v.get('veto')}  box {v['box_2d']}")
    print(f"Recommend : {plan['recommendation']}")
    print(f"Priority  : {plan['priority']}")
    print(f"Uncertain : {plan['uncertainty']}")


if __name__ == "__main__":
    for p in IMAGES:
        try: run(p)
        except Exception as e: print(f"[{p}] ERROR: {e}")
