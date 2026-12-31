"""
HorusEye Q3 - Extraction-plan loop: perception nodes (backend dispatcher).

Each node runs on one of two backends, selected by HORUS_BACKEND
("gemini" | "qwen"); graph.py drives these nodes unchanged.

  gemini : live backend, runs anywhere (Vertex AI). Structured JSON + self-
           reported confidence. Used for the Mac demo.
  qwen   : research backend -- REUSES the measured research bricks verbatim
           (no reinvention). Needs a GPU (Kaggle). Models, per Armel's RQ results:
             scene    -> Q1_scene_understanding/q1_classification_kaggle.py
                         (Qwen2.5-VL-7B: qwen_predict + parse_response)
             locate   -> RQ1_visual_grouding/visual_grouding_Qwen2.py
                         (Qwen2-VL-2B: predict_bbox_qwen + parse_bbox_from_response)
             posture  -> RQ3_health_vqa/health_vqa_qwen.py
                         (Qwen2-VL-2B: ask_posture_qwen + parse_posture)
           RQ4: BLIP-2 excluded (hallucinates under degradation).

Node -> brick mapping (honest):
  classify_scene : Q1 level 1 (measured brick, both backends)
  locate_victims : outputs VICTIMS only. qwen = RQ1 referring-expression
                   grounding of a victim phrase (RQ1 is phrase->box, not a
                   multi-person detector). gemini = people+roles, roles kept
                   INTERNAL (a responder is excluded, not reported).
  assess_posture : RQ3 health VQA on the victim crop (measured brick)
  recommend_plan : Q3 synthesis -- NOT a measured brick; no invented time window
                   (the window is a separate deterministic module, veto-guarded).

Run one image:
    HORUS_BACKEND=qwen  python nodes.py ../emergency.png      # on Kaggle (GPU)
    HORUS_BACKEND=gemini python nodes.py ../emergency.png     # on the Mac
"""

import re
import json
import sys
import io
import os
import gc
import mimetypes

from PIL import Image

BACKEND = os.environ.get("HORUS_BACKEND", "gemini").lower()

# --- make the research bricks importable from the loop (sibling folders) ---
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _sub in ("Q1_scene_understanding", "RQ1_visual_grouding", "RQ3_health_vqa"):
    _p = os.path.join(_ROOT, _sub)
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

# --- shared contracts (identical label sets to the research code) ---
LABELS = ["fire", "flood", "collapsed_building", "traffic_accident", "normal"]  # Q1 L1
POSTURES = ["standing", "sitting", "lying"]                                      # Q1 L2 / RQ3
ROLES = ["victim", "responder", "bystander"]                                     # internal only

# ======================================================================
# GEMINI BACKEND (live demo; runs anywhere via Vertex AI)
# ======================================================================
PROJECT = "studio-6400668306-1ec3d"
LOCATION = "global"
MODEL = "gemini-3.5-flash"

CLASSIFY_PROMPT = (
    "You are analyzing a drone/aerial image of a potential emergency scene. "
    "Classify the emergency type as EXACTLY one of: "
    "[fire, flood, collapsed_building, traffic_accident, normal]. "
    "Give your confidence between 0.0 and 1.0 (how certain you are). "
    "Respond ONLY with valid JSON, no markdown:\n"
    '{"emergency_type": "<one of the 5>", "confidence": <float 0-1>}'
)
LOCATE_PROMPT = (
    "You are analyzing a drone/aerial image of an emergency scene. "
    "Detect every PERSON visible. For each, assign a role from visual cues:\n"
    "- 'victim': appears to need rescue (injured, trapped, stranded, lying or "
    "sitting helplessly, being carried or helped).\n"
    "- 'responder': a rescuer / first responder (helmet, hi-visibility vest, "
    "uniform, carrying equipment, actively helping others).\n"
    "- 'bystander': an onlooker, journalist or camera operator.\n"
    "Give a bounding box [ymin, xmin, ymax, xmax] normalized 0-1000 and a "
    "confidence 0.0-1.0 for each. If no person is visible, return an empty list. "
    "Respond ONLY with valid JSON, no markdown:\n"
    '{"people": [{"box_2d": [ymin, xmin, ymax, xmax], "role": '
    '"<victim|responder|bystander>", "confidence": <float>}]}'
)
ASSESS_PROMPT = (
    "You are analyzing a cropped image of a single person in an emergency scene. "
    "Classify their body posture as EXACTLY one of: [standing, sitting, lying]. "
    "A lying person (on the ground) is likely a high-priority victim. "
    "Give your confidence 0.0-1.0. Respond ONLY with valid JSON, no markdown:\n"
    '{"posture": "<one of the 3>", "confidence": <float 0-1>}'
)

FOCUS_PROMPT = (
    "You are analyzing a drone image of an emergency scene. The responder wants to "
    "focus on this person/target: \"{expr}\". Return ONE bounding box for it as "
    "[ymin, xmin, ymax, xmax] normalized 0-1000. Respond ONLY with valid JSON, no "
    'markdown:\n{"box_2d": [ymin, xmin, ymax, xmax]}'
)

_client = None


def get_client():
    """Lazy Gemini client. Returns None on non-gemini backends (so graph.py,
    which calls get_client() and passes it through, works unchanged)."""
    global _client
    if BACKEND != "gemini":
        return None
    if _client is None:
        from google import genai
        _client = genai.Client(vertexai=True, project=PROJECT, location=LOCATION)
    return _client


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


def _conf(o):
    try:
        return min(max(float(o.get("confidence", 0.0)), 0.0), 1.0)
    except Exception:
        return 0.0


def _gemini(contents, client=None):
    client = client or get_client()
    return client.models.generate_content(model=MODEL, contents=contents).text


def _image_part(image_bytes, mime="image/png"):
    from google.genai import types
    return types.Part.from_bytes(data=image_bytes, mime_type=mime)


def _classify_scene_gemini(image_path, client=None):
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    mime = mimetypes.guess_type(image_path)[0] or "image/png"
    raw = _gemini([_image_part(image_bytes, mime), CLASSIFY_PROMPT], client)
    o = _extract_json(raw)
    e = str(o.get("emergency_type", "")).lower().strip()
    if e not in LABELS:
        for l in LABELS:
            if l.split("_")[0] in e:
                e = l
                break
    return {"label": e if e in LABELS else "unknown", "confidence": _conf(o), "raw": raw}


def _locate_victims_gemini(image_path, client=None):
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    mime = mimetypes.guess_type(image_path)[0] or "image/png"
    raw = _gemini([_image_part(image_bytes, mime), LOCATE_PROMPT], client)
    o = _extract_json(raw)
    people_raw = o.get("people", []) if isinstance(o, dict) else []
    people = []
    for p in people_raw:
        box = p.get("box_2d") or p.get("box") or p.get("bbox")
        if isinstance(box, list) and len(box) == 4:
            role = str(p.get("role", "")).lower().strip()
            role = role if role in ROLES else "victim"  # default to victim = safe
            people.append({"box_2d": [float(x) for x in box],
                           "role": role, "confidence": _conf(p)})
    # roles are INTERNAL: we keep only victims; responders/bystanders are excluded,
    # not reported to the responder on the ground.
    victims = [p for p in people if p["role"] == "victim"]
    counts = {r: sum(1 for p in people if p["role"] == r) for r in ROLES}
    return {"people": people, "victims": victims, "counts": counts,
            "count": len(victims), "raw": raw}


def _assess_posture_gemini(image_path, victims, client=None):
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    results = []
    for v in victims:
        ymin, xmin, ymax, xmax = v["box_2d"]  # normalized 0-1000
        left, top = max(0, xmin / 1000 * w), max(0, ymin / 1000 * h)
        right, bottom = min(w, xmax / 1000 * w), min(h, ymax / 1000 * h)
        if right <= left or bottom <= top:
            results.append({**v, "posture": "unknown", "posture_confidence": 0.0})
            continue
        crop = img.crop((left, top, right, bottom))
        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        raw = _gemini([_image_part(buf.getvalue(), "image/png"), ASSESS_PROMPT], client)
        o = _extract_json(raw)
        p = str(o.get("posture", "")).lower().strip()
        p = p if p in POSTURES else "unknown"
        results.append({**v, "posture": p, "posture_confidence": _conf(o)})
    return results


# ======================================================================
# QWEN BACKEND (research bricks, verbatim; GPU/Kaggle). Lazy model loading;
# the 7B (scene) is freed before the 2B (locate+posture) to fit a T4.
# ======================================================================
VICTIM_EXPRESSION = "an injured person lying on the ground who needs rescue"

_q1 = _rq1 = _rq3 = None


def _load_q1():
    """Q1 scene brick (Qwen2.5-VL-7B)."""
    global _q1
    if _q1 is None:
        import q1_classification_kaggle as q1
        q1.load_model()
        _q1 = q1
    return _q1


def _free_q1():
    """Free the 7B so the 2B fits on a T4."""
    global _q1
    if _q1 is not None:
        try:
            import torch
            _q1.model = None
            _q1.processor = None
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass
        _q1 = None


def _load_qwen2b():
    """Load the shared Qwen2-VL-2B once and point BOTH RQ1 (grounding) and
    RQ3 (posture) at the same instance -- they use the same weights."""
    global _rq1, _rq3
    if _rq1 is None:
        import visual_grouding_Qwen2 as rq1
        m, p = rq1.load_model()
        _rq1 = rq1
        import health_vqa_qwen as rq3
        rq3.model, rq3.processor = m, p   # share the single 2B instance
        _rq3 = rq3
    return _rq1, _rq3


def _classify_scene_qwen(image_path, client=None):
    q1 = _load_q1()
    pil = Image.open(image_path).convert("RGB")
    raw = q1.qwen_predict(pil)          # verbatim research call
    parsed = q1.parse_response(raw)     # verbatim research parser
    if parsed is None:
        return {"label": "unknown", "confidence": 0.0, "raw": raw}
    return {"label": parsed["label"], "confidence": parsed["confidence"], "raw": raw}


def _locate_victims_qwen(image_path, client=None):
    """RQ1 is referring-expression grounding (phrase -> one box), not a
    multi-person detector. We ground a victim phrase and report the victim box.
    Roles stay implicit (we only ask for victims)."""
    _free_q1()                          # drop the 7B before loading the 2B
    rq1, _ = _load_qwen2b()
    bbox, raw = rq1.predict_bbox_qwen(image_path, VICTIM_EXPRESSION,
                                      rq1.model, rq1.processor)
    if not bbox:
        return {"people": [], "victims": [], "counts": {r: 0 for r in ROLES},
                "count": 0, "raw": raw}
    # research bbox is [x, y, w, h] in pixels; convert to the loop's
    # [ymin, xmin, ymax, xmax] normalized 0-1000 for assess_posture.
    img = Image.open(image_path)
    W, H = img.size
    x, y, bw, bh = bbox
    box_2d = [y / H * 1000, x / W * 1000, (y + bh) / H * 1000, (x + bw) / W * 1000]
    victim = {"box_2d": box_2d, "role": "victim", "confidence": 1.0}
    return {"people": [victim], "victims": [victim],
            "counts": {"victim": 1, "responder": 0, "bystander": 0},
            "count": 1, "raw": raw}


def _assess_posture_qwen(image_path, victims, client=None):
    _, rq3 = _load_qwen2b()
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    results = []
    for v in victims:
        ymin, xmin, ymax, xmax = v["box_2d"]  # normalized 0-1000
        # RQ3 crop_image expects [x, y, width, height] in pixels
        px, py = xmin / 1000 * w, ymin / 1000 * h
        pw, ph = (xmax - xmin) / 1000 * w, (ymax - ymin) / 1000 * h
        crop = rq3.crop_image(img, [px, py, pw, ph])     # verbatim research crop
        raw = rq3.ask_posture_qwen(crop, method="full")  # verbatim research VQA
        posture = rq3.parse_posture(raw).lower()         # research parser returns UPPERCASE
        posture = posture if posture in POSTURES else "unknown"
        results.append({**v, "posture": posture, "posture_confidence": None})
    return results


def _recommend_plan_qwen(image_path, emergency, victims, client=None, feedback=None):
    """Q3 synthesis on the already-loaded 2B VLM (NOT a measured brick).
    Deliberately invents no time window (deterministic module + veto)."""
    rq1, _ = _load_qwen2b()
    import torch
    from qwen_vl_utils import process_vision_info
    postures = [v.get("posture", "unknown") for v in victims]
    fb = ""
    if feedback:
        joined = "; ".join(str(f) for f in feedback)
        fb = ("The responder's corrections are AUTHORITATIVE and override your "
              f"assessment -- follow them: {joined}\n")
    prompt = (
        "You are HorusEye, assisting a rescue team. Based ONLY on what is visible, "
        "give a brief grounded extraction recommendation. Prioritize victims lying "
        "on the ground. Do NOT invent a time estimate; the intervention window is "
        "computed by a separate module. State what is uncertain.\n"
        f"Detected: emergency={emergency}, victims={len(victims)} "
        f"(postures: {postures if postures else 'none'}).\n{fb}"
        "Respond ONLY with valid JSON, no markdown:\n"
        '{"recommendation": "<2-3 sentences>", "priority": "<which victims first>", '
        '"uncertainty": "<what you are unsure about>", "confidence": <float 0-1>}'
    )
    pil = Image.open(image_path).convert("RGB")
    msgs = [{"role": "user", "content": [{"type": "image", "image": pil},
                                         {"type": "text", "text": prompt}]}]
    text = rq1.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ii, vi = process_vision_info(msgs)
    inp = rq1.processor(text=[text], images=ii, videos=vi, padding=True,
                        return_tensors="pt").to(rq1.model.device)
    with torch.no_grad():
        gen = rq1.model.generate(**inp, max_new_tokens=256, do_sample=False)
    tr = [o[len(i):] for i, o in zip(inp.input_ids, gen)]
    raw = rq1.processor.batch_decode(tr, skip_special_tokens=True)[0]
    o = _extract_json(raw)
    return {"recommendation": o.get("recommendation", ""),
            "priority": o.get("priority", ""),
            "uncertainty": o.get("uncertainty", ""),
            "confidence": _conf(o), "raw": raw}


# ======================================================================
# DISPATCH -- graph.py calls these four; backend chosen by HORUS_BACKEND
# ======================================================================
def classify_scene(image_path, client=None):
    if BACKEND == "qwen":
        return _classify_scene_qwen(image_path, client)
    return _classify_scene_gemini(image_path, client)


def locate_victims(image_path, client=None):
    if BACKEND == "qwen":
        return _locate_victims_qwen(image_path, client)
    return _locate_victims_gemini(image_path, client)


def assess_posture(image_path, victims, client=None):
    if BACKEND == "qwen":
        return _assess_posture_qwen(image_path, victims, client)
    return _assess_posture_gemini(image_path, victims, client)


def recommend_plan(image_path, emergency, victims, client=None, feedback=None):
    if BACKEND == "qwen":
        return _recommend_plan_qwen(image_path, emergency, victims, client, feedback)
    return _recommend_plan_gemini(image_path, emergency, victims, client, feedback)


# --- focus: ground the operator's target to ONE box (gemini backend). The qwen
# backend grounds on its remote server, so this returns None there. ---
def ground_expression(image_path, expression, client=None):
    if BACKEND == "qwen":
        return None
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    mime = mimetypes.guess_type(image_path)[0] or "image/png"
    raw = _gemini([_image_part(image_bytes, mime), FOCUS_PROMPT.format(expr=expression)], client)
    o = _extract_json(raw)
    box = o.get("box_2d") or o.get("box") or o.get("bbox")
    if isinstance(box, list) and len(box) == 4:
        return [float(x) for x in box]
    return None


# --- recommend (gemini) kept from the original loop (planning = synthesis) ---
def _recommend_plan_gemini(image_path, emergency, victims, client=None, feedback=None):
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    mime = mimetypes.guess_type(image_path)[0] or "image/png"
    postures = [v.get("posture", "unknown") for v in victims]
    context = (
        f"Detected emergency: {emergency}. "
        f"Victims found: {len(victims)} (postures: {postures if postures else 'none'}). "
        f"Responders and bystanders on scene are NOT victims."
    )
    fb = ""
    if feedback:
        joined = "; ".join(str(f) for f in feedback)
        fb = ("The responder on the ground has given these corrections and "
              "instructions. They are AUTHORITATIVE and override your own "
              f"assessment -- follow them: {joined}\n")
    prompt = (
        "You are HorusEye, assisting a rescue team. Based ONLY on what is visible "
        "in this image and the detected information, give a brief grounded "
        "extraction recommendation. Prioritize victims who are lying on the ground. "
        "Do NOT invent a time estimate or anything not visible; the intervention "
        "time window is computed by a separate module, not by you. State explicitly "
        "what is uncertain.\n"
        f"Detected information: {context}\n"
        f"{fb}"
        "Respond ONLY with valid JSON, no markdown:\n"
        '{"recommendation": "<2-3 sentences>", "priority": "<which victims first, '
        'or none visible>", "uncertainty": "<what you are unsure about>", '
        '"confidence": <float 0-1>}'
    )
    raw = _gemini([_image_part(image_bytes, mime), prompt], client)
    o = _extract_json(raw)
    return {"recommendation": o.get("recommendation", ""),
            "priority": o.get("priority", ""),
            "uncertainty": o.get("uncertainty", ""),
            "confidence": _conf(o), "raw": raw}


# --- plain sequential chain (no LangGraph) ---
def run_situation(image_path, client=None):
    client = client or get_client()
    scene = classify_scene(image_path, client)
    loc = locate_victims(image_path, client)
    victims = assess_posture(image_path, loc["victims"], client) if loc["count"] else []
    plan = recommend_plan(image_path, scene["label"], victims, client)
    return {"image": image_path, "scene": scene, "victims": victims,
            "victim_count": loc["count"], "counts": loc["counts"], "plan": plan}


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "../emergency.png"
    print(f"[backend = {BACKEND}]")
    r = run_situation(path)
    print("=" * 60)
    print(f"HorusEye situation report  |  {path}")
    print("=" * 60)
    print(f"Emergency type : {r['scene']['label']}  (conf {r['scene']['confidence']})")
    c = r["counts"]
    print(f"Victims found  : {r['victim_count']}")
    for i, v in enumerate(r["victims"], 1):
        print(f"  victim {i}: posture={v['posture']} "
              f"(conf {v['posture_confidence']})  box={v['box_2d']}")
    print("-" * 60)
    print(f"Recommendation : {r['plan']['recommendation']}")
    print(f"Priority       : {r['plan']['priority']}")
    print(f"Uncertainty    : {r['plan']['uncertainty']}")