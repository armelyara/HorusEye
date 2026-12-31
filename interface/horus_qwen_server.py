"""
HorusEye Qwen inference server (Kaggle GPU). Serves the fine-tuned loop over HTTP
so the Mac interface can call it. REUSES the research bricks verbatim.

Both models are loaded in 4-bit so the 7B (scene) and the 2B (grounding+posture)
stay RESIDENT together on a T4 -> fast responses, no per-request reload.

Endpoints (same JSON shape as interface/server.py):
  POST /perceive  {image_b64}  -> {scene, counts, victims, plan, veto}
  POST /respond   {feedback}   -> regenerated plan (perception kept)
A public URL is printed via cloudflared (trycloudflare, no account needed).

Paste into a Kaggle GPU cell, set ADAPTER_PATH, run. Copy the printed PUBLIC URL
into interface/server.py (QWEN_URL).
"""
import os, re, gc, io, json, base64, time, threading, subprocess, stat, tempfile, hmac, urllib.request
import torch
from PIL import Image

ADAPTER_PATH = "/kaggle/working/grounding_thermal_lora"   # <-- the fine-tuned grounding adapter
PORT = 8000

# globals the bricks use; swapped per call between the two resident models
model = None
processor = None
VICTIM_EXPRESSION = "an injured person lying on the ground who needs rescue"

# ===== Q1 scene brick (verbatim) =====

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

# ===== RQ1 grounding brick (verbatim) =====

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

# ===== RQ3 posture brick (verbatim) =====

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

# ===== load BOTH models in 4-bit, resident =====
from transformers import (Qwen2_5_VLForConditionalGeneration,
                          Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig)
from qwen_vl_utils import process_vision_info
import contextlib

_bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                          bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)

print("loading 7B (scene, 4-bit)...")
SCENE_MODEL = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2.5-VL-7B-Instruct", quantization_config=_bnb, device_map="auto")
SCENE_PROC = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

print("loading 2B (grounding+posture, 4-bit)...")
VLM2B = Qwen2VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2-VL-2B-Instruct", quantization_config=_bnb, device_map="auto", trust_remote_code=True)
PROC2B = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct", trust_remote_code=True)
HAS_ADAPTER = False
if ADAPTER_PATH and os.path.isdir(ADAPTER_PATH):
    from peft import PeftModel
    VLM2B = PeftModel.from_pretrained(VLM2B, ADAPTER_PATH)
    HAS_ADAPTER = True
    print("grounding adapter loaded:", ADAPTER_PATH)
print("models ready.")

# Whisper for French voice (optional; the Mac interface posts audio to /transcribe)
try:
    from faster_whisper import WhisperModel
    WHISPER = WhisperModel("small", device="cuda", compute_type="float16")
    print("whisper ready.")
except Exception as _e:
    WHISPER = None
    print("whisper not available:", _e)

def base_2b():
    """Context: 2B with the grounding adapter OFF (for posture/recommend)."""
    return VLM2B.disable_adapter() if HAS_ADAPTER else contextlib.nullcontext()

def _json(text):
    if not text: return {}
    text = text.replace("```json", "").replace("```", "").strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    try: return json.loads(m.group(0)) if m else {}
    except Exception: return {}

def recommend_qwen(pil, scene_label, postures, feedback):
    fb = ""
    if feedback:
        fb = "The responder's corrections are AUTHORITATIVE -- follow them: " + "; ".join(feedback) + "\n"
    prompt = ("You are HorusEye, assisting a rescue team. Based ONLY on what is visible, give a brief "
              "grounded extraction recommendation. Prioritize victims lying on the ground. Do NOT invent a "
              "time estimate. State what is uncertain.\n"
              "Detected: emergency=" + str(scene_label) + ", victim postures=" + str(postures) + ".\n" + fb +
              'Respond ONLY with valid JSON: {"recommendation": "<2-3 sentences>", "priority": "<which first>", '
              '"uncertainty": "<unsure about>", "confidence": <float 0-1>}')
    msgs = [{"role":"user","content":[{"type":"image","image":pil},{"type":"text","text":prompt}]}]
    txt = PROC2B.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ii, vi = process_vision_info(msgs)
    inp = PROC2B(text=[txt], images=ii, videos=vi, padding=True, return_tensors="pt").to(VLM2B.device)
    with torch.no_grad():
        out = VLM2B.generate(**inp, max_new_tokens=256, do_sample=False)
    raw = PROC2B.batch_decode([o[len(i):] for i,o in zip(inp.input_ids,out)], skip_special_tokens=True)[0]
    return _json(raw)

def _veto(scene_conf, has_posture):
    # Qwen posture has no calibrated confidence here; scene conf is self-reported.
    s = {"status": "uncalibrated", "reason": "self-reported confidence (not calibrated)"}
    p = [{"posture": None, "status": "uncalibrated", "reason": "posture has no calibrated confidence"}] if has_posture else []
    return {"scene": s, "perception": p, "temporal": {"status": "suspended", "reason": "time-window module not built"}}

# ===== the loop, reusing the bricks; sets the module globals model/processor per step =====
def perceive(pil):
    global model, processor
    # scene -- 7B
    model, processor = SCENE_MODEL, SCENE_PROC
    scene = parse_response(qwen_predict(pil)) or {"label": "unknown", "confidence": 0.0}
    # grounding (adapter ON) + posture (adapter OFF) -- 2B
    model, processor = VLM2B, PROC2B
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False).name
    try:
        pil.save(tmp)
        bbox, _ = predict_bbox_qwen(tmp, VICTIM_EXPRESSION, VLM2B, PROC2B)
    finally:
        try: os.unlink(tmp)
        except OSError: pass
    victims, postures = [], []
    if bbox:
        x, y, w, h = bbox
        with base_2b():
            posture = ask_posture_qwen(crop_image(pil, [x, y, w, h]), method="cropped")
        postures = [posture]
        W, H = pil.size
        box_2d = [y/H*1000, x/W*1000, (y+h)/H*1000, (x+w)/W*1000]  # [ymin,xmin,ymax,xmax] 0-1000
        victims = [{"box_2d": box_2d, "posture": posture, "posture_confidence": None, "role": "victim"}]
    counts = {"victim": len(victims), "responder": 0, "bystander": 0}
    return scene, counts, victims, postures

def make_plan(pil, scene_label, postures, feedback):
    with base_2b():
        return recommend_qwen(pil, scene_label, postures, feedback)


# ===== FastAPI =====
from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="HorusEye-Qwen")
_ALLOWED_ORIGINS = [o.strip() for o in os.environ.get(
    "HORUS_ALLOWED_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_ALLOWED_ORIGINS, allow_methods=["*"], allow_headers=["*"])

# Optional bearer-token auth: set HORUS_API_TOKEN to require it on every route except /health.
HORUS_API_TOKEN = os.environ.get("HORUS_API_TOKEN", "").strip()


@app.middleware("http")
async def _require_token(request, call_next):
    if HORUS_API_TOKEN and request.url.path != "/health":
        if not hmac.compare_digest(request.headers.get("Authorization", ""), f"Bearer {HORUS_API_TOKEN}"):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
    return await call_next(request)
STATE = {"pil": None, "scene": None, "counts": None, "victims": None, "postures": [], "feedback": []}

_TARGET_WORDS = ("focus", "concentre", "cible", "vise", "regarde", "zoom", "victime", "celui",
                 "celle", "fille", "garcon", "garçon", "enfant", "homme", "femme", "gauche",
                 "droite", "centre", "milieu", "couche", "couché", "assis", "blesse", "blessé",
                 "rose", "bleu", "rouge", "vert", "pink", "blue", "red", "green", "lying",
                 "injured", "left", "right", "center", "child", "girl", "boy", "man", "woman")


def _is_target(fb):
    t = (fb or "").lower()
    return any(w in t for w in _TARGET_WORDS)

def _b64_to_pil(b64):
    if "," in b64: b64 = b64.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")

def _payload(scene, counts, victims, plan):
    return {"scene": scene, "counts": counts, "victims": victims, "plan": plan,
            "veto": _veto(scene.get("confidence", 0.0), bool(victims)), "model": "qwen"}

@app.get("/health")
def health(): return {"ok": True, "adapter": HAS_ADAPTER}

@app.post("/perceive")
async def perceive_ep(req: Request):
    body = await req.json()
    try:
        pil = _b64_to_pil(body["image_b64"])
    except Exception as e:
        return JSONResponse({"error": "bad image: %s" % e}, status_code=400)
    scene, counts, victims, postures = perceive(pil)
    STATE.update(pil=pil, scene=scene, counts=counts, victims=victims, postures=postures, feedback=[])
    plan = make_plan(pil, scene["label"], postures, [])
    return JSONResponse(_payload(scene, counts, victims, plan))

@app.post("/respond")
async def respond_ep(req: Request):
    body = await req.json()
    if STATE["scene"] is None:
        return JSONResponse({"error": "call /perceive first"}, status_code=400)
    fb = str(body.get("feedback", "")).strip()
    if fb: STATE["feedback"].append(fb)
    plan = make_plan(STATE["pil"], STATE["scene"]["label"], STATE["postures"], STATE["feedback"])
    data = _payload(STATE["scene"], STATE["counts"], STATE["victims"], plan)
    if fb and _is_target(fb):          # ground the target with the FINE-TUNED grounding -> frame on it
        try:
            tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False).name
            try:
                STATE["pil"].save(tmp)
                bbox, _ = predict_bbox_qwen(tmp, fb, VLM2B, PROC2B)
            finally:
                try: os.unlink(tmp)
                except OSError: pass
            if bbox:
                x, y, w, h = bbox
                W, H = STATE["pil"].size
                data["focus"] = [y / H * 1000, x / W * 1000, (y + h) / H * 1000, (x + w) / W * 1000]
        except Exception:
            pass
    return JSONResponse(data)


@app.post("/transcribe")
async def transcribe_ep(audio: UploadFile = File(...)):
    if WHISPER is None:
        return JSONResponse({"error": "whisper not loaded"}, status_code=200)
    raw = await audio.read()
    p = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    try:
        with open(p, "wb") as fh:
            fh.write(raw)
        segments, _info = WHISPER.transcribe(p, language="fr")
        text = "".join(seg.text for seg in segments).strip()
        return {"text": text}
    finally:
        try: os.unlink(p)
        except OSError: pass

# ===== serve + public tunnel (cloudflared, no account) =====
import nest_asyncio, uvicorn
nest_asyncio.apply()
threading.Thread(target=lambda: uvicorn.run(app, host=("0.0.0.0" if (os.environ.get("ENABLE_TUNNEL") == "1" and HORUS_API_TOKEN) else "127.0.0.1"), port=PORT, log_level="warning"),
                 daemon=True).start()
time.sleep(3)

# SECURITY: public tunnel OFF by default. Starts only with ENABLE_TUNNEL=1 AND HORUS_API_TOKEN set,
# so a public URL is never served without authentication.
PUBLIC_URL = None
if os.environ.get("ENABLE_TUNNEL") == "1" and HORUS_API_TOKEN:
    CF = "/kaggle/working/cloudflared"
    if not os.path.exists(CF):
        urllib.request.urlretrieve(
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", CF)
        os.chmod(CF, 0o755)
    proc = subprocess.Popen([CF, "tunnel", "--url", "http://localhost:%d" % PORT],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def _drain():
        # Keep reading cloudflared's output forever so its pipe never fills and the tunnel stays alive.
        global PUBLIC_URL
        for line in proc.stdout:
            m = re.search(r"https://[-\w.]+\.trycloudflare\.com", line)
            if m and not PUBLIC_URL:
                PUBLIC_URL = m.group(0)
                print("\n\n================ PUBLIC URL (copie-la dans server.py -> QWEN_URL) ================")
                print(PUBLIC_URL)
                print("====================================================================================")

    threading.Thread(target=_drain, daemon=True).start()
    for _ in range(90):
        if PUBLIC_URL:
            break
        time.sleep(1)
    if not PUBLIC_URL:
        print("tunnel: pas d'URL après 90 s — interromps et relance la cellule.")
else:
    print("Tunnel OFF (set ENABLE_TUNNEL=1 + HORUS_API_TOKEN to expose publicly). Serving on 127.0.0.1:%d" % PORT)

# Keep the Kaggle kernel alive so the server + tunnel stay up. The cell stays
# "running"; interrupt it (stop) when you are done with the demo.
print("\nServeur + tunnel ACTIFS. Laisse cette cellule tourner (ne l'arrête pas).")
while True:
    time.sleep(30)
