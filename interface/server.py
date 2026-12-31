"""
HorusEye interface backend - FastAPI bridge to the Q3 perception loop.

Wraps the EXISTING research code (Q3_extraction_plan/nodes.py + veto.py) with no
duplication: it imports them and exposes two endpoints the browser UI calls.

  POST /perceive  {image_path}            -> run the full chain ONCE, return the
                                             situation (scene, victims, postures,
                                             recommendation, veto). Stores state.
  POST /respond   {feedback}              -> human-in-the-loop: perception is NOT
                                             re-run; only the recommendation is
                                             regenerated with the operator's
                                             correction as authoritative context
                                             (same design as graph.py).

Serves index.html + app.js, and /frame to stream the current image.

Running model: Gemini via Vertex AI (same creds as test_gemini.py). Note: Gemini
confidence is self-reported, so the veto marks it "uncalibrated" -> the calibrated
head (Qwen + T=1.65) is the bridge to real certification. See CLAUDE.md.

Run (in the venv that has google-genai):
    pip install fastapi "uvicorn[standard]"
    cd interface && uvicorn server:app --reload --port 8000
    open http://localhost:8000  (Chrome, for the voice input)
"""

import os
import sys

import base64
import json
import urllib.request
import uuid
import asyncio

from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import JSONResponse, FileResponse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))                 # Horus_dev
sys.path.insert(0, os.path.join(ROOT, "Q3_extraction_plan"))

import nodes   # noqa: E402  classify_scene / locate_victims / assess_posture / recommend_plan
import veto    # noqa: E402  perception_veto / temporal_veto

app = FastAPI(title="HorusEye")

# Single-operator demo state: perception runs once, recommendation regenerates.
STATE = {"image": None, "scene": None, "victims": None, "counts": None, "feedback": [], "model": "gemini"}

# --- Qwen backend: a GPU inference server (horus_qwen_server.py on Kaggle) exposed
# via cloudflared. Paste its printed URL here each Kaggle session (it changes). ---
QWEN_URL = os.environ.get("QWEN_URL", "").strip()


def _image_b64(path):
    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode()


def _qwen_post(endpoint, payload):
    data = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    _tok = os.environ.get("HORUS_API_TOKEN", "").strip()
    if _tok:
        headers["Authorization"] = "Bearer " + _tok
    req = urllib.request.Request(QWEN_URL.rstrip("/") + endpoint, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode())


# Does the operator's feedback name a target to frame on? (loose heuristic)
_TARGET_WORDS = ("focus", "concentre", "cible", "vise", "regarde", "zoom", "victime",
                 "celui", "celle", "fille", "garcon", "garçon", "enfant", "homme", "femme",
                 "gauche", "droite", "centre", "milieu", "couche", "couché", "assis",
                 "blesse", "blessé", "rose", "bleu", "rouge", "vert", "pink", "blue", "red",
                 "green", "lying", "injured", "left", "right", "center", "child", "girl",
                 "boy", "man", "woman")


def _is_target(fb):
    t = (fb or "").lower()
    return any(w in t for w in _TARGET_WORDS)


_ALLOWED_IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")


def _resolve(image_path):
    """Resolve a browser-sent path safely inside ROOT (reject absolute paths and `..` escapes)."""
    if not image_path:
        image_path = "emerg.jpg"
    if os.path.isabs(image_path):
        raise ValueError("absolute paths are not allowed")
    p = os.path.realpath(os.path.join(ROOT, image_path))
    root = os.path.realpath(ROOT)
    if os.path.commonpath([p, root]) != root:
        raise ValueError("path escapes project root")
    return p


def _veto_block(scene, victims):
    # Gemini confidence is self-reported -> not calibrated.
    perception = [
        {"posture": v.get("posture"),
         **veto.perception_veto(v.get("posture_confidence", 0.0), calibrated=False)}
        for v in victims
    ]
    scene_v = veto.perception_veto(scene.get("confidence", 0.0), calibrated=False)
    temporal = veto.temporal_veto(window_module_available=False)
    return {"scene": scene_v, "perception": perception, "temporal": temporal}


def _payload(scene, counts, victims, plan):
    return {"scene": scene, "counts": counts, "victims": victims, "plan": plan,
            "veto": _veto_block(scene, victims),
            "image": os.path.relpath(STATE["image"], ROOT) if STATE["image"] else None}


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "index.html"))


def _whisper_reachable():
    # server-side health probe so whisper_enabled reflects reachability (the browser
    # cannot reach the GPU server directly). /health is auth-exempt on the GPU server.
    if not QWEN_URL:
        return False
    try:
        req = urllib.request.Request(QWEN_URL.rstrip("/") + "/health")
        with urllib.request.urlopen(req, timeout=2.5) as r:
            return bool(json.loads(r.read().decode()).get("ok"))
    except Exception:
        return False


@app.get("/config")
def config():
    # the browser never talks to the Qwen server directly; transcription is proxied via /transcribe
    return {"whisper_enabled": _whisper_reachable()}


@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    # Proxy audio to the Qwen GPU server's /transcribe, keeping its URL + token server-side.
    if not QWEN_URL:
        return JSONResponse({"error": "whisper disabled"}, status_code=200)
    raw = await audio.read()
    filename = os.path.basename(audio.filename or "audio.webm").replace('"', "").replace("\r", "").replace("\n", "")
    ctype = (audio.content_type or "application/octet-stream").replace("\r", "").replace("\n", "")
    boundary = "----horus" + uuid.uuid4().hex
    body = (("--%s\r\n" % boundary).encode()
            + ('Content-Disposition: form-data; name="audio"; filename="%s"\r\n' % filename).encode()
            + ("Content-Type: %s\r\n\r\n" % ctype).encode()
            + raw + ("\r\n--%s--\r\n" % boundary).encode())
    headers = {"Content-Type": "multipart/form-data; boundary=%s" % boundary}
    _tok = os.environ.get("HORUS_API_TOKEN", "").strip()
    if _tok:
        headers["Authorization"] = "Bearer " + _tok

    def _do():
        req = urllib.request.Request(QWEN_URL.rstrip("/") + "/transcribe", data=body, headers=headers)
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read().decode())

    try:
        return JSONResponse(await asyncio.to_thread(_do))
    except TimeoutError:
        return JSONResponse({"error": "whisper backend timeout"}, status_code=504)
    except Exception:
        return JSONResponse({"error": "whisper backend unreachable"}, status_code=502)


@app.get("/app.js")
def appjs():
    return FileResponse(os.path.join(HERE, "app.js"), media_type="application/javascript")


@app.get("/frame")
def frame(path: str = "emerg.jpg"):
    try:
        p = _resolve(path)
    except ValueError:
        return JSONResponse({"error": "invalid path"}, status_code=403)
    if os.path.splitext(p)[1].lower() not in _ALLOWED_IMG_EXT:
        return JSONResponse({"error": "not an image"}, status_code=403)
    if not os.path.isfile(p):
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(p)


@app.post("/perceive")
async def perceive(req: Request):
    body = await req.json()
    model = (body.get("model") or "gemini").lower()
    STATE["model"] = model
    try:
        image_path = _resolve(body.get("image_path"))
    except ValueError:
        return JSONResponse({"error": "invalid path"}, status_code=403)
    if not os.path.exists(image_path):
        return JSONResponse({"error": f"image not found: {image_path}"}, status_code=404)
    if model == "qwen":
        if not QWEN_URL:
            return JSONResponse({"error": "QWEN_URL vide — colle l'URL Kaggle dans server.py."}, status_code=200)
        try:
            data = _qwen_post("/perceive", {"image_b64": _image_b64(image_path)})
        except Exception as e:
            return JSONResponse({"error": "serveur Qwen injoignable : %s" % e}, status_code=200)
        STATE.update(image=image_path, model="qwen")
        return JSONResponse(data)
    if model != "gemini":
        return JSONResponse({"error": f"modèle '{model}' inconnu."}, status_code=200)
    client = nodes.get_client()
    scene = nodes.classify_scene(image_path, client)
    loc = nodes.locate_victims(image_path, client)
    victims = nodes.assess_posture(image_path, loc["victims"], client) if loc["count"] else []
    STATE.update(image=image_path, scene=scene, victims=victims,
                 counts=loc["counts"], feedback=[])
    plan = nodes.recommend_plan(image_path, scene["label"], victims, client)
    return JSONResponse(_payload(scene, loc["counts"], victims, plan))


@app.post("/respond")
async def respond(req: Request):
    body = await req.json()
    if STATE.get("model") == "qwen":
        fb = str(body.get("feedback", "")).strip()
        try:
            data = _qwen_post("/respond", {"feedback": fb})
        except Exception as e:
            return JSONResponse({"error": "serveur Qwen injoignable : %s" % e}, status_code=200)
        return JSONResponse(data)
    fb = str(body.get("feedback", "")).strip()
    if STATE["scene"] is None:
        return JSONResponse({"error": "no perception yet; call /perceive first"}, status_code=400)
    if fb:
        STATE["feedback"].append(fb)
    client = nodes.get_client()
    # perception runs ONCE; only the recommendation regenerates with feedback
    plan = nodes.recommend_plan(STATE["image"], STATE["scene"]["label"],
                                STATE["victims"], client, feedback=STATE["feedback"])
    data = _payload(STATE["scene"], STATE["counts"], STATE["victims"], plan)
    if fb and _is_target(fb):          # operator named a target -> ground it, frame on it
        try:
            box = nodes.ground_expression(STATE["image"], fb, client)
            if box:
                data["focus"] = box
        except Exception:
            pass
    return JSONResponse(data)