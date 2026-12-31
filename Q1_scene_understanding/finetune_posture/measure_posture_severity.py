"""
Posture of the BASE Qwen2.5-VL-7B across THERMAL SEVERITIES.

Question: is thermal_0.5 just unrealistically harsh? We sweep add_thermal at
0 / 0.25 / 0.5 / 0.75 / 1.0 over the already-uploaded CLEAN crops (one per scene)
and read posture (no adapter), to see where it breaks. If 0.25 is fine, the
"posture-thermal weakness" was an artifact of a too-strong degradation.

Self-contained for Kaggle: needs ONLY the posture dataset already attached
(clean crops + train/val.jsonl). Finds files by basename, robust to nesting.
GPU T4 ON, Internet ON. Scoring = teacher-forced 3-word log-likelihood (same as
eval_posture.py), so numbers are comparable to the FT eval.
"""

import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers", "accelerate",
                "bitsandbytes", "qwen-vl-utils", "pillow", "opencv-python-headless"], check=False)

import os, json, numpy as np, cv2, torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info

np.random.seed(0)   # reproducible sensor noise
MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
POSTURES = ["standing", "sitting", "lying"]
PROMPT = ("Classify the body posture of the person in this image as "
          "exactly one of: standing, sitting, lying. Answer with one word.")
SEVERITIES = [0.0, 0.25, 0.5, 0.75, 1.0]
MIN_PIXELS, MAX_PIXELS = 128 * 28 * 28, 512 * 28 * 28

# ---- add_thermal: VERBATIM from RQ1_visual_grouding/degradation_pipeline.py ----
def add_thermal(image, severity):
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    power = 1.5 + (severity * 1.5)
    gray_thermal = np.power(gray, power)
    gray_thermal = (gray_thermal * 255).astype(np.uint8)
    thermal = cv2.applyColorMap(gray_thermal, cv2.COLORMAP_MAGMA)
    blur_size = int(3 * severity) * 2 + 1
    if blur_size > 1:
        bloom = cv2.GaussianBlur(thermal, (blur_size, blur_size), 0)
        thermal = cv2.addWeighted(thermal, 0.8, bloom, 0.2 * severity, 0)
    if severity > 0.2:
        f = int(3 + (severity * 4))
        small = cv2.resize(thermal, (w // f, h // f), interpolation=cv2.INTER_LINEAR)
        thermal = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    noise_level = 20 * severity
    if noise_level > 0:
        noise = np.random.normal(0, noise_level, thermal.shape).astype(np.float32)
        thermal = np.clip(thermal.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return thermal   # BGR

# ---- locate clean crops + labels (robust to Kaggle nesting: match by basename) ----
def build_png_index():
    idx = {}
    for base in ("/kaggle/input", "/kaggle/working"):
        for root, _, files in os.walk(base):
            for f in files:
                if f.endswith(".png"):
                    idx.setdefault(f, os.path.join(root, f))
    return idx

def load_clean_samples():
    idx = build_png_index()
    jsonls = []
    for base in ("/kaggle/input", "/kaggle/working"):
        for root, _, files in os.walk(base):
            for f in ("train.jsonl", "val.jsonl"):
                if f in files:
                    jsonls.append(os.path.join(root, f))
    seen, samples = set(), []
    for jp in jsonls:
        for line in open(jp):
            r = json.loads(line)
            if r.get("condition") != "clean":
                continue
            bn = os.path.basename(r["image"])
            if bn in seen or bn not in idx:
                continue
            seen.add(bn)
            samples.append((idx[bn], r["posture"].lower()))
    return samples

# ---- model ----
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
print("loading base Qwen2.5-VL-7B (4-bit)...")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL, quantization_config=bnb, torch_dtype=torch.float16, device_map={"": 0})
model.eval()
processor = AutoProcessor.from_pretrained(MODEL, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
DEV = next(model.parameters()).device

@torch.no_grad()
def predict(pil):
    user = [{"role": "user", "content": [{"type": "image", "image": pil},
                                         {"type": "text", "text": PROMPT}]}]
    pt = processor.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
    imgs, _ = process_vision_info(user)
    p_in = processor(text=[pt], images=imgs, return_tensors="pt").to(DEV)
    plen = p_in.input_ids.shape[1]
    scores = []
    for wd in POSTURES:
        full = user + [{"role": "assistant", "content": [{"type": "text", "text": wd}]}]
        ft = processor.apply_chat_template(full, tokenize=False, add_generation_prompt=False)
        f_in = processor(text=[ft], images=imgs, return_tensors="pt").to(DEV)
        ans = f_in.input_ids[0, plen:]
        logits = model(**f_in).logits[0]
        lp = torch.log_softmax(logits[plen - 1:-1].float(), dim=-1)
        scores.append(lp[torch.arange(len(ans)), ans].sum().item())
    t = torch.tensor(scores)
    probs = torch.softmax(t, 0).tolist()
    i = int(t.argmax())
    return POSTURES[i], probs[i]

# ---- run ----
samples = load_clean_samples()
n_ly = sum(1 for _, p in samples if p == "lying")
print(f"clean scenes: {len(samples)}  (lying={n_ly})")
if not samples:
    raise SystemExit("No clean crops found. Is the posture dataset attached?")

print("\nsev  | overall | lying            | conf correct/wrong")
print("-----+---------+------------------+-------------------")
for sev in SEVERITIES:
    recs = []
    for path, truth in samples:
        if sev == 0.0:
            pil = Image.open(path).convert("RGB")
        else:
            bgr = cv2.imread(path)
            th = add_thermal(bgr, sev)
            pil = Image.fromarray(cv2.cvtColor(th, cv2.COLOR_BGR2RGB))
        pred, conf = predict(pil)
        recs.append((pred == truth, conf, truth))
    acc = sum(c for c, _, _ in recs) / len(recs)
    ly = [(c, cf) for c, cf, t in recs if t == "lying"]
    lyacc = sum(c for c, _ in ly) / len(ly) if ly else float("nan")
    rc = [cf for c, cf, _ in recs if c]
    wc = [cf for c, cf, _ in recs if not c]
    cr = sum(rc) / len(rc) if rc else float("nan")
    cw = sum(wc) / len(wc) if wc else float("nan")
    tag = " (clean)" if sev == 0.0 else ""
    print(f"{sev:.2f} | {acc:.3f}   | {lyacc:.3f} (n={len(ly):2d})     | {cr:.2f}/{cw:.2f}{tag}")

print("\nLecture : si l'acc (surtout lying) remonte fort quand la severity baisse,")
print("alors thermal_0.5 etait trop dur et 0.25 est le niveau realiste a viser.")
