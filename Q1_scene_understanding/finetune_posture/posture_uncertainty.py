"""
Posture uncertainty flag for Horus (base Qwen2.5-VL-7B, NO adapter).

Principle (founding): Horus informs fully but flags uncertainty. The FT does not
fix posture under thermal and the signal degrades at every severity, so instead
of asserting a wrong posture we ABSTAIN when confidence is low.

This builds the operating point: a SINGLE confidence threshold tau. If
max-prob(posture) >= tau -> report the posture; else -> "posture unclear".
With one tau applied everywhere: in clear imagery Horus asserts often and is
right; under thermal it abstains often (low coverage) but stays reliable when it
does assert. We print the coverage vs selective-accuracy curve per severity and
recommend tau for a target selective accuracy (default 0.90).

Confidence = softmax over the 3 teacher-forced word log-likelihoods (same scoring
as eval_posture.py). Self-contained for Kaggle: needs only the posture dataset
(clean crops + jsonl) attached. GPU T4 ON, Internet ON. Saves posture_conf.csv.
"""

import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers", "accelerate",
                "bitsandbytes", "qwen-vl-utils", "pillow", "opencv-python-headless"], check=False)

import os, json, csv, numpy as np, cv2, torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info

np.random.seed(0)
MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
POSTURES = ["standing", "sitting", "lying"]
PROMPT = ("Classify the body posture of the person in this image as "
          "exactly one of: standing, sitting, lying. Answer with one word.")
SEVERITIES = [0.0, 0.25, 0.5]        # clear + realistic thermal range
TARGET_SACC = 0.90                   # when Horus asserts, aim for >= this accuracy
MIN_PIXELS, MAX_PIXELS = 128 * 28 * 28, 512 * 28 * 28

# ---- add_thermal: VERBATIM from degradation_pipeline.py ----
def add_thermal(image, severity):
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    power = 1.5 + (severity * 1.5)
    gt = np.power(gray, power); gt = (gt * 255).astype(np.uint8)
    thermal = cv2.applyColorMap(gt, cv2.COLORMAP_MAGMA)
    bs = int(3 * severity) * 2 + 1
    if bs > 1:
        bloom = cv2.GaussianBlur(thermal, (bs, bs), 0)
        thermal = cv2.addWeighted(thermal, 0.8, bloom, 0.2 * severity, 0)
    if severity > 0.2:
        f = int(3 + (severity * 4))
        small = cv2.resize(thermal, (w // f, h // f), interpolation=cv2.INTER_LINEAR)
        thermal = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    nl = 20 * severity
    if nl > 0:
        noise = np.random.normal(0, nl, thermal.shape).astype(np.float32)
        thermal = np.clip(thermal.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return thermal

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
            seen.add(bn); samples.append((idx[bn], r["posture"].lower()))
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
    t = torch.tensor(scores); probs = torch.softmax(t, 0).tolist(); i = int(t.argmax())
    return POSTURES[i], float(probs[i])

# ---- collect per-sample ----
samples = load_clean_samples()
print(f"clean scenes: {len(samples)} (lying={sum(1 for _,p in samples if p=='lying')})")
rows = []
for sev in SEVERITIES:
    for path, truth in samples:
        if sev == 0.0:
            pil = Image.open(path).convert("RGB")
        else:
            pil = Image.fromarray(cv2.cvtColor(add_thermal(cv2.imread(path), sev), cv2.COLOR_BGR2RGB))
        pred, conf = predict(pil)
        rows.append({"severity": sev, "truth": truth, "pred": pred,
                     "conf": conf, "correct": int(pred == truth)})
with open("/kaggle/working/posture_conf.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=["severity", "truth", "pred", "conf", "correct"])
    wr.writeheader(); wr.writerows(rows)
print("saved /kaggle/working/posture_conf.csv")

# ---- risk-coverage analysis (single tau for all conditions) ----
TAUS = [round(x, 2) for x in np.arange(0.40, 0.96, 0.05)]
def cov_sacc(subset, tau):
    conf = [r for r in subset if r["conf"] >= tau]
    cov = len(conf) / len(subset) if subset else 0.0
    sacc = np.mean([r["correct"] for r in conf]) if conf else float("nan")
    return cov, sacc

print("\n=== Risk-coverage (pooled over all severities) ===")
print("tau  | coverage | selective_acc  (= accuracy WHEN Horus asserts)")
best_tau = None
for tau in TAUS:
    cov, sacc = cov_sacc(rows, tau)
    mark = ""
    if best_tau is None and not np.isnan(sacc) and sacc >= TARGET_SACC:
        best_tau = tau; mark = "  <- first tau with selective_acc >= %.2f" % TARGET_SACC
    print(f"{tau:.2f} |  {cov:.2f}    |  {sacc:.3f}{mark}")

tau = best_tau if best_tau is not None else 0.75
print(f"\n=== Operating point tau = {tau:.2f} — per severity ===")
print("severity | coverage (Horus affirme) | selective_acc | lying coverage/sacc")
for sev in SEVERITIES:
    sub = [r for r in rows if r["severity"] == sev]
    cov, sacc = cov_sacc(sub, tau)
    ly = [r for r in sub if r["truth"] == "lying"]
    lcov, lsacc = cov_sacc(ly, tau)
    print(f"{sev:.2f}     |  {cov:.2f}                   |  {sacc:.3f}      |  {lcov:.2f} / {lsacc:.3f}")

print(f"\nRegle Horus : si max-prob(posture) >= {tau:.2f} -> affirme ; sinon -> 'posture incertaine'.")
print("Lecture : en clair, forte couverture + forte precision ; en thermal, Horus")
print("s'abstient souvent (couverture basse) mais reste fiable quand il affirme.")
