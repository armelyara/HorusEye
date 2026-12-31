"""
HorusEye posture fine-tune - EVAL (Kaggle T4).

Compares ZERO-SHOT (base Qwen2.5-VL-7B) vs the QLoRA FINE-TUNED adapter on the
held-out val scenes (clean/fog/smoke), with REAL confidence read from the model.

For each crop we score the three candidate words (standing/sitting/lying) by
teacher-forced log-likelihood, softmax over the three -> prediction = argmax,
confidence = max prob. This is the honest confidence (calibratable), NOT the
self-reported "1.0" the model emits when asked out loud.

Run in the SAME Kaggle session right after training (adapter still in
/kaggle/working/posture_lora). If a new session, point ADAPTER at your saved
output. GPU T4 ON, Internet ON. Same pip install as training.
"""

import os, json, csv, collections
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel
from qwen_vl_utils import process_vision_info

MODEL   = "Qwen/Qwen2.5-VL-7B-Instruct"
DATA_DIR = "/kaggle/input/horuseye-posture-crops"   # <- same as training
ADAPTER = "/kaggle/working/posture_lora"            # <- the trained adapter
VAL     = os.path.join(DATA_DIR, "val.jsonl")
POSTURES = ["standing", "sitting", "lying"]
PROMPT = ("Classify the body posture of the person in this image as "
          "exactly one of: standing, sitting, lying. Answer with one word.")
MIN_PIXELS, MAX_PIXELS = 128*28*28, 512*28*28

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16,
                         bnb_4bit_use_double_quant=True)
print("loading base model (4-bit)...")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL, quantization_config=bnb, torch_dtype=torch.float16, device_map={"": 0})
model.eval()
processor = AutoProcessor.from_pretrained(MODEL, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)

def _images(messages):
    out = process_vision_info(messages)
    return out[0]  # image_inputs (first element whatever the version returns)

@torch.no_grad()
def predict(m, image_path):
    """Return (pred_word, confidence, {word: prob}) by scoring the 3 candidates."""
    user = [{"role": "user", "content": [{"type": "image", "image": image_path},
                                         {"type": "text", "text": PROMPT}]}]
    prompt_text = processor.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
    imgs = _images(user)
    p_in = processor(text=[prompt_text], images=imgs, return_tensors="pt").to(m.device)
    prompt_len = p_in.input_ids.shape[1]

    scores = []
    for w in POSTURES:
        full = user + [{"role": "assistant", "content": [{"type": "text", "text": w}]}]
        full_text = processor.apply_chat_template(full, tokenize=False, add_generation_prompt=False)
        f_in = processor(text=[full_text], images=imgs, return_tensors="pt").to(m.device)
        ans_ids = f_in.input_ids[0, prompt_len:]
        logits = m(**f_in).logits[0]                      # (seq, vocab)
        lp = torch.log_softmax(logits[prompt_len-1:-1].float(), dim=-1)
        score = lp[torch.arange(len(ans_ids)), ans_ids].sum().item()
        scores.append(score)
    t = torch.tensor(scores)
    probs = torch.softmax(t, dim=0).tolist()
    i = int(t.argmax())
    return POSTURES[i], probs[i], dict(zip(POSTURES, probs))

rows = [json.loads(l) for l in open(VAL)]

def run(m, tag):
    recs = []
    for r in rows:
        path = os.path.join(DATA_DIR, r["image"])
        pred, conf, _ = predict(m, path)
        recs.append({"image": r["image"], "cond": r["condition"], "truth": r["posture"],
                     "pred": pred, "correct": int(pred == r["posture"]), "conf": conf})
    # overall + by condition
    def acc(sub): return sum(x["correct"] for x in sub)/len(sub) if sub else float("nan")
    print(f"\n===== {tag} =====")
    print(f"overall acc: {acc(recs):.3f}  (n={len(recs)})")
    for c in ["clean", "fog", "smoke", "thermal"]:
        sub = [x for x in recs if x["cond"] == c]
        mc = sum(x["conf"] for x in sub)/len(sub)
        print(f"  {c:5s}  acc {acc(sub):.3f}  mean_conf {mc:.3f}")
    print("  -- lying only, by condition (the critical cell) --")
    for c in ["clean", "fog", "smoke", "thermal"]:
        sub = [x for x in recs if x["cond"] == c and x["truth"] == "lying"]
        if sub:
            mc = sum(x["conf"] for x in sub)/len(sub)
            print(f"     lying/{c:5s}  acc {acc(sub):.3f}  mean_conf {mc:.3f}  (n={len(sub)})")
    # calibration: mean conf when right vs wrong
    right = [x["conf"] for x in recs if x["correct"]]
    wrong = [x["conf"] for x in recs if not x["correct"]]
    print(f"  calibration: mean_conf correct={sum(right)/len(right):.3f} | "
          f"wrong={ (sum(wrong)/len(wrong)) if wrong else float('nan'):.3f}  "
          f"(good = clearly lower when wrong)")
    return recs

zs = run(model, "ZERO-SHOT (base)")
print("\nloading adapter...")
ft_model = PeftModel.from_pretrained(model, ADAPTER)
ft_model.eval()
ft = run(ft_model, "FINE-TUNED (QLoRA)")

# save per-crop results for the record
with open("/kaggle/working/eval_results.csv", "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["model","image","cond","truth","pred","correct","conf"])
    for tag, recs in [("zero_shot", zs), ("fine_tuned", ft)]:
        for x in recs:
            wr.writerow([tag, x["image"], x["cond"], x["truth"], x["pred"], x["correct"], f"{x['conf']:.4f}"])
print("\nsaved /kaggle/working/eval_results.csv")
