"""
HorusEye calibration - dump BASE-model 3-class logits on val (Kaggle T4).

Produces val_logits.csv: [image, cond, truth, s_standing, s_sitting, s_lying]
where s_* = teacher-forced log-likelihood of each candidate word (pre-softmax score).
Temperature scaling and ECE are fit OFF-GPU from this file (no GPU needed for that part).

Base model only - no fine-tuning: the two fine-tune experiments showed FT does not help
the critical case, so we calibrate the base model's own confidence instead.

Kaggle: GPU T4 ON, Internet ON. Same deps as before. ~8 min.
"""
import os, json, csv, torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
DATA_DIR = "/kaggle/input/horuseye-posture-crops"   # <- adjust to your dataset
POSTURES = ["standing", "sitting", "lying"]
PROMPT = ("Classify the body posture of the person in this image as "
          "exactly one of: standing, sitting, lying. Answer with one word.")
MIN_PIXELS, MAX_PIXELS = 128 * 28 * 28, 512 * 28 * 28

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL, quantization_config=bnb, torch_dtype=torch.float16, device_map={"": 0}).eval()
processor = AutoProcessor.from_pretrained(MODEL, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
DEV = next(model.parameters()).device


@torch.no_grad()
def scores(image_path):
    """Pre-softmax log-likelihood score for each of the 3 candidate words."""
    user = [{"role": "user", "content": [{"type": "image", "image": image_path},
                                         {"type": "text", "text": PROMPT}]}]
    pt = processor.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
    imgs, _ = process_vision_info(user)
    p_in = processor(text=[pt], images=imgs, return_tensors="pt").to(DEV)
    plen = p_in.input_ids.shape[1]
    out = []
    for w in POSTURES:
        full = user + [{"role": "assistant", "content": [{"type": "text", "text": w}]}]
        ft = processor.apply_chat_template(full, tokenize=False, add_generation_prompt=False)
        f_in = processor(text=[ft], images=imgs, return_tensors="pt").to(DEV)
        ans = f_in.input_ids[0, plen:]
        logits = model(**f_in).logits[0]
        lp = torch.log_softmax(logits[plen - 1:-1].float(), dim=-1)
        out.append(lp[torch.arange(len(ans)), ans].sum().item())
    return out


rows = [json.loads(l) for l in open(os.path.join(DATA_DIR, "val.jsonl"))]
with open("/kaggle/working/val_logits.csv", "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["image", "cond", "truth", "s_standing", "s_sitting", "s_lying"])
    for i, r in enumerate(rows):
        s = scores(os.path.join(DATA_DIR, r["image"]))
        wr.writerow([r["image"], r["condition"], r["posture"]] + [f"{x:.5f}" for x in s])
        if i % 20 == 0:
            print(i, "/", len(rows))
print("saved /kaggle/working/val_logits.csv")
