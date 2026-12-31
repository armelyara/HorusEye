"""
HorusEye posture fine-tune - QLoRA on Qwen2.5-VL-7B (Kaggle T4). TRAIN + EVAL in ONE run.

v2 (corrected recipe). The first run (imbalanced, 3 epochs) HURT the critical case:
lying recall 0.73 -> 0.55, lying/smoke 0.82 -> 0.45, and over-confidence got worse.
Two changes only, so the effect is attributable:
  (1) BALANCED classes  : oversample the minority postures to the majority count
                          (train imbalance was sitting 231 >> lying 135 -> sitting bias).
  (2) ONE epoch         : 3 epochs overfit 528 crops and erased the pretrained prior.
Everything else (LR 1e-4, r=16, target = posture WORD only) is unchanged.

This script also EVALUATES in the same process (zero-shot base vs fine-tuned) so the
adapter can never be lost between a separate train and eval step. Real confidence =
softmax over the three candidate-word log-likelihoods (calibratable), not self-reported.

Data: upload finetune_posture/{crops, train.jsonl, val.jsonl} as a Kaggle dataset,
point DATA_DIR at it. Kaggle: GPU T4 ON, Internet ON. Do NOT click Save Version until
the whole run finishes (that restarts the kernel and wipes /kaggle/working).
  pip install -U "transformers>=4.49" peft bitsandbytes accelerate qwen-vl-utils
"""

import os, json, csv, random, shutil
from collections import Counter
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from transformers import (
    Qwen2_5_VLForConditionalGeneration, AutoProcessor,
    BitsAndBytesConfig, TrainingArguments, Trainer,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from qwen_vl_utils import process_vision_info

import transformers
print("transformers", transformers.__version__)

# ---------------- CONFIG ----------------
MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
DATA_DIR = "/kaggle/input/horuseye-posture-crops"   # <- adjust to your dataset
OUT_DIR = "/kaggle/working/posture_lora_bal"
POSTURES = ["standing", "sitting", "lying"]
TRAIN_PROMPT = ("Classify the body posture of the person in this image as "
                "exactly one of: standing, sitting, lying. Answer with one word.")
MIN_PIXELS, MAX_PIXELS = 128 * 28 * 28, 512 * 28 * 28

# ---------------- MODEL (4-bit) ----------------
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16,
                         bnb_4bit_use_double_quant=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL, quantization_config=bnb, torch_dtype=torch.float16, device_map={"": 0})
processor = AutoProcessor.from_pretrained(MODEL, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
DEV = next(model.parameters()).device

# ---------------- EVAL (shared, in-process) ----------------
VAL_ROWS = [json.loads(l) for l in open(os.path.join(DATA_DIR, "val.jsonl"))]


@torch.no_grad()
def _predict(m, image_path):
    """Score the 3 candidate words; return (pred, confidence). Real confidence."""
    user = [{"role": "user", "content": [{"type": "image", "image": image_path},
                                         {"type": "text", "text": TRAIN_PROMPT}]}]
    prompt_text = processor.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
    imgs, _ = process_vision_info(user)
    p_in = processor(text=[prompt_text], images=imgs, return_tensors="pt").to(DEV)
    plen = p_in.input_ids.shape[1]
    scores = []
    for w in POSTURES:
        full = user + [{"role": "assistant", "content": [{"type": "text", "text": w}]}]
        ft = processor.apply_chat_template(full, tokenize=False, add_generation_prompt=False)
        f_in = processor(text=[ft], images=imgs, return_tensors="pt").to(DEV)
        ans = f_in.input_ids[0, plen:]
        logits = m(**f_in).logits[0]
        lp = torch.log_softmax(logits[plen - 1:-1].float(), dim=-1)
        scores.append(lp[torch.arange(len(ans)), ans].sum().item())
    t = torch.tensor(scores)
    probs = torch.softmax(t, dim=0).tolist()
    i = int(t.argmax())
    return POSTURES[i], probs[i]


def _run_eval(m, tag):
    m.eval()
    recs = []
    for r in VAL_ROWS:
        pred, conf = _predict(m, os.path.join(DATA_DIR, r["image"]))
        recs.append({"image": r["image"], "cond": r["condition"], "truth": r["posture"],
                     "pred": pred, "correct": int(pred == r["posture"]), "conf": conf})
    acc = lambda s: sum(x["correct"] for x in s) / len(s) if s else float("nan")
    print(f"\n===== {tag} =====")
    print(f"overall acc {acc(recs):.3f} (n={len(recs)})")
    for c in ["clean", "fog", "smoke", "thermal"]:
        print(f"  {c:5s} acc {acc([x for x in recs if x['cond']==c]):.3f}")
    print("  -- lying only, by condition (the critical cell) --")
    for c in ["clean", "fog", "smoke", "thermal"]:
        sub = [x for x in recs if x["cond"] == c and x["truth"] == "lying"]
        print(f"     lying/{c:5s} acc {acc(sub):.3f} (n={len(sub)})")
    rr = [x["conf"] for x in recs if x["correct"]]
    ww = [x["conf"] for x in recs if not x["correct"]]
    print(f"  calibration: conf correct={sum(rr)/len(rr):.3f} | "
          f"wrong={(sum(ww)/len(ww)) if ww else float('nan'):.3f}")
    return recs


# ---- zero-shot BEFORE attaching LoRA (base model = the baseline we must beat) ----
print("\n[eval] zero-shot baseline...")
zs = _run_eval(model, "ZERO-SHOT (base)")

# ---------------- PREPARE + LoRA ----------------
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model.config.use_cache = False
lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora)
model.print_trainable_parameters()


# ---------------- DATASET ----------------
class PostureDataset(Dataset):
    def __init__(self, jsonl, base, balance=False):
        rows = [json.loads(l) for l in open(jsonl)]
        self.base = base
        if balance:
            # oversample each minority posture (with replacement) to the majority count,
            # so the model is not pushed toward the dominant class (sitting)
            by = {}
            for r in rows:
                by.setdefault(r["posture"], []).append(r)
            target = max(len(v) for v in by.values())
            rng = random.Random(42)
            bal = []
            for rs in by.values():
                full = rs * (target // len(rs))
                full += rng.sample(rs, target - len(full))   # top up to target
                bal += full
            rng.shuffle(bal)
            self.rows = bal
            print("balanced train:", dict(Counter(r["posture"] for r in self.rows)))
        else:
            self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = os.path.join(self.base, r["image"])
        user = {"role": "user", "content": [
            {"type": "image", "image": img}, {"type": "text", "text": TRAIN_PROMPT}]}
        answer = {"role": "assistant", "content": [{"type": "text", "text": r["posture"]}]}

        full = processor.apply_chat_template([user, answer], tokenize=False,
                                             add_generation_prompt=False)
        prompt = processor.apply_chat_template([user], tokenize=False,
                                               add_generation_prompt=True)
        images, _ = process_vision_info([user, answer])
        enc = processor(text=[full], images=images, return_tensors="pt", padding=False)
        # same image -> identical visual-token expansion, so prompt length is valid
        enc_p = processor(text=[prompt], images=images, return_tensors="pt", padding=False)
        prompt_len = enc_p["input_ids"].shape[1]

        labels = enc["input_ids"].clone()
        labels[:, :prompt_len] = -100          # train only on the answer tokens
        return {
            "input_ids": enc["input_ids"][0],
            "attention_mask": enc["attention_mask"][0],
            "labels": labels[0],
            "pixel_values": enc["pixel_values"],
            "image_grid_thw": enc["image_grid_thw"],
        }


PAD = processor.tokenizer.pad_token_id


def collate(batch):
    return {
        "input_ids": pad_sequence([b["input_ids"] for b in batch], batch_first=True, padding_value=PAD),
        "attention_mask": pad_sequence([b["attention_mask"] for b in batch], batch_first=True, padding_value=0),
        "labels": pad_sequence([b["labels"] for b in batch], batch_first=True, padding_value=-100),
        "pixel_values": torch.cat([b["pixel_values"] for b in batch], dim=0),
        "image_grid_thw": torch.cat([b["image_grid_thw"] for b in batch], dim=0),
    }


train_ds = PostureDataset(os.path.join(DATA_DIR, "train.jsonl"), DATA_DIR, balance=True)
print(f"train {len(train_ds)} (balanced) | val {len(VAL_ROWS)}")

# ---------------- TRAIN ----------------
args = TrainingArguments(
    output_dir=OUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,      # effective batch 8
    num_train_epochs=1,                 # v2: 1 epoch (was 3 -> overfit)
    learning_rate=1e-4,
    logging_steps=10,
    fp16=True,
    optim="paged_adamw_8bit",
    gradient_checkpointing=True,
    remove_unused_columns=False,        # keep pixel_values etc.
    report_to="none",
)

trainer = Trainer(model=model, args=args, train_dataset=train_ds, data_collator=collate)
model.enable_input_require_grads()      # needed for grad checkpointing + k-bit
trainer.train()

model.save_pretrained(OUT_DIR)
processor.save_pretrained(OUT_DIR)
print(f"LoRA adapter saved to {OUT_DIR}")

# ---------------- EVAL fine-tuned + compare ----------------
print("\n[eval] fine-tuned...")
model.config.use_cache = True
ft = _run_eval(model, "FINE-TUNED (balanced, 1 epoch)")

with open("/kaggle/working/eval_results_bal.csv", "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["model", "image", "cond", "truth", "pred", "correct", "conf"])
    for tag, recs in [("zero_shot", zs), ("fine_tuned", ft)]:
        for x in recs:
            wr.writerow([tag, x["image"], x["cond"], x["truth"], x["pred"], x["correct"], f"{x['conf']:.4f}"])
print("saved /kaggle/working/eval_results_bal.csv")

# zip the adapter so it can be downloaded even without Save Version
shutil.make_archive("/kaggle/working/posture_lora_bal", "zip", OUT_DIR)
print("zipped /kaggle/working/posture_lora_bal.zip")
