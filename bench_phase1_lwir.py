#!/usr/bin/env python3
"""
bench_phase1_lwir.py - HorusEye Phase-1 benchmark on REAL LWIR (LLVIP).

Compares Qwen2.5-VL-7B vs Qwen3-VL-8B at open-vocabulary *person* detection on
aligned visible / infrared pairs, WITHOUT fine-tuning. Run the two models in
SEPARATE processes (one --model per call) so a single T4 (~16 GB) never holds both.

LLVIP is 8-bit, mostly nocturnal, single class 'person', and has NO posture
labels -> this script measures DETECTION/GROUNDING only. Posture (full /
crop_padded / full_with_box) is OUT OF SCOPE here; it needs a clean posture
subset and a separate bench.

Two things the human must confirm (do NOT assume):
  1. The box convention of each model -> use --smoke-check 5 and LOOK at the overlays.
  2. The transformers version that ships Qwen3-VL -> see the KAGGLE block at the bottom.
"""
import os, sys, json, time, math, argparse, hashlib, random, statistics, re, glob
import xml.etree.ElementTree as ET

MODELS = {"qwen25-7b": "Qwen/Qwen2.5-VL-7B-Instruct",
          "qwen3-8b":  "Qwen/Qwen3-VL-8B-Instruct"}
MODALITIES = ("rgb", "ir", "rgb+ir")
IOU_THR = 0.5
FACTOR = 28
MIN_PIXELS = 256 * 28 * 28      # identical for both models (logged in every record)
MAX_PIXELS = 1280 * 28 * 28

PROMPT = ("You are an emergency-rescue drone vision system. Find EVERY person visible "
          "in the image(s). Return STRICT JSON only, no prose: "
          '{"persons":[{"bbox_2d":[x1,y1,x2,y2]}]} where x1,y1,x2,y2 are pixel '
          "coordinates (top-left, bottom-right) in the image you were given. "
          'If no person is visible return {"persons":[]}.')

# ----------------------------- geometry -----------------------------
def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
          + max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1]) - inter)
    return inter / ua if ua > 0 else 0.0

def greedy_match(preds, gts):
    """Greedy IoU matching at IOU_THR. Returns (tp, matched_ious)."""
    used = [False] * len(gts); tp = 0; mi = []
    for p in preds:
        best, bj = IOU_THR, -1
        for j, g in enumerate(gts):
            if used[j]:
                continue
            v = iou(p, g)
            if v >= best:
                best, bj = v, j
        if bj >= 0:
            used[bj] = True; tp += 1; mi.append(best)
    return tp, mi

def smart_resize(h, w, factor=FACTOR, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS):
    hb = max(factor, round(h / factor) * factor)
    wb = max(factor, round(w / factor) * factor)
    if hb * wb > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        hb = max(factor, math.floor(h / beta / factor) * factor)
        wb = max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb = math.ceil(h * beta / factor) * factor
        wb = math.ceil(w * beta / factor) * factor
    return hb, wb

def rescale_boxes(boxes, orig_w, orig_h, convention):
    """Map model-space boxes to ORIGINAL-image pixels per the chosen convention."""
    out = []
    if convention == "normalized_1000":
        for x1, y1, x2, y2 in boxes:
            out.append([x1/1000.0*orig_w, y1/1000.0*orig_h, x2/1000.0*orig_w, y2/1000.0*orig_h])
    elif convention == "resized_pixels":          # Qwen2.5-VL default (bbox in resized frame)
        rh, rw = smart_resize(orig_h, orig_w)
        sx, sy = orig_w / rw, orig_h / rh
        for x1, y1, x2, y2 in boxes:
            out.append([x1*sx, y1*sy, x2*sx, y2*sy])
    else:                                          # raw_pixels: already original pixels
        out = [list(b) for b in boxes]
    return out

def parse_persons(text):
    """Extract [[x1,y1,x2,y2],...] from the model's JSON. None => parse failure."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    boxes = []
    for p in d.get("persons", []):
        b = p.get("bbox_2d") or p.get("bbox") or p.get("box_2d")
        if b and len(b) == 4:
            try:
                boxes.append([float(v) for v in b])
            except (TypeError, ValueError):
                pass
    return boxes

# ----------------------------- dataset -----------------------------
def _index(dirpath, exts=(".jpg", ".jpeg", ".png", ".bmp")):
    d = {}
    for p in glob.glob(os.path.join(dirpath, "**", "*"), recursive=True):
        if os.path.splitext(p)[1].lower() in exts:
            d[os.path.splitext(os.path.basename(p))[0]] = p
    return d

def build_manifest(dataset_dir, n, seed, out_path):
    vis = _index(os.path.join(dataset_dir, "visible"))
    ir = _index(os.path.join(dataset_dir, "infrared"))
    ann_dir = (os.path.join(dataset_dir, "Annotations")
               if os.path.isdir(os.path.join(dataset_dir, "Annotations"))
               else dataset_dir)
    xml = {os.path.splitext(os.path.basename(p))[0]: p
           for p in glob.glob(os.path.join(ann_dir, "**", "*.xml"), recursive=True)}
    ids = sorted(set(vis) & set(ir) & set(xml))
    if not ids:
        sys.exit("No aligned visible/infrared/xml triplets found under %s "
                 "(expected visible/, infrared/, Annotations/)." % dataset_dir)
    random.Random(seed).shuffle(ids)
    ids = ids[:n]
    items = [{"id": i, "visible": vis[i], "infrared": ir[i], "xml": xml[i]} for i in ids]
    payload = {"seed": seed, "n": len(items), "dataset_dir": os.path.abspath(dataset_dir), "items": items}
    blob = json.dumps(payload, sort_keys=True).encode()
    payload["manifest_hash"] = hashlib.sha256(blob).hexdigest()[:16]
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print("manifest: %s  (n=%d, hash=%s)" % (out_path, len(items), payload["manifest_hash"]))
    return payload

def gt_boxes(xml_path):
    boxes = []
    root = ET.parse(xml_path).getroot()
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower()
        if name and name != "person":
            continue
        bb = obj.find("bndbox")
        if bb is None:
            continue
        boxes.append([float(bb.findtext("xmin")), float(bb.findtext("ymin")),
                      float(bb.findtext("xmax")), float(bb.findtext("ymax"))])
    return boxes

# ----------------------------- model -----------------------------
def load_model(key):
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig
    try:
        from transformers import AutoModelForImageTextToText as AutoVLM
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLM
    model_id = MODELS[key]
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16,
                               bnb_4bit_use_double_quant=True)
    proc = AutoProcessor.from_pretrained(model_id, min_pixels=MIN_PIXELS,
                                         max_pixels=MAX_PIXELS, trust_remote_code=True)
    model = AutoVLM.from_pretrained(model_id, quantization_config=quant,
                                    device_map={"": 0}, trust_remote_code=True)
    model.eval()
    return model, proc, model_id

def generate(model, proc, pil_images, prompt):
    import torch
    content = [{"type": "image", "image": im} for im in pil_images]
    content.append({"type": "text", "text": prompt})
    msgs = [{"role": "user", "content": content}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = proc(text=[text], images=pil_images, return_tensors="pt").to(model.device)
    n_in = int(inp.input_ids.shape[1])
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=512, do_sample=False)
    dt = time.time() - t0
    gen = out[:, inp.input_ids.shape[1]:]
    txt = proc.batch_decode(gen, skip_special_tokens=True)[0]
    return txt, n_in, int(gen.shape[1]), dt

# ----------------------------- run -----------------------------
def done_ids(jsonl):
    seen = set()
    if os.path.exists(jsonl):
        for line in open(jsonl):
            try:
                r = json.loads(line); seen.add((r["id"], r["modality"]))
            except Exception:
                pass
    return seen

def run(args):
    import torch
    from PIL import Image
    man = json.load(open(args.manifest))
    model, proc, model_id = load_model(args.model)
    import transformers
    meta = {"model": args.model, "model_id": model_id,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS,
            "box_convention": args.box_convention, "manifest_hash": man.get("manifest_hash")}
    os.makedirs(args.out_dir, exist_ok=True)
    jsonl = os.path.join(args.out_dir, "bench_%s.jsonl" % args.model)
    with open(os.path.join(args.out_dir, "meta_%s.json" % args.model), "w") as f:
        json.dump(meta, f, indent=2)
    print("meta:", json.dumps(meta))

    items = man["items"]
    if args.smoke_check:
        items = items[:args.smoke_check]
    elif args.limit:
        items = items[:args.limit]
    seen = set() if args.smoke_check else done_ids(jsonl)

    for it in items:
        rgb = Image.open(it["visible"]).convert("RGB")
        ir = Image.open(it["infrared"]).convert("RGB")
        W, H = rgb.size
        gts = gt_boxes(it["xml"])
        for modality in MODALITIES:
            if (it["id"], modality) in seen:
                continue
            imgs = {"rgb": [rgb], "ir": [ir], "rgb+ir": [rgb, ir]}[modality]
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            try:
                txt, n_in, n_out, dt = generate(model, proc, imgs, PROMPT)
            except Exception as e:
                rec = {**meta, "id": it["id"], "modality": modality, "error": repr(e)}
                _append(jsonl, rec); print("ERR", it["id"], modality, e); continue
            raw = parse_persons(txt)
            parse_fail = raw is None
            preds = rescale_boxes(raw or [], W, H, args.box_convention)
            tp, mi = greedy_match(preds, gts)
            vram = int(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0
            rec = {"id": it["id"], "modality": modality, "model": args.model,
                   "n_gt": len(gts), "n_pred": len(preds), "tp": tp,
                   "mean_iou_matched": round(statistics.fmean(mi), 4) if mi else 0.0,
                   "parse_fail": parse_fail, "latency_s": round(dt, 3),
                   "vram_mb": vram, "tok_in": n_in, "tok_out": n_out,
                   "manifest_hash": meta["manifest_hash"]}
            _append(jsonl, rec)
            if args.smoke_check:
                _overlay(args.out_dir, args.model, it, modality, imgs[0], gts, preds)
            print("%-10s %-7s gt=%d pred=%d tp=%d iou=%.2f %s" %
                  (it["id"], modality, len(gts), len(preds), tp,
                   rec["mean_iou_matched"], "PARSE_FAIL" if parse_fail else ""))
    print("done ->", jsonl)

def _append(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")

def _overlay(out_dir, model, it, modality, pil, gts, preds):
    from PIL import ImageDraw
    im = pil.convert("RGB").copy(); d = ImageDraw.Draw(im)
    for g in gts:
        d.rectangle(g, outline=(0, 220, 0), width=3)          # GT green
    for p in preds:
        d.rectangle(p, outline=(230, 0, 0), width=2)          # pred red
    sub = os.path.join(out_dir, "smoke"); os.makedirs(sub, exist_ok=True)
    im.save(os.path.join(sub, "%s_%s_%s.png" % (model, it["id"], modality)))

# ----------------------------- summarize -----------------------------
def summarize(args):
    rows = {}
    for jsonl in glob.glob(os.path.join(args.out_dir, "bench_*.jsonl")):
        for line in open(jsonl):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "modality" not in r:
                continue
            k = (r.get("model", "?"), r["modality"])
            a = rows.setdefault(k, {"tp": 0, "pred": 0, "gt": 0, "iou": [], "pf": 0,
                                    "lat": [], "vram": 0, "ti": [], "to": [], "n": 0})
            if r.get("error"):
                a["pf"] += 1; a["n"] += 1; continue
            a["tp"] += r["tp"]; a["pred"] += r["n_pred"]; a["gt"] += r["n_gt"]
            a["pf"] += int(r["parse_fail"]); a["n"] += 1
            if r["mean_iou_matched"]:
                a["iou"].append(r["mean_iou_matched"])
            a["lat"].append(r["latency_s"]); a["vram"] = max(a["vram"], r["vram_mb"])
            a["ti"].append(r["tok_in"]); a["to"].append(r["tok_out"])
    hdr = ["model", "modality", "precision", "recall", "f1@0.5", "mean_iou",
           "parse_fail_rate", "lat_med_s", "lat_p95_s", "peak_vram_mb", "n"]
    lines = []
    for (model, mod), a in sorted(rows.items()):
        prec = a["tp"] / a["pred"] if a["pred"] else 0.0
        rec = a["tp"] / a["gt"] if a["gt"] else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        miou = statistics.fmean(a["iou"]) if a["iou"] else 0.0
        pfr = a["pf"] / a["n"] if a["n"] else 0.0
        lat = sorted(a["lat"]); med = statistics.median(lat) if lat else 0.0
        p95 = lat[max(0, math.ceil(0.95 * len(lat)) - 1)] if lat else 0.0
        lines.append([model, mod, round(prec, 3), round(rec, 3), round(f1, 3),
                      round(miou, 3), round(pfr, 3), round(med, 2), round(p95, 2),
                      a["vram"], a["n"]])
    csv = os.path.join(args.out_dir, "summary.csv")
    with open(csv, "w") as f:
        f.write(",".join(hdr) + "\n")
        for r in lines:
            f.write(",".join(str(x) for x in r) + "\n")
    md = os.path.join(args.out_dir, "summary.md")
    with open(md, "w") as f:
        f.write("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n")
        for r in lines:
            f.write("| " + " | ".join(str(x) for x in r) + " |\n")
    print("wrote", csv, "and", md)
    for r in lines:
        print(r)

# ----------------------------- cli -----------------------------
def main():
    ap = argparse.ArgumentParser(description="HorusEye Phase-1 LWIR bench (LLVIP).")
    ap.add_argument("--dataset-dir")
    ap.add_argument("--build-manifest", action="store_true")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--box-convention", choices=["resized_pixels", "normalized_1000", "raw_pixels"],
                    default="resized_pixels",
                    help="Confirm with --smoke-check before trusting metrics.")
    ap.add_argument("--smoke-check", type=int, default=0, metavar="N",
                    help="Run only N items and export GT/pred overlays (no resume).")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", default="bench_out")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()

    if args.manifest is None:
        args.manifest = "manifest_llvip_%d.json" % args.n
    if args.build_manifest:
        if not args.dataset_dir:
            sys.exit("--build-manifest needs --dataset-dir")
        build_manifest(args.dataset_dir, args.n, args.seed, args.manifest); return
    if args.summarize:
        summarize(args); return
    if not args.model:
        sys.exit("give --model qwen25-7b|qwen3-8b (or --build-manifest / --summarize)")
    if not os.path.exists(args.manifest):
        sys.exit("manifest %s missing -> run --build-manifest first" % args.manifest)
    run(args)

if __name__ == "__main__":
    main()

# ============================ KAGGLE (T4) ============================
# LLVIP as a Kaggle dataset mounted at /kaggle/input/llvip (visible/ infrared/ Annotations/).
#
#   pip -q install -U "transformers>=4.49" accelerate bitsandbytes qwen-vl-utils pillow
#   # Qwen3-VL needs a transformers that ships its class; if AutoModelForImageTextToText
#   # cannot load Qwen3-VL, upgrade transformers (check the model card) and re-run.
#
#   python bench_phase1_lwir.py --dataset-dir /kaggle/input/llvip --build-manifest --n 200
#   # ---- process 1 (7B): smoke-check FIRST, LOOK at bench_out/smoke/*.png to confirm boxes ----
#   python bench_phase1_lwir.py --dataset-dir /kaggle/input/llvip --model qwen25-7b --smoke-check 5
#   python bench_phase1_lwir.py --dataset-dir /kaggle/input/llvip --model qwen25-7b
#   # ---- restart the kernel (free VRAM), then process 2 (8B) ----
#   python bench_phase1_lwir.py --dataset-dir /kaggle/input/llvip --model qwen3-8b --smoke-check 5
#   python bench_phase1_lwir.py --dataset-dir /kaggle/input/llvip --model qwen3-8b
#   # ---- aggregate both ----
#   python bench_phase1_lwir.py --summarize
#
# If a smoke-check overlay shows boxes in the wrong place, re-run with
#   --box-convention normalized_1000   (or raw_pixels)
# and keep the one whose overlays line up with the GT.
