#!/usr/bin/env python3
"""
bench_phase1_lwir.py (v2) - HorusEye Phase-1 benchmark on REAL LWIR (LLVIP).

Qwen2.5-VL-7B vs Qwen3-VL-8B, open-vocabulary PERSON detection on aligned
visible/infrared pairs, NO fine-tuning. One --model per process (never both on a
T4). Detection/grounding ONLY: LLVIP has no posture labels (posture is a separate
bench on a clean subset).

DATASET LICENSE: LLVIP is NON-COMMERCIAL / research only. HorusEye is a commercial
product -> LLVIP may be used here to BENCHMARK, never shipped or trained-into a
delivered model. (Noted in PROTOCOLE.md.)

Box convention is per-model DEFAULT but must be CONFIRMED visually (--smoke-check):
  qwen25-7b -> resized_pixels (bbox in the smart-resized frame; rescale by grid)
  qwen3-8b  -> normalized_1000 (0..1000)
Override with --box-convention. Run --selftest for CPU unit tests (no GPU/dataset).
"""
import os, sys, json, time, math, argparse, hashlib, random, statistics, re, glob
import xml.etree.ElementTree as ET

MODEL_DEFAULTS = {
    "qwen25-7b": {"id": "Qwen/Qwen2.5-VL-7B-Instruct", "convention": "resized_pixels", "patch_size": 14},
    "qwen3-8b":  {"id": "Qwen/Qwen3-VL-8B-Instruct",   "convention": "normalized_1000", "patch_size": 16},
}
MODALITIES = ("rgb", "ir", "rgb+ir")
IOU_THR = 0.5
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 1280 * 28 * 28
MAX_NEW_TOKENS = 1024

def build_prompt(convention, modality):
    coord = ("0..1000 normalized coordinates" if convention == "normalized_1000"
             else "pixel coordinates in the image as given to you")
    base = ("You are an emergency-rescue drone vision system. Find EVERY person visible. "
            'Return STRICT JSON only, no prose, no markdown: '
            '{"persons":[{"bbox_2d":[x1,y1,x2,y2]}]} '
            "where x1,y1,x2,y2 are %s (top-left, bottom-right). "
            'If no person is visible return {"persons":[]}.' % coord)
    if modality == "rgb+ir":
        base += (" You are given TWO aligned images of the SAME scene: image 1 is the "
                 "visible RGB, image 2 is the aligned thermal infrared (same coordinates).")
    return base

# ----------------------------- geometry -----------------------------
def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (max(0.0, a[2]-a[0])*max(0.0, a[3]-a[1])
          + max(0.0, b[2]-b[0])*max(0.0, b[3]-b[1]) - inter)
    return inter / ua if ua > 0 else 0.0

def match_boxes(preds, gts, thr=IOU_THR):
    """Global IoU-sorted greedy matching (not per-pred order).
    Returns (tp, sum_iou_matched)."""
    pairs = []
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            v = iou(p, g)
            if v >= thr:
                pairs.append((v, i, j))
    pairs.sort(reverse=True)
    pu, gu = set(), set(); tp = 0; s = 0.0
    for v, i, j in pairs:
        if i in pu or j in gu:
            continue
        pu.add(i); gu.add(j); tp += 1; s += v
    return tp, s

def rescale_boxes(boxes, orig_w, orig_h, convention, model_hw=None):
    """Map model-space boxes to ORIGINAL-image pixels."""
    out = []
    if convention == "normalized_1000":
        for x1, y1, x2, y2 in boxes:
            out.append([x1/1000.0*orig_w, y1/1000.0*orig_h, x2/1000.0*orig_w, y2/1000.0*orig_h])
    elif convention == "resized_pixels":
        rh, rw = model_hw if model_hw else (orig_h, orig_w)
        sx, sy = (orig_w/rw if rw else 1.0), (orig_h/rh if rh else 1.0)
        for x1, y1, x2, y2 in boxes:
            out.append([x1*sx, y1*sy, x2*sx, y2*sy])
    else:  # raw_pixels
        out = [list(b) for b in boxes]
    return out

# ----------------------------- parsing -----------------------------
def parse_persons(text):
    """Return list of [x1,y1,x2,y2]. None => real parse failure (visible, not a silent []).
    Picks the top-level bracket that opens FIRST in the text; never digs an inner array
    out of a dict (so {"objects":[]} -> None, not [])."""
    if not text:
        return None
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I|re.S).strip()
    fo, fl = t.find("{"), t.find("[")
    if fo < 0 and fl < 0:
        return None
    op, cl = ("[", "]") if (fl >= 0 and (fo < 0 or fl < fo)) else ("{", "}")
    for cand in (t, _first_json(t, op, cl)):
        if not cand:
            continue
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict):
            if "persons" not in obj:          # wrong key -> try next cand, else None
                continue
            items = obj["persons"]
        elif isinstance(obj, list):
            items = obj
        else:
            continue
        if not isinstance(items, list):       # persons present but null/dict/str -> real fail
            return None
        boxes = []
        for pp in items:
            b = None
            if isinstance(pp, dict):
                b = pp.get("bbox_2d") or pp.get("bbox") or pp.get("box_2d") or pp.get("box")
            elif isinstance(pp, (list, tuple)) and len(pp) == 4:
                b = pp
            if b and len(b) == 4:
                try:
                    boxes.append([float(v) for v in b])
                except (TypeError, ValueError):
                    pass
        return boxes
    return None

def _first_json(t, op, cl):
    i = t.find(op)
    if i < 0:
        return None
    depth = 0
    for k in range(i, len(t)):
        if t[k] == op: depth += 1
        elif t[k] == cl:
            depth -= 1
            if depth == 0:
                return t[i:k+1]
    return None

# ----------------------------- dataset -----------------------------
def _index(dirpath, split, exts=(".jpg", ".jpeg", ".png", ".bmp")):
    d = {}
    for p in glob.glob(os.path.join(dirpath, "**", "*"), recursive=True):
        if os.path.splitext(p)[1].lower() not in exts:
            continue
        if split != "all" and split not in os.path.relpath(p, dirpath).split(os.sep):
            continue
        d[os.path.splitext(os.path.basename(p))[0]] = p
    return d

def build_manifest(dataset_dir, n, seed, split, out_path):
    vis = _index(os.path.join(dataset_dir, "visible"), split)
    ir = _index(os.path.join(dataset_dir, "infrared"), split)
    ann_dir = (os.path.join(dataset_dir, "Annotations")
               if os.path.isdir(os.path.join(dataset_dir, "Annotations")) else dataset_dir)
    xml = {}
    for p in glob.glob(os.path.join(ann_dir, "**", "*.xml"), recursive=True):
        xml[os.path.splitext(os.path.basename(p))[0]] = p
    ids = sorted(set(vis) & set(ir) & set(xml))
    if not ids:
        tree = sorted(set(os.path.relpath(p, dataset_dir).split(os.sep)[0]
                          for p in glob.glob(os.path.join(dataset_dir, "*"))))
        sys.exit("No visible/infrared/xml triplets for split=%r under %s. Top-level: %s. "
                 "Use --split all if this mirror has no train/test subfolders."
                 % (split, dataset_dir, tree))
    random.Random(seed).shuffle(ids)
    ids = ids[:n]
    items = [{"id": i, "visible": vis[i], "infrared": ir[i], "xml": xml[i]} for i in ids]
    payload = {"seed": seed, "n": len(items), "split": split,
               "dataset_dir": os.path.abspath(dataset_dir), "items": items}
    payload["manifest_hash"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print("manifest: %s  n=%d split=%s hash=%s" % (out_path, len(items), split, payload["manifest_hash"]))
    return payload

def gt_boxes(xml_path):
    root = ET.parse(xml_path).getroot()
    boxes = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower()
        if name and name != "person":
            continue
        bb = obj.find("bndbox")
        if bb is None:
            continue
        boxes.append([float(bb.findtext("xmin")), float(bb.findtext("ymin")),
                      float(bb.findtext("xmax")), float(bb.findtext("ymax"))])
    sz = root.find("size")
    xml_wh = ((int(sz.findtext("width")), int(sz.findtext("height")))
              if sz is not None and sz.findtext("width") else None)
    return boxes, xml_wh

# ----------------------------- model -----------------------------
def load_model(key):
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig
    try:
        from transformers import AutoModelForImageTextToText as AutoVLM
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLM
    model_id = MODEL_DEFAULTS[key]["id"]
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    proc = AutoProcessor.from_pretrained(model_id, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    ip = getattr(proc, "image_processor", None)
    if ip is not None:                     # force the pixel budget on both processor families
        for a, v in (("min_pixels", MIN_PIXELS), ("max_pixels", MAX_PIXELS)):
            if hasattr(ip, a):
                setattr(ip, a, v)
        if isinstance(getattr(ip, "size", None), dict):
            for a, v in (("min_pixels", MIN_PIXELS), ("max_pixels", MAX_PIXELS),
                         ("shortest_edge", MIN_PIXELS), ("longest_edge", MAX_PIXELS)):
                if a in ip.size:
                    ip.size[a] = v
    model = AutoVLM.from_pretrained(model_id, quantization_config=quant, device_map={"": 0})
    model.eval()
    return model, proc, model_id

def generate(model, proc, pil_images, prompt, patch_size):
    import torch
    content = [{"type": "image", "image": im} for im in pil_images]
    content.append({"type": "text", "text": prompt})
    msgs = [{"role": "user", "content": content}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = proc(text=[text], images=pil_images, return_tensors="pt").to(model.device)
    n_in = int(inp.input_ids.shape[1])
    # resized (h,w) the model actually saw, from the vision grid (no hardcoded factor)
    model_hw = None
    if "image_grid_thw" in inp:
        thw = inp["image_grid_thw"][0]
        model_hw = (int(thw[1]) * patch_size, int(thw[2]) * patch_size)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    dt = time.time() - t0
    gen = out[:, inp.input_ids.shape[1]:]
    txt = proc.batch_decode(gen, skip_special_tokens=True)[0]
    return txt, n_in, int(gen.shape[1]), dt, model_hw

# ----------------------------- run -----------------------------
def done_keys(jsonl):
    seen = set()
    if os.path.exists(jsonl):
        for line in open(jsonl):
            try:
                r = json.loads(line)
                seen.add((r["id"], r["modality"], r.get("box_convention"), r.get("manifest_hash")))
            except Exception:
                pass
    return seen

def run(args):
    import torch
    from PIL import Image
    man = json.load(open(args.manifest))
    conv = args.box_convention or MODEL_DEFAULTS[args.model]["convention"]
    patch = MODEL_DEFAULTS[args.model]["patch_size"]
    model, proc, model_id = load_model(args.model)
    import transformers
    try:
        import bitsandbytes as _bnb; bnb_ver = _bnb.__version__
    except Exception:
        bnb_ver = "n/a"
    print("versions: torch=%s transformers=%s bitsandbytes=%s" %
          (torch.__version__, transformers.__version__, bnb_ver))
    ip = getattr(proc, "image_processor", None)
    actual_ip = {}
    if ip is not None:
        if isinstance(getattr(ip, "size", None), dict):
            actual_ip["size"] = dict(ip.size)
        for a in ("min_pixels", "max_pixels"):
            if hasattr(ip, a):
                actual_ip[a] = getattr(ip, a)
    mh = man.get("manifest_hash")
    meta = {"model": args.model, "model_id": model_id, "torch": torch.__version__,
            "transformers": transformers.__version__, "bitsandbytes": bnb_ver,
            "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS, "box_convention": conv,
            "manifest_hash": mh, "patch_size": patch, "actual_ip_size": actual_ip}
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "meta_%s.json" % args.model), "w") as f:
        json.dump(meta, f, indent=2)
    print("meta:", json.dumps(meta))
    smoke = bool(args.smoke_check)
    jsonl = os.path.join(args.out_dir, ("smoke_%s.jsonl" if smoke else "bench_%s.jsonl") % args.model)
    if smoke and os.path.exists(jsonl):
        os.remove(jsonl)                    # smoke never pollutes a real run and never resumes
    seen = set() if smoke else done_keys(jsonl)
    items = man["items"][:args.smoke_check] if smoke else (man["items"][:args.limit] if args.limit else man["items"])

    for it in items:
        rgb = Image.open(it["visible"]).convert("RGB")
        ir = Image.open(it["infrared"]).convert("RGB")
        if rgb.size != ir.size:
            print("SKIP %s: rgb %s != ir %s" % (it["id"], rgb.size, ir.size)); continue
        W, H = rgb.size
        gts, xml_wh = gt_boxes(it["xml"])
        if xml_wh and xml_wh != (W, H):
            print("WARN %s: xml size %s != image %s" % (it["id"], xml_wh, (W, H)))
        for modality in MODALITIES:
            if (it["id"], modality, conv, mh) in seen:
                continue
            imgs = {"rgb": [rgb], "ir": [ir], "rgb+ir": [rgb, ir]}[modality]
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            try:
                txt, n_in, n_out, dt, model_hw = generate(
                    model, proc, imgs, build_prompt(conv, modality), patch)
            except Exception as e:
                _append(jsonl, {**{k: meta[k] for k in ("model","box_convention","manifest_hash")},
                                "id": it["id"], "modality": modality, "error": repr(e)[:300]})
                print("ERR", it["id"], modality, repr(e)[:120]); continue
            if smoke and modality == "rgb":
                print("  grid model_hw=%s (resized frame the model saw)" % (model_hw,))
            raw = parse_persons(txt)
            parse_fail = raw is None
            preds = rescale_boxes(raw or [], W, H, conv, model_hw)
            tp, sum_iou = match_boxes(preds, gts)
            truncated = n_out >= MAX_NEW_TOKENS
            rec = {"id": it["id"], "modality": modality, "model": args.model,
                   "box_convention": conv, "manifest_hash": mh,
                   "n_gt": len(gts), "n_pred": len(preds), "tp": tp,
                   "sum_iou_matched": round(sum_iou, 4), "parse_fail": parse_fail,
                   "truncated": truncated, "latency_s": round(dt, 3),
                   "vram_mb": int(torch.cuda.max_memory_allocated()/1e6) if torch.cuda.is_available() else 0,
                   "tok_in": n_in, "tok_out": n_out}
            if parse_fail or truncated:
                rec["raw_sample"] = (txt or "")[:300]
            _append(jsonl, rec)
            if smoke:
                _overlay(args.out_dir, args.model, it, modality, imgs[0], gts, preds)
            print("%-12s %-7s gt=%d pred=%d tp=%d %s%s" % (
                it["id"], modality, len(gts), len(preds), tp,
                "PARSE_FAIL " if parse_fail else "", "TRUNC" if truncated else ""))
    print("done ->", jsonl)

def _append(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")

def _overlay(out_dir, model, it, modality, pil, gts, preds):
    from PIL import ImageDraw
    im = pil.convert("RGB").copy(); d = ImageDraw.Draw(im)
    for g in gts:
        d.rectangle(g, outline=(0, 220, 0), width=3)
    for p in preds:
        d.rectangle(p, outline=(230, 0, 0), width=2)
    sub = os.path.join(out_dir, "smoke"); os.makedirs(sub, exist_ok=True)
    im.save(os.path.join(sub, "%s_%s_%s.png" % (model, it["id"], modality)))

# ----------------------------- aggregate / summarize -----------------------------
def aggregate(records):
    """Pure: list of per-(model,modality) metric rows. TP-weighted mean IoU;
    n_err (runtime) separate from parse_fail_rate (JSON format on successful calls)."""
    g = {}
    for r in records:
        if "modality" not in r:
            continue
        k = (r.get("model", "?"), r["modality"])
        a = g.setdefault(k, {"tp": 0, "pred": 0, "gt": 0, "sum_iou": 0.0, "pf": 0,
                             "calls": 0, "err": 0, "lat": [], "vram": 0,
                             "ti": [], "to": [], "conv": set(), "mh": set()})
        if r.get("error"):
            a["err"] += 1; continue
        a["calls"] += 1
        a["tp"] += r["tp"]; a["pred"] += r["n_pred"]; a["gt"] += r["n_gt"]
        a["sum_iou"] += r.get("sum_iou_matched", 0.0); a["pf"] += int(r["parse_fail"])
        a["lat"].append(r["latency_s"]); a["vram"] = max(a["vram"], r["vram_mb"])
        a["ti"].append(r["tok_in"]); a["to"].append(r["tok_out"])
        a["conv"].add(r.get("box_convention")); a["mh"].add(r.get("manifest_hash"))
    rows = []
    for (model, mod), a in sorted(g.items()):
        prec = a["tp"]/a["pred"] if a["pred"] else 0.0
        rec = a["tp"]/a["gt"] if a["gt"] else 0.0
        f1 = 2*prec*rec/(prec+rec) if (prec+rec) else 0.0
        miou = a["sum_iou"]/a["tp"] if a["tp"] else 0.0
        pfr = a["pf"]/a["calls"] if a["calls"] else 0.0
        lat = sorted(a["lat"]); med = statistics.median(lat) if lat else 0.0
        p95 = lat[max(0, math.ceil(0.95*len(lat))-1)] if lat else 0.0
        rows.append({"model": model, "modality": mod, "precision": round(prec, 3),
                     "recall": round(rec, 3), "f1@0.5": round(f1, 3), "mean_iou": round(miou, 3),
                     "parse_fail_rate": round(pfr, 3), "n_err": a["err"], "calls": a["calls"],
                     "lat_med_s": round(med, 2), "lat_p95_s": round(p95, 2), "peak_vram_mb": a["vram"],
                     "tok_in_med": int(statistics.median(a["ti"])) if a["ti"] else 0,
                     "tok_out_med": int(statistics.median(a["to"])) if a["to"] else 0,
                     "warn": "MIXED_RUNS" if (len(a["conv"]) > 1 or len(a["mh"]) > 1) else ""})
    return rows

def summarize(args):
    records = []
    for jsonl in glob.glob(os.path.join(args.out_dir, "bench_*.jsonl")):  # smoke_*.jsonl excluded
        for line in open(jsonl):
            try:
                records.append(json.loads(line))
            except Exception:
                pass
    rows = aggregate(records)
    cols = ["model","modality","precision","recall","f1@0.5","mean_iou","parse_fail_rate",
            "n_err","calls","lat_med_s","lat_p95_s","peak_vram_mb","tok_in_med","tok_out_med","warn"]
    with open(os.path.join(args.out_dir, "summary.csv"), "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r[c]) for c in cols) + "\n")
    with open(os.path.join(args.out_dir, "summary.md"), "w") as f:
        f.write("| " + " | ".join(cols) + " |\n|" + "---|"*len(cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")
    for r in rows:
        print(r)
    print("wrote summary.csv / summary.md in", args.out_dir)

# ----------------------------- selftest (CPU) -----------------------------
def selftest():
    ok = True
    def chk(name, cond):
        nonlocal ok
        print(("  PASS " if cond else "  FAIL ") + name); ok = ok and cond
    # (a) parse_persons
    chk("parse dict", parse_persons('{"persons":[{"bbox_2d":[1,2,3,4]}]}') == [[1,2,3,4]])
    chk("parse bare list", parse_persons('[{"bbox_2d":[1,2,3,4]}]') == [[1,2,3,4]])
    chk("parse markdown fence", parse_persons('```json\n{"persons":[{"bbox_2d":[5,6,7,8]}]}\n```') == [[5,6,7,8]])
    chk("parse wrong key -> None", parse_persons('{"objects":[]}') is None)
    chk("parse free text -> None", parse_persons('there are two people') is None)
    chk("parse empty persons -> []", parse_persons('{"persons":[]}') == [])
    chk("parse prose + bare list", parse_persons('Found: [{"bbox_2d":[1,2,3,4]}]') == [[1,2,3,4]])
    chk("parse persons=null -> None", parse_persons('{"persons": null}') is None)
    chk("parse persons='none' -> None", parse_persons('{"persons": "none"}') is None)
    # (b) match_boxes trap (naive per-pred order would give tp=1; global gives tp=2)
    gts = [[0,0,10,10], [4,0,14,10]]
    preds = [[1,0,11,10], [0,0,10,9]]
    i00 = iou(preds[0], gts[0]); i01 = iou(preds[0], gts[1]); i10 = iou(preds[1], gts[0])
    tp, _ = match_boxes(preds, gts)
    print("    (iou p0g0=%.3f p0g1=%.3f p1g0=%.3f)" % (i00, i01, i10))
    chk("match_boxes global -> tp=2", tp == 2)
    # (c) rescale conventions
    chk("rescale normalized_1000", rescale_boxes([[500,0,1000,500]], 200, 100, "normalized_1000") == [[100.0,0.0,200.0,50.0]])
    chk("rescale resized_pixels", rescale_boxes([[50,50,100,100]], 200, 200, "resized_pixels", (100,100)) == [[100.0,100.0,200.0,200.0]])
    # (d) aggregate: TP-weighted mean_iou + n_err separate + smoke excluded by caller
    recs = [
        {"model":"m","modality":"rgb","box_convention":"c","manifest_hash":"h","n_gt":1,"n_pred":1,"tp":1,"sum_iou_matched":0.9,"parse_fail":False,"latency_s":1.0,"vram_mb":100,"tok_in":10,"tok_out":5},
        {"model":"m","modality":"rgb","box_convention":"c","manifest_hash":"h","n_gt":3,"n_pred":3,"tp":3,"sum_iou_matched":1.8,"parse_fail":False,"latency_s":2.0,"vram_mb":120,"tok_in":12,"tok_out":7},
        {"model":"m","modality":"rgb","box_convention":"c","manifest_hash":"h","error":"OOM"},
    ]
    row = aggregate(recs)[0]
    chk("aggregate mean_iou TP-weighted = (0.9+1.8)/4 = 0.675", row["mean_iou"] == 0.675)
    chk("aggregate n_err separate = 1", row["n_err"] == 1)
    chk("aggregate parse_fail_rate over successful calls = 0", row["parse_fail_rate"] == 0.0 and row["calls"] == 2)
    recs2 = recs[:2] + [dict(recs[0], box_convention="other")]
    chk("aggregate flags MIXED_RUNS", aggregate(recs2)[0]["warn"] == "MIXED_RUNS")
    print("SELFTEST:", "ALL PASS" if ok else "FAILURES")
    return 0 if ok else 1

# ----------------------------- cli -----------------------------
def main():
    ap = argparse.ArgumentParser(description="HorusEye Phase-1 LWIR bench (LLVIP).")
    ap.add_argument("--dataset-dir")
    ap.add_argument("--build-manifest", action="store_true")
    ap.add_argument("--split", default="test", help="LLVIP split segment to use: test (default), train, or all")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", choices=list(MODEL_DEFAULTS))
    ap.add_argument("--box-convention", choices=["resized_pixels", "normalized_1000", "raw_pixels"], default=None,
                    help="Override the per-model default; confirm with --smoke-check.")
    ap.add_argument("--smoke-check", type=int, default=0, metavar="N")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", default="bench_out")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    if args.manifest is None:
        args.manifest = "manifest_llvip_%d.json" % args.n
    if args.build_manifest:
        if not args.dataset_dir:
            sys.exit("--build-manifest needs --dataset-dir")
        build_manifest(args.dataset_dir, args.n, args.seed, args.split, args.manifest); return
    if args.summarize:
        summarize(args); return
    if not args.model:
        sys.exit("give --model qwen25-7b|qwen3-8b (or --build-manifest / --summarize / --selftest)")
    if not os.path.exists(args.manifest):
        sys.exit("manifest %s missing -> run --build-manifest first" % args.manifest)
    run(args)

if __name__ == "__main__":
    main()

# ============================ KAGGLE (T4) ============================
# LLVIP mounted at /kaggle/input/llvip (visible/ infrared/ Annotations/, train+test).
# NOTE: LLVIP is NON-COMMERCIAL / research only -> benchmarking only, never ship/train-into a product.
#
#   python -c "import torch; print(torch.__version__)"   # CHECK FIRST
#   # transformers 5.x needs torch>=2.6. If torch<2.6, bound it:
#   pip -q install -U "transformers>=4.57.0,<5" "qwen-vl-utils>=0.0.14" accelerate bitsandbytes pillow
#   # (torch>=2.6: you may drop the <5 bound after confirming the 4-bit load works)
#
#   python bench_phase1_lwir.py --dataset-dir /kaggle/input/llvip --build-manifest --split test --n 200
#   # process 1 (7B): SMOKE-CHECK FIRST, then open bench_out/smoke/*.png and confirm boxes line up
#   python bench_phase1_lwir.py --model qwen25-7b --smoke-check 5
#   python bench_phase1_lwir.py --model qwen25-7b
#   # restart kernel to free VRAM, then process 2 (8B)
#   python bench_phase1_lwir.py --model qwen3-8b --smoke-check 5
#   python bench_phase1_lwir.py --model qwen3-8b
#   python bench_phase1_lwir.py --summarize
#
# If smoke overlays are misaligned, re-run that model with --box-convention {normalized_1000|resized_pixels|raw_pixels}
# and keep the one whose boxes match the GT.
