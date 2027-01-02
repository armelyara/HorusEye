"""Gate 1A comparison figure: Qwen2.5-VL-7B vs Qwen3-VL-8B on LLVIP.
Reads bench_qwen25-7b.jsonl and bench_qwen3-8b.jsonl from this script's folder.
Recall/F1 with 95% image-clustered bootstrap CIs. Standalone matplotlib."""
import json, random
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RAW = {"7B": HERE / "bench_qwen25-7b.jsonl", "8B": HERE / "bench_qwen3-8b.jsonl"}

def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]

def per_img(recs, mod):
    return {r["id"]: (r["tp"], r["n_pred"], r["n_gt"]) for r in recs
            if r.get("modality") == mod and not r.get("error")}

def rec_f1(items):
    tp = sum(i[0] for i in items); pred = sum(i[1] for i in items); gt = sum(i[2] for i in items)
    P = tp / pred if pred else 0.0
    R = tp / gt if gt else 0.0
    return R, (2 * P * R / (P + R) if (P + R) else 0.0)

raw = {k: load(v) for k, v in RAW.items()}
mods = ["ir", "rgb", "rgb+ir"]; models = ["7B", "8B"]
rng = random.Random(42); B = 5000
est = {}
for mdl in models:
    for mod in mods:
        d = per_img(raw[mdl], mod); ids = sorted(d); items = [d[i] for i in ids]
        R, F = rec_f1(items)
        bR, bF = [], []
        for _ in range(B):
            s = [d[ids[rng.randrange(len(ids))]] for _ in range(len(ids))]
            r, f = rec_f1(s); bR.append(r); bF.append(f)
        bR.sort(); bF.sort()
        est[(mdl, mod)] = dict(R=R, F=F,
            Rci=(bR[int(.025*B)], bR[int(.975*B)]),
            Fci=(bF[int(.025*B)], bF[int(.975*B)]))

C = {"7B": "#9E9E9E", "8B": "#2166AC"}
xl = {"ir": "IR", "rgb": "RGB", "rgb+ir": "RGB+IR"}
x = np.arange(3); w = 0.38
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 4.2))
for ax, key, ttl in [(a1, "F", "F1@0.5 (IoU>=0.5)"), (a2, "R", "Rappel (personnes)")]:
    ax.set_axisbelow(True); ax.yaxis.grid(True, color="#E6E6E6", lw=0.8)
    for k, mdl in enumerate(models):
        vals = [est[(mdl, m)][key] for m in mods]; ci = [est[(mdl, m)][key + "ci"] for m in mods]
        lo = [v - c[0] for v, c in zip(vals, ci)]; hi = [c[1] - v for v, c in zip(vals, ci)]
        ax.bar(x + (k - .5) * w, vals, w, color=C[mdl],
               label=("Qwen3-VL-8B" if mdl == "8B" else "Qwen2.5-VL-7B"),
               hatch=("" if mdl == "8B" else "////"), edgecolor="white", linewidth=.6,
               yerr=[lo, hi], capsize=3, error_kw=dict(lw=1, ecolor="#444"))
    ax.set_xticks(x); ax.set_xticklabels([xl[m] for m in mods]); ax.set_ylim(0, 1.0); ax.set_title(ttl)
a2.axhline(0.751, ls=":", lw=1.1, color="#B22222")
a2.text(2.42, 0.93, "best recall 0.75\n-> 1 in 4 missed", ha="right", va="top", fontsize=10, color="#B22222")
h, l = a1.get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.955))
fig.suptitle("HorusEye -- Gate 1A: person detection on LLVIP (night, 8-bit)", y=1.0)
fig.text(0.5, -0.04,
    "LLVIP n=100 (249 persons), float16, image-clustered 95% CI. RGB+IR: generation loop -> truncation "
    "(7B 3/100, 8B 7/100). LLVIP = NON-COMMERCIAL licence, benchmark only.",
    ha="center", va="top", fontsize=9, color="#555")
fig.tight_layout(rect=[0, 0.04, 1, 0.90])
fig.savefig(HERE / "gate1a_comparison.png", dpi=200, bbox_inches="tight")
print("saved", HERE / "gate1a_comparison.png")
