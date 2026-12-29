"""
HorusEye Q3 - test the loop under DEGRADED VISIBILITY.

Applies the exact benchmark DegradationPipeline (RQ1) to one emergency image,
then runs the perception chain on clean / fog / smoke and prints a side-by-side
comparison. The research question: does the situation report hold under the
veil, and does self-reported confidence stay pinned high while it degrades
(the Q1 over-confidence finding, seen at system level)?

Run:
    python compare_degraded.py ../emerg.jpg
"""

import sys
import os
import statistics
import cv2

import nodes

# Reuse the identical degradation used for the benchmark (no duplication).
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "RQ1_visual_grouding"))
from degradation_pipeline import DegradationPipeline  # noqa: E402

SEVERITY = 0.5
OUT_DIR = "degraded_test"
CONDITIONS = ["clean", "fog", "smoke"]   # thermal dropped for Q1 (veil vs content)


def make_degraded(image_path):
    """Write clean/fog/smoke copies of image_path; return {cond: path}."""
    os.makedirs(OUT_DIR, exist_ok=True)
    img = cv2.imread(image_path)
    if img is None:
        raise SystemExit(f"cannot read {image_path}")
    deg = DegradationPipeline(severity=SEVERITY)
    variants = {"clean": img, "fog": deg.add_fog(img), "smoke": deg.add_smoke(img)}
    paths = {}
    base = os.path.splitext(os.path.basename(image_path))[0]
    for cond, arr in variants.items():
        p = os.path.join(OUT_DIR, f"{base}_{cond}.png")
        cv2.imwrite(p, arr)
        paths[cond] = p
    return paths


def _mean_posture_conf(victims):
    cs = [v["posture_confidence"] for v in victims] if victims else []
    return round(statistics.mean(cs), 3) if cs else None


def _variance_mode(paths, client, repeats):
    """Run each condition `repeats` times; show victim-count spread.
    Separates the veil effect from Gemini run-to-run noise: if fog/smoke
    counts fall outside clean's own spread, the veil is doing something."""
    print("=" * 72)
    print(f"Variance mode: victim count across {repeats} runs per condition")
    print("=" * 72)
    spreads = {}
    for cond in CONDITIONS:
        counts = [nodes.run_situation(paths[cond], client)["counts"]["victim"]
                  for _ in range(repeats)]
        spreads[cond] = counts
        print(f"{cond:7}: {counts}   (min {min(counts)}, max {max(counts)}, "
              f"range {max(counts) - min(counts)})")
    cmin, cmax = min(spreads["clean"]), max(spreads["clean"])
    print("-" * 72)
    print(f"clean baseline range: [{cmin}, {cmax}]")
    for cond in ("fog", "smoke"):
        outside = [c for c in spreads[cond] if c < cmin or c > cmax]
        verdict = (f"{len(outside)}/{repeats} runs outside clean range -> veil effect likely"
                   if outside else "within clean range -> indistinguishable from noise")
        print(f"{cond:7}: {verdict}")


def main():
    args = sys.argv[1:]
    image_path = args[0] if args else "../emerg.jpg"
    repeats = int(args[1]) if len(args) > 1 and args[1].isdigit() else 1
    paths = make_degraded(image_path)
    client = nodes.get_client()

    if repeats > 1:
        _variance_mode(paths, client, repeats)
        return

    rows = {}
    for cond in CONDITIONS:
        rows[cond] = nodes.run_situation(paths[cond], client)

    print("=" * 72)
    print(f"HorusEye under degraded visibility  |  {image_path}  (severity {SEVERITY})")
    print(f"degraded copies saved in: {OUT_DIR}/")
    print("=" * 72)
    hdr = f"{'':14}" + "".join(f"{c:>18}" for c in CONDITIONS)
    print(hdr)

    def line(label, fn):
        print(f"{label:14}" + "".join(f"{str(fn(rows[c])):>18}" for c in CONDITIONS))

    line("type", lambda r: r["scene"]["label"])
    line("type conf", lambda r: r["scene"]["confidence"])
    line("victims", lambda r: r["counts"]["victim"])
    line("responders", lambda r: r["counts"]["responder"])
    line("bystanders", lambda r: r["counts"]["bystander"])
    line("postures", lambda r: "/".join(sorted({v["posture"] for v in r["victims"]})) or "-")
    line("posture conf", lambda r: _mean_posture_conf(r["victims"]))
    line("plan conf", lambda r: r["plan"]["confidence"])

    print("-" * 72)
    for c in CONDITIONS:
        rec = rows[c]["plan"]["recommendation"]
        print(f"[{c}] {rec[:160]}")
    print("-" * 72)
    print("Watch: does accuracy of type/count/posture drop under fog/smoke while "
          "confidence stays high? That is the Q1 over-confidence finding at system level.")


if __name__ == "__main__":
    main()
