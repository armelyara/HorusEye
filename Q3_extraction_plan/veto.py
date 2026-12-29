"""
HorusEye Q3 - uncertainty veto (the deterministic safeguard).

Encodes the locked design principle (CLAUDE.md / protocol): a model that cannot
be TRUSTED on a prediction VETOES rather than inventing one -- "calibration ->
refusal". This is the culmination of the calibration thread that starts in Q1.

Two vetoes, matching the project's asymmetric-safeguard design:

  1. PERCEPTION veto. A perception confidence may certify a recommendation ONLY
     if it is CALIBRATED -- read from class logits with a fitted temperature.
     A self-reported confidence (e.g. Gemini's own "confidence" field) is NOT
     calibrated: the over-confidence experiments showed it does not track
     accuracy, so it cannot certify anything and the veto forces human
     confirmation. Calibrated confidence below the threshold -> suspend.

  2. TEMPORAL veto (locked, asymmetric). The intervention time-window is NOT
     loop-correctable (the responder cannot see propagation kinetics), so it is
     the highest automation-bias risk. Until the deterministic engine (thermal
     isotherm / dA-dt of the danger mask) exists AND its output is calibrated,
     the countdown is SUSPENDED -- reason "propagation not modellable" -- never
     an invented margin.

Calibration measured on the posture head (Qwen2.5-VL, held-out val):
temperature scaling T=1.65 took ECE 0.117 -> 0.056. See CLAUDE.md.
"""

import math

# Measured temperatures, per calibrated head (fit on val, min-NLL).
# Add a head here only once it has been calibrated the same way.
CALIBRATION_T = {"posture": 1.65}

# Trust a calibrated confidence only above this. Starting value; tune on val
# against the operational cost of a missed vs. a false "proceed".
VETO_THRESHOLD = 0.70


def calibrated_confidence(class_logprobs, head):
    """
    Turn raw per-class log-scores into a CALIBRATED confidence.

    class_logprobs : {label: logprob}  pre-softmax scores over the classes,
                     e.g. the 3 posture scores read from the VLM's logits.
    head           : which calibrated head ("posture", ...) -> its temperature.
    Returns (pred_label, confidence, probs) with temperature T applied.
    """
    T = CALIBRATION_T.get(head, 1.0)
    labels = list(class_logprobs)
    z = [class_logprobs[l] / T for l in labels]
    m = max(z)
    exps = [math.exp(v - m) for v in z]
    s = sum(exps)
    probs = {l: e / s for l, e in zip(labels, exps)}
    pred = max(probs, key=probs.get)
    return pred, probs[pred], probs


def perception_veto(confidence, *, calibrated, threshold=VETO_THRESHOLD):
    """
    Decide whether a perception output may be asserted to the responder.

      not calibrated           -> "uncalibrated": self-reported confidence cannot
                                   be trusted; require human confirmation.
      calibrated, conf <  thr  -> "suspend".
      calibrated, conf >= thr  -> "proceed".
    """
    if not calibrated:
        return {"status": "uncalibrated", "confidence": confidence,
                "threshold": threshold,
                "reason": "self-reported confidence is not calibrated; "
                          "cannot certify -> require human confirmation"}
    if confidence < threshold:
        return {"status": "suspend", "confidence": confidence,
                "threshold": threshold,
                "reason": f"calibrated confidence {confidence:.2f} below "
                          f"threshold {threshold:.2f}"}
    return {"status": "proceed", "confidence": confidence, "threshold": threshold,
            "reason": f"calibrated confidence {confidence:.2f} >= "
                      f"threshold {threshold:.2f}"}


def temporal_veto(window_module_available=False, window_calibrated=False):
    """
    The intervention time-window veto (asymmetric, locked). Suspends the
    countdown unless a deterministic, calibrated time-window engine exists.
    """
    if not window_module_available:
        return {"status": "suspend", "countdown": None,
                "reason": "propagation not modellable: deterministic time-window "
                          "engine not available; refusing to invent a margin"}
    if not window_calibrated:
        return {"status": "suspend", "countdown": None,
                "reason": "time-window estimate not calibrated; refusing to "
                          "assert a margin the responder cannot verify"}
    return {"status": "proceed", "countdown": None,
            "reason": "time-window computed deterministically and calibrated"}


if __name__ == "__main__":
    # Demo the two branches without any model call.
    print("calibrated posture head (T applied):")
    for name, scores in [
        ("confident lying", {"standing": -8.4, "sitting": -6.4, "lying": -1.5}),
        ("ambiguous",       {"standing": -3.1, "sitting": -2.7, "lying": -2.5}),
    ]:
        pred, conf, _ = calibrated_confidence(scores, head="posture")
        v = perception_veto(conf, calibrated=True)
        print(f"  {name:16s}: pred={pred:8s} conf={conf:.2f} -> {v['status']} ({v['reason']})")

    print("\nself-reported (Gemini) posture confidence 0.98:")
    v = perception_veto(0.98, calibrated=False)
    print(f"  -> {v['status']} ({v['reason']})")

    print("\ntemporal window:")
    v = temporal_veto(window_module_available=False)
    print(f"  -> {v['status']} ({v['reason']})")
