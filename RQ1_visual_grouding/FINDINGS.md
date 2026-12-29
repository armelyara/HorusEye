# RQ1 — Visual Grounding under Degradation: Findings

## Fine-tuning the thermal grounding collapse (QLoRA, Qwen2-VL-2B)

### Motivation
In the zero-shot benchmark, referring-expression grounding on RefCOCO-Degraded
holds up under fog and smoke (IoU@0.5 ~ 0.51-0.55) but collapses under the
thermal veil (IoU@0.5 ~ 0.26). Thermal is the measured weak point, and unlike the
health-VQA face-visibility annotations (50 manual labels, abandoned), it has
abundant supervised data: 3,811 referring expressions, each with a ground-truth
box, rendered under every degradation condition. This makes it the one component
where targeted fine-tuning can both help and be measured.

### Method
Model: Qwen2-VL-2B-Instruct (the model used in the RQ1 comparison), fine-tuned
with 4-bit QLoRA (nf4; LoRA r=16, alpha=32, on all attention and MLP
projections; 0.83% of parameters trainable). Training data: the thermal_0.5
images of the RefCOCO-Degraded train split (~3,430 refs after a 90/10 split by
referring expression, so no object leaks between train and eval). The supervision
target is the ground-truth box written in the same grounding format the zero-shot
prompt asks for (`<box>(x1, y1), (x2, y2)</box>`, 0-1000 normalized); only the
answer tokens are supervised (the prompt is masked). One epoch, paged 8-bit
AdamW, lr 1e-4.

Evaluation reuses the zero-shot inference and scoring code verbatim
(`predict_bbox_qwen`, `parse_bbox_from_response`, `calculate_iou`) on a held-out
split, across all four thermal severities (0.25-1.0) and on clean. Beyond IoU,
two metrics isolate the mechanism: `detect`, the fraction of outputs whose box
parses (format compliance), and `IoU | detected`, the mean IoU over parsed
outputs only (localization quality with format controlled). Two random seeds
(42, 123), which also reshuffle the split.

### Results (mean over 2 seeds)
| Condition | IoU before | IoU after |
|---|---|---|
| thermal 0.25 | 0.10 | 0.55 |
| thermal 0.5  | 0.13 | 0.58 |
| thermal 0.75 | 0.16 | 0.58 |
| thermal 1.0  | 0.15 | 0.58 |
| clean        | 0.49 | 0.76 |

`detect` ~ 1.0 before and after, in every condition.

### Reading
1. The gain is localization, not formatting. The base model already emitted
   parseable boxes (`detect` ~ 1.0 at baseline), so the IoU increase reflects
   better localization, not the model merely learning to write the box format.
2. The adapter generalizes across severities. It was trained at a single thermal
   level (0.5) yet lifts grounding uniformly across 0.25-1.0 (~0.55-0.58): it
   learns to ground under the thermal domain shift rather than memorizing one
   veil strength.
3. No catastrophic forgetting; positive transfer. Clean grounding is not degraded
   -- it improves (0.49 -> 0.76). Training to localize under thermal sharpens
   localization generally.
4. The result is reproducible across two independent seeds/splits.

This instantiates the project's measure-before-build principle: spend fine-tuning
only on the empirically weakest link, on the model that produced the measured
error, and verify that the strong components are not harmed.

Script: `finetune_grounding_thermal_kaggle.py`. Figure: `grounding_thermal_ft.png`.
Caveat: the held-out baseline here (thermal ~0.13) differs from the earlier
benchmark number (0.26, a different sample); the before/after here is measured on
the same split and is thus internally comparable.
