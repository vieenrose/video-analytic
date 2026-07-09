# VLM Training Plan — Fall/Faint Detection with Synthetic Data

**Target workstation:** 2× RTX 5090 (32 GB each, Blackwell) + AMD Ryzen 9 9950X3D (16C/32T), 96–192 GB RAM recommended, ≥4 TB NVMe.
**Deployment target:** Jetson Xavier NX (8 GB, JetPack 5.x, TensorRT 8.5), 3 cameras, DeepStream cascade.
**Goal:** a sub-1B–3B VLM that classifies N-frame windows as `normal / uncertain / fall / faint` with high precision, view/lighting/lens robustness, trained predominantly on synthesized data.

Evidence base: deep-research run of 2026-07 (OmniFall arXiv:2505.19889, SURREACT arXiv:1912.04070, ElderSim arXiv:2010.14742, GTAutoAct arXiv:2401.13414, UnrealFall, RoCoG-v2 arXiv:2303.10280, ICRA'21 domain-randomization benchmark arXiv:2011.07112).

---

## Phase 0 — Environment (week 0)

- Ubuntu 24.04, NVIDIA driver ≥ 570, **CUDA 12.8+, PyTorch 2.7+** (Blackwell sm_120 kernels — older wheels silently fall back or fail), FlashAttention 3 build.
- Stack: `transformers` + `peft` + `trl` (or LLaMA-Factory) for VLM LoRA; `accelerate` DDP over 2 GPUs; NVLink is not available on 5090 — keep gradient sync light (LoRA params only) so PCIe is a non-issue.
- UE5.4+ with MetaHuman + Movie Render Queue; Blender (SMPL-X add-on) as fallback renderer; `smplx`, VIBE/4D-Humans for motion lifting; Kornia + NVIDIA DALI for GPU post-augmentation.
- 9950X3D role: UE5 scene cooking, video encode/decode (32 threads), dataset packing (WebDataset shards).

## Phase 1 — Motion corpus (weeks 1–3)

Falls/faints as **SMPL(-X) motion clips**, three sources:

1. **Lifted from real videos** (SURREACT/GTAutoAct recipe — real dynamics, synthetic appearance): run 4D-Humans/VIBE on UP-Fall, UR Fall, Le2i, CAUCAFall, OOPS fall segments → ~500–1,000 fall motions.
2. **Motion-diffusion, text-prompted** (UnrealFall recipe): generate faint variants underrepresented in datasets — slow slumps, seated collapse, sink-against-wall, catch-on-furniture, ~500 motions, manually screened.
3. **Hard-negative motions, equal budget:** sit down fast, bend, tie shoes, floor exercise, kneel/pray, nap on sofa, pick up object, play with pet/child, ~1,000 motions.

Deliverable: ~2,500 motion clips, class-balanced, each tagged with ground-truth event label + phase annotations (pre-fall / falling / on-floor).

## Phase 2 — Rendering + domain randomization (weeks 2–6, overlaps)

**Engine:** UE5 + MetaHuman retargeting (fork UnrealFall pipeline). Scenes: 10–15 built interiors + 5–10 **Gaussian-splat reconstructions of real rooms** (bedrooms, living rooms, corridors).

**Randomize per clip (sampled, not fixed):**

| Axis | Range |
|---|---|
| Camera pose | full mount distribution: ceiling 2.8 m … eye-level 1.4 m, tilt 0–60° down, incl. deliberately bad placements |
| Lens | FOV 60–180°, parametric fisheye/wide-angle distortion applied in post (Kornia), rolling shutter optional |
| Lighting | day / dusk / single-lamp / TV-glow / near-dark |
| IR/night | grayscale + IR shading, sensor noise, bloom, active-IR hotspot (⚠ unvalidated by literature — must pass real-IR eval before trusted) |
| Appearance | avatar body/age/clothing (skew elderly), textures on walls/floor/furniture |
| Clutter | randomized distractor objects + occluding furniture (verified important, arXiv:2011.07112) |
| Compression | H.264 artifacts at CCTV bitrates, 5–15 FPS temporal subsampling to match deployment |

**Volume over fidelity** (the fidelity-beats-volume claim was refuted in verification): target **50–100 K clips** at 512–640 px, 4–8 s each. One 5090 renders while the other trains; post-augmentation on GPU so re-randomization needs no re-render. Renderer emits free labels: keypoints, segmentation, depth, event phase — also used to fine-tune the stage-1 pose model.

**Real-data anchor set:** OmniFall unified corpus (8 datasets, 29 views) for the real fraction of training and all evaluation. Never train on OOPS-Fall.

## Phase 3 — Teacher (weeks 4–6)

- **Model:** Qwen2.5-VL-7B, LoRA r=32–64, bf16, one GPU (~24–28 GB with 16-frame 448 px inputs, batch via gradient accumulation); second GPU continues rendering/ablations.
- **Data:** full synthetic set + OmniFall real training splits (≈70/30), 8–16 frame windows.
- **Output format:** structured JSON — `{event: normal|uncertain|fall|faint, on_floor, on_furniture, moving, assisted, confidence}`. Grounding auxiliaries trained jointly (reduces hallucinated verdicts).
- **Uncertain class trained explicitly** on ambiguous clips (occluded outcomes, partial views).

## Phase 4 — Distillation → student (weeks 6–8)

- **Student:** SmolVLM2-500M (deployment pick) and Qwen2.5-VL-3B (accuracy ceiling reference) — train both, dual-GPU DDP; 500M is hours/epoch, 3B ~1–3 days total.
- **Recipe:** teacher labels a large unlabeled pool (extra synthetic renders + real non-annotated footage) with soft judgments + short rationales; student trains on ground truth + teacher outputs (response-level distillation). This recovers most of the 7B→student gap and manufactures calibrated `uncertain` supervision.
- **Preserve view-invariance:** low LoRA rank (8–16) on the student, few epochs, keep vision tower frozen first, unfreeze last blocks only if leave-one-view-out improves.
- **Ablations to run (evidence-thin in literature — measure, don't assume):** frame count {4, 8, 16}, input res {384, 448, 512}, synthetic ratio {50, 70, 90 %}, with/without distillation, LoRA rank.

## Phase 5 — Compression for Xavier NX (week 8–9)

- Quantize student → **Q4 GGUF (llama.cpp, CUDA on Volta sm_72)**; TensorRT-LLM does not support Xavier.
- Run all evaluation gates on the **quantized** model. If Q4 costs > 1–2 pp on gate metrics: quantization-aware distillation pass on the workstation (train student under quant noise), re-export.
- Stage-1 pose model: YOLOv8n/11n-pose fine-tuned on synthetic keypoints + COCO → ONNX → TensorRT engine **built on the NX**, INT8 with a calibration set that includes IR/night frames.

## Phase 6 — Evaluation gates (continuous; every retrain)

| Gate | Test | Pass criterion |
|---|---|---|
| G1 | OmniFall cross-dataset (train on none of the 8, test all) | ≥ baseline published I3D/VideoMAE numbers |
| G2 | Leave-one-view-out across OmniFall's 29 views | ≤ 5 pp drop on held-out views vs seen views |
| G3 | **OOPS-Fall wild accidents** (release gate) | recall ≥ 90 % at precision ≥ 90 % on wild clips; staged-to-wild gap tracked every run |
| G4 | False alarms/day on own continuous 24 h no-fall footage (3-camera rig) | < 0.1/camera-day at VLM stage (with cascade gate in front → system-level ~1/month) |
| G5 | Real-IR holdout clips | no more than 3 pp below RGB performance (validates synthetic IR) |

Promotion rule: a candidate model ships to the NX only if it beats the incumbent on G3 **and** G4.

## Phase 7 — Deployment loop (ongoing)

Per-site Gaussian-splat reconstruction → render site-specific falls → small per-site LoRA top-up (minutes on one 5090). Field false positives feed the hard-negative pool; retrain monthly; gates re-run automatically.

---

## Budget summary

| Resource | Estimate |
|---|---|
| Rendering | 1–2 weeks background on one 5090 (50–100 K clips) |
| Teacher LoRA (7B) | 2–4 days, one GPU |
| Student (500M / 3B) | hours / 1–3 days, dual-GPU |
| Full ablation grid | ~1–2 weeks wall-clock, interleaved |
| Disk | ~2–3 TB (renders + shards + checkpoints) |
| End-to-end to first NX-deployable model | **~9 weeks** |

## Known risks (from verified research caveats)

1. No published evidence on sub-3B VLM recipes for this task — Phase 4 ablations are mandatory, not optional.
2. Synthetic IR/night is unvalidated → G5 gate exists specifically for this; collect real IR clips early.
3. All published transfer numbers are from adjacent tasks (action/gesture recognition), self-reported; GTAutoAct's transfer verified only 2-1. Expect the staged-to-wild gap (OmniFall's core finding) to be the hard part — G3 is the gate that matters.
4. Fisheye-distortion augmentation has no published transfer evidence — keep a distorted-real holdout if fisheye cameras are planned.
