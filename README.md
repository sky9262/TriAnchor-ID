# TriAnchor-ID

**Multi-View Semantic Identity Anchoring for Pose-Aware Personalized Diffusion**

TriAnchor-ID is a prototype research project for identity-conditioned diffusion portrait generation. The project explores whether a multi-view, quality-weighted semantic face identity anchor can reduce identity drift compared with a single-reference baseline when generating personalized portraits with diffusion models.

> DOI: https://doi.org/10.5281/zenodo.19836585  
> Author: Akash Kumar  
> Status: Prototype / preprint research artifact

---

## Overview

Personalized diffusion models often preserve a subject's identity under simple prompts, but the identity can drift under stronger pose, lighting, expression, or style changes. TriAnchor-ID addresses this problem by building an **Identity Capsule** from multiple reference views of the same person.

The current prototype implements:

- Multi-view face detection using InsightFace / ArcFace-style embeddings
- Quality-weighted identity embedding aggregation
- Landmark-derived geometric observations
- A structured identity capsule artifact
- IP-Adapter FaceID generation hooks
- Qualitative ablation examples
- Post-generation evaluation design for ArcFace similarity and identity drift

The current prototype does **not** claim full 3DMM/FLAME fitting, UV texture locking, or a mathematical guarantee of identity consistency. Those components are defined as future extensions.

---

## Repository Structure

```text
TriAnchor-ID/
├── docs/
│   └── TriAnchor_ID_paper.pdf
├── notebooks/
│   └── TriAnchor_ID_Corrected_Akash_Kumar.ipynb
├── figures/
│   ├── qualitative_comparison.png
│   ├── multiview_reference_detections.png
│   └── facial_topology.png
├── logs/
│   ├── capsule_extraction_log.txt
│   └── ablation_generation_log.txt
├── src/
│   ├── capsule_schema.py
│   └── metrics.py
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md
```

---

## Method Summary

TriAnchor-ID separates identity into implemented and future components:

| Component | Status | Role |
|---|---:|---|
| `e_id` semantic identity embedding | Implemented | ArcFace/InsightFace-style global identity anchor |
| Multi-view quality weighting | Implemented | Downweights weaker reference images during embedding aggregation |
| 2D/3D landmarks | Implemented | Geometric observations and topology visualization |
| `alpha_shape` FLAME/3DMM identity shape | Future work | Physical 3D face-shape parameter |
| UV texture representation | Future work | Texture and high-frequency identity details |
| Spatial ControlNet branch | Future work | Landmark/depth/normal conditioning |
| Identity consistency critic | Future work | Inference-time correction against identity drift |

---

## Figures

### Multi-view reference detections

The prototype extracts face detections and landmarks from multiple reference views.

![Multi-view reference detections](figures/multiview_reference_detections.png)

### Landmark-derived facial topology

The current geometry is landmark-derived evidence, not a fitted FLAME/3DMM shape vector.

![Facial topology](figures/facial_topology.png)

### Qualitative ablation example

Image A uses multi-view identity anchoring. Image B is a baseline/single-reference style comparison. This is a qualitative illustration only; a rigorous benchmark requires repeated seeds and quantitative metrics.

![Qualitative comparison](figures/qualitative_comparison.png)

---

## Installation

The notebook is intended for Google Colab with GPU support.

```bash
pip install -r requirements.txt
```

Core dependencies include:

- `torch`
- `diffusers`
- `transformers`
- `accelerate`
- `insightface`
- `onnxruntime-gpu`
- `opencv-python`
- `numpy`
- `pillow`
- `matplotlib`
- `scipy`

---

## Quick Start

1. Open the notebook:

```text
notebooks/TriAnchor_ID_Corrected_Akash_Kumar.ipynb
```

2. Upload 3--5 clear reference images of the same consenting subject.

3. Run the identity extraction cells to create:

```text
trianchor_eid.npy
trianchor_identity_capsule.npz
```

4. Run the generation cells with IP-Adapter FaceID hooks.

5. Evaluate generated images with ArcFace cosine similarity and identity drift.

---

## Evaluation Plan

A stronger benchmark should compare the following methods using identical prompts, seeds, and generation settings:

| Method | Description |
|---|---|
| Text-only | No identity reference |
| Single-reference FaceID | One face reference image |
| Multi-view `e_id` | Quality-weighted average identity anchor |
| Multi-view `e_id` + spatial branch | Future ControlNet/depth/landmark conditioning |

Recommended metrics:

- ArcFace cosine similarity
- Identity drift score: `1 - cosine_similarity`
- Face detection failure rate
- Landmark normalized mean error
- Prompt alignment score
- Runtime
- Mean, standard deviation, and 95% confidence intervals

---

## Research Claim Boundary

This project should be cited as a prototype experiment, not as a proven state-of-the-art method.

Safe claim:

> TriAnchor-ID proposes and demonstrates a prototype pipeline for multi-view semantic identity anchoring in identity-conditioned diffusion portrait generation.

Unsafe claim:

> TriAnchor-ID guarantees perfect biometric identity preservation.

---

## Ethics and Privacy

Face embeddings and identity capsules are sensitive personal data. Use this project only with images of yourself or subjects who have explicitly consented. Do not use this system to generate non-consensual images, impersonate real people, or create misleading identity-based media.

Do not publish private reference images or identity capsule files unless the subject has given clear permission.

---

## Citation

```bibtex
@misc{kumar2026trianchorid,
  author       = {Kumar, Akash},
  title        = {TriAnchor-ID: Multi-View Semantic Identity Anchoring for Pose-Aware Personalized Diffusion},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.19836585},
  url          = {https://doi.org/10.5281/zenodo.19836585}
}
```

---

## License

This repository is released under the MIT License for code. The paper is released under CC-BY-4.0 through Zenodo.
