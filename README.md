# Optical Flow — Classical Methods and RAFT

Dense per-pixel motion estimation between consecutive frames. Implements classical
Lucas-Kanade (sparse) and Farneback (dense) baselines, then runs pretrained RAFT
(Recurrent All-Pairs Field Transforms) and visualizes its internal architecture.

---

## Results — Benchmark EPE (End-Point Error, pixels — lower is better)

| Method | Sintel Clean | Sintel Final | KITTI |
|---|---|---|---|
| Farneback (classical) | ~7.0 | ~9.5 | ~12.0 |
| PWC-Net (2018) | 2.55 | 3.93 | 3.45 |
| **RAFT (2020)** | **1.43** | **2.71** | **0.63** |
| FlowFormer (2022) | 1.01 | 2.40 | 0.58 |

RAFT is roughly **5× better** than classical Farneback on Sintel and **19×** on KITTI.
The KITTI gap is the largest because real driving involves fast motion (30+ px displacements)
that Farneback's 15px window cannot handle.

![Benchmark](benchmark_epe.png)

---

## Notebook 01 — Classical Optical Flow

Two classical methods on a 35px displacement (intentionally beyond Farneback's ~15px limit):

**Lucas-Kanade (sparse):** Detects corners with Shi-Tomasi, then tracks each one by assuming
flow is constant in a 15×15 window. Stacks one constraint equation per pixel in the window
and solves the overdetermined system with least squares. Works only at corners — flat regions
and long edges suffer from the aperture problem (one equation, two unknowns).

**Farneback (dense):** Models each local neighborhood as a quadratic polynomial, then finds
the displacement that best aligns polynomial coefficients between frames. Computes flow at
every pixel. Fast, runs on CPU, but limited to small displacements (~15px).

**The aperture problem:** the optical flow constraint `Ix·u + Iy·v + It = 0` gives one
equation for two unknowns. Only the motion component perpendicular to an edge is visible —
motion along the edge is indistinguishable from no motion at all. Lucas-Kanade resolves this
by combining equations from a window of pixels with different edge orientations.

![Classical flow](farneback_dense_flow.png)

![LK sparse flow](lk_sparse_flow.png)

---

## Notebook 02 — RAFT

Pretrained RAFT-Large from torchvision (trained on FlyingChairs + FlyingThings3D,
fine-tuned on Sintel and KITTI).

### Architecture

```
Frame 1 + Frame 2
      ↓
Feature Encoder (CNN)          — 256-dim features, downsample 8×
      ↓
All-Pairs Correlation Volume   — dot product between every patch pair: (H/8 × W/8)² table
      ↓
Context Encoder (CNN)          — encodes Frame 1 only, captures scene semantics
      ↓
ConvGRU × 12 iterations        — iteratively refines flow using correlation lookups
      ↓
Dense flow field (H × W × 2)   — upsampled back to full resolution
```

### Correlation Volume

The key innovation over classical methods. Farneback searches a 15px window.
RAFT builds a dot-product similarity table between every feature patch in frame 1
and every patch in frame 2 — a `(H/8 × W/8)²` lookup. A 200px displacement is just
as findable as a 2px one.

A 4-level pyramid of this volume lets the GRU query coarse and fine structure simultaneously.

### Iterative Refinement

Starting from zero flow, each ConvGRU step looks up the correlation volume at the
current estimate, combines it with learned context, and outputs a flow correction.
Early iterations find coarse structure; later ones sharpen boundaries.

![Iterative refinement](raft_iterations.png)

### Correlation Volume Visualization

For a single query point in frame 1, the correlation map shows where RAFT looks
in frame 2. The hotspot reliably lands near the correct displaced location even
when the final flow is noisy — raw matching is more robust than the learned refinement.

![Correlation volume](correlation_volume.png)

### RAFT flow output

![RAFT flow](raft_flow.png)

---

## Key Observation — Correlation vs Refinement

On a query point at the image center, the raw correlation peak landed at **(32, 8)px**
— close to the ground truth (35, 8). But RAFT's final predicted flow at the same
point was **(21, −101)px**.

This reveals the two-stage failure mode on out-of-distribution inputs:

```
Correlation volume  →  correct local match ✓   (simple dot-product, no learned priors)
Context encoder     →  confused by unnatural input ✗
ConvGRU refinement  →  bad context poisons all 12 iterations ✗
```

The correlation volume is robust because it makes no assumptions — just patch similarity.
The ConvGRU has strong learned priors about natural video motion that break on synthetic
frames. RAFT's benchmark numbers come from evaluation on Sintel and KITTI, not arbitrary
image pairs.

---

## Stack

- Python 3.10
- PyTorch + torchvision (RAFT pretrained weights)
- OpenCV (classical flow, visualization)
- scikit-image (test images)
- NumPy, Matplotlib

---

## Project Structure

```
project9_optical_flow/
  notebooks/
    01_classical_flow.ipynb   — Lucas-Kanade sparse + Farneback dense, aperture problem demo
    02_raft_deep_flow.ipynb   — RAFT inference, iterative refinement, correlation volume viz
  README.md
```
