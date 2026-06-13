# Reference-Based Manga Colorization via Graph Correspondence and Quadratic Programming

Unofficial reproduction of:

> Sato et al., *"Reference-based manga colorization by graph correspondence using quadratic programming"*, SIGGRAPH Asia Technical Briefs, 2014.

---

## Pipeline

1. **Segment** the colored reference into connected color blocks, and the monochrome target into closed line-art regions.
2. **Represent** each region as a graph node with centroid and area.
3. **Build** the pairwise cost matrix **Q** from pairwise length, angle, and area differences between node pairs (Eq. 2–6 of the paper).
4. **Solve** the convexified continuous relaxation of the 0–1 quadratic program (Eq. 7–9) using SLSQP (CPU) or Frank-Wolfe (GPU).
5. **Discretize** the relaxed assignment into a one-to-one matching with the Hungarian algorithm.
6. **Transfer** the dominant color of each matched reference region to the corresponding target region.

### Demo result

| Reference (colored) | Target (line art) | Output (colorized) |
|:---:|:---:|:---:|
| ![ref](examples/demo/demo_reference.png) | ![target](examples/demo/demo_target.png) | ![out](examples/demo/demo_output.png) |

---

## Installation

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
```

For the GPU solver (`--solver qp-gpu-fw`) also install PyTorch:

```bash
pip install torch
```

---

## Quick start — built-in demo

Generates a synthetic colored reference and a matching monochrome line-art, then runs the full pipeline:

```bash
python reproduce_manga_qp_colorization.py \
  --make-demo examples/demo \
  --max-nodes 20 \
  --min-area 30
```

Outputs written to `examples/demo/`:

| File | Description |
|---|---|
| `demo_reference.png` | Synthetic colored reference |
| `demo_target.png` | Synthetic monochrome target |
| `demo_output.png` | Colorized result |
| `debug/reference_labels.png` | Reference segmentation visualization |
| `debug/target_labels.png` | Target segmentation visualization |
| `debug/relaxed_assignment.png` | Continuous relaxed assignment matrix |
| `debug/binary_assignment.png` | Discretized one-to-one assignment matrix |
| `debug/metadata.json` | Per-match records and solver metadata |

---

## Usage

```bash
python reproduce_manga_qp_colorization.py \
  --reference path/to/colored_reference.png \
  --target    path/to/target_lineart.png \
  --output    path/to/colorized_output.png \
  --debug-dir path/to/debug_dir
```

**Input requirements:**

- The reference should be a colored manga panel.
- The target should be a monochrome line-art panel.
- Black (or near-black) ink lines should form closed regions.
- Reference and target should share a similar pose / composition for best results.

---

## Parameters

### I/O

| Argument | Default | Description |
|---|---|---|
| `--reference` | — | Path to the colored reference image |
| `--target` | — | Path to the monochrome target image |
| `--output` | — | Output path for the colorized image |
| `--debug-dir` | — | Optional directory for debug visualizations and metadata |
| `--make-demo DIR` | — | Generate a synthetic demo in DIR and run the pipeline |

---

### Segmentation — Reference image

| Argument | Default | Description |
|---|---|---|
| `--reference-region-mode` | `line` | `line`: segment by closed ink-bounded regions (same as target). `color`: segment by connected same-color blocks |
| `--reference-line-threshold` | `50` | Pixels with max channel ≤ this are treated as ink for the reference |
| `--reference-color-bin-size` | `1` | RGB quantization bin size for color-block segmentation. `1` = exact equality |
| `--reference-color-tolerance` | `0` | Per-channel flood-fill tolerance for color-block segmentation. `0` = use bin-quantized mode |
| `--reference-background-threshold` | `245` | Pixels with min channel ≥ this, connected to the image border, are removed as background. Use `-1` to disable |
| `--reference-color-statistic` | `dominant` | Color assigned to each reference region: `dominant` (most frequent color bin) or `mean` |
| `--dominant-color-line-threshold` | `120` | When computing dominant color, ignore pixels with max channel ≤ this (avoids dark ink skewing the color). Use `-1` to disable |
| `--dominant-color-bin-size` | `8` | RGB bin size for dominant-color histogram. Larger values reduce anti-aliasing noise |
| `--reference-min-area` | `None` | Minimum region area (pixels) for the reference only. Falls back to `--min-area` if not set |

---

### Segmentation — Target image

| Argument | Default | Description |
|---|---|---|
| `--target-line-threshold` | `80` | Pixels with max channel ≤ this are treated as ink for the target |
| `--target-min-area` | `None` | Minimum region area (pixels) for the target only. Falls back to `--min-area` if not set |

---

### Segmentation — Shared

| Argument | Default | Description |
|---|---|---|
| `--min-area` | `1` | Discard regions smaller than this many pixels. `1` keeps single-pixel regions |
| `--keep-border-regions` | `False` | Keep regions that touch the image border. By default they are dropped as background |
| `--connectivity` | `4` | Connected-component connectivity: `4` or `8` |
| `--max-nodes` | `60` | Keep at most this many largest regions per image. `0` = no cap |

---

### Solver

| Argument | Default | Description |
|---|---|---|
| `--solver` | `qp` | `qp`: CPU SLSQP on the full relaxed QP (paper method). `linear`: fast Hungarian matching on a spatial+area cost (not the paper's QP objective). `qp-gpu-fw`: GPU Frank-Wolfe on the full dense Q |
| `--max-qp-nodes` | `35` | Refuse dense Q construction above this padded node count for `--solver qp` |
| `--alpha` | `1.0` | Color transfer blend: `1.0` = fully replace with reference color, `0.0` = no change |

---

### CPU QP solver (`--solver qp`)

| Argument | Default | Description |
|---|---|---|
| `--maxiter` | `500` | Maximum SLSQP iterations |
| `--ftol` | `1e-8` | SLSQP objective convergence tolerance |
| `--exact-eig-limit` | `900` | Use exact eigendecomposition for matrices smaller than this variable count; use sparse Lanczos above it |

---

### GPU Frank-Wolfe solver (`--solver qp-gpu-fw`)

| Argument | Default | Description |
|---|---|---|
| `--gpu-device` | `cuda:0` | PyTorch device string |
| `--gpu-dtype` | `float32` | Dense Q matrix dtype: `float32` or `float64` |
| `--gpu-q-block-size` | `256` | Rows processed per block when building Q on GPU |
| `--gpu-convexify` | `False` | Estimate the smallest eigenvalue (LOBPCG) and apply the paper's diagonal shift to make Q PSD |
| `--gpu-eig-iters` | `80` | LOBPCG iterations for eigenvalue estimation |
| `--gpu-eig-tol` | `1e-4` | LOBPCG convergence tolerance |
| `--fw-iters` | `200` | Maximum Frank-Wolfe iterations |
| `--fw-tol` | `1e-4` | Frank-Wolfe dual-gap stopping tolerance |
| `--fw-log-every` | `10` | Print progress every N iterations. `0` = silent |

---

## Examples

### Small scene — CPU QP

```bash
python reproduce_manga_qp_colorization.py \
  --reference ref.png \
  --target    target.png \
  --output    out.png \
  --debug-dir debug \
  --reference-region-mode color \
  --min-area 1 \
  --reference-min-area 50 \
  --target-min-area 50 \
  --max-nodes 30 \
  --solver qp
```

### Large scene — GPU Frank-Wolfe

```bash
python reproduce_manga_qp_colorization.py \
  --reference ref.png \
  --target    target.png \
  --output    out.png \
  --reference-region-mode color \
  --min-area 1 \
  --reference-min-area 40 \
  --target-min-area 40 \
  --max-nodes 0 \
  --solver qp-gpu-fw \
  --gpu-device cuda:0 \
  --gpu-convexify \
  --fw-iters 1000 \
  --fw-log-every 50
```

### Many small regions — linear fallback

```bash
python reproduce_manga_qp_colorization.py \
  --reference ref.png \
  --target    target.png \
  --output    out.png \
  --min-area 1 \
  --reference-min-area 50 \
  --target-min-area 50 \
  --max-nodes 0 \
  --solver linear \
  --reference-region-mode color
```

---

## Code–paper correspondence

| Paper | Code |
|---|---|
| Eq. 2–5 — pairwise edge cost (`d_length · d_angle · d_area`) | `length_angle_area_cost()` |
| Eq. 6 — Q matrix assembly | `build_q_matrix()` / `build_q_matrix_torch()` |
| Eq. 7 — doubly-stochastic assignment constraints | `build_assignment_constraint()` |
| Eq. 8–9 — convexified continuous relaxation + discretization | `solve_relaxed_qp()` / `solve_gpu_frank_wolfe_qp()` |
| Color propagation | `apply_color_transfer()` |

---

## Differences from the original paper

This is an **unofficial** reproduction based solely on the paper text.

- **Segmentation**: The paper uses superpixels and a specialized preprocessing step not described in detail. Here, the colored reference is segmented into connected same-color blocks (exact or tolerance-based), and the monochrome target is segmented into ink-bounded closed regions. This is practical and functional but not identical to the original.
- **No interactive correction**: The paper mentions a user-correction interface; this implementation is fully automatic.
- **Dense Q matrix**: Q is built as a dense `n²×n²` matrix. This is memory-intensive and slow for large n. The `--max-qp-nodes` guard and the `qp-gpu-fw` solver mitigate this.
- **Linear fallback**: `--solver linear` (spatial + area cost, Hungarian matching) is an engineering shortcut for large region counts; it does not optimize the paper's quadratic objective.

---

## Citation

```bibtex
@inproceedings{sato2014manga,
  title     = {Reference-based manga colorization by graph correspondence using quadratic programming},
  author    = {Sato, Takanori and Hachisuka, Toshiya and Sugimoto, Masanori and Igarashi, Takeo},
  booktitle = {SIGGRAPH Asia Technical Briefs},
  year      = {2014}
}
```
