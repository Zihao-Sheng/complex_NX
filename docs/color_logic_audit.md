# Color Logic Audit (Preservation Checklist)

This audit covers all color-related logic in the package and marks what must be preserved.

## 1) Node color mapping

- File: `src/complex_nx/backends/pyvis2d.py`
  - `community_partition` branch: node colors are discrete categories via `matplotlib.tab20`.
  - `node_color` branch: numeric attribute normalized to `[0,1]`, then mapped by selected colormap.
  - fallback branch: constant node color (`#4169E1`) when no color attribute is provided.
- File: `src/complex_nx/backends/plotly3d.py`
  - `node_color` branch: numeric attribute normalized to `[0,1]` and displayed with colorscale + colorbar.
  - fallback branch: constant node color (`royalblue`) when no color attribute is provided.

Preservation rule: keep all three branches in 2D and both branches in 3D.

## 2) Edge color mapping (strong edges)

- File: `src/complex_nx/backends/pyvis2d.py`
  - if `edge_colormap=True` and `edge_color_attr` exists, edge values are normalized and colored by selected colormap.
  - otherwise fallback to neutral gray (`rgba(160,160,160,0.8)`).
- File: `src/complex_nx/backends/plotly3d.py`
  - strong-edge color is derived from colormap + lightening + alpha scaling with normalized weight.
  - optional edge colorbar is rendered when `edge_color_attr` is available.

Preservation rule: keep weighted strong-edge color variation and fallback behavior.

## 3) Weak-edge readability channel

- File: `src/complex_nx/backends/pyvis2d.py`
  - weak edges are rendered with fixed transparent light gray: `rgba(210,210,210,0.5)`.
- File: `src/complex_nx/backends/plotly3d.py`
  - weak edges are rendered with fixed transparent light gray: `rgba(210,210,210,0.30)`.
- File: `src/complex_nx/api.py`
  - weak edges are selected by `weak_weights` and sampled by `weak_max_per_node`.

Preservation rule: keep weak-edge neutral/transparent treatment as a dedicated readability layer.

## 4) Colormap style selection

- File: `src/complex_nx/utils/colors.py`
  - `_get_mpl_cmap` maps style names (`turbo`, `viridis`, `plasma`, `inferno`, etc.) to matplotlib colormaps.
  - unknown style falls back to `viridis`.

Preservation rule: keep style-name mapping + safe fallback.

## 5) Scope for style redesign

To avoid breaking the above logic, visual redesign should be done by:

- choosing harmonized `node_style` / `edge_style` values;
- controlling `community_partition` usage per scene;
- tuning size/width ranges and layout settings;
- keeping weak-edge settings unchanged.
