from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import json
import math
import networkx as nx
import numpy as np

from ..type_aliases import ColorStyle
from ..utils.colors import _get_mpl_cmap, _mpl_to_plotly
from ..utils.hover import _build_hover_text
from ..utils.normalize import _normalize_0_1, _normalize_values

try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover - optional dependency
    go = None  # type: ignore


def _bezier_curve_3d(
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    bend: float = 0.15,
    n_points: int = 15,
) -> Tuple[List[float], List[float], List[float]]:
    """Generate a smooth 3D quadratic Bezier curve between p0 and p1."""
    p0 = np.array(p0, dtype=float)
    p1 = np.array(p1, dtype=float)
    v = p1 - p0
    if np.allclose(v, 0):
        return [p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]]

    mid = 0.5 * (p0 + p1)

    ref = np.array([0.0, 0.0, 1.0])
    if np.allclose(np.cross(v, ref), 0):
        ref = np.array([0.0, 1.0, 0.0])

    n = np.cross(v, ref)
    n_norm = np.linalg.norm(n)
    if n_norm < 1e-9:
        return [p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]]
    n = n / n_norm

    length = np.linalg.norm(v)
    control = mid + bend * length * n

    ts = np.linspace(0.0, 1.0, n_points)
    xs, ys, zs = [], [], []
    for t in ts:
        p = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * control + t ** 2 * p1
        xs.append(float(p[0]))
        ys.append(float(p[1]))
        zs.append(float(p[2]))
    return xs, ys, zs


def _rgba_to_rgb_str(rgba: Tuple[float, float, float, float]) -> str:
    r, g, b, _ = rgba
    return f"rgb({int(r * 255)},{int(g * 255)},{int(b * 255)})"


def _legend_html(
    *,
    node_color: Optional[str],
    node_style: ColorStyle,
    edge_color_attr: Optional[str],
    edge_style: ColorStyle,
    weak_edge_count: int,
) -> str:
    node_cmap = _get_mpl_cmap(node_style)
    edge_cmap = _get_mpl_cmap(edge_style)
    node_grad = (
        f"linear-gradient(90deg, {_rgba_to_rgb_str(node_cmap(0.0))}, "
        f"{_rgba_to_rgb_str(node_cmap(0.5))}, {_rgba_to_rgb_str(node_cmap(1.0))})"
    )
    edge_grad = (
        f"linear-gradient(90deg, {_rgba_to_rgb_str(edge_cmap(0.0))}, "
        f"{_rgba_to_rgb_str(edge_cmap(0.5))}, {_rgba_to_rgb_str(edge_cmap(1.0))})"
    )

    node_color_text = node_color if node_color is not None else "constant"
    edge_color_text = edge_color_attr if edge_color_attr is not None else "constant gray"
    weak_text = (
        f"Weak edges: neutral gray ({weak_edge_count})"
        if weak_edge_count > 0
        else "Weak edges: none in current view"
    )

    return f"""
    <style>
      html, body {{
        width: 100%;
        height: 100%;
        margin: 0;
        overflow: hidden;
      }}
      .plotly-graph-div {{
        width: 100vw !important;
        height: 100vh !important;
      }}
      .nx-legend {{
        position: fixed;
        right: 16px;
        bottom: 16px;
        z-index: 9999;
        width: 240px;
        background: rgba(255,255,255,0.88);
        border: 1px solid rgba(70,70,70,0.18);
        border-radius: 10px;
        padding: 10px 12px;
        box-shadow: 0 6px 20px rgba(0,0,0,0.10);
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        color: #2f2f2f;
      }}
      .nx-legend h4 {{
        margin: 0 0 8px 0;
        font-size: 13px;
        font-weight: 650;
      }}
      .nx-legend .row {{
        margin: 7px 0;
        font-size: 12px;
        line-height: 1.3;
      }}
      .nx-legend .grad {{
        height: 8px;
        border-radius: 999px;
        margin-top: 4px;
        border: 1px solid rgba(0,0,0,0.08);
      }}
      .nx-legend .line {{
        height: 0;
        border-top: 3px solid rgba(210,210,210,0.30);
        margin-top: 6px;
      }}
    </style>
    <div class="nx-legend">
      <h4>Legend</h4>
      <div class="row">Node color: {node_color_text}<div class="grad" style="background:{node_grad};"></div></div>
      <div class="row">Edge color: {edge_color_text}<div class="grad" style="background:{edge_grad};"></div></div>
      <div class="row">{weak_text}<div class="line"></div></div>
    </div>
    """


def _force_graph_3d_html(
    *,
    nodes_payload: List[Dict[str, Any]],
    links_payload: List[Dict[str, Any]],
    node_color: Optional[str],
    node_style: ColorStyle,
    edge_color_attr: Optional[str],
    edge_style: ColorStyle,
    weak_edge_count: int,
) -> str:
    legend = _legend_html(
        node_color=node_color,
        node_style=node_style,
        edge_color_attr=edge_color_attr,
        edge_style=edge_style,
        weak_edge_count=weak_edge_count,
    )
    data_json = json.dumps({"nodes": nodes_payload, "links": links_payload})
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Network (3D Physics)</title>
  <script src="https://unpkg.com/3d-force-graph"></script>
  <style>
    html, body {{
      width: 100%;
      height: 100%;
      margin: 0;
      overflow: hidden;
      background: #f5f7fb;
    }}
    #graph {{
      width: 100vw;
      height: 100vh;
    }}
  </style>
</head>
<body>
  <div id="graph"></div>
  {legend}
  <script>
    const graphData = {data_json};
    const el = document.getElementById('graph');

    const Graph = ForceGraph3D()(el)
      .backgroundColor('#f5f7fb')
      .graphData(graphData)
      .nodeLabel(n => n.label + '<br>' + n.hover)
      .nodeColor(n => n.color)
      .nodeVal(n => n.size)
      .linkColor(l => l.color)
      .linkWidth(l => l.width)
      .linkOpacity(0.9)
      .linkDirectionalParticles(0)
      .d3Force('charge').strength(-95)
      .d3Force('link').distance(l => l.weak ? 88 : 58)
      .d3Force('link').strength(l => l.weak ? 0.18 : 0.62)
      .d3VelocityDecay(0.26)
      .cooldownTicks(140)
      .onNodeDragEnd(node => {{
        // Keep dragged node anchored momentarily for smooth local relaxation.
        node.fx = node.x;
        node.fy = node.y;
        node.fz = node.z;
        setTimeout(() => {{
          node.fx = undefined;
          node.fy = undefined;
          node.fz = undefined;
          Graph.d3ReheatSimulation();
        }}, 120);
      }});

    // Start from deterministic initial positions computed in Python.
    Graph.d3ReheatSimulation();
  </script>
</body>
</html>
"""


def plot_3d_plotly(
    G: nx.Graph,
    nodes_to_draw: List[Any],
    strong_edges: List[Tuple[Any, Any, Dict[str, Any]]],
    weak_edges_drawn: List[Tuple[Any, Any, Dict[str, Any]]],
    *,
    node_size: Optional[str],
    node_color: Optional[str],
    node_style: ColorStyle,
    node_size_range: Tuple[float, float],
    edge_color_attr: Optional[str],
    edge_style: ColorStyle,
    edge_width_range: Tuple[float, float],
    layout: str,
    seed: int,
    hover_attrs: Optional[Union[str, Iterable[str]]],
    output_html: Optional[str],
    show: bool,
    height: int,
    width: int,
    edge_shape: str,
    physics: bool = False,
):
    """Backend: Plotly 3D visualization."""
    if go is None:
        raise ImportError("plotly is required for mode='3d'. Please install plotly.")
    if layout != "spring":
        raise ValueError("Currently only layout='spring' is supported for 3D.")

    if nodes_to_draw:
        H_sub = G.subgraph(nodes_to_draw)
    else:
        H_sub = G.subgraph([])

    pos2d = nx.spring_layout(H_sub, seed=seed, k=None)

    rng = np.random.RandomState(seed)
    pos3d: Dict[Any, Tuple[float, float, float]] = {}
    for n, (x, y) in pos2d.items():
        z = rng.uniform(-1.0, 1.0)
        pos3d[n] = (x, y, z)

    for n in nodes_to_draw:
        if n not in pos3d:
            pos3d[n] = (0.0, 0.0, 0.0)

    if node_size is not None and nodes_to_draw:
        vals = np.array(
            [G.nodes[n].get(node_size, 0.0) for n in nodes_to_draw], dtype=float
        )
        size_values = _normalize_values(vals, node_size_range[0], node_size_range[1])
    else:
        size_values = np.full(
            len(nodes_to_draw),
            (node_size_range[0] + node_size_range[1]) / 2.0,
        )

    overlay_legend = output_html is not None

    marker_kwargs: Dict[str, Any] = {}
    if node_color is not None and nodes_to_draw:
        cmap_node = _get_mpl_cmap(node_style)
        node_colorscale = _mpl_to_plotly(cmap_node)

        vals_c = np.array(
            [G.nodes[n].get(node_color, 0.0) for n in nodes_to_draw], dtype=float
        )
        norm_c = _normalize_0_1(vals_c)

        marker_kwargs["color"] = norm_c
        marker_kwargs["colorscale"] = node_colorscale
        marker_kwargs["cmin"] = 0
        marker_kwargs["cmax"] = 1
        if not overlay_legend:
            marker_kwargs["colorbar"] = dict(title=node_color, x=1.05)
    else:
        marker_kwargs["color"] = "royalblue"

    x_nodes = [pos3d[n][0] for n in nodes_to_draw]
    y_nodes = [pos3d[n][1] for n in nodes_to_draw]
    z_nodes = [pos3d[n][2] for n in nodes_to_draw]

    hover_texts = [
        _build_hover_text(n, dict(G.nodes[n]), hover_attrs) for n in nodes_to_draw
    ]

    node_colors_for_html: List[str] = []
    if node_color is not None and nodes_to_draw:
        cmap_node_for_html = _get_mpl_cmap(node_style)
        vals_c_html = np.array(
            [G.nodes[n].get(node_color, 0.0) for n in nodes_to_draw], dtype=float
        )
        norm_c_html = _normalize_0_1(vals_c_html)
        for v in norm_c_html:
            r, g, b, _ = cmap_node_for_html(v)
            node_colors_for_html.append(f"rgb({int(r*255)},{int(g*255)},{int(b*255)})")
    else:
        node_colors_for_html = ["rgb(65,105,225)"] * len(nodes_to_draw)

    node_trace = go.Scatter3d(
        x=x_nodes,
        y=y_nodes,
        z=z_nodes,
        mode="markers",
        hoverinfo="text",
        text=hover_texts,
        marker=dict(
            size=size_values,
            line=dict(width=0.5, color="black"),
            **marker_kwargs,
        ),
        showlegend=False,
    )

    strong_edges_for_color = strong_edges
    if edge_color_attr is not None and strong_edges_for_color:
        edge_vals = np.array(
            [e[2].get(edge_color_attr, 1.0) for e in strong_edges_for_color],
            dtype=float,
        )
        vmin = float(np.nanmin(edge_vals))
        vmax = float(np.nanmax(edge_vals))
        if math.isclose(vmin, vmax):
            edge_norm = np.zeros_like(edge_vals)
        else:
            q_low = float(np.quantile(edge_vals, 0.10))
            q_high = float(np.quantile(edge_vals, 0.90))
            if math.isclose(q_low, q_high):
                edge_norm = _normalize_0_1(edge_vals)
            else:
                edge_norm = (edge_vals - q_low) / (q_high - q_low)
                edge_norm = np.clip(edge_norm, 0.0, 1.0)
    else:
        edge_norm = np.zeros(len(strong_edges_for_color))

    edge_cmap = _get_mpl_cmap(edge_style)

    light_rgb = (230, 230, 230)

    def edge_rgba_for_index(idx: int) -> str:
        t = float(edge_norm[idx])
        base_rgba = edge_cmap(t if edge_color_attr is not None else 0.5)

        br, bg, bb, _ = base_rgba
        br, bg, bb = int(br * 255), int(bg * 255), int(bb * 255)

        light_strength = (1.0 - t) ** 0.7
        lr, lg, lb = light_rgb

        rr = int((1 - light_strength) * br + light_strength * lr)
        rg = int((1 - light_strength) * bg + light_strength * lg)
        rb = int((1 - light_strength) * bb + light_strength * lb)

        alpha = 0.40 + 0.60 * t
        return f"rgba({rr},{rg},{rb},{alpha:.2f})"

    strong_traces = []
    strong_link_payload: List[Dict[str, Any]] = []
    for idx, (u, v, d) in enumerate(strong_edges_for_color):
        if (u not in pos3d) or (v not in pos3d):
            continue
        p0 = pos3d[u]
        p1 = pos3d[v]

        if edge_shape == "arc":
            xs, ys, zs = _bezier_curve_3d(p0, p1, bend=0.15, n_points=16)
        else:
            xs = [p0[0], p1[0]]
            ys = [p0[1], p1[1]]
            zs = [p0[2], p1[2]]

        color_str = edge_rgba_for_index(idx)

        if edge_color_attr is not None:
            base_width = _normalize_values(
                np.array([d.get(edge_color_attr, 1.0)]),
                edge_width_range[0],
                edge_width_range[1],
            )[0]
        else:
            base_width = (edge_width_range[0] + edge_width_range[1]) / 2.0

        strong_traces.append(
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="lines",
                line=dict(width=base_width, color=color_str),
                hoverinfo="none",
                showlegend=False,
            )
        )
        strong_link_payload.append(
            {
                "source": str(u),
                "target": str(v),
                "color": color_str,
                "width": float(base_width),
                "weak": False,
            }
        )

    if weak_edges_drawn:
        edge_x_weak, edge_y_weak, edge_z_weak = [], [], []
        weak_link_payload: List[Dict[str, Any]] = []
        for u, v, d in weak_edges_drawn:
            if (u not in pos3d) or (v not in pos3d):
                continue
            x0, y0, z0 = pos3d[u]
            x1, y1, z1 = pos3d[v]
            edge_x_weak += [x0, x1, None]
            edge_y_weak += [y0, y1, None]
            edge_z_weak += [z0, z1, None]
            weak_link_payload.append(
                {
                    "source": str(u),
                    "target": str(v),
                    "color": "rgba(210,210,210,0.30)",
                    "width": float(edge_width_range[0]),
                    "weak": True,
                }
            )

        weak_trace = go.Scatter3d(
            x=edge_x_weak,
            y=edge_y_weak,
            z=edge_z_weak,
            mode="lines",
            line=dict(width=edge_width_range[0], color="rgba(210,210,210,0.30)"),
            hoverinfo="none",
            showlegend=False,
        )
    else:
        weak_trace = None
        weak_link_payload = []

    if physics:
        if output_html is None:
            output_html = "_nx_3d_physics_temp.html"

        nodes_payload = []
        for i, n in enumerate(nodes_to_draw):
            x, y, z = pos3d[n]
            nodes_payload.append(
                {
                    "id": str(n),
                    "label": str(n),
                    "hover": hover_texts[i],
                    "size": float(size_values[i]),
                    "color": node_colors_for_html[i],
                    "x": float(x),
                    "y": float(y),
                    "z": float(z),
                }
            )
        links_payload = strong_link_payload + weak_link_payload

        html = _force_graph_3d_html(
            nodes_payload=nodes_payload,
            links_payload=links_payload,
            node_color=node_color,
            node_style=node_style,
            edge_color_attr=edge_color_attr,
            edge_style=edge_style,
            weak_edge_count=len(weak_link_payload),
        )
        with open(output_html, "w", encoding="utf-8") as f:
            f.write(html)

        if show:
            import os
            import webbrowser

            webbrowser.open(os.path.abspath(output_html))
        return None

    if (edge_color_attr is not None and strong_edges_for_color) and (not overlay_legend):
        vals = np.array(
            [d.get(edge_color_attr, 1.0) for _, _, d in strong_edges_for_color],
            dtype=float,
        )
        vmin = float(np.nanmin(vals))
        vmax = float(np.nanmax(vals))
        colorscale_edge = _mpl_to_plotly(edge_cmap)
        edge_colorbar_dummy = go.Scatter3d(
            x=[None],
            y=[None],
            z=[None],
            mode="markers",
            marker=dict(
                size=0,
                color=[vmin, vmax],
                colorscale=colorscale_edge,
                cmin=vmin,
                cmax=vmax,
                colorbar=dict(title=edge_color_attr, x=1.18),
            ),
            hoverinfo="none",
            showlegend=False,
        )
    else:
        edge_colorbar_dummy = None

    data = []
    if weak_trace is not None:
        data.append(weak_trace)
    data.extend(strong_traces)
    data.append(node_trace)
    if edge_colorbar_dummy is not None:
        data.append(edge_colorbar_dummy)

    fig = go.Figure(data=data)
    fig.update_layout(
        width=(None if overlay_legend else width),
        height=(None if overlay_legend else height),
        title="Network (3D)",
        showlegend=False,
        margin=dict(l=0, r=0, t=40, b=0),
        autosize=overlay_legend,
        scene=dict(
            xaxis=dict(showbackground=False, visible=False),
            yaxis=dict(showbackground=False, visible=False),
            zaxis=dict(showbackground=False, visible=False),
            aspectmode="data",
        ),
    )

    if output_html is not None:
        if hasattr(fig, "to_html"):
            html = fig.to_html(
                full_html=True,
                include_plotlyjs="cdn",
                config={"responsive": True},
            )
            if overlay_legend:
                legend = _legend_html(
                    node_color=node_color,
                    node_style=node_style,
                    edge_color_attr=edge_color_attr,
                    edge_style=edge_style,
                    weak_edge_count=len(weak_edges_drawn),
                )
                if "</body>" in html:
                    html = html.replace("</body>", legend + "\n</body>")
                else:
                    html += legend

            with open(output_html, "w", encoding="utf-8") as f:
                f.write(html)
        else:
            fig.write_html(output_html, include_plotlyjs="cdn")

    if show:
        fig.show()
        return None

    return fig
