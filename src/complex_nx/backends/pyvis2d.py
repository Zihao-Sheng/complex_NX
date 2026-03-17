from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from ..type_aliases import ColorStyle
from ..utils.colors import _get_mpl_cmap
from ..utils.hover import _build_hover_text
from ..utils.normalize import _normalize_0_1, _normalize_values

try:
    from pyvis.network import Network
    _PYVIS_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    Network = None  # type: ignore
    _PYVIS_AVAILABLE = False


def _rgba_to_rgb_str(rgba: Tuple[float, float, float, float]) -> str:
    r, g, b, _ = rgba
    return f"rgb({int(r * 255)},{int(g * 255)},{int(b * 255)})"


def _legend_html(
    *,
    node_color: Optional[str],
    node_style: ColorStyle,
    edge_color_attr: Optional[str],
    edge_style: ColorStyle,
    edge_colormap: bool,
    community_partition: Optional[Dict[Any, int]],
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

    node_color_text = "constant"
    if community_partition is not None:
        node_color_text = "community (discrete)"
    elif node_color is not None:
        node_color_text = node_color

    edge_color_text = "constant gray"
    if edge_colormap and edge_color_attr is not None:
        edge_color_text = edge_color_attr

    weak_text = (
        f"Weak edges: neutral gray ({weak_edge_count})"
        if weak_edge_count > 0
        else "Weak edges: none in current view"
    )

    return f"""
    <style>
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
        border-top: 3px solid rgba(210,210,210,0.50);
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


def plot_2d_pyvis(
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
    notebook: bool,
    show: bool,
    height: int,
    width: int,
    cdn_resources: str,
    community_partition: Optional[Dict[Any, int]],
    edge_colormap: bool,
    physics: bool,
):
    """Backend: PyVis 2D interactive visualization."""
    if not _PYVIS_AVAILABLE:
        raise ImportError(
            "PyVis is required for mode='2d'. Please install pyvis (`pip install pyvis`)."
        )

    height_str = f"{height}px" if isinstance(height, (int, float)) else str(height)
    width_str = f"{width}px" if isinstance(width, (int, float)) else str(width)

    net = Network(
        height=height_str,
        width=width_str,
        notebook=notebook,
        cdn_resources=cdn_resources,
    )

    id_map: Dict[Any, Union[int, str]] = {}
    for n in nodes_to_draw:
        if isinstance(n, (int, str)):
            id_map[n] = n
        elif isinstance(n, np.integer):
            id_map[n] = int(n)
        else:
            id_map[n] = str(n)

    if layout != "spring":
        raise ValueError("Currently only layout='spring' is supported for 2D.")

    if nodes_to_draw:
        H_sub = G.subgraph(nodes_to_draw)
        pos = nx.spring_layout(H_sub, seed=seed, k=None)
    else:
        pos = {}

    if node_size is not None and nodes_to_draw:
        vals = np.array(
            [G.nodes[n].get(node_size, 0.0) for n in nodes_to_draw],
            dtype=float,
        )
        size_values = _normalize_values(vals, node_size_range[0], node_size_range[1])
    else:
        size_values = np.full(
            len(nodes_to_draw),
            (node_size_range[0] + node_size_range[1]) / 2.0,
        )

    colors: List[str] = []

    if community_partition is not None and nodes_to_draw:
        cmap_disc = plt.cm.tab20
        coms = [community_partition.get(n, -1) for n in nodes_to_draw]
        unique_coms = sorted(set(coms))
        com_to_idx = {c: i for i, c in enumerate(unique_coms)}
        n_colors = max(len(unique_coms), 1)

        for n in nodes_to_draw:
            c = community_partition.get(n, -1)
            idx = com_to_idx[c]
            v = idx / max(n_colors - 1, 1)
            r, g, b, a = cmap_disc(v)
            colors.append(f"rgb({int(r*255)},{int(g*255)},{int(b*255)})")

    elif node_color is not None and nodes_to_draw:
        cmap_node = _get_mpl_cmap(node_style)
        vals_c = np.array(
            [G.nodes[n].get(node_color, 0.0) for n in nodes_to_draw], dtype=float
        )
        norm_c = _normalize_0_1(vals_c)
        for v in norm_c:
            r, g, b, a = cmap_node(v)
            colors.append(f"rgb({int(r * 255)},{int(g * 255)},{int(b * 255)})")

    else:
        colors = ["#4169E1"] * len(nodes_to_draw)

    for n, size, color in zip(nodes_to_draw, size_values, colors):
        attrs = dict(G.nodes[n])
        title = _build_hover_text(n, attrs, hover_attrs)
        nid = id_map[n]
        x, y = pos.get(n, (0.0, 0.0))
        # Vis.js treats coordinates as pixels; larger scale prevents initial overlap.
        px_scale = 900.0
        net.add_node(
            nid,
            label=str(n),
            title=title,
            size=float(size),
            color=color,
            x=float(x * px_scale),
            y=float(y * px_scale),
            fixed=(not physics),
        )

    node_set = set(nodes_to_draw)
    strong_edges_for_color = [
        (u, v, d)
        for (u, v, d) in strong_edges
        if (u in node_set and v in node_set)
    ]
    weak_edges_for_color = [
        (u, v, d)
        for (u, v, d) in weak_edges_drawn
        if (u in node_set and v in node_set)
    ]

    if strong_edges_for_color:
        if edge_color_attr is not None:
            vals_e = np.array(
                [d.get(edge_color_attr, 1.0) for _, _, d in strong_edges_for_color],
                dtype=float,
            )
            min_w = max(edge_width_range[0], 1.2)
            max_w = max(edge_width_range[1], min_w + 1.0)
            width_vals = _normalize_values(vals_e, min_w, max_w)
        else:
            width_vals = np.full(
                len(strong_edges_for_color),
                max((edge_width_range[0] + edge_width_range[1]) / 2.0, 1.5),
            )
    else:
        width_vals = np.array([])

    strong_edge_colors: List[str] = []

    if edge_colormap and edge_color_attr is not None and strong_edges_for_color:
        edge_cmap = _get_mpl_cmap(edge_style)
        vals_e = np.array(
            [d.get(edge_color_attr, 1.0) for _, _, d in strong_edges_for_color],
            dtype=float,
        )
        norm_e = _normalize_0_1(vals_e)
        for v in norm_e:
            r, g, b, a = edge_cmap(v)
            strong_edge_colors.append(
                f"rgba({int(r*255)},{int(g*255)},{int(b*255)},{a:.2f})"
            )
    else:
        strong_edge_colors = ["rgba(160,160,160,0.8)"] * len(strong_edges_for_color)

    for (u, v, d), w_width, col in zip(
        strong_edges_for_color, width_vals, strong_edge_colors
    ):
        uid = id_map.get(u, u)
        vid = id_map.get(v, v)
        net.add_edge(uid, vid, value=float(w_width), color=col)

    weak_width = max(edge_width_range[0] * 0.9, 1.0)
    for u, v, d in weak_edges_for_color:
        uid = id_map.get(u, u)
        vid = id_map.get(v, v)
        net.add_edge(
            uid,
            vid,
            value=weak_width,
            color="rgba(210,210,210,0.5)",
        )

    physics_enabled_str = "true" if physics else "false"

    net.set_options(
        f"""
        {{
          "physics": {{
            "enabled": {physics_enabled_str},
            "solver": "barnesHut",
            "stabilization": {{
              "enabled": true,
              "iterations": 150,
              "fit": true
            }},
            "minVelocity": 1
          }},
          "interaction": {{
            "dragNodes": true,
            "dragView": true,
            "zoomView": true
          }},
          "layout": {{
            "improvedLayout": false
          }}
        }}
        """
    )

    if output_html is not None:
        filename = output_html
    else:
        filename = "_nx_2d_temp.html"

    try:
        html = net.generate_html(name=filename, notebook=notebook)
    except TypeError:
        html = net.generate_html(notebook=notebook)

    legend = _legend_html(
        node_color=node_color,
        node_style=node_style,
        edge_color_attr=edge_color_attr,
        edge_style=edge_style,
        edge_colormap=edge_colormap,
        community_partition=community_partition,
        weak_edge_count=len(weak_edges_for_color),
    )
    if "</body>" in html:
        html = html.replace("</body>", legend + "\n</body>")
    else:
        html += legend

    with open(filename, "w", encoding="utf-8") as f:
        f.write(html)

    if show and notebook:
        try:
            from IPython.display import HTML, display

            display(HTML(html))
        except Exception:
            pass
    elif show and not notebook:
        import os
        import webbrowser

        webbrowser.open(os.path.abspath(filename))

    return net
