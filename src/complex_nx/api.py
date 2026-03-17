from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import networkx as nx
import numpy as np

from .backends.plotly3d import plot_3d_plotly
from .backends.pyvis2d import plot_2d_pyvis
from .type_aliases import ColorStyle


def _select_edges(
    H: nx.Graph,
    weak_weights: Optional[List[Union[int, float]]],
    weak_max_per_node: Optional[List[int]],
    simple: bool,
    seed: int,
) -> Tuple[
    List[Tuple[Any, Any, Dict[str, Any]]],
    List[Tuple[Any, Any, Dict[str, Any]]],
]:
    def edge_key(u: Any, v: Any) -> frozenset:
        # Works for any hashable node type and avoids ordering comparisons.
        return frozenset((u, v))

    edges_data = list(H.edges(data=True))
    weak_set = set(weak_weights or [])

    strong_edges: List[Tuple[Any, Any, Dict[str, Any]]] = []
    weak_edges_all: List[Tuple[Any, Any, Dict[str, Any]]] = []

    from collections import defaultdict

    weak_incident: Dict[Union[int, float], Dict[Any, List[Tuple[Any, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for u, v, d in edges_data:
        w = d.get("weight", 1)
        if w in weak_set:
            weak_edges_all.append((u, v, d))
            weak_incident[w][u].append((u, v))
            weak_incident[w][v].append((u, v))
        else:
            strong_edges.append((u, v, d))

    weak_edges_drawn: List[Tuple[Any, Any, Dict[str, Any]]] = []
    if weak_set and not simple:
        if weak_max_per_node is not None:
            if len(weak_max_per_node) != len(weak_weights or []):
                raise ValueError(
                    "weak_max_per_node must have the same length as weak_weights"
                )
            weight_to_cap = dict(zip(weak_weights or [], weak_max_per_node))
        else:
            weight_to_cap = {w: float("inf") for w in weak_set}

        rng = np.random.RandomState(seed)
        chosen_keys = set()
        for w in sorted(weak_set):
            cap = weight_to_cap.get(w, float("inf"))
            if cap < 0:
                raise ValueError("weak_max_per_node values must be >= 0")
            incident_dict = weak_incident[w]
            for node, edge_pairs in incident_dict.items():
                if len(edge_pairs) <= cap:
                    chosen = edge_pairs
                else:
                    idx = rng.choice(len(edge_pairs), size=int(cap), replace=False)
                    chosen = [edge_pairs[i] for i in idx]
                for e in chosen:
                    chosen_keys.add(edge_key(e[0], e[1]))

        edge_lookup = {edge_key(u, v): (u, v, d) for (u, v, d) in weak_edges_all}
        for key in chosen_keys:
            if key in edge_lookup:
                weak_edges_drawn.append(edge_lookup[key])

    return strong_edges, weak_edges_drawn


def NX_style(
    G: nx.Graph,
    mode: str = "3d",
    node_size: Optional[str] = None,
    node_color: Optional[str] = None,
    node_style: ColorStyle = "turbo",
    node_size_range: Tuple[float, float] = (5.0, 30.0),
    edge_color_attr: Optional[str] = "weight",
    edge_style: ColorStyle = "inferno",
    edge_width_range: Tuple[float, float] = (1.0, 6.0),
    weak_weights: Optional[List[Union[int, float]]] = None,
    weak_max_per_node: Optional[List[int]] = None,
    simple: bool = False,
    hide_isolates: Optional[bool] = None,
    layout: str = "spring",
    seed: int = 42,
    hover_attrs: Optional[Union[str, Iterable[str]]] = "all",
    output_html: Optional[str] = None,
    notebook: bool = True,
    show: bool = True,
    height: int = 800,
    width: int = 1000,
    cdn_resources: str = "in_line",
    community_partition: Optional[Dict[Any, int]] = None,
    edge_colormap: bool = True,
    physics: bool = False,
    edge_shape: str = "straight",
):
    """
    Unified entry point for interactive NetworkX graph visualization.
    """
    if mode not in {"3d", "2d"}:
        raise ValueError("mode must be '3d' or '2d'")
    if edge_shape not in {"straight", "arc"}:
        raise ValueError("edge_shape must be 'straight' or 'arc'")

    hide_isolates_effective = simple if hide_isolates is None else hide_isolates

    if isinstance(G, (nx.DiGraph, nx.MultiDiGraph)):
        H = G.to_undirected()
    else:
        H = G

    strong_edges, weak_edges_drawn = _select_edges(
        H,
        weak_weights=weak_weights,
        weak_max_per_node=weak_max_per_node,
        simple=simple,
        seed=seed,
    )

    if hide_isolates_effective:
        incident_nodes = set()
        for u, v, _ in strong_edges + weak_edges_drawn:
            incident_nodes.add(u)
            incident_nodes.add(v)
        nodes_to_draw = [n for n in H.nodes() if n in incident_nodes]
    else:
        nodes_to_draw = list(H.nodes())

    if mode == "3d":
        return plot_3d_plotly(
            H,
            nodes_to_draw,
            strong_edges,
            weak_edges_drawn,
            node_size=node_size,
            node_color=node_color,
            node_style=node_style,
            node_size_range=node_size_range,
            edge_color_attr=edge_color_attr,
            edge_style=edge_style,
            edge_width_range=edge_width_range,
            layout=layout,
            seed=seed,
            hover_attrs=hover_attrs,
            output_html=output_html,
            show=show,
            height=height,
            width=width,
            edge_shape=edge_shape,
            physics=physics,
        )

    return plot_2d_pyvis(
        H,
        nodes_to_draw,
        strong_edges,
        weak_edges_drawn,
        node_size=node_size,
        node_color=node_color,
        node_style=node_style,
        node_size_range=node_size_range,
        edge_color_attr=edge_color_attr,
        edge_style=edge_style,
        edge_width_range=edge_width_range,
        layout=layout,
        seed=seed,
        hover_attrs=hover_attrs,
        output_html=output_html,
        notebook=notebook,
        show=show,
        height=height,
        width=width,
        cdn_resources=cdn_resources,
        community_partition=community_partition,
        edge_colormap=edge_colormap,
        physics=physics,
    )


def NX_3d_style(G: nx.Graph, **kwargs: Any):
    """Compatibility wrapper for older code using NX_3d_style."""
    return NX_style(G, mode="3d", **kwargs)
