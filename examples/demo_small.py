from pathlib import Path

import networkx as nx

from complex_nx import NX_style


def build_demo_graph() -> nx.Graph:
    g = nx.Graph()

    # Small graph with heterogeneous node attributes for size/color mapping.
    node_attrs = {
        "Alice": {"influence": 92, "activity": 0.86, "group": 0},
        "Bob": {"influence": 78, "activity": 0.72, "group": 0},
        "Carol": {"influence": 64, "activity": 0.58, "group": 0},
        "Dan": {"influence": 88, "activity": 0.81, "group": 1},
        "Eve": {"influence": 55, "activity": 0.49, "group": 1},
        "Frank": {"influence": 73, "activity": 0.66, "group": 1},
        "Grace": {"influence": 47, "activity": 0.42, "group": 2},
        "Heidi": {"influence": 69, "activity": 0.61, "group": 2},
    }
    for n, attrs in node_attrs.items():
        g.add_node(n, **attrs)

    # Strong edges with clearly different weights.
    g.add_edge("Alice", "Bob", weight=5.0, relation="core")
    g.add_edge("Alice", "Dan", weight=4.5, relation="core")
    g.add_edge("Bob", "Carol", weight=3.6, relation="support")
    g.add_edge("Dan", "Eve", weight=3.9, relation="core")
    g.add_edge("Dan", "Frank", weight=4.2, relation="core")
    g.add_edge("Frank", "Heidi", weight=2.8, relation="bridge")
    g.add_edge("Carol", "Grace", weight=2.2, relation="bridge")

    # Weak edges: use distinct low weights for weak-edge rendering logic.
    g.add_edge("Alice", "Carol", weight=0.20, relation="weak")
    g.add_edge("Bob", "Eve", weight=0.20, relation="weak")
    g.add_edge("Carol", "Dan", weight=0.20, relation="weak")
    g.add_edge("Eve", "Grace", weight=0.10, relation="weak")
    g.add_edge("Frank", "Grace", weight=0.10, relation="weak")
    g.add_edge("Heidi", "Alice", weight=0.10, relation="weak")

    return g


def main() -> None:
    out_dir = Path(".artifacts/demo")
    out_dir.mkdir(parents=True, exist_ok=True)

    g = build_demo_graph()
    # Multiple style presets with the same logic:
    # node color/edge color still map by attributes;
    # weak edges stay neutral gray for readability.
    theme_specs = [
        ("natural", "cividis", "cividis"),
        ("fresh", "viridis", "viridis"),
        ("vivid", "turbo", "plasma"),
    ]

    common = dict(
        node_size="influence",
        node_color="activity",
        edge_color_attr="weight",
        weak_weights=[0.10, 0.20],
        weak_max_per_node=[1, 2],
        simple=False,
        hide_isolates=False,
        seed=7,
    )

    outputs = []
    for theme_name, node_style, edge_style in theme_specs:
        style = dict(common, node_style=node_style, edge_style=edge_style)

        out_2d = out_dir / f"small_2d_{theme_name}.html"
        out_3d = out_dir / f"small_3d_{theme_name}.html"

        NX_style(
            g,
            mode="2d",
            node_size_range=(11, 34),
            edge_width_range=(1.0, 4.8),
            hover_attrs=["influence", "activity", "group"],
            output_html=str(out_2d),
            notebook=False,
            show=False,
            height=760,
            width=1080,
            community_partition=None,
            edge_colormap=True,
            physics=True,
            **style,
        )

        NX_style(
            g,
            mode="3d",
            node_size_range=(7, 26),
            edge_width_range=(1.0, 4.6),
            hover_attrs="all",
            output_html=str(out_3d),
            show=False,
            height=760,
            width=1080,
            edge_shape="arc",
            **style,
        )

        outputs.extend([out_2d, out_3d])

    print("Demo generated:")
    for p in outputs:
        print(p)


if __name__ == "__main__":
    main()
