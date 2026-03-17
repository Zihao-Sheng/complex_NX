from pathlib import Path

import networkx as nx
import pytest

import complex_nx.backends.plotly3d as p3d


class DummyScatter3d:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class DummyFigure:
    def __init__(self, data):
        self.data = data
        self.layout = None
        self.written = None
        self.shown = False

    def update_layout(self, **kwargs):
        self.layout = kwargs

    def write_html(self, path, include_plotlyjs="cdn"):
        self.written = (path, include_plotlyjs)

    def show(self):
        self.shown = True


class DummyGo:
    Scatter3d = DummyScatter3d
    Figure = DummyFigure


def _sample_graph():
    g = nx.Graph()
    g.add_node("a", size_attr=1.0, c_attr=10.0)
    g.add_node("b", size_attr=2.0, c_attr=20.0)
    g.add_node("c", size_attr=3.0, c_attr=30.0)
    g.add_edge("a", "b", weight=1.0)
    g.add_edge("b", "c", weight=2.0)
    return g


def test_plotly3d_import_error(monkeypatch):
    monkeypatch.setattr(p3d, "go", None)
    with pytest.raises(ImportError, match="plotly"):
        p3d.plot_3d_plotly(
            nx.Graph(),
            [],
            [],
            [],
            node_size=None,
            node_color=None,
            node_style="viridis",
            node_size_range=(5, 10),
            edge_color_attr="weight",
            edge_style="inferno",
            edge_width_range=(1, 3),
            layout="spring",
            seed=1,
            hover_attrs="all",
            output_html=None,
            show=False,
            height=400,
            width=600,
            edge_shape="straight",
        )


def test_plotly3d_invalid_layout(monkeypatch):
    monkeypatch.setattr(p3d, "go", DummyGo)
    with pytest.raises(ValueError, match="layout='spring'"):
        p3d.plot_3d_plotly(
            nx.Graph(),
            [],
            [],
            [],
            node_size=None,
            node_color=None,
            node_style="viridis",
            node_size_range=(5, 10),
            edge_color_attr="weight",
            edge_style="inferno",
            edge_width_range=(1, 3),
            layout="kamada",
            seed=1,
            hover_attrs="all",
            output_html=None,
            show=False,
            height=400,
            width=600,
            edge_shape="straight",
        )


def test_plotly3d_show_false_returns_figure_and_writes_html(monkeypatch):
    monkeypatch.setattr(p3d, "go", DummyGo)
    g = _sample_graph()
    nodes = ["a", "b", "c"]
    strong_edges = list(g.edges(data=True))
    weak_edges = [("a", "c", {"weight": 0.2})]
    out_path = Path("graph3d.html")

    fig = p3d.plot_3d_plotly(
        g,
        nodes,
        strong_edges,
        weak_edges,
        node_size="size_attr",
        node_color="c_attr",
        node_style="viridis",
        node_size_range=(5, 10),
        edge_color_attr="weight",
        edge_style="inferno",
        edge_width_range=(1, 3),
        layout="spring",
        seed=1,
        hover_attrs="all",
        output_html=str(out_path),
        show=False,
        height=400,
        width=600,
        edge_shape="arc",
    )

    assert isinstance(fig, DummyFigure)
    assert fig.written is not None
    assert Path(fig.written[0]) == out_path
    assert fig.layout["height"] in (None, 400)


def test_plotly3d_show_true_returns_none(monkeypatch):
    monkeypatch.setattr(p3d, "go", DummyGo)
    g = _sample_graph()
    nodes = ["a", "b"]
    strong_edges = [("a", "b", {"weight": 1.0})]

    out = p3d.plot_3d_plotly(
        g,
        nodes,
        strong_edges,
        [],
        node_size=None,
        node_color=None,
        node_style="viridis",
        node_size_range=(5, 10),
        edge_color_attr=None,
        edge_style="inferno",
        edge_width_range=(1, 3),
        layout="spring",
        seed=1,
        hover_attrs=None,
        output_html=None,
        show=True,
        height=400,
        width=600,
        edge_shape="straight",
    )

    assert out is None
