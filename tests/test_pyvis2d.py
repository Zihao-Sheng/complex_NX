import io

import networkx as nx
import pytest

import complex_nx.backends.pyvis2d as p2d


class DummyNetwork:
    def __init__(self, height, width, notebook, cdn_resources):
        self.height = height
        self.width = width
        self.notebook = notebook
        self.cdn_resources = cdn_resources
        self.nodes = []
        self.edges = []
        self.options = None

    def add_node(self, *args, **kwargs):
        self.nodes.append((args, kwargs))

    def add_edge(self, *args, **kwargs):
        self.edges.append((args, kwargs))

    def set_options(self, options):
        self.options = options

    def generate_html(self, name=None, notebook=False):
        return "<html><body>ok</body></html>"


class DummyNetworkTypeError(DummyNetwork):
    def generate_html(self, name=None, notebook=False):
        if name is not None:
            raise TypeError("legacy signature")
        return "<html><body>ok</body></html>"


def _sample_graph():
    g = nx.Graph()
    g.add_node("a", size_attr=1.0, c_attr=10.0)
    g.add_node("b", size_attr=2.0, c_attr=20.0)
    g.add_node("c", size_attr=3.0, c_attr=30.0)
    g.add_edge("a", "b", weight=1.0)
    g.add_edge("b", "c", weight=2.0)
    return g


def test_pyvis2d_import_error(monkeypatch):
    monkeypatch.setattr(p2d, "_PYVIS_AVAILABLE", False)
    with pytest.raises(ImportError, match="PyVis"):
        p2d.plot_2d_pyvis(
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
            notebook=False,
            show=False,
            height=400,
            width=600,
            cdn_resources="in_line",
            community_partition=None,
            edge_colormap=True,
            physics=False,
        )


def test_pyvis2d_invalid_layout(monkeypatch):
    monkeypatch.setattr(p2d, "_PYVIS_AVAILABLE", True)
    monkeypatch.setattr(p2d, "Network", DummyNetwork)
    with pytest.raises(ValueError, match="layout='spring'"):
        p2d.plot_2d_pyvis(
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
            notebook=False,
            show=False,
            height=400,
            width=600,
            cdn_resources="in_line",
            community_partition=None,
            edge_colormap=True,
            physics=False,
        )


def test_pyvis2d_happy_path_node_color_branch(monkeypatch):
    monkeypatch.setattr(p2d, "_PYVIS_AVAILABLE", True)
    monkeypatch.setattr(p2d, "Network", DummyNetwork)
    g = _sample_graph()
    nodes = ["a", "b", "c"]
    strong = list(g.edges(data=True))
    weak = [("a", "c", {"weight": 0.2})]
    written = {}

    class DummyFile(io.StringIO):
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def write(self, s):
            written["html"] = s
            return super().write(s)

    def fake_open(path, mode="r", encoding=None):
        written["path"] = path
        written["mode"] = mode
        return DummyFile()

    monkeypatch.setattr("builtins.open", fake_open)
    out_path = "graph2d.html"

    net = p2d.plot_2d_pyvis(
        g,
        nodes,
        strong,
        weak,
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
        notebook=False,
        show=False,
        height=400,
        width=600,
        cdn_resources="in_line",
        community_partition=None,
        edge_colormap=True,
        physics=True,
    )

    assert isinstance(net, DummyNetwork)
    assert len(net.nodes) == 3
    assert len(net.edges) >= 2
    assert written["path"] == out_path
    assert "<html>" in written["html"]
    assert '"enabled": true' in net.options


def test_pyvis2d_community_partition_and_generate_html_fallback(monkeypatch):
    monkeypatch.setattr(p2d, "_PYVIS_AVAILABLE", True)
    monkeypatch.setattr(p2d, "Network", DummyNetworkTypeError)
    g = _sample_graph()
    nodes = ["a", "b", "c"]
    strong = list(g.edges(data=True))
    written = {}

    class DummyFile(io.StringIO):
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def write(self, s):
            written["html"] = s
            return super().write(s)

    def fake_open(path, mode="r", encoding=None):
        written["path"] = path
        written["mode"] = mode
        return DummyFile()

    monkeypatch.setattr("builtins.open", fake_open)
    out_path = "graph2d_community.html"
    monkeypatch.setattr("webbrowser.open", lambda *_args, **_kwargs: True)

    net = p2d.plot_2d_pyvis(
        g,
        nodes,
        strong,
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
        hover_attrs=["size_attr"],
        output_html=str(out_path),
        notebook=False,
        show=True,
        height=400,
        width=600,
        cdn_resources="in_line",
        community_partition={"a": 1, "b": 1, "c": 2},
        edge_colormap=False,
        physics=False,
    )

    assert isinstance(net, DummyNetworkTypeError)
    assert written["path"] == out_path
    assert "<html>" in written["html"]
