import networkx as nx
import pytest

import complex_nx.api as api


def test_select_edges_basic_and_caps():
    g = nx.Graph()
    g.add_edge("a", "b", weight=1)
    g.add_edge("a", "c", weight=0.1)
    g.add_edge("a", "d", weight=0.1)

    strong, weak = api._select_edges(
        g,
        weak_weights=[0.1],
        weak_max_per_node=[1],
        simple=False,
        seed=1,
    )

    assert len(strong) == 1
    assert strong[0][:2] == ("a", "b")
    assert len(weak) >= 1
    for u, v, d in weak:
        assert d["weight"] == 0.1


def test_select_edges_mixed_node_types_does_not_crash():
    g = nx.Graph()
    g.add_edge(1, "x", weight=0.1)
    g.add_edge("x", 2, weight=0.1)

    strong, weak = api._select_edges(
        g, weak_weights=[0.1], weak_max_per_node=[1], simple=False, seed=0
    )
    assert strong == []
    assert isinstance(weak, list)


def test_select_edges_length_mismatch():
    g = nx.Graph()
    g.add_edge(1, 2, weight=0.1)
    with pytest.raises(ValueError, match="same length"):
        api._select_edges(
            g,
            weak_weights=[0.1, 0.2],
            weak_max_per_node=[1],
            simple=False,
            seed=0,
        )


def test_select_edges_negative_cap():
    g = nx.Graph()
    g.add_edge(1, 2, weight=0.1)
    with pytest.raises(ValueError, match=">= 0"):
        api._select_edges(
            g,
            weak_weights=[0.1],
            weak_max_per_node=[-1],
            simple=False,
            seed=0,
        )


def test_nx_style_invalid_mode():
    g = nx.Graph()
    with pytest.raises(ValueError, match="mode"):
        api.NX_style(g, mode="x")


def test_nx_style_invalid_edge_shape():
    g = nx.Graph()
    with pytest.raises(ValueError, match="edge_shape"):
        api.NX_style(g, mode="3d", edge_shape="curve")


def test_nx_style_routes_to_3d_backend_and_hides_isolates(monkeypatch):
    called = {}

    def fake_plot_3d(H, nodes_to_draw, strong, weak, **kwargs):
        called["H"] = H
        called["nodes"] = nodes_to_draw
        called["kwargs"] = kwargs
        return "3d-ok"

    monkeypatch.setattr(api, "plot_3d_plotly", fake_plot_3d)

    g = nx.DiGraph()
    g.add_edge("u", "v", weight=1)
    g.add_node("iso")

    out = api.NX_style(g, mode="3d", simple=True, show=False)

    assert out == "3d-ok"
    assert isinstance(called["H"], nx.Graph)
    assert "iso" not in called["nodes"]
    assert called["kwargs"]["edge_shape"] == "straight"


def test_nx_style_routes_to_2d_backend_with_explicit_hide(monkeypatch):
    called = {}

    def fake_plot_2d(H, nodes_to_draw, strong, weak, **kwargs):
        called["H"] = H
        called["nodes"] = nodes_to_draw
        called["kwargs"] = kwargs
        return "2d-ok"

    monkeypatch.setattr(api, "plot_2d_pyvis", fake_plot_2d)

    g = nx.Graph()
    g.add_edge("u", "v", weight=1)
    g.add_node("iso")

    out = api.NX_style(g, mode="2d", hide_isolates=False, show=False)

    assert out == "2d-ok"
    assert "iso" in called["nodes"]
    assert called["kwargs"]["physics"] is False


def test_nx_3d_style_wrapper(monkeypatch):
    def fake_nx_style(G, **kwargs):
        assert kwargs["mode"] == "3d"
        return "wrapped"

    monkeypatch.setattr(api, "NX_style", fake_nx_style)
    out = api.NX_3d_style(nx.Graph(), show=False)
    assert out == "wrapped"
