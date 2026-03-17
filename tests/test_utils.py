import numpy as np

from complex_nx.utils.colors import _get_mpl_cmap, _mpl_to_plotly
from complex_nx.utils.hover import _build_hover_text
from complex_nx.utils.normalize import _normalize_0_1, _normalize_values


def test_normalize_values_empty():
    out = _normalize_values(np.array([]), 1.0, 2.0)
    assert out.size == 0


def test_normalize_values_constant():
    out = _normalize_values(np.array([5.0, 5.0, 5.0]), 2.0, 6.0)
    assert np.allclose(out, np.array([4.0, 4.0, 4.0]))


def test_normalize_values_linear():
    out = _normalize_values(np.array([1.0, 3.0, 5.0]), 0.0, 10.0)
    assert np.allclose(out, np.array([0.0, 5.0, 10.0]))


def test_normalize_0_1_empty():
    out = _normalize_0_1(np.array([]))
    assert out.size == 0


def test_normalize_0_1_constant():
    out = _normalize_0_1(np.array([7.0, 7.0]))
    assert np.allclose(out, np.array([0.0, 0.0]))


def test_hover_none_only_id():
    txt = _build_hover_text("n1", {"a": 1}, None)
    assert txt == "id: n1"


def test_hover_all_sorted_keys():
    txt = _build_hover_text("n1", {"b": 2, "a": 1}, "all")
    assert txt == "id: n1<br>a: 1<br>b: 2"


def test_hover_single_key():
    txt = _build_hover_text("n1", {"a": 1, "b": 2}, "b")
    assert txt == "id: n1<br>b: 2"


def test_hover_iterable():
    txt = _build_hover_text("n1", {"a": 1, "b": 2}, ["x", "a"])
    assert txt == "id: n1<br>a: 1"


def test_get_cmap_default_and_named():
    assert _get_mpl_cmap("viridis") is not None
    assert _get_mpl_cmap("not_exists") is not None


def test_mpl_to_plotly_shape():
    cmap = _get_mpl_cmap("turbo")
    scale = _mpl_to_plotly(cmap, n=5)
    assert len(scale) == 5
    assert scale[0][0] == 0.0
    assert "rgb(" in scale[0][1]
