from typing import List, Union

import matplotlib.pyplot as plt
import numpy as np

from ..type_aliases import ColorStyle


def _mpl_to_plotly(cmap, n: int = 256) -> List[List[Union[float, str]]]:
    """Convert a matplotlib colormap to a Plotly colorscale."""
    xs = np.linspace(0, 1, n)
    colors = cmap(xs)
    scale: List[List[Union[float, str]]] = []
    for x, (r, g, b, a) in zip(xs, colors):
        scale.append(
            [float(x), f"rgb({int(r * 255)},{int(g * 255)},{int(b * 255)})"]
        )
    return scale


def _get_mpl_cmap(style_name: ColorStyle):
    """Return a matplotlib colormap by string name, with a safe default."""
    name = (style_name or "").lower()
    cmap_dict = {
        "turbo": plt.cm.turbo,
        "viridis": plt.cm.viridis,
        "plasma": plt.cm.plasma,
        "inferno": plt.cm.inferno,
        "magma": plt.cm.magma,
        "cividis": plt.cm.cividis,
        "cool": plt.cm.cool,
        "hot": plt.cm.hot,
        "spring": plt.cm.spring,
        "winter": plt.cm.winter,
    }
    return cmap_dict.get(name, plt.cm.viridis)
