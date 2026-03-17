from typing import Any, Dict, Iterable, List, Optional, Union


def _build_hover_text(
    node_id: Any,
    attrs: Dict[str, Any],
    hover_attrs: Optional[Union[str, Iterable[str]]],
) -> str:
    """
    Build a multi-line hover string for a node.

    hover_attrs:
        - "all": show all attributes (sorted by key)
        - iterable: only those keys
        - None: only show id
    """
    lines: List[str] = [f"id: {node_id}"]

    if hover_attrs is None:
        return "<br>".join(lines)

    if isinstance(hover_attrs, str):
        if hover_attrs.lower() != "all":
            key = hover_attrs
            if key in attrs:
                lines.append(f"{key}: {attrs[key]}")
            return "<br>".join(lines)
        for key in sorted(attrs.keys()):
            lines.append(f"{key}: {attrs[key]}")
        return "<br>".join(lines)

    for key in hover_attrs:
        if key in attrs:
            lines.append(f"{key}: {attrs[key]}")
    return "<br>".join(lines)
