def shape_render_snapshot(shapes) -> tuple:
    """Immutable snapshot of exactly the Shape attributes the minimap docks
    (NavigatorWidget / UpdateDistributionWidget) draw.

    The docks paint from this snapshot, not from the Shape objects, and keep
    it as the key of their cached scene. So the cache cannot disagree with
    what was drawn, and one snapshot can be handed to both docks. It is
    compared against a fresh one to decide whether the cached scene is still
    valid. This deliberately avoids external revision counters or
    invalidation hooks in shape-mutation paths: an in-place change of any
    drawn attribute (including QPointF coordinates inside the same list
    object) always produces a different snapshot.

    Each entry is (shape_type, ((x, y), ...), line colour, closed, modified):
    the line colour as its 64-bit RGBA value (QColor.rgba64(), which
    reproduces the colour exactly; None when the shape has none) and
    `modified` as whether modified_at is set.

    Order matters (kept as-is: painting order affects overlaps). Attributes
    the docks do not draw (selected, label, mask, ...) are intentionally
    excluded so unrelated changes do not invalidate the cache.
    """
    result = []
    for s in shapes:
        line_color = getattr(s, "line_color", None)
        result.append(
            (
                s.shape_type,
                tuple((p.x(), p.y()) for p in s.points),
                int(line_color.rgba64()) if line_color is not None else None,
                bool(getattr(s, "_closed", False)),
                bool(getattr(s, "modified_at", None)),
            )
        )
    return tuple(result)
