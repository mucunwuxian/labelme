"""The shape bounds kept between paints never change what is painted.

The canvas rules out the shapes nowhere near the rect being repainted with
bounds it keeps from one paint to the next. Guards that
  1. the shapes painted are exactly those a scan over every shape paints
  2. geometry changed through Shape's methods is followed without anyone
     telling the canvas
  3. a re-sort measures every shape again, however it was changed
  4. a change the bounds cannot notice is repaired once the canvas rests
"""

import numpy as np
import pytest
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

from labelme.shape import Shape
from labelme.widgets.canvas import Canvas

W, H = 900, 700


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _shape(rng, index):
    kinds = ["polygon"] * 5 + ["rectangle", "circle", "point", "linestrip", "line"]
    kind = kinds[index % len(kinds)]
    shape = Shape(shape_type=kind, label=f"l{index % 4}")
    cx, cy = rng.uniform(-20, W + 20), rng.uniform(-20, H + 20)
    r = rng.uniform(4, 70)
    if kind in ("rectangle", "circle", "line"):
        shape.addPoint(QtCore.QPointF(cx, cy))
        shape.addPoint(QtCore.QPointF(cx + r, cy + r * 0.6))
    elif kind == "point":
        shape.addPoint(QtCore.QPointF(cx, cy))
    else:
        for a in np.sort(rng.uniform(0, 2 * np.pi, int(rng.integers(3, 9)))):
            shape.addPoint(QtCore.QPointF(cx + r * np.cos(a), cy + r * np.sin(a)))
    if kind == "polygon":
        shape.close()
    return shape


@pytest.fixture
def canvas(app):
    widget = Canvas(
        epsilon=10.0,
        double_click="close",
        num_backups=10,
        crosshair={
            k: False
            for k in [
                "polygon", "rectangle", "circle", "line", "point",
                "linestrip", "ai_polygon", "ai_mask", "magic_wand",
            ]
        },
    )
    widget.resize(W, H)
    pixmap = QtGui.QPixmap(W, H)
    pixmap.fill(QtGui.QColor(225, 225, 225))
    widget.loadPixmap(pixmap)
    widget.setEditing(True)
    rng = np.random.default_rng(11)
    shapes = [_shape(rng, i) for i in range(160)]
    shapes.append(Shape(shape_type="polygon", label="empty"))  # no points yet
    widget.loadShapes(shapes)
    widget.show()
    QtWidgets.QApplication.processEvents()
    widget.repaint()
    yield widget
    widget.close()


@pytest.fixture
def painted(canvas, monkeypatch):
    """painted(rect, prefilter) -> the shapes painted for `rect`, in order."""
    record = []
    original_paint = Shape.paint

    def recording_paint(self, painter):
        record.append(self)
        return original_paint(self, painter)

    monkeypatch.setattr(Shape, "paint", recording_paint)
    real = Canvas._cullCandidates

    def everything(self, cull_rect, transform):
        return [True] * len(self._shapes_paint_order)

    def run(rect, prefilter=True):
        candidates = real if prefilter else everything
        monkeypatch.setattr(Canvas, "_cullCandidates", candidates)
        del record[:]
        canvas.repaint(rect)
        live = {id(shape) for shape in canvas.shapes}
        return [shape for shape in record if id(shape) in live]

    return run


def _rects(rng, count=12):
    rects = [QtCore.QRect(0, 0, W, H), QtCore.QRect(0, 300, W, 24)]
    for _ in range(count):
        w, h = int(rng.integers(2, 180)), int(rng.integers(2, 180))
        x, y = int(rng.integers(-30, W)), int(rng.integers(-30, H))
        rects.append(QtCore.QRect(x, y, w, h))
    return rects


def _assert_same_as_full_scan(painted, rng, what):
    some = False
    for rect in _rects(rng):
        with_prefilter = painted(rect, True)
        full_scan = painted(rect, False)
        assert [id(s) for s in with_prefilter] == [id(s) for s in full_scan], (
            f"{what}: {rect}"
        )
        some = some or bool(full_scan)
    assert some  # the rects did hit shapes


def _bounds_are_fresh(canvas):
    kept, kept_always = canvas._paintOrderBounds()
    fresh, fresh_always = canvas._shapeBoundsRows(canvas._shapes_paint_order)
    return np.array_equal(kept, fresh, equal_nan=True) and np.array_equal(
        kept_always, fresh_always
    )


def test_painted_shapes_equal_a_full_scan(canvas, painted):
    rng = np.random.default_rng(1)
    _assert_same_as_full_scan(painted, rng, "as loaded")
    for scale in (0.5, 2.5):
        canvas.scale = scale
        canvas.repaint()
        _assert_same_as_full_scan(painted, rng, f"scale {scale}")
    canvas.scale = 1.0
    canvas.shapes[3].selected = True  # selected shapes paint on top
    canvas.selectedShapes = [canvas.shapes[3]]
    canvas.setShapeVisible(canvas.shapes[7], False)
    _assert_same_as_full_scan(painted, rng, "selection and a hidden shape")


def _to_the_far_corner(shape):
    """Offset that takes the shape from wherever it is to the corner it is
    furthest from (still inside the canvas)."""
    first = shape.points[0]
    target_x = W - 150.0 if first.x() < W / 2 else 150.0
    target_y = H - 150.0 if first.y() < H / 2 else 150.0
    return QtCore.QPointF(target_x - first.x(), target_y - first.y())


def _move_far(shape):
    shape.moveBy(_to_the_far_corner(shape))


def _new_points_list(shape):
    by = _to_the_far_corner(shape)
    dx, dy = by.x(), by.y()
    shape.points = [QtCore.QPointF(p.x() + dx, p.y() + dy) for p in shape.points]


def _set_item(shape):
    shape[0] = QtCore.QPointF(W - 5.0, H - 5.0)


def _insert_point(shape):
    shape.insertPoint(1, QtCore.QPointF(5.0, 5.0))


def _move_vertex(shape):
    shape.moveVertexBy(0, _to_the_far_corner(shape))


def _to_circle(shape):
    shape.shape_type = "circle"  # same two points, bounds grow to the circle


SILENT_EDITS = [
    ("moveBy", "polygon", _move_far),
    ("new points list", "polygon", _new_points_list),
    ("item assignment through Shape", "polygon", _set_item),
    ("insertPoint", "polygon", _insert_point),
    ("moveVertexBy", "linestrip", _move_vertex),
    ("shape type", "rectangle", _to_circle),
]


@pytest.mark.parametrize(
    "name,kind,edit", SILENT_EDITS, ids=[name for name, _, _ in SILENT_EDITS]
)
def test_edits_through_shape_are_followed(canvas, painted, name, kind, edit):
    rng = np.random.default_rng(2)
    victim = next(s for s in canvas.shapes if s.shape_type == kind and s.points)
    edit(victim)  # the canvas is not told
    assert _bounds_are_fresh(canvas), name
    _assert_same_as_full_scan(painted, rng, name)
    # ...and the shape is painted where it now is.
    rect = canvas._shapeImageBounds(victim)
    offset = canvas.offsetToCenter()
    where = QtCore.QRectF(
        (rect[0] + offset.x()) * canvas.scale,
        (rect[1] + offset.y()) * canvas.scale,
        (rect[2] - rect[0]) * canvas.scale,
        (rect[3] - rect[1]) * canvas.scale,
    ).toAlignedRect().intersected(canvas.rect())
    assert not where.isEmpty()
    assert any(shape is victim for shape in painted(where, True)), name


def _refine(shape):
    refined = [QtCore.QPointF(p.x() + 120, p.y() + 90) for p in shape.points]
    shape.setShapeRefined("polygon", refined, list(shape.point_labels))


def _remove_leftmost(shape):
    xs = [p.x() for p in shape.points]
    shape.removePoint(xs.index(min(xs)))


OTHER_GEOMETRY_METHODS = [
    ("addPoint", "linestrip", lambda s: s.addPoint(QtCore.QPointF(450.0, 350.0))),
    ("popPoint", "polygon", lambda s: s.popPoint()),
    ("removePoint", "polygon", _remove_leftmost),
    (
        "moveEdgeBy",
        "rectangle",
        lambda s: s.moveEdgeBy(Shape.EDGE_RIGHT, QtCore.QPointF(140.0, 0.0)),
    ),
    (
        "moveEdgeTo",
        "rectangle",
        lambda s: s.moveEdgeTo(Shape.EDGE_BOTTOM, QtCore.QPointF(0.0, H - 10.0)),
    ),
    ("setShapeRefined", "polygon", _refine),
    ("restoreShapeRaw", "polygon", lambda s: s.restoreShapeRaw()),
]


@pytest.mark.parametrize(
    "name,kind,edit",
    OTHER_GEOMETRY_METHODS,
    ids=[name for name, _, _ in OTHER_GEOMETRY_METHODS],
)
def test_every_geometry_method_is_followed(canvas, painted, name, kind, edit):
    needed = 2 if kind == "rectangle" else 4
    victim = next(
        s for s in canvas.shapes if s.shape_type == kind and len(s.points) >= needed
    )
    if name == "restoreShapeRaw":
        _refine(victim)  # something to restore from
    before = canvas._shapeImageBounds(victim)
    canvas._paintOrderBounds()
    edit(victim)  # the canvas is not told
    assert canvas._shapeImageBounds(victim) != before, "the edit changed nothing"
    assert _bounds_are_fresh(canvas), name
    _assert_same_as_full_scan(painted, np.random.default_rng(6), name)


def test_only_the_changed_rows_are_measured_again(canvas, monkeypatch):
    canvas._paintOrderBounds()
    measured = []
    original = Canvas._shapeBoundsRows

    def counting(self, shapes):
        measured.append(len(shapes))
        return original(self, shapes)

    monkeypatch.setattr(Canvas, "_shapeBoundsRows", counting)
    canvas._paintOrderBounds()
    assert measured == []  # nothing changed, nothing measured
    canvas.shapes[5].moveBy(QtCore.QPointF(3.0, 3.0))
    canvas.shapes[9].moveBy(QtCore.QPointF(3.0, 3.0))
    canvas._paintOrderBounds()
    assert measured == [2]


def test_a_resort_measures_every_shape_again(canvas, painted):
    # Changed behind Shape's back: a list item replaced, a point moved in
    # place. "Change the points anyhow, then sort" has always been enough.
    grower = min(
        (s for s in canvas.shapes if s.shape_type == "polygon" and s.points),
        key=lambda s: canvas._shapeImageBounds(s)[2] - canvas._shapeImageBounds(s)[0],
    )
    was_at = canvas._shapes_paint_order.index(grower)
    grower.points[0] = QtCore.QPointF(grower.points[0].x() - 420, grower.points[0].y())
    grower.points[1].setY(grower.points[1].y() + 380)
    canvas.sortShapesByArea()

    # It is now one of the largest shapes and paints well before where it did.
    assert canvas._shapes_paint_order.index(grower) < was_at - 20

    assert _bounds_are_fresh(canvas)
    areas = {}
    for shape in canvas.shapes:
        b = canvas._shapeImageBounds(shape)
        areas[id(shape)] = 0.0 if b is None else (b[2] - b[0]) * (b[3] - b[1])
    expected = sorted(
        canvas.shapes,
        key=lambda s: (1 if s.shape_type == "point" else 0, -areas[id(s)]),
    )
    assert [id(s) for s in canvas._shapes_paint_order] == [id(s) for s in expected]
    _assert_same_as_full_scan(painted, np.random.default_rng(3), "after the re-sort")


def test_an_unnoticed_change_is_repaired_at_rest(canvas, painted):
    canvas.repaint()
    assert canvas._cull_verify_timer.isActive()  # armed by every paint
    victim = next(s for s in canvas.shapes if s.shape_type == "polygon" and s.points)
    victim.points[0].setX(victim.points[0].x() + 300)  # nothing can see this
    assert not _bounds_are_fresh(canvas)

    canvas._verifyPaintOrderBounds()  # the timer's slot
    assert _bounds_are_fresh(canvas)
    _assert_same_as_full_scan(painted, np.random.default_rng(4), "after the repair")


def test_hover_candidates_equal_the_per_shape_test(canvas):
    rng = np.random.default_rng(5)
    canvas.shapes[2].moveBy(QtCore.QPointF(50.0, 40.0))  # the canvas is not told
    for _ in range(40):
        pos = QtCore.QPointF(rng.uniform(-30, W + 30), rng.uniform(-30, H + 30))
        margin = float(rng.uniform(0.5, 40))
        expected = set()
        for shape in canvas._shapes_hover_order:
            b = canvas._shapeImageBounds(shape)
            if b is not None and (
                pos.x() < b[0] - margin
                or pos.x() > b[2] + margin
                or pos.y() < b[1] - margin
                or pos.y() > b[3] + margin
            ):
                continue
            expected.add(id(shape))
        assert canvas._shapesNearPoint(pos, margin) == expected
