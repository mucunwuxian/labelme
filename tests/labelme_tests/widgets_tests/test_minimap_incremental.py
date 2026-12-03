"""The minimap docks repaint only what changed, and only when something did.

Guards the three properties the docks rely on:
  1. a scene patched in place is bit-identical to one rebuilt from scratch
  2. a paint that only follows a viewport move takes no snapshot, and an
     edit nobody announced is still picked up afterwards
  3. a snapshot handed over by the owner is the state that gets drawn
"""

import numpy as np
import pytest
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

from labelme.shape import Shape
from labelme.widgets._shape_render_snapshot import shape_render_snapshot
from labelme.widgets.navigator import NavigatorWidget
from labelme.widgets.update_distribution import UpdateDistributionWidget

IMG_W, IMG_H = 1600, 900
BOTH = pytest.mark.parametrize("cls", [NavigatorWidget, UpdateDistributionWidget])


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _pixels(pixmap):
    image = pixmap.toImage().convertToFormat(QtGui.QImage.Format_ARGB32)
    ptr = image.constBits()
    ptr.setsize(image.sizeInBytes())
    rows = np.frombuffer(ptr, np.uint8).reshape(image.height(), image.bytesPerLine())
    return rows[:, : image.width() * 4].copy()


def _shape(rng, index, near_edge=False):
    kinds = ["polygon"] * 5 + ["rectangle", "circle", "point", "linestrip", "line"]
    kind = kinds[index % len(kinds)]
    shape = Shape(shape_type=kind, label=f"l{index % 4}")
    if near_edge:
        # On the image border: what is drawn is cut by the widget's edge.
        cx = rng.choice([rng.uniform(-20, 30), rng.uniform(IMG_W - 30, IMG_W + 20)])
        cy = rng.choice([rng.uniform(-20, 30), rng.uniform(IMG_H - 30, IMG_H + 20)])
    else:
        cx, cy = rng.uniform(0, IMG_W), rng.uniform(0, IMG_H)
    r = rng.uniform(8, 90)
    if kind in ("rectangle", "circle", "line"):
        shape.addPoint(QtCore.QPointF(cx, cy))
        shape.addPoint(QtCore.QPointF(cx + r, cy + r * 0.7))
    elif kind == "point":
        shape.addPoint(QtCore.QPointF(cx, cy))
    else:
        for a in np.sort(rng.uniform(0, 2 * np.pi, int(rng.integers(3, 10)))):
            shape.addPoint(QtCore.QPointF(cx + r * np.cos(a), cy + r * np.sin(a)))
    if kind == "polygon":
        shape.close()
    shape.line_color = QtGui.QColor(
        *[int(v) for v in rng.integers(0, 255, 3)], int(rng.integers(40, 255))
    )
    if index % 3 == 0:
        shape.modified_at = "2026-01-01T00:00:00"
    return shape


def _widget(cls, shapes, size=(320, 190)):
    widget = cls()
    widget.resize(*size)
    image = QtGui.QImage(IMG_W, IMG_H, QtGui.QImage.Format_RGB32)
    image.fill(QtGui.QColor(90, 120, 150))
    widget.setPixmap(QtGui.QPixmap.fromImage(image))
    widget.setShapes(shapes)
    widget.setViewportRect(0.1, 0.1, 0.4, 0.5)
    widget.show()
    QtWidgets.QApplication.processEvents()
    widget.repaint()
    return widget


def _skip_if_fractional(widget):
    if widget.devicePixelRatioF() != int(widget.devicePixelRatioF()):
        pytest.skip("cache is bypassed at fractional device pixel ratio")


def _assert_scene_matches_rebuild(widget, what):
    assert np.array_equal(
        _pixels(widget._scene_layer), _pixels(widget._buildSceneLayer())
    ), f"scene differs from a rebuild after: {what}"


def _edits(rng, shapes):
    """(name, edit) pairs covering every way the shape list changes."""

    def some():
        return shapes[int(rng.integers(0, len(shapes)))]

    def vertex_in_place():
        point = next(s for s in shapes if s.points).points[0]
        point.setX(point.x() + 37)
        point.setY(point.y() - 22)

    def move():
        some().moveBy(QtCore.QPointF(60.0, -45.0))

    def jump():
        some().moveBy(QtCore.QPointF(-700.0, 350.0))  # old / new areas apart

    def recolour():
        some().line_color = QtGui.QColor(250, 20, 40, 90)

    def toggle_modified():
        victim = some()
        victim.modified_at = None if victim.modified_at else "2026-02-02T00:00:00"

    def insert():
        shapes.insert(int(rng.integers(0, len(shapes))), _shape(rng, 0))

    def insert_on_edge():
        shapes.insert(3, _shape(rng, 1, near_edge=True))

    def append():
        shapes.append(_shape(rng, 6))

    def delete():
        del shapes[int(rng.integers(0, len(shapes)))]

    def swap():
        shapes[2], shapes[-3] = shapes[-3], shapes[2]

    def move_several():
        for index in rng.integers(0, len(shapes), 5):
            shapes[int(index)].moveBy(QtCore.QPointF(20.0, 15.0))

    def move_edge_shape():
        shapes[0].moveBy(QtCore.QPointF(6.0, 4.0))  # shapes[0] sits on the border

    return [
        ("vertex in place", vertex_in_place),
        ("move", move),
        ("jump", jump),
        ("recolour", recolour),
        ("toggle modified", toggle_modified),
        ("insert", insert),
        ("insert on edge", insert_on_edge),
        ("append", append),
        ("delete", delete),
        ("swap", swap),
        ("move several", move_several),
        ("move edge shape", move_edge_shape),
    ]


@BOTH
@pytest.mark.parametrize("size", [(320, 190), (257, 190)])
def test_patched_scene_is_identical_to_a_rebuild(app, cls, size):
    rng = np.random.default_rng(3)
    shapes = [_shape(rng, i, near_edge=(i % 6 == 0)) for i in range(150)]
    widget = _widget(cls, shapes, size)
    _skip_if_fractional(widget)
    try:
        for round_ in range(3):
            for name, edit in _edits(rng, shapes):
                updates, patches = widget._scene_layer_builds, widget._layer_patches
                edit()
                widget.repaint()
                what = f"{name} (round {round_})"
                assert widget._scene_layer_builds == updates + 1, what
                assert widget._layer_patches == patches + 1, f"not patched: {what}"
                _assert_scene_matches_rebuild(widget, what)
    finally:
        widget.close()


@BOTH
def test_too_many_changes_rebuild_instead(app, cls):
    rng = np.random.default_rng(4)
    shapes = [_shape(rng, i) for i in range(200)]
    widget = _widget(cls, shapes)
    _skip_if_fractional(widget)
    try:
        patches = widget._layer_patches
        for shape in shapes[: cls._PATCH_MAX_ENTRIES + 1]:
            shape.moveBy(QtCore.QPointF(1.0, 1.0))
        widget.repaint()
        assert widget._layer_patches == patches
        _assert_scene_matches_rebuild(widget, "more changes than the patch limit")

        # A change that covers most of the widget is rebuilt as well.
        big = Shape(shape_type="rectangle")
        big.addPoint(QtCore.QPointF(10, 10))
        big.addPoint(QtCore.QPointF(IMG_W - 10, IMG_H - 10))
        big.line_color = QtGui.QColor(10, 200, 30, 120)
        shapes.append(big)
        widget.repaint()
        assert widget._layer_patches == patches
        _assert_scene_matches_rebuild(widget, "a change covering the widget")
    finally:
        widget.close()


@BOTH
def test_viewport_moves_take_no_snapshot(app, cls):
    rng = np.random.default_rng(5)
    shapes = [_shape(rng, i) for i in range(60)]
    widget = _widget(cls, shapes)
    _skip_if_fractional(widget)
    try:
        taken, updates = widget._snapshots_taken, widget._scene_layer_builds
        for i in range(20):
            assert widget.setViewportRect(0.01 * i, 0.02 * i, 0.3, 0.4)
            widget.repaint()
        assert widget._snapshots_taken == taken
        assert widget._scene_layer_builds == updates
        assert not widget.setViewportRect(0.19, 0.38, 0.3, 0.4)  # unchanged

        # An edit nobody announced is not looked for while the viewport moves...
        shapes[0].points[0].setX(shapes[0].points[0].x() + 40)
        widget.setViewportRect(0.5, 0.5, 0.2, 0.2)
        widget.repaint()
        assert widget._scene_layer_builds == updates
        assert widget._settle_timer.isActive()
        # ...and is found when the viewport has settled (the timer's slot).
        widget._validateShapes()
        widget.repaint()
        assert widget._scene_layer_builds == updates + 1
        assert not widget._settle_timer.isActive()
        _assert_scene_matches_rebuild(widget, "edit found after the viewport settled")

        # Any paint that does not follow a viewport move looks at the shapes.
        shapes[1].moveBy(QtCore.QPointF(15.0, 15.0))
        widget.repaint()
        assert widget._scene_layer_builds == updates + 2
    finally:
        widget.close()


@BOTH
def test_a_snapshot_handed_over_is_the_state_drawn(app, cls):
    rng = np.random.default_rng(6)
    shapes = [_shape(rng, i) for i in range(60)]
    widget = _widget(cls, shapes)
    _skip_if_fractional(widget)
    try:
        shapes[0].moveBy(QtCore.QPointF(30.0, 20.0))
        snapshot = shape_render_snapshot(shapes)
        taken = widget._snapshots_taken
        widget.setShapes(shapes, snapshot)
        # The shapes move on before the paint happens: the scene must show
        # the snapshot, not a mix of the two states.
        shapes[5].moveBy(QtCore.QPointF(-200.0, 100.0))
        widget.repaint()
        assert widget._snapshots_taken == taken
        assert widget._scene_layer_key[0] is snapshot
        assert np.array_equal(
            _pixels(widget._scene_layer), _pixels(widget._buildSceneLayer(snapshot))
        )
        # The next ordinary paint catches up with the later move.
        widget.repaint()
        assert widget._snapshots_taken == taken + 1
        _assert_scene_matches_rebuild(widget, "paint after a handed-over snapshot")
    finally:
        widget.close()


@BOTH
def test_a_hidden_widget_takes_its_own_snapshot_when_shown(app, cls):
    rng = np.random.default_rng(7)
    shapes = [_shape(rng, i) for i in range(40)]
    widget = _widget(cls, shapes)
    _skip_if_fractional(widget)
    try:
        widget.hide()
        widget.setShapes(shapes, shape_render_snapshot(shapes))
        shapes[0].moveBy(QtCore.QPointF(50.0, 50.0))  # after the snapshot
        taken = widget._snapshots_taken
        widget.show()
        QtWidgets.QApplication.processEvents()
        widget.repaint()
        assert widget._snapshots_taken > taken
        _assert_scene_matches_rebuild(widget, "shown again after a stale snapshot")
    finally:
        widget.close()


def test_expanded_paths_are_reused_and_change_nothing(app):
    rng = np.random.default_rng(8)
    shapes = [_shape(rng, i * 10) for i in range(80)]  # polygons only
    widget = _widget(UpdateDistributionWidget, shapes)
    _skip_if_fractional(widget)
    try:
        cached = len(widget._expanded_paths)
        assert cached > 0
        with_cache = _pixels(widget._buildSceneLayer())
        assert len(widget._expanded_paths) == cached  # all found again
        widget._expanded_paths = {}
        assert np.array_equal(with_cache, _pixels(widget._buildSceneLayer()))

        # A different scale invalidates them.
        widget.resize(260, 150)
        QtWidgets.QApplication.processEvents()
        widget.repaint()
        _assert_scene_matches_rebuild(widget, "resize")
        fresh = UpdateDistributionWidget()
        fresh.resize(260, 150)
        fresh.setPixmap(widget._pixmap)
        fresh.setShapes(shapes)
        fresh.show()
        QtWidgets.QApplication.processEvents()
        fresh.repaint()
        assert np.array_equal(_pixels(widget._scene_layer), _pixels(fresh._scene_layer))
        fresh.close()
    finally:
        widget.close()
