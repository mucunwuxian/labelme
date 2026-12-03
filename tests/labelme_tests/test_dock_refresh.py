"""How the main window keeps the two minimap docks up to date.

One render snapshot per change serves both docks, scrolling does not look at
the shapes at all, and the docks follow the shape list when undo / redo
replace it.
"""

import numpy as np
import PIL.Image
import pytest
from PyQt5 import QtCore
from PyQt5 import QtWidgets

import labelme.app
from labelme.app import MainWindow
from labelme.shape import Shape


@pytest.fixture(autouse=True)
def _isolated_qtsettings(tmp_path, monkeypatch):
    """Keep the real "labelme" QSettings out of the test run."""
    settings = QtCore.QSettings(
        str(tmp_path / "qtsettings.ini"), QtCore.QSettings.IniFormat
    )
    monkeypatch.setattr(
        labelme.app.QtCore, "QSettings", lambda *args, **kwargs: settings
    )
    yield


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def win(app, tmp_path):
    path = tmp_path / "img.png"
    PIL.Image.fromarray(np.full((600, 900, 3), 210, np.uint8)).save(path)
    window = MainWindow()
    window.resize(900, 700)
    window.show()
    app.processEvents()
    assert window._load_file(str(path))

    shapes = []
    for i in range(6):
        shape = Shape(shape_type="polygon", label=f"l{i % 2}")
        for dx, dy in ((0, 0), (90, 0), (90, 80), (0, 80)):
            shape.addPoint(QtCore.QPointF(30 + i * 130 + dx, 60 + i * 40 + dy))
        shape.close()
        shapes.append(shape)
    window._load_shapes(shapes)
    app.processEvents()
    app.processEvents()
    yield window
    # Closing a dirty window pops the "save annotations?" dialog and blocks.
    window._is_changed = False
    window.close()
    window.deleteLater()
    app.processEvents()


@pytest.fixture
def snapshots(monkeypatch):
    """Counts the snapshots the main window takes for the docks."""
    calls = []
    original = labelme.app.shape_render_snapshot

    def counting(shapes):
        calls.append(len(shapes))
        return original(shapes)

    monkeypatch.setattr(labelme.app, "shape_render_snapshot", counting)
    return calls


def _docks(window):
    return window.navigator, window.update_distribution


def _dock_state_is_current(window):
    current = labelme.app.shape_render_snapshot(window.canvas.shapes)
    return all(
        dock._shapes is window.canvas.shapes and dock._scene_layer_key[0] == current
        for dock in _docks(window)
    )


def test_docks_show_the_loaded_shapes(win):
    for dock in _docks(win):
        if not dock.isVisible():
            pytest.skip("docks are not shown in this layout")
    assert _dock_state_is_current(win)


def test_one_snapshot_serves_both_docks(win, app, snapshots):
    for dock in _docks(win):
        if not dock.isVisible():
            pytest.skip("docks are not shown in this layout")
    own = [dock._snapshots_taken for dock in _docks(win)]
    updates = [dock._scene_layer_builds for dock in _docks(win)]

    win.canvas.shapes[0].moveBy(QtCore.QPointF(12.0, 9.0))
    win.setDirty()
    win.setDirty()  # coalesced with the first
    app.processEvents()
    app.processEvents()

    assert len(snapshots) == 1
    assert [dock._snapshots_taken for dock in _docks(win)] == own
    now = [dock._scene_layer_builds for dock in _docks(win)]
    assert now == [u + 1 for u in updates]
    assert _dock_state_is_current(win)
    for dock in _docks(win):
        assert dock._scene_layer_key[0] is _docks(win)[0]._scene_layer_key[0]


def test_scrolling_does_not_look_at_the_shapes(win, app, snapshots):
    for dock in _docks(win):
        if not dock.isVisible():
            pytest.skip("docks are not shown in this layout")
    win._set_zoom(300)
    app.processEvents()
    app.processEvents()
    del snapshots[:]
    own = [dock._snapshots_taken for dock in _docks(win)]
    updates = [dock._scene_layer_builds for dock in _docks(win)]
    rect = win.navigator._viewport_rect

    bar = win.scrollBars[QtCore.Qt.Vertical]
    for step in range(1, 9):
        win.setScroll(QtCore.Qt.Vertical, bar.minimum() + step * 20)
        app.processEvents()

    assert win.navigator._viewport_rect != rect  # the rectangle did move
    assert snapshots == []
    assert [dock._snapshots_taken for dock in _docks(win)] == own
    assert [dock._scene_layer_builds for dock in _docks(win)] == updates
    # ...and they are looked at once the viewport has come to rest.
    assert win._dock_settle_timer.isActive()
    win._dock_settle_timer.timeout.emit()
    assert len(snapshots) == 1
    assert not win._dock_settle_timer.isActive()


def test_docks_follow_undo_and_redo(win, app):
    for dock in _docks(win):
        if not dock.isVisible():
            pytest.skip("docks are not shown in this layout")
    canvas = win.canvas
    canvas.shapes[2].moveBy(QtCore.QPointF(40.0, 30.0))
    canvas.storeShapes()
    win.setDirty()
    app.processEvents()
    app.processEvents()
    moved = labelme.app.shape_render_snapshot(canvas.shapes)
    assert _dock_state_is_current(win)

    win.undoShapeEdit()
    app.processEvents()
    app.processEvents()
    assert labelme.app.shape_render_snapshot(canvas.shapes) != moved
    assert _dock_state_is_current(win)

    win.redoShapeEdit()
    app.processEvents()
    app.processEvents()
    assert labelme.app.shape_render_snapshot(canvas.shapes) == moved
    assert _dock_state_is_current(win)


def test_line_opacity_reaches_the_navigator(win, app):
    for dock in _docks(win):
        if not dock.isVisible():
            pytest.skip("docks are not shown in this layout")
    before = win.navigator._scene_layer_key[0]
    default_alpha = Shape.line_color.alpha()  # class-wide; put it back
    try:
        win._line_opacity_changed(15)
        app.processEvents()
        app.processEvents()
        assert win.navigator._scene_layer_key[0] != before
        assert _dock_state_is_current(win)
    finally:
        Shape.line_color.setAlpha(default_alpha)
