"""The undo stack copies only the shapes that changed.

Guards what makes sharing snapshots between undo steps safe:
  1. a shape is copied again whenever anything about it changed, however
     small and however it was changed
  2. a snapshot is never modified and never handed out as a live shape
  3. undo / redo give back exactly the states that were stored
"""

import numpy as np
import pytest
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

from labelme.shape import Shape
from labelme.widgets.canvas import Canvas


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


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
    widget.resize(600, 500)
    pixmap = QtGui.QPixmap(600, 500)
    pixmap.fill(QtGui.QColor(225, 225, 225))
    widget.loadPixmap(pixmap)
    widget.setEditing(True)
    return widget


def _square(cx, cy, label, half=20):
    shape = Shape(shape_type="polygon", label=label, flags={"a": False})
    for dx, dy in ((-half, -half), (half, -half), (half, half), (-half, half)):
        shape.addPoint(QtCore.QPointF(cx + dx, cy + dy))
    shape.close()
    shape.other_data = {"note": {"tags": ["x"]}}
    return shape


def _shapes(count=12):
    return [_square(40 + 45 * i, 60 + 30 * i, f"l{i % 3}") for i in range(count)]


def _state(shape):
    """Everything a snapshot has to preserve, in comparable form."""
    out = {}
    for name, value in shape.__dict__.items():
        if name in ("points", "_shape_raw"):
            continue
        if isinstance(value, np.ndarray):
            value = (value.dtype.str, value.shape, value.tobytes())
        elif isinstance(value, QtGui.QColor):
            value = value.rgba64().toArgb32(), value.spec()
        out[name] = value
    out["points"] = [(p.x(), p.y()) for p in shape.points]
    return out


def _states(shapes):
    return [_state(shape) for shape in shapes]


def test_only_the_changed_shape_is_copied(canvas):
    canvas.loadShapes(_shapes())
    first = canvas.shapesBackups[-1]

    canvas.shapes[4].moveBy(QtCore.QPointF(7.0, 3.0))
    canvas.storeShapes()
    second = canvas.shapesBackups[-1]

    assert second is not first
    for index, (old, new) in enumerate(zip(first, second)):
        assert (new is old) == (index != 4)
    # ...and no snapshot is one of the live shapes.
    live = {id(shape) for shape in canvas.shapes}
    assert not live & {id(s) for backup in canvas.shapesBackups for s in backup}


def _nudge_in_place(shape):
    point = shape.points[2]
    point.setX(point.x() + 1e-13)  # QPointF.__eq__ calls this equal


def _mask_pixel(shape):
    shape.mask[1, 1] = not shape.mask[1, 1]


EDITS = [
    ("moveBy", lambda s: s.moveBy(QtCore.QPointF(5.0, 0.0))),
    ("vertex moved in place by 1e-13", _nudge_in_place),
    ("item assignment", lambda s: s.points.__setitem__(0, QtCore.QPointF(1.0, 2.0))),
    ("point appended", lambda s: s.points.append(QtCore.QPointF(9.0, 9.0))),
    ("label", lambda s: setattr(s, "label", "renamed")),
    ("flag changed in place", lambda s: s.flags.__setitem__("a", True)),
    ("flag added in place", lambda s: s.flags.__setitem__("b", False)),
    ("group id", lambda s: setattr(s, "group_id", 3)),
    ("description", lambda s: setattr(s, "description", "text")),
    ("nested other_data", lambda s: s.other_data["note"]["tags"].append("y")),
    ("selected", lambda s: setattr(s, "selected", True)),
    ("line colour", lambda s: setattr(s, "line_color", QtGui.QColor(1, 2, 3, 4))),
    ("modified_at", lambda s: setattr(s, "modified_at", "2026-03-03T00:00:00")),
    ("shape type", lambda s: setattr(s, "shape_type", "linestrip")),
    ("opened", lambda s: s.setOpen()),
    ("mask pixel in place", _mask_pixel),
]


@pytest.mark.parametrize("name,edit", EDITS, ids=[name for name, _ in EDITS])
def test_any_change_gets_a_new_snapshot(canvas, name, edit):
    shapes = _shapes()
    for shape in shapes:
        shape.mask = np.zeros((4, 4), dtype=bool)
    canvas.loadShapes(shapes)
    before = canvas.shapesBackups[-1]
    kept = _states(before)

    edit(canvas.shapes[5])
    canvas.storeShapes()
    after = canvas.shapesBackups[-1]

    assert after[5] is not before[5], name
    assert _state(after[5]) == _state(canvas.shapes[5])
    assert _states(before) == kept  # history did not move with the edit
    assert all(after[i] is before[i] for i in range(len(before)) if i != 5)


def test_identical_state_is_not_copied_again(canvas):
    shapes = _shapes()
    shapes[3].mask = np.ones((3, 3), dtype=bool)
    canvas.loadShapes(shapes)
    before = canvas.shapesBackups[-1]
    # Same values through new objects: nothing to copy.
    canvas.shapes[2].label = "".join(["l", "2"])
    canvas.shapes[2].flags = dict(canvas.shapes[2].flags)
    canvas.shapes[3].mask = canvas.shapes[3].mask.copy()
    canvas.storeShapes()
    assert all(new is old for new, old in zip(canvas.shapesBackups[-1], before))


def test_undo_and_redo_return_the_stored_states(canvas):
    canvas.loadShapes(_shapes())
    history = [_states(canvas.shapes)]
    edits = [
        lambda: canvas.shapes[1].moveBy(QtCore.QPointF(30.0, 10.0)),
        lambda: canvas.shapes.pop(6),
        lambda: canvas.shapes.append(_square(300, 300, "new")),
        lambda: _nudge_in_place(canvas.shapes[0]),
        lambda: setattr(canvas.shapes[2], "label", "other"),
    ]
    for edit in edits:
        edit()
        canvas.storeShapes()
        history.append(_states(canvas.shapes))

    def reload():
        # What MainWindow does after an undo / redo: load the shapes again
        # (which stores them) and keep the redo stack.
        redo = list(canvas.shapesRedoStack)
        canvas.loadShapes(canvas.shapes)
        canvas.shapesRedoStack = redo

    for expected in reversed(history[:-1]):
        canvas.restoreShape()
        assert _states(canvas.shapes) == expected
        reload()
    assert not canvas.isShapeRestorable

    for expected in history[1:]:
        assert canvas.isShapeRedoable
        canvas.redoShape()
        assert _states(canvas.shapes) == expected
        reload()
    assert not canvas.isShapeRedoable


def test_editing_after_undo_does_not_rewrite_history(canvas):
    canvas.loadShapes(_shapes())
    canvas.shapes[0].moveBy(QtCore.QPointF(50.0, 50.0))
    canvas.storeShapes()
    snapshots = [list(backup) for backup in canvas.shapesBackups]
    kept = [_states(backup) for backup in snapshots]

    canvas.restoreShape()
    restored = canvas.shapes
    assert not {id(s) for s in restored} & {id(s) for b in snapshots for s in b}
    redo = list(canvas.shapesRedoStack)
    canvas.loadShapes(restored)
    # The copies handed out equal their snapshots, so nothing is copied again.
    assert all(a is b for a, b in zip(canvas.shapesBackups[-1], snapshots[0]))

    for shape in restored:
        shape.moveBy(QtCore.QPointF(-9.0, 4.0))
        shape.points[0].setY(shape.points[0].y() + 1.0)
        shape.flags["a"] = True
        shape.other_data["note"]["tags"].append("z")
    assert [_states(backup) for backup in snapshots] == kept
    assert _states(redo[-1]) == kept[1]

