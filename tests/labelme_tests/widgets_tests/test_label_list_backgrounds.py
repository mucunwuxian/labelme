"""Marking the rows of never-modified shapes without visiting every row.

markUnmodifiedShapes remembers what it gave each row. Guards that this never
shows anything else than looking at every row does (the loop it replaced),
whatever happens to the rows in between, and that it emits the same changes.
"""

import random

import pytest
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

from labelme.shape import Shape
from labelme.widgets.label_list_widget import LabelListWidget
from labelme.widgets.label_list_widget import LabelListWidgetItem

BRUSH = QtGui.QColor(229, 57, 53, 20)


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _shape(index, modified=False, points=True):
    shape = Shape(shape_type="polygon", label=f"l{index}")
    if points:
        for dx, dy in ((0, 0), (10, 0), (10, 10)):
            shape.addPoint(QtCore.QPointF(index + dx, index + dy))
    shape.modified_at = "2026-01-01T00:00:00" if modified else None
    return shape


def _reference(widget, brush):
    """The loop markUnmodifiedShapes replaced."""
    cleared = QtGui.QBrush()
    for row in range(widget._model.rowCount()):
        item = widget._model.item(row)
        if item:
            shape = item.shape()
            if not shape:
                continue
            wanted = cleared if getattr(shape, "modified_at", None) else brush
            if item.background() != wanted:
                item.setBackground(wanted)


def _backgrounds(widget):
    out = []
    for row in range(widget._model.rowCount()):
        brush = widget._model.item(row).background()
        out.append((brush.style(), brush.color().rgba()))
    return out


class _Pair:
    """The same rows in two lists: one marked the new way, one the old."""

    def __init__(self):
        self.new, self.old = LabelListWidget(), LabelListWidget()
        self.changes = {id(self.new): [], id(self.old): []}
        for widget in (self.new, self.old):
            widget.itemChanged.connect(
                lambda item, w=widget: self.changes[id(w)].append(item.row())
            )

    def both(self, action):
        for widget in (self.new, self.old):
            action(widget)

    def add(self, shape, row=None):
        def action(widget):
            item = LabelListWidgetItem(shape.label, shape)
            if row is None:
                widget.addItem(item)
            else:
                widget._model.insertRow(row, item)

        self.both(action)

    def sync_and_compare(self, what):
        for changes in self.changes.values():
            del changes[:]
        self.new.markUnmodifiedShapes(BRUSH)
        _reference(self.old, BRUSH)
        assert _backgrounds(self.new) == _backgrounds(self.old), what
        assert self.changes[id(self.new)] == self.changes[id(self.old)], what


def test_same_backgrounds_and_changes_as_visiting_every_row(app):
    rng = random.Random(7)
    pair = _Pair()
    shapes = [_shape(i, modified=(i % 3 == 0)) for i in range(40)]
    for shape in shapes:
        pair.add(shape)
    pair.sync_and_compare("first call")

    def rows():
        return pair.new._model.rowCount()

    def toggle():
        shape = pair.new._model.item(rng.randrange(rows())).shape()
        shape.modified_at = None if shape.modified_at else "2026-02-02T00:00:00"

    def add():
        pair.add(_shape(rng.randrange(10**6), modified=rng.random() < 0.5))

    def insert():
        pair.add(_shape(rng.randrange(10**6)), row=rng.randrange(rows()))

    def remove():
        row = rng.randrange(rows())
        pair.both(lambda w: w._model.removeRows(row, 1))

    def move():  # what a drag and drop inside the list amounts to
        source, target = rng.randrange(rows()), rng.randrange(rows() - 1)
        pair.both(lambda w: w._model.insertRow(target, w._model.takeRow(source)))

    def paint_over():  # a background changed by someone else
        row = rng.randrange(rows())
        colour = QtGui.QColor(1, 2, 3) if rng.random() < 0.5 else BRUSH
        pair.both(lambda w: w._model.item(row).setBackground(colour))

    def clear_one():
        row = rng.randrange(rows())
        pair.both(lambda w: w._model.item(row).setBackground(QtGui.QBrush()))

    def other_shape():
        row = rng.randrange(rows())
        shape = _shape(rng.randrange(10**6), modified=rng.random() < 0.5)
        pair.both(lambda w: w._model.item(row).setShape(shape))

    def replace_item():
        row = rng.randrange(rows())
        shape = _shape(rng.randrange(10**6), modified=rng.random() < 0.5)
        pair.both(
            lambda w: w._model.setItem(row, 0, LabelListWidgetItem("x", shape))
        )

    def no_points_yet():
        pair.add(_shape(rng.randrange(10**6), points=False))

    def gets_points():
        for row in range(rows()):
            shape = pair.new._model.item(row).shape()
            if not shape.points:
                shape.addPoint(QtCore.QPointF(1.0, 1.0))
                return

    def rename():  # another role: nothing to do with the backgrounds
        row = rng.randrange(rows())
        pair.both(lambda w: w._model.item(row).setText("renamed"))

    def uncheck():
        row = rng.randrange(rows())
        pair.both(lambda w: w._model.item(row).setCheckState(QtCore.Qt.Unchecked))

    operations = [
        toggle, toggle, toggle, add, insert, remove, move, paint_over, clear_one,
        other_shape, replace_item, no_points_yet, gets_points, rename, uncheck,
    ]
    for step in range(600):
        names = []
        for _ in range(rng.randrange(1, 4)):
            operation = rng.choice(operations)
            if rows() < 3 and operation in (remove, move):
                operation = add
            operation()
            names.append(operation.__name__)
        pair.sync_and_compare(f"step {step}: {names}")

    pair.both(lambda w: w.clear())
    pair.sync_and_compare("cleared")
    for shape in shapes[:5]:
        pair.add(shape)
    pair.sync_and_compare("filled again")


def test_rows_that_did_not_change_are_not_visited(app, monkeypatch):
    widget = LabelListWidget()
    shapes = [_shape(i, modified=(i % 2 == 0)) for i in range(30)]
    for shape in shapes:
        widget.addItem(LabelListWidgetItem(shape.label, shape))
    widget.markUnmodifiedShapes(BRUSH)

    looked = []
    original = LabelListWidgetItem.background

    def counting(self):
        looked.append(self.row())
        return original(self)

    monkeypatch.setattr(LabelListWidgetItem, "background", counting)
    changed = []
    widget.itemChanged.connect(lambda item: changed.append(item.row()))

    widget.markUnmodifiedShapes(BRUSH)
    assert looked == [] and changed == []

    shapes[7].modified_at = "2026-03-03T00:00:00"
    shapes[8].modified_at = None
    widget.markUnmodifiedShapes(BRUSH)
    assert looked == [7, 8] and changed == [7, 8]
    del looked[:], changed[:]

    # Its own changes do not make it start over...
    widget.markUnmodifiedShapes(BRUSH)
    assert looked == []
    # ...a background changed by someone else does...
    widget._model.item(3).setBackground(QtGui.QColor(9, 9, 9))
    del changed[:]
    widget.markUnmodifiedShapes(BRUSH)
    assert len(looked) == 30 and changed == [3]
    # ...and so does another brush.
    del looked[:]
    widget.markUnmodifiedShapes(QtGui.QColor(0, 0, 255, 40))
    assert len(looked) == 30


def test_a_model_change_during_the_marking_is_not_lost(app):
    widget = LabelListWidget()
    shapes = [_shape(i) for i in range(6)]
    for shape in shapes:
        widget.addItem(LabelListWidgetItem(shape.label, shape))
    late = _shape(99)

    def add_a_row_once(item):
        widget.itemChanged.disconnect(add_a_row_once)
        widget.addItem(LabelListWidgetItem(late.label, late))

    widget.itemChanged.connect(add_a_row_once)
    widget.markUnmodifiedShapes(BRUSH)  # the slot adds a row half way
    widget.markUnmodifiedShapes(BRUSH)
    reference = LabelListWidget()
    for shape in shapes + [late]:
        reference.addItem(LabelListWidgetItem(shape.label, shape))
    _reference(reference, BRUSH)
    assert _backgrounds(widget) == _backgrounds(reference)
