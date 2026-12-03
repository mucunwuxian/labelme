"""While a zoom gesture is in progress the shapes are shown as a stretched
picture; the exact picture is back the moment the gesture is over.

Guards that
  1. the preview is used only when painting exactly cannot keep up
  2. a zoom step in preview paints no shape at all
  3. what is on screen after the gesture is bit for bit what it always was
  4. the picture is renewed when it would be stretched too far, when it
     covers too little of the view, and when the shapes change
  5. any other input brings the exact picture back at once
"""

import numpy as np
import pytest
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets
from PyQt5.QtCore import Qt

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
    cx, cy = rng.uniform(10, W - 10), rng.uniform(10, H - 10)
    r = rng.uniform(6, 60)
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
    colour = [int(v) for v in rng.integers(0, 255, 3)]
    shape.line_color = QtGui.QColor(*colour, 200)
    shape.fill_color = QtGui.QColor(*colour, 60)
    shape.select_fill_color = QtGui.QColor(*colour, 120)
    return shape


def _canvas():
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
    image = QtGui.QImage(W, H, QtGui.QImage.Format_RGB32)
    image.fill(QtGui.QColor(215, 220, 225))
    widget.loadPixmap(QtGui.QPixmap.fromImage(image))
    widget.setEditing(True)
    rng = np.random.default_rng(21)
    shapes = [_shape(rng, i) for i in range(120)]
    shapes[4].selected = True  # painted last, on top
    widget.loadShapes(shapes)
    widget.selectedShapes = [shapes[4]]
    return widget


def _scrolled_canvas(scale=2.0, scroll=(500, 400)):
    """A canvas in a scroll area whose viewport shows only part of it."""
    area = QtWidgets.QScrollArea()
    widget = _canvas()
    area.setWidget(widget)
    area.resize(420, 330)
    widget.scale = scale
    widget.adjustSize()
    area.show()
    area.horizontalScrollBar().setValue(scroll[0])
    area.verticalScrollBar().setValue(scroll[1])
    QtWidgets.QApplication.processEvents()
    widget.repaint()
    widget.area = area
    return widget


@pytest.fixture
def scrolled(app):
    widget = _scrolled_canvas()
    yield widget
    widget.area.close()


def _zoom(canvas, scale, gesture=True):
    """One zoom step the way the main window makes it: the point of the
    image in the middle of the view stays where it is."""
    bars = canvas.area.horizontalScrollBar(), canvas.area.verticalScrollBar()
    centre = canvas.visibleRegion().boundingRect().center()
    offset = canvas.offsetToCenter()
    image_x = centre.x() / canvas.scale - offset.x()
    image_y = centre.y() / canvas.scale - offset.y()
    in_view = centre.x() - bars[0].value(), centre.y() - bars[1].value()
    if gesture:
        canvas._zoom_input_continuous = True  # a pinch / trackpad step
        try:
            canvas.beginZoomStep()
        finally:
            canvas._zoom_input_continuous = False
    canvas.scale = scale
    canvas.adjustSize()  # the scroll area follows at once, nothing is painted
    offset = canvas.offsetToCenter()
    bars[0].setValue(int((image_x + offset.x()) * scale - in_view[0]))
    bars[1].setValue(int((image_y + offset.y()) * scale - in_view[1]))
    canvas.repaint()


def _frame(canvas):
    """What the canvas shows in the part of it that is in view."""
    image = canvas.grab(canvas.visibleRegion().boundingRect()).toImage()
    image = image.convertToFormat(QtGui.QImage.Format_ARGB32)
    ptr = image.constBits()
    ptr.setsize(image.sizeInBytes())
    rows = np.frombuffer(ptr, np.uint8).reshape(image.height(), image.bytesPerLine())
    return rows[:, : image.width() * 4].astype(np.int16)


@pytest.fixture
def paints(monkeypatch):
    """Counts the shapes painted."""
    calls = []
    original = Shape.paint

    def counting(self, painter):
        calls.append(self)
        return original(self, painter)

    monkeypatch.setattr(Shape, "paint", counting)
    return calls


def _slow(canvas):
    canvas._shapes_paint_ms = 500.0  # as if painting the view took this long


def _same_but_for_rounding(preview, exact):
    """Painted through a picture instead of straight onto the widget, which
    rounds a blended pixel once more per overlapping shape: a level, rarely
    two or three where several overlap. A picture out of place, or one of
    other shapes, would differ by tens of levels along every outline."""
    difference = np.abs(preview - exact)
    return difference.max() <= 4 and (difference > 1).mean() < 1e-3


def test_not_used_while_painting_exactly_keeps_up(scrolled, paints):
    canvas = scrolled
    canvas._shapes_paint_ms = canvas._ZOOM_PREVIEW_MIN_PAINT_MS - 1.0
    del paints[:]
    _zoom(canvas, 2.2)
    assert not canvas._zoom_preview_active
    assert canvas._zoom_preview_captures == 0
    assert paints  # the shapes themselves were painted


def test_a_full_paint_is_timed(scrolled):
    canvas = scrolled
    canvas._shapes_paint_ms = -1.0
    canvas.repaint()
    assert canvas._shapes_paint_ms > 0.0
    # A small repaint says nothing about the cost of the whole view.
    canvas._shapes_paint_ms = -1.0
    visible = canvas.visibleRegion().boundingRect()
    canvas.repaint(QtCore.QRect(visible.x() + 5, visible.y() + 5, 30, 30))
    assert canvas._shapes_paint_ms == -1.0


def test_steps_in_preview_paint_no_shapes(scrolled, paints):
    canvas = scrolled
    _slow(canvas)
    del paints[:]
    _zoom(canvas, 2.1)
    assert canvas._zoom_preview_active
    assert canvas._zoom_preview_captures == 1
    assert paints  # painted once, into the picture
    del paints[:]
    for scale in (2.2, 2.35, 2.5, 2.4, 2.3):
        _zoom(canvas, scale)
    assert paints == []
    assert canvas._zoom_preview_captures == 1
    assert canvas._zoom_preview_timer.isActive()


def test_the_frame_after_the_gesture_is_the_exact_one(scrolled):
    canvas = scrolled
    _slow(canvas)
    for scale in (2.1, 2.3, 2.6):
        _zoom(canvas, scale)
    during = _frame(canvas)
    canvas._zoom_preview_timer.timeout.emit()  # the gesture has settled
    assert not canvas._zoom_preview_active
    assert not canvas._zoom_preview_timer.isActive()
    QtWidgets.QApplication.processEvents()
    after = _frame(canvas)

    # A canvas that was never in preview, at the same zoom and position.
    bars = canvas.area.horizontalScrollBar(), canvas.area.verticalScrollBar()
    other = _scrolled_canvas(scale=2.6, scroll=(bars[0].value(), bars[1].value()))
    try:
        assert other._zoom_preview_captures == 0
        exact = _frame(other)
    finally:
        other.area.close()
    assert np.array_equal(after, exact)
    assert not np.array_equal(during, exact)  # the preview did look different


def test_the_picture_at_its_own_zoom_shows_what_exact_painting_shows(scrolled):
    canvas = scrolled
    exact = _frame(canvas)
    _slow(canvas)
    canvas._zoom_input_continuous = True
    canvas.beginZoomStep()
    canvas.repaint()  # same zoom: the picture is shown unstretched
    assert canvas._zoom_preview_active and canvas._zoom_preview_captures == 1
    preview = _frame(canvas)
    assert _same_but_for_rounding(preview, exact)


@pytest.mark.parametrize("first,then", [(2.1, 2.3), (1.98, 1.9)], ids=["in", "out"])
def test_the_stretched_picture_lines_up_with_the_exact_one(scrolled, first, then):
    canvas = scrolled
    _slow(canvas)
    _zoom(canvas, first)
    _zoom(canvas, then)
    assert canvas._zoom_preview_captures == 1
    stretched = _frame(canvas)
    canvas.endZoomPreview()
    QtWidgets.QApplication.processEvents()
    exact = _frame(canvas)
    # Lines are a little thicker or thinner, but everything is in its place:
    # a picture drawn 6 px off would differ by 5 to 8 levels on average.
    assert np.abs(stretched - exact).mean() < 1.5


def test_renewed_when_stretched_too_far(scrolled):
    canvas = scrolled
    _slow(canvas)
    _zoom(canvas, 2.1)
    limit = 2.1 * canvas._ZOOM_PREVIEW_MAX_STRETCH
    _zoom(canvas, limit * 0.98)
    assert canvas._zoom_preview_captures == 1
    _zoom(canvas, limit * 1.05)
    assert canvas._zoom_preview_captures == 2
    assert canvas._zoom_preview_layer[2] == pytest.approx(limit * 1.05)


def test_renewed_when_it_covers_too_little_of_the_view(scrolled):
    canvas = scrolled
    _slow(canvas)
    _zoom(canvas, 1.95)  # zooming out: painted larger than the view
    assert canvas._zoom_preview_captures == 1
    visible = canvas.visibleRegion().boundingRect()
    covered = canvas._zoom_preview_layer[1]
    assert covered.width() * 1.95 > visible.width() * 1.2

    _zoom(canvas, 1.7)  # still most of the view
    assert canvas._zoom_preview_captures == 1
    _zoom(canvas, 1.0)  # the view is now several times what was painted
    assert canvas._zoom_preview_captures == 2
    # What is shown is complete again: the same as the exact picture.
    preview = _frame(canvas)
    canvas.endZoomPreview()
    QtWidgets.QApplication.processEvents()
    assert _same_but_for_rounding(preview, _frame(canvas))


def test_a_change_of_the_shapes_is_shown_during_the_gesture(scrolled):
    canvas = scrolled
    _slow(canvas)
    _zoom(canvas, 2.1)
    assert canvas._zoom_preview_captures == 1
    # e.g. an undo by shortcut while the fingers are still on the trackpad
    canvas.loadShapes(canvas.shapes[: len(canvas.shapes) // 2])
    assert canvas._zoom_preview_layer is None
    canvas.repaint()
    assert canvas._zoom_preview_active and canvas._zoom_preview_captures == 2
    preview = _frame(canvas)
    canvas.endZoomPreview()
    QtWidgets.QApplication.processEvents()
    assert _same_but_for_rounding(preview, _frame(canvas))


def _select_half(canvas):
    def apply(shapes):  # what the main window does when asked
        for shape in canvas.selectedShapes:
            shape.selected = False
        canvas.selectedShapes = list(shapes)
        for shape in shapes:
            shape.selected = True

    canvas.selectionChanged.connect(apply)
    canvas.selectShapes(canvas.shapes[::2])


def _hide_half(canvas):
    for shape in canvas.shapes[::2]:
        canvas.setShapeVisible(shape, False)


@pytest.mark.parametrize(
    "change", [_select_half, _hide_half], ids=["selection", "visibility"]
)
def test_a_change_made_outside_the_canvas_is_shown_during_the_gesture(
    scrolled, change
):
    """A click in the label list, a menu shortcut: nothing the canvas gets
    as mouse or key input of its own."""
    canvas = scrolled
    _slow(canvas)
    _zoom(canvas, 2.1)
    before = _frame(canvas)
    assert canvas._zoom_preview_captures == 1
    change(canvas)
    assert canvas._zoom_preview_layer is None
    canvas.repaint()
    assert canvas._zoom_preview_active and canvas._zoom_preview_captures == 2
    preview = _frame(canvas)
    assert not np.array_equal(preview, before)
    canvas.endZoomPreview()
    QtWidgets.QApplication.processEvents()
    assert _same_but_for_rounding(preview, _frame(canvas))


def _mouse_press(canvas):
    pos = QtCore.QPointF(canvas.visibleRegion().boundingRect().center())
    event = QtGui.QMouseEvent(
        QtCore.QEvent.MouseButtonPress, pos, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier
    )
    canvas.mousePressEvent(event)
    release = QtGui.QMouseEvent(
        QtCore.QEvent.MouseButtonRelease, pos, Qt.LeftButton, Qt.NoButton, Qt.NoModifier
    )
    canvas.mouseReleaseEvent(release)


def _key_press(canvas):
    event = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, Qt.Key_F13, Qt.NoModifier)
    canvas.keyPressEvent(event)


def _shortcut_key(canvas):
    # A key bound to a menu action: the canvas is asked about it first and
    # never gets the key press itself.
    kind = QtCore.QEvent.ShortcutOverride
    canvas.event(QtGui.QKeyEvent(kind, Qt.Key_Delete, Qt.NoModifier))


def _scroll(canvas):
    pos = QtCore.QPointF(canvas.visibleRegion().boundingRect().center())
    event = QtGui.QWheelEvent(
        pos, pos, QtCore.QPoint(0, -30), QtCore.QPoint(0, -30),
        Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False,
    )
    canvas.wheelEvent(event)


@pytest.mark.parametrize(
    "interrupt",
    [
        _mouse_press,
        _key_press,
        _shortcut_key,
        _scroll,
        lambda canvas: canvas.endZoomPreview(),
        lambda canvas: canvas.loadPixmap(canvas.pixmap, clear_shapes=False),
    ],
    ids=[
        "mouse press", "key press", "shortcut key", "scroll",
        "gesture finished", "another image",
    ],
)
def test_other_input_brings_the_exact_picture_back(scrolled, paints, interrupt):
    canvas = scrolled
    _slow(canvas)
    _zoom(canvas, 2.1)
    _zoom(canvas, 2.3)
    assert canvas._zoom_preview_active
    interrupt(canvas)
    assert not canvas._zoom_preview_active
    assert canvas._zoom_preview_layer is None
    del paints[:]
    canvas.repaint()
    assert paints  # shapes are painted for real again


@pytest.mark.parametrize("key", [Qt.Key_Control, Qt.Key_Meta, Qt.Key_Shift])
@pytest.mark.parametrize("kind", ["KeyPress", "ShortcutOverride"])
def test_the_modifier_held_for_the_zoom_is_not_other_input(scrolled, key, kind):
    """ctrl + scroll is a zoom gesture, and where held keys repeat the
    modifier arrives again and again while it lasts."""
    canvas = scrolled
    _slow(canvas)
    _zoom(canvas, 2.1)
    for repeated in (False, True):
        event = QtGui.QKeyEvent(
            getattr(QtCore.QEvent, kind), key, Qt.ControlModifier, "", repeated
        )
        if kind == "KeyPress":
            canvas.keyPressEvent(event)
        else:
            canvas.event(event)
        assert canvas._zoom_preview_active
        assert canvas._zoom_preview_layer is not None


def test_other_repaints_do_not_put_the_exact_picture_off(scrolled, monkeypatch):
    canvas = scrolled
    _slow(canvas)
    _zoom(canvas, 2.1)
    restarts = []
    timer = canvas._zoom_preview_timer
    original = timer.start
    monkeypatch.setattr(timer, "start", lambda: (restarts.append(1), original())[1])

    visible = canvas.visibleRegion().boundingRect()
    for _ in range(5):  # e.g. hover highlights while the mouse keeps moving
        canvas.repaint(QtCore.QRect(visible.x() + 10, visible.y() + 10, 60, 40))
        canvas.repaint()
    assert restarts == []
    assert canvas._zoom_preview_active and timer.isActive()

    _zoom(canvas, 2.2)  # the next step does: once asked for, once shown
    assert len(restarts) == 2


def test_no_preview_while_a_drag_is_in_progress(scrolled):
    canvas = scrolled
    _slow(canvas)
    canvas._mouse_pressed = True
    try:
        _zoom(canvas, 2.1)
        assert not canvas._zoom_preview_active
    finally:
        canvas._mouse_pressed = False


def test_zoom_changes_that_are_not_a_gesture_are_painted_exactly(scrolled, paints):
    canvas = scrolled
    _slow(canvas)
    del paints[:]
    _zoom(canvas, 3.0, gesture=False)  # a button, fit, the spin box
    assert not canvas._zoom_preview_active
    assert paints


def _ctrl_wheel(canvas, angle, pixels=0, phase=Qt.NoScrollPhase):
    pos = QtCore.QPointF(canvas.visibleRegion().boundingRect().center())
    event = QtGui.QWheelEvent(
        pos, pos, QtCore.QPoint(0, pixels), QtCore.QPoint(0, angle),
        Qt.NoButton, Qt.ControlModifier, phase, False,
    )
    canvas.wheelEvent(event)


WHEEL_INPUTS = [
    ("one click of a notched wheel", dict(angle=120), False),
    ("three clicks at once", dict(angle=-360), False),
    ("trackpad: scroll phase", dict(angle=120, phase=Qt.ScrollUpdate), True),
    ("trackpad: pixel deltas", dict(angle=120, pixels=9), True),
    ("wheel without notches", dict(angle=17), True),
]


@pytest.mark.parametrize(
    "name,event,previewed", WHEEL_INPUTS, ids=[name for name, _, _ in WHEEL_INPUTS]
)
def test_which_wheel_steps_start_a_preview(scrolled, name, event, previewed):
    canvas = scrolled
    _slow(canvas)
    # stands in for the main window, which answers a zoom request with a step
    canvas.zoomRequest.connect(lambda delta, pos: canvas.beginZoomStep())
    _ctrl_wheel(canvas, **event)
    assert canvas._zoom_preview_active is previewed, name
    assert canvas._zoom_input_continuous is False  # only while it is handled


def test_a_wheel_click_during_a_preview_belongs_to_it(scrolled):
    canvas = scrolled
    _slow(canvas)
    canvas.zoomRequest.connect(lambda delta, pos: canvas.beginZoomStep())
    _zoom(canvas, 2.1)
    assert canvas._zoom_preview_active
    _ctrl_wheel(canvas, 120)
    assert canvas._zoom_preview_active


class _Pinch:
    def __init__(self, state):
        self._state = state

    def state(self):
        return self._state

    def scaleFactor(self):
        return 1.05

    def centerPoint(self):
        return QtCore.QPointF(50.0, 50.0)


class _GestureEvent:
    def __init__(self, state):
        self._pinch = _Pinch(state)

    def gesture(self, kind):
        return self._pinch if kind == Qt.PinchGesture else None


def test_a_pinch_previews_until_the_fingers_are_off(scrolled):
    canvas = scrolled
    _slow(canvas)
    canvas.pinchZoomRequest.connect(lambda factor, pos: canvas.beginZoomStep())
    assert canvas._gestureEvent(_GestureEvent(Qt.GestureUpdated))
    assert canvas._zoom_preview_active
    assert canvas._zoom_input_continuous is False
    canvas.repaint()
    assert canvas._gestureEvent(_GestureEvent(Qt.GestureFinished))
    assert not canvas._zoom_preview_active
    assert not canvas._zoom_preview_timer.isActive()


def test_notched_wheel_previews_can_be_switched_on(scrolled, monkeypatch):
    canvas = scrolled
    monkeypatch.setattr(Canvas, "_ZOOM_PREVIEW_NOTCHED_WHEEL", True)
    _slow(canvas)
    canvas.zoomRequest.connect(lambda delta, pos: canvas.beginZoomStep())
    _ctrl_wheel(canvas, 120)
    assert canvas._zoom_preview_active


def test_switched_off(scrolled, monkeypatch):
    canvas = scrolled
    monkeypatch.setattr(Canvas, "_ZOOM_PREVIEW", False)
    _slow(canvas)
    _zoom(canvas, 2.1)
    assert not canvas._zoom_preview_active
    assert canvas._zoom_preview_timer is None
