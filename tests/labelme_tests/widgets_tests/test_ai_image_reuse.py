"""The pixels handed to the AI session are copied once per image.

Every AI click used to copy the whole page (33 MB for a 4K image) before
calling the session, although the session only needs it for the first click
on an image. The copy is now kept for as long as the image is displayed.
"""

import numpy as np
import pytest
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

import labelme.widgets.canvas as canvas_module
from labelme.shape import Shape
from labelme.widgets.canvas import Canvas


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _pixmap(seed):
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 255, (60, 80, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    image = QtGui.QImage(pixels.tobytes(), 80, 60, QtGui.QImage.Format_RGB32).copy()
    return QtGui.QPixmap.fromImage(image)


class _Session:
    def __init__(self):
        self.calls = []

    def run(self, image, image_id, points=None, point_labels=None, texts=None):
        self.calls.append((image, image_id))
        return object()


@pytest.fixture
def canvas(app, monkeypatch):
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
    widget.resize(300, 200)
    widget.loadPixmap(_pixmap(1))
    session = _Session()
    monkeypatch.setattr(widget, "_get_osam_session", lambda: session)
    monkeypatch.setattr(
        canvas_module, "_update_shape_with_ai_response", lambda **kwargs: None
    )
    widget.session = session
    return widget


def _click(canvas):
    shape = Shape(shape_type="polygon")
    canvas._update_shape_with_ai([QtCore.QPointF(10.0, 10.0)], [1], shape)
    return canvas.session.calls[-1]


def test_the_session_gets_the_same_pixels_as_before(canvas):
    image, image_id = _click(canvas)
    # What used to be built for every click.
    expected = np.array(canvas._img_arr_cache, copy=True)[:, :, :3]
    assert image.dtype == np.uint8 and image.shape == (60, 80, 3)
    assert np.array_equal(image, expected)
    assert image_id == str(canvas._pixmap_hash)
    # Still a copy of its own: writable, and not the buffer Qt paints from.
    assert image.flags.writeable
    assert not np.shares_memory(image, canvas._img_arr_cache)


def test_later_clicks_on_the_image_reuse_the_copy(canvas):
    first, first_id = _click(canvas)
    second, second_id = _click(canvas)
    assert np.shares_memory(first, second)
    assert second_id == first_id


def test_another_image_gets_its_own_copy(canvas):
    first, first_id = _click(canvas)
    kept = first.copy()

    canvas.loadPixmap(_pixmap(2))
    assert canvas._ai_image is None  # the old copy went with the old image
    second, second_id = _click(canvas)

    assert second_id != first_id
    assert not np.shares_memory(first, second)
    assert not np.array_equal(second, kept)
    assert np.array_equal(second, np.array(canvas._img_arr_cache)[:, :, :3])
    assert np.array_equal(first, kept)  # the first image's copy was left alone

    canvas.resetState()
    assert canvas._ai_image is None
