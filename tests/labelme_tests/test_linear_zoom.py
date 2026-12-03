"""Pinch / ctrl+wheel zoom follows the gesture.

Each event carries a small factor. The zoom is a whole percentage, so the
exact product is carried between events instead of forcing every event to a
1% step.
"""

import numpy as np
import PIL.Image
import pytest
from PyQt5 import QtCore
from PyQt5 import QtWidgets

import labelme.app
from labelme.app import MainWindow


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
    app.processEvents()
    window._zoom_mode = labelme.app._ZoomMode.MANUAL_ZOOM
    window._set_zoom(100)
    app.processEvents()
    yield window
    window._is_changed = False
    window.close()
    window.deleteLater()
    app.processEvents()


def _pinch(window, factor):
    window._pinch_zoom_requested(factor, QtCore.QPointF(100, 100))


def test_a_factor_of_one_changes_nothing(win):
    for _ in range(50):
        _pinch(win, 1.0)
    assert win.zoomWidget.value() == 100


def test_small_factors_add_up_to_the_exact_product(win):
    factors = [1.004] * 40  # 1.004 ** 40 = 1.1731
    seen = []
    for factor in factors:
        _pinch(win, factor)
        seen.append(win.zoomWidget.value())
    assert seen[0] == 100  # 100.4 %: not a whole percent yet
    assert seen == sorted(seen)
    assert win.zoomWidget.value() == round(100 * 1.004**40)  # 117, not 140


def test_zooming_in_and_back_out_returns_to_the_start(win):
    for factor in [1.003] * 60:
        _pinch(win, factor)
    assert win.zoomWidget.value() == round(100 * 1.003**60)
    for factor in [1 / 1.003] * 60:
        _pinch(win, factor)
    assert win.zoomWidget.value() == 100


def test_a_wheel_click_still_zooms_by_ten_percent(win):
    win._zoom_requested(120, QtCore.QPointF(100, 100))
    assert win.zoomWidget.value() == 110
    win._zoom_requested(-120, QtCore.QPointF(100, 100))
    assert win.zoomWidget.value() == 99


def test_a_zoom_set_elsewhere_drops_the_carried_fraction(win):
    for factor in [1.004] * 3:  # carries 101.2 %
        _pinch(win, factor)
    assert win.zoomWidget.value() == 101
    win._set_zoom(200)
    _pinch(win, 1.004)  # 200.8 %, from 200 and not from 101.2
    assert win.zoomWidget.value() == 201


def test_zoom_stays_within_the_zoom_levels(win):
    for _ in range(200):
        _pinch(win, 1.2)
    assert win.zoomWidget.value() == win.ZOOM_LEVELS[-1]
    for _ in range(400):
        _pinch(win, 0.8)
    assert win.zoomWidget.value() == win.ZOOM_LEVELS[0]
    _pinch(win, float("nan"))
    _pinch(win, 0.0)
    assert win.zoomWidget.value() == win.ZOOM_LEVELS[0]


def test_a_gesture_too_small_to_zoom_keeps_the_fit_mode(win):
    win.setFitWindow(True)
    value = win.zoomWidget.value()
    _pinch(win, 1.0005)
    assert win.zoomWidget.value() == value
    assert win._zoom_mode == labelme.app._ZoomMode.FIT_WINDOW


def test_only_gesture_steps_are_announced_to_the_canvas(win, monkeypatch):
    """The canvas may preview a zoom gesture; any other zoom is exact."""
    announced = []
    order = []
    original_begin = win.canvas.beginZoomStep
    original_set_zoom = win._set_zoom

    def begin():
        announced.append(win.canvas.scale)  # still the scale before the step
        order.append("begin")
        return original_begin()

    def set_zoom(*args, **kwargs):
        order.append("zoom")
        return original_set_zoom(*args, **kwargs)

    monkeypatch.setattr(win.canvas, "beginZoomStep", begin)
    monkeypatch.setattr(win, "_set_zoom", set_zoom)

    _pinch(win, 1.004)  # too small to change the zoom: no step
    assert announced == []
    _pinch(win, 1.02)
    win._zoom_requested(120, QtCore.QPointF(100, 100))  # ctrl + wheel
    assert announced == [1.0, pytest.approx(1.02)]
    assert order == ["begin", "zoom", "begin", "zoom"]

    del announced[:]
    win._set_zoom(150)  # spin box, fit, buttons
    win._add_zoom(1.1)
    win._set_zoom_to_original()
    assert announced == []
