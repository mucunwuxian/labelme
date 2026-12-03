import math

import numpy as np
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

from labelme.widgets._shape_render_snapshot import shape_render_snapshot


class MinimapWidget(QtWidgets.QWidget):
    """What the navigator and the update distribution docks have in common.

    Both show the whole image with every shape on it and the orange viewport
    rectangle on top. Drawing thousands of shapes is the expensive part, so
    the scene (gray background + scaled image + shapes) is kept in a pixmap:

    - Shapes are painted from a render snapshot (see shape_render_snapshot),
      never from the live Shape objects, so the pixmap always shows exactly
      the state its key describes and one snapshot can serve both docks.
    - A paint that only follows a viewport move reuses the pixmap without
      looking at the shapes. Any other paint compares a fresh snapshot, and
      one more comparison runs once the viewport has been still for a moment,
      so an in-place edit nobody announced still shows up.
    - When a few shapes changed, only the areas they covered and cover now
      are repainted; the result is the same pixels a full rebuild gives.

    The background and the image are baked into the pixmap (instead of a
    transparent shapes-only layer) so blitting it is an opaque copy and stays
    bit-exact with painting directly; a transparent layer would add 8-bit
    premultiplied quantization (measured +-2 LSB on antialiased edges).

    Subclasses provide _paintShapes() and _shapeMarginPx().
    """

    # Signal emitted when user clicks to move viewport
    viewportChangeRequested = QtCore.pyqtSignal(
        float, float
    )  # center_x_ratio, center_y_ratio

    # How long the viewport has to stay still before the shapes are compared
    # again after viewport-only paints.
    _SETTLE_MS = 300
    # Repainting the changed areas pays off for a handful of shapes. Past
    # these limits the scene is rebuilt from scratch instead.
    _PATCH_MAX_ENTRIES = 64
    _PATCH_MAX_AREA_RATIO = 0.5

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pixmap: QtGui.QPixmap | None = None
        self._scaled_pixmap: QtGui.QPixmap | None = None
        self._viewport_rect: QtCore.QRectF | None = None  # In ratio (0-1)
        self._shapes: list = []  # Live shapes; only read to take snapshots
        self._img_size: tuple[int, int] = (0, 0)  # Original image size
        self._img_offset: tuple[int, int] = (0, 0)  # Offset for centered image

        # Render snapshot the next paint draws from, and why it may be reused
        # without taking a new one.
        self._snapshot: tuple | None = None
        self._snapshot_fresh = False  # handed over by setShapes(), not painted yet
        self._viewport_moved = False  # the pending paint follows a viewport move
        self._validate = True  # the pending paint must take a new snapshot

        # Cached scene; _scene_layer_key is (snapshot, *geometry).
        self._scene_layer: QtGui.QPixmap | None = None
        self._scene_layer_key: tuple | None = None
        # Padded widget-coordinate bounds of every snapshot entry in the
        # scene, one row per entry (NaN for entries that draw nothing).
        self._layer_bounds: np.ndarray | None = None
        # Instrumentation (tests/bench): how often the scene was brought up to
        # date, and how many of those only repainted the changed areas.
        self._scene_layer_builds: int = 0
        self._layer_patches: int = 0
        self._snapshots_taken: int = 0
        self._scene_layer_enabled: bool = True  # False: paint directly (tests)

        self._settle_timer = QtCore.QTimer(self)
        self._settle_timer.setSingleShot(True)
        self._settle_timer.setInterval(self._SETTLE_MS)
        self._settle_timer.timeout.connect(self._validateShapes)

        self.setMinimumSize(100, 50)  # Allow small size
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding
        )

    def setPixmap(self, pixmap: QtGui.QPixmap | None):
        """Set the source image pixmap."""
        self._pixmap = pixmap
        if pixmap and not pixmap.isNull():
            self._img_size = (pixmap.width(), pixmap.height())
        else:
            self._img_size = (0, 0)
        self._updateScaledPixmap()
        self._validate = True
        self.update()

    def setShapes(self, shapes: list, snapshot: tuple | None = None):
        """Set the shapes to draw.

        `snapshot` is shape_render_snapshot(shapes) taken by the caller just
        now, for when several widgets show the same shapes; without it the
        widget takes its own on the next paint.
        """
        self._shapes = shapes
        if snapshot is not None and self.isVisible():
            self._snapshot = snapshot
            self._snapshot_fresh = True
            self._validate = False
        else:
            # A hidden widget is not painted, so a snapshot handed over now
            # could be out of date by the time it is shown.
            self._snapshot_fresh = False
            self._validate = True
        self.update()

    def setViewportRect(
        self, x_ratio: float, y_ratio: float, w_ratio: float, h_ratio: float
    ) -> bool:
        """Set the viewport rectangle in ratio coordinates (0-1).

        Returns whether the rectangle changed.
        """
        rect = QtCore.QRectF(x_ratio, y_ratio, w_ratio, h_ratio)
        if self._viewport_rect is not None and rect == self._viewport_rect:
            return False
        self._viewport_rect = rect
        self._viewport_moved = True
        self.update()
        return True

    def _validateShapes(self) -> None:
        self._validate = True
        self.update()

    def showEvent(self, event):
        super().showEvent(event)
        self._validate = True

    def resizeEvent(self, event):
        """Handle resize events."""
        super().resizeEvent(event)
        self._updateScaledPixmap()

    def _updateScaledPixmap(self):
        """Update the scaled pixmap to fit widget size with centered padding."""
        if self._pixmap is None or self._pixmap.isNull():
            self._scaled_pixmap = None
            self._img_offset = (0, 0)
            return

        # Get available space
        available_w = self.width()
        available_h = self.height()

        # Scale to fit within available space while maintaining aspect ratio
        self._scaled_pixmap = self._pixmap.scaled(
            available_w,
            available_h,
            QtCore.Qt.KeepAspectRatio,
            QtCore.Qt.SmoothTransformation,
        )

        # Calculate offset for centering
        offset_x = (available_w - self._scaled_pixmap.width()) // 2
        offset_y = (available_h - self._scaled_pixmap.height()) // 2
        self._img_offset = (offset_x, offset_y)

    def _snapshotForPaint(self) -> tuple:
        """The render snapshot this paint draws from."""
        fresh = self._snapshot_fresh
        moved = self._viewport_moved
        validate = self._validate
        self._snapshot_fresh = self._viewport_moved = self._validate = False
        if self._snapshot is None or validate or not (fresh or moved):
            # Not a paint whose cause is known to leave the shapes alone
            # (expose, resize, ...): look at them.
            self._snapshot = shape_render_snapshot(self._shapes)
            self._snapshots_taken += 1
            self._settle_timer.stop()
        elif fresh:
            self._settle_timer.stop()
        else:
            # Viewport move only. The snapshot is reused unchecked, so check
            # once the viewport stops moving.
            self._settle_timer.start()
        return self._snapshot

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)

        # Fill background with gray
        painter.fillRect(self.rect(), QtGui.QColor(180, 180, 180))

        if self._scaled_pixmap is None or self._scaled_pixmap.isNull():
            # Draw placeholder text
            painter.setPen(QtGui.QColor(128, 128, 128))
            painter.drawText(self.rect(), QtCore.Qt.AlignCenter, "No Image")
            return

        offset_x, offset_y = self._img_offset
        w = self._scaled_pixmap.width()
        h = self._scaled_pixmap.height()

        snapshot = self._snapshotForPaint()
        has_shapes = bool(snapshot) and self._img_size[0] > 0 and self._img_size[1] > 0
        dpr = self.devicePixelRatioF()
        # Fractional DPR (e.g. 1.5): the layer's pixel grid cannot align with
        # the widget's physical pixels when width*dpr is not an integer, so
        # the blit is not bit-exact - fall back to direct painting. Integer
        # DPR (1 / 2, incl. macOS Retina) uses the cache.
        if has_shapes and self._scene_layer_enabled and dpr == int(dpr):
            geometry = (
                self.width(),
                self.height(),
                w,
                h,
                offset_x,
                offset_y,
                self._img_size,
                dpr,
                self._scaled_pixmap.cacheKey(),  # detects image content change
            )
            self._syncSceneLayer(snapshot, geometry)
            painter.drawPixmap(0, 0, self._scene_layer)
        else:
            # Draw scaled image at centered position
            painter.drawPixmap(offset_x, offset_y, self._scaled_pixmap)
            if has_shapes:
                self._paintShapes(painter, snapshot)

        # Draw viewport rectangle
        if self._viewport_rect is not None:
            rect = QtCore.QRectF(
                self._viewport_rect.x() * w + offset_x,
                self._viewport_rect.y() * h + offset_y,
                self._viewport_rect.width() * w,
                self._viewport_rect.height() * h,
            )

            # Orange semi-transparent fill
            painter.setBrush(QtGui.QColor(255, 165, 0, 80))
            # Orange border
            pen = QtGui.QPen(QtGui.QColor(255, 165, 0, 200))
            pen.setWidth(2)
            painter.setPen(pen)
            painter.drawRect(rect)

    def _syncSceneLayer(self, snapshot: tuple, geometry: tuple) -> None:
        """Make the cached scene show `snapshot` at `geometry`."""
        key = (snapshot,) + geometry
        if self._scene_layer is not None and key == self._scene_layer_key:
            return
        previous = self._scene_layer_key
        if (
            self._scene_layer is not None
            and previous is not None
            and previous[1:] == geometry
            and self._patchSceneLayer(previous[0], snapshot)
        ):
            self._layer_patches += 1
        else:
            self._scene_layer = self._buildSceneLayer(snapshot)
            self._layer_bounds = self._paddedBounds(snapshot)
            self._sceneRebuilt(snapshot)
        self._scene_layer_key = key
        self._scene_layer_builds += 1

    def _buildSceneLayer(self, snapshot: tuple | None = None) -> QtGui.QPixmap:
        """Render background + image + shapes into a widget-sized pixmap.

        Uses the exact same paint sequence as the direct path so the cached
        result is bit-identical (the layer is opaque, so compositing it is a
        plain copy). Physical resolution follows the device pixel ratio so
        the cache does not blur on Retina displays.
        """
        assert self._scaled_pixmap is not None  # guarded by paintEvent
        if snapshot is None:
            snapshot = shape_render_snapshot(self._shapes)
        dpr = self.devicePixelRatioF()
        layer = QtGui.QPixmap(
            max(1, round(self.width() * dpr)), max(1, round(self.height() * dpr))
        )
        layer.setDevicePixelRatio(dpr)
        p = QtGui.QPainter(layer)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.fillRect(self.rect(), QtGui.QColor(180, 180, 180))
        offset_x, offset_y = self._img_offset
        p.drawPixmap(offset_x, offset_y, self._scaled_pixmap)
        self._paintShapes(p, snapshot)
        p.end()
        return layer

    # -- repainting only what changed ---------------------------------------

    @staticmethod
    def _entryImageBounds(
        entry: tuple, circle_stretch_x: float = 1.0, circle_stretch_y: float = 1.0
    ) -> tuple[float, float, float, float]:
        """Bounds of a snapshot entry's geometry in image coordinates.

        A circle is drawn round in widget pixels, with a radius of up to the
        image radius times the larger of the two axis scales; the stretch
        factors widen its bounds on the other axis to match.
        """
        shape_type, points = entry[0], entry[1]
        if not points:
            nan = math.nan
            return nan, nan, nan, nan
        if shape_type == "circle" and len(points) == 2:
            (cx, cy), (ex, ey) = points
            radius = ((ex - cx) ** 2 + (ey - cy) ** 2) ** 0.5
            radius_x = radius * circle_stretch_x
            radius_y = radius * circle_stretch_y
            return cx - radius_x, cy - radius_y, cx + radius_x, cy + radius_y
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        return min(xs), min(ys), max(xs), max(ys)

    def _paddedBounds(self, entries) -> np.ndarray:
        """Widget-coordinate bounds of everything drawn for each entry.

        One row (left, top, right, bottom) per entry, padded so that it
        encloses every pixel _paintShapes touches for it; NaN rows for
        entries that draw nothing.
        """
        assert self._scaled_pixmap is not None
        scale_x = self._scaled_pixmap.width() / self._img_size[0]
        scale_y = self._scaled_pixmap.height() / self._img_size[1]
        larger = max(scale_x, scale_y)
        stretch_x = larger / scale_x
        stretch_y = larger / scale_y
        rows = np.array(
            [self._entryImageBounds(entry, stretch_x, stretch_y) for entry in entries],
            dtype=np.float64,
        ).reshape(-1, 4)
        offset_x, offset_y = self._img_offset
        margin = self._shapeMarginPx(scale_x, scale_y)
        rows[:, 0] = rows[:, 0] * scale_x + offset_x - margin
        rows[:, 1] = rows[:, 1] * scale_y + offset_y - margin
        rows[:, 2] = rows[:, 2] * scale_x + offset_x + margin
        rows[:, 3] = rows[:, 3] * scale_y + offset_y + margin
        return rows

    def _dirtyRects(self, rows) -> list[list[int]]:
        """Pixel rects [left, top, right, bottom) covering `rows`, inside the
        widget, with rects that touch merged into one."""
        width, height = self.width(), self.height()
        rects: list[list[int]] = []
        for x0, y0, x1, y1 in rows:
            if not (
                math.isfinite(x0)
                and math.isfinite(y0)
                and math.isfinite(x1)
                and math.isfinite(y1)
            ):
                continue  # entry draws nothing
            left = max(0, math.floor(x0))
            top = max(0, math.floor(y0))
            right = min(width, math.ceil(x1))
            bottom = min(height, math.ceil(y1))
            if right > left and bottom > top:
                rects.append([left, top, right, bottom])
        merged = True
        while merged:
            merged = False
            i = 0
            while i < len(rects):
                a = rects[i]
                j = len(rects) - 1
                while j > i:
                    b = rects[j]
                    if a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]:
                        a[0] = min(a[0], b[0])
                        a[1] = min(a[1], b[1])
                        a[2] = max(a[2], b[2])
                        a[3] = max(a[3], b[3])
                        del rects[j]
                        merged = True
                    j -= 1
                i += 1
        return rects

    def _patchSceneLayer(self, old: tuple, new: tuple) -> bool:
        """Bring the scene from snapshot `old` to `new` by repainting only
        the areas whose content can differ. Returns False when a rebuild is
        the better choice; the scene is untouched in that case.

        The entries that differ are found as a common head and tail with a
        differing middle (insert / delete), or entry by entry when the length
        is the same (edits in place). Every pixel that can change lies inside
        the padded bounds of those entries before or after the change.
        """
        bounds = self._layer_bounds
        if bounds is None or len(bounds) != len(old):
            return False
        n_old, n_new = len(old), len(new)
        limit = min(n_old, n_new)
        head = 0
        while head < limit and old[head] == new[head]:
            head += 1
        tail = 0
        while tail < limit - head and old[n_old - 1 - tail] == new[n_new - 1 - tail]:
            tail += 1

        if n_old == n_new:
            changed = [i for i in range(head, n_new - tail) if old[i] != new[i]]
            if len(changed) > self._PATCH_MAX_ENTRIES:
                return False
            new_rows = self._paddedBounds([new[i] for i in changed])
            dirty_rows = list(bounds[changed]) + list(new_rows)
            new_bounds = bounds.copy()
            new_bounds[changed] = new_rows
        else:
            if (n_old - tail - head) + (n_new - tail - head) > self._PATCH_MAX_ENTRIES:
                return False
            new_rows = self._paddedBounds(new[head : n_new - tail])
            dirty_rows = list(bounds[head : n_old - tail]) + list(new_rows)
            new_bounds = np.concatenate(
                [bounds[:head], new_rows, bounds[n_old - tail :]]
            )

        rects = self._dirtyRects(dirty_rows)
        area = sum((r[2] - r[0]) * (r[3] - r[1]) for r in rects)
        if area > self._PATCH_MAX_AREA_RATIO * self.width() * self.height():
            return False
        for rect in rects:
            self._repaintLayerRect(rect, new, new_bounds)
        self._layer_bounds = new_bounds
        return True

    def _repaintLayerRect(self, rect, entries: tuple, bounds: np.ndarray) -> None:
        """Repaint one pixel rect of the scene so it shows `entries`.

        Every shape that can reach the rect is drawn, whole and in order, on
        top of the background into a scratch pixmap laid out exactly like the
        scene, and only the rect is copied back. Each shape is then
        rasterized at the same device coordinates and cut by the same edges
        as in a full rebuild, so the copied pixels are the ones a rebuild
        produces.

        Cheaper-looking alternatives do not give the same pixels: Qt's raster
        engine renders an antialiased primitive slightly differently once a
        clip rect is set (measured: 1-2 levels on a 0.5 px pen, even when the
        clip fully contains it), and differently again in a smaller scratch
        when the shape is cut by the widget's edge (measured: 1 level on the
        edge row).
        """
        assert self._scaled_pixmap is not None and self._scene_layer is not None
        left, top, right, bottom = rect
        with np.errstate(invalid="ignore"):
            hit = np.nonzero(
                (bounds[:, 2] >= left)
                & (bounds[:, 0] <= right)
                & (bounds[:, 3] >= top)
                & (bounds[:, 1] <= bottom)
            )[0]

        dpr = self._scene_layer.devicePixelRatioF()
        scratch = QtGui.QPixmap(self._scene_layer.size())
        scratch.setDevicePixelRatio(dpr)
        p = QtGui.QPainter(scratch)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.fillRect(self.rect(), QtGui.QColor(180, 180, 180))
        offset_x, offset_y = self._img_offset
        p.drawPixmap(offset_x, offset_y, self._scaled_pixmap)
        if len(hit):
            self._paintShapes(p, [entries[i] for i in hit])
        p.end()

        target = QtGui.QPainter(self._scene_layer)
        target.setCompositionMode(QtGui.QPainter.CompositionMode_Source)
        target.drawPixmap(
            QtCore.QRectF(left, top, right - left, bottom - top),
            scratch,
            QtCore.QRectF(
                left * dpr, top * dpr, (right - left) * dpr, (bottom - top) * dpr
            ),
        )
        target.end()

    # -- provided by the docks ----------------------------------------------

    def _shapeMarginPx(self, scale_x: float, scale_y: float) -> float:
        """How far, in widget pixels, _paintShapes can draw outside a shape's
        own bounds (pen width, expansion, antialiasing)."""
        raise NotImplementedError

    def _paintShapes(self, painter: QtGui.QPainter, entries=None) -> None:
        """Draw snapshot entries, in order (all shapes when `entries` is None)."""
        raise NotImplementedError

    def _sceneRebuilt(self, snapshot: tuple) -> None:
        """Called after the scene was rebuilt from scratch for `snapshot`."""

    # -- mouse ---------------------------------------------------------------

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self._emitViewportChange(event.pos())

    def mouseMoveEvent(self, event):
        if event.buttons() & QtCore.Qt.LeftButton:
            self._emitViewportChange(event.pos())

    def _emitViewportChange(self, pos):
        """Emit signal to move viewport center to clicked position."""
        if self._scaled_pixmap is None or self._scaled_pixmap.isNull():
            return

        # Convert click position to ratio (accounting for offset)
        offset_x, offset_y = self._img_offset
        x_ratio = (pos.x() - offset_x) / self._scaled_pixmap.width()
        y_ratio = (pos.y() - offset_y) / self._scaled_pixmap.height()

        # Clamp to valid range
        x_ratio = max(0.0, min(1.0, x_ratio))
        y_ratio = max(0.0, min(1.0, y_ratio))

        self.viewportChangeRequested.emit(x_ratio, y_ratio)
