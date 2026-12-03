from PyQt5 import QtCore
from PyQt5 import QtGui

from labelme.widgets._minimap_base import MinimapWidget
from labelme.widgets._shape_render_snapshot import shape_render_snapshot


class NavigatorWidget(MinimapWidget):
    """Minimap navigator showing the full image with current viewport indicator."""

    def _shapeMarginPx(self, scale_x: float, scale_y: float) -> float:
        # The 5 px pen reaches 2.5 px past the geometry, 3.6 px at the corner
        # of a square line cap; the rest is room for antialiasing.
        return 6.0

    def _paintShapes(self, painter: QtGui.QPainter, entries=None) -> None:
        """Draw snapshot entries (identical commands to the pre-cache
        implementation, fed from the snapshot instead of the Shape)."""
        assert self._scaled_pixmap is not None  # guarded by paintEvent
        if entries is None:
            entries = shape_render_snapshot(self._shapes)
        offset_x, offset_y = self._img_offset
        scale_x = self._scaled_pixmap.width() / self._img_size[0]
        scale_y = self._scaled_pixmap.height() / self._img_size[1]
        for shape_type, shape_points, rgba64, closed, _modified in entries:
            if not shape_points:
                continue
            color = (
                QtGui.QColor(QtGui.QRgba64.fromRgba64(rgba64))
                if rgba64 is not None
                else QtGui.QColor(0, 255, 0)
            )
            # Make shapes more visible on navigator
            pen = QtGui.QPen(color)
            pen.setWidth(5)
            painter.setPen(pen)
            # Semi-transparent fill
            fill_color = QtGui.QColor(color)
            fill_color.setAlpha(60)
            painter.setBrush(fill_color)

            points = [
                QtCore.QPointF(x * scale_x + offset_x, y * scale_y + offset_y)
                for x, y in shape_points
            ]
            if shape_type == "rectangle" and len(points) == 2:
                rect = QtCore.QRectF(points[0], points[1])
                painter.drawRect(rect)
            elif shape_type == "circle" and len(points) == 2:
                center = points[0]
                radius = (
                    (points[1].x() - points[0].x()) ** 2
                    + (points[1].y() - points[0].y()) ** 2
                ) ** 0.5
                painter.drawEllipse(center, radius, radius)
            elif shape_type == "point" and len(points) >= 1:
                painter.drawEllipse(points[0], 2, 2)
            elif len(points) >= 2:
                polygon = QtGui.QPolygonF(points)
                if shape_type == "polygon" or closed:
                    polygon.append(points[0])  # Close polygon
                painter.drawPolyline(polygon)
