from PyQt5 import QtCore
from PyQt5 import QtGui

from labelme.widgets._minimap_base import MinimapWidget
from labelme.widgets._shape_render_snapshot import shape_render_snapshot


class UpdateDistributionWidget(MinimapWidget):
    """Widget showing update distribution based on shape modification times."""

    def __init__(self, parent=None):
        super().__init__(parent)
        # Expanded outline of each large polygon, by its points. Building one
        # (stroke + union) costs far more than drawing it - about 80% of a
        # full scene build - and a shape that did not move needs the same
        # one again. Valid for one scale / offset only.
        self._expanded_paths: dict[tuple, QtGui.QPainterPath] = {}
        self._expanded_paths_geometry: tuple | None = None

    def _shapeMarginPx(self, scale_x: float, scale_y: float) -> float:
        # Small shapes become a circle of radius 25 + 30 image px around
        # their centre, everything else grows by 30 image px; the rest is
        # room for the 0.5 px border and antialiasing.
        return 55 * max(scale_x, scale_y) + 2.0

    def _get_shape_alpha(self, shape) -> int:
        """Calculate alpha value for a shape based on whether modified_at is set.

        - modified_at is set = alpha 0 (transparent, no overlay)
        - modified_at is not set = alpha 128 (semi-transparent red)
        """
        modified_at_str = getattr(shape, "modified_at", None)
        if modified_at_str:
            return 0  # Has modification date = transparent
        else:
            return 128  # No modification date = show red overlay

    def _paintShapes(self, painter: QtGui.QPainter, entries=None) -> None:
        """Draw snapshot entries (identical commands to the pre-cache
        implementation, fed from the snapshot instead of the Shape).

        Newer shapes = less overlay (bright), older shapes = more overlay (red).
        Small shapes (both dimensions <= 50) and points are drawn as 50x50
        circles. All shapes are expanded by 20 pixels in all directions.
        """
        assert self._scaled_pixmap is not None  # guarded by paintEvent
        if entries is None:
            entries = shape_render_snapshot(self._shapes)
        offset_x, offset_y = self._img_offset
        w = self._scaled_pixmap.width()
        h = self._scaled_pixmap.height()
        scale_x = w / self._img_size[0]
        scale_y = h / self._img_size[1]
        min_radius_img = 25  # Minimum radius in image coordinates (50x50 circle)
        expand_img = 30  # Expansion in image coordinates
        geometry = (scale_x, scale_y, offset_x, offset_y)
        if geometry != self._expanded_paths_geometry:
            self._expanded_paths = {}
            self._expanded_paths_geometry = geometry
        expanded_paths = self._expanded_paths

        for shape_type, shape_points, rgba64, _closed, modified in entries:
            if not shape_points:
                continue

            # modified_at set = alpha 0 (no overlay), not set = alpha 128
            alpha = 0 if modified else 128
            # Use shape's assigned color for overlay
            shape_color = (
                QtGui.QColor(QtGui.QRgba64.fromRgba64(rgba64))
                if rgba64 is not None
                else QtGui.QColor(255, 0, 0)
            )
            fill_color = QtGui.QColor(
                shape_color.red(), shape_color.green(), shape_color.blue(), alpha
            )
            painter.setBrush(fill_color)
            # Border with shape color and alpha 176
            border_color = QtGui.QColor(
                shape_color.red(), shape_color.green(), shape_color.blue(), 176
            )
            border_pen = QtGui.QPen(border_color)
            border_pen.setWidthF(0.5)
            painter.setPen(border_pen)

            # Calculate bounding box in image coordinates
            xs = [p[0] for p in shape_points]
            ys = [p[1] for p in shape_points]

            if shape_type == "circle" and len(shape_points) == 2:
                # Circle: center + edge point
                cx, cy = shape_points[0]
                ex, ey = shape_points[1]
                radius_img = ((ex - cx) ** 2 + (ey - cy) ** 2) ** 0.5
                bbox_w = bbox_h = radius_img * 2
            elif shape_type == "point":
                cx, cy = shape_points[0]
                bbox_w = bbox_h = 0  # Point has no size
            else:
                bbox_w = max(xs) - min(xs)
                bbox_h = max(ys) - min(ys)
                cx = (max(xs) + min(xs)) / 2
                cy = (max(ys) + min(ys)) / 2

            # If both dimensions <= 50 or is a point, draw as circle
            # (radius 25 + 20 expansion)
            if (bbox_w <= 50 and bbox_h <= 50) or shape_type == "point":
                # Draw circle with minimum radius + expansion
                center_x = cx * scale_x + offset_x
                center_y = cy * scale_y + offset_y
                radius = (min_radius_img + expand_img) * min(scale_x, scale_y)
                painter.drawEllipse(QtCore.QPointF(center_x, center_y), radius, radius)
            else:
                # Draw expanded shape
                expand_x = expand_img * scale_x
                expand_y = expand_img * scale_y

                if shape_type == "rectangle" and len(shape_points) == 2:
                    # Expand rectangle by 20 pixels on each side
                    x1 = min(xs) * scale_x + offset_x - expand_x
                    y1 = min(ys) * scale_y + offset_y - expand_y
                    x2 = max(xs) * scale_x + offset_x + expand_x
                    y2 = max(ys) * scale_y + offset_y + expand_y
                    painter.drawRect(QtCore.QRectF(x1, y1, x2 - x1, y2 - y1))
                elif shape_type == "circle" and len(shape_points) == 2:
                    # Expand circle radius by 20 pixels
                    center_x = cx * scale_x + offset_x
                    center_y = cy * scale_y + offset_y
                    radius = (radius_img + expand_img) * min(scale_x, scale_y)
                    painter.drawEllipse(
                        QtCore.QPointF(center_x, center_y), radius, radius
                    )
                elif len(shape_points) >= 3:
                    expanded_path = expanded_paths.get(shape_points)
                    if expanded_path is None:
                        # Expand polygon using QPainterPathStroker
                        points = [
                            QtCore.QPointF(
                                x * scale_x + offset_x, y * scale_y + offset_y
                            )
                            for x, y in shape_points
                        ]
                        path = QtGui.QPainterPath()
                        path.addPolygon(QtGui.QPolygonF(points))
                        path.closeSubpath()

                        # Create expanded path using stroker
                        stroker = QtGui.QPainterPathStroker()
                        stroker.setWidth(expand_img * 2 * min(scale_x, scale_y))
                        stroker.setJoinStyle(QtCore.Qt.RoundJoin)
                        expanded_path = stroker.createStroke(path).united(path)
                        expanded_paths[shape_points] = expanded_path
                    painter.drawPath(expanded_path)

    def _sceneRebuilt(self, snapshot: tuple) -> None:
        # Paths of shapes that are gone (edited away, other pages) pile up;
        # drop them once they outnumber the ones in use.
        if len(self._expanded_paths) > 2 * len(snapshot) + 256:
            in_use = {entry[1] for entry in snapshot}
            self._expanded_paths = {
                points: path
                for points, path in self._expanded_paths.items()
                if points in in_use
            }
