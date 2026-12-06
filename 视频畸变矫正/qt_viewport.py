"""Qt image viewport: zoom / pan, multi-region 4-point quad editor, export-region handles and magnifier."""

from __future__ import annotations

import math
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

import cv2
import numpy as np

from rectifier_core import validate_quad

POINT_COLORS = ["#ff4d4f", "#52c41a", "#1890ff", "#faad14"]
EXPORT_COLOR = "#ffd700"


class ImageViewport(QWidget):
    """Zoomable, pannable image canvas.

    interactive_points=True  -> source canvas: place / drag the 4 anchors of the active region and the
                                corners of the (optional) export quad.
    interactive_points=False -> read-only preview canvas (left drag pans).
    """

    pointsChanged = Signal(list)
    exportCornerChanged = Signal(int, float, float)  # corner idx, image x, image y
    interactionStarted = Signal()
    interactionFinished = Signal()
    selectedPointChanged = Signal(int)  # -1 when none
    stabRoisChanged = Signal(list)

    def __init__(self, parent=None, interactive_points: bool = False, empty_hint: str = ""):
        super().__init__(parent)
        self.interactive_points = interactive_points
        self.empty_hint = empty_hint
        self.setMouseTracking(True)
        self.setMinimumSize(320, 240)

        self.frame_rgb: Optional[np.ndarray] = None
        self._qimg: Optional[QImage] = None

        # Source-canvas overlay state
        self.all_regions: list[dict] = []  # [{"name","points","color","enabled"}]
        self.active_region_idx: int = 0
        self.points: list[list[float]] = []
        self.export_quad: Optional[list[list[float]]] = None  # TL, TR, BR, BL in source pixels
        self.selected_pt_idx: Optional[int] = None

        # Stabilization static background ROIs ([x0, y0, x1, y1] in source pixels)
        self.stab_rois: list[list[float]] = []
        self.show_stab_rois: bool = False
        self.drawing_stab_roi: bool = False
        self._drag_stab_roi_start: Optional[tuple[float, float]] = None
        self._drag_stab_roi_cur: Optional[tuple[float, float]] = None

        # Preview-canvas overlay state
        self.preview_inner_quad: Optional[np.ndarray] = None
        self.seam_lines: list[tuple[str, float]] = []
        self.region_boxes: list[tuple[str, int, int, int, int, str]] = []

        # Preview physical measurement ruler
        self.ruler_enabled: bool = False
        self.ruler_points: Optional[tuple[tuple[float, float], tuple[float, float]]] = None
        self._dragging_ruler: bool = False
        self._ruler_start_canvas: Optional[tuple[float, float]] = None
        self.ruler_unit_per_pixel: Optional[float] = None
        self.ruler_unit: Optional[str] = None

        self.show_grid = True
        self.show_magnifier = interactive_points

        self.scale = 1.0
        self.offset_x = 0.0
        self.offset_y = 0.0
        self._fit_pending = True

        self._pan_last: Optional[tuple[float, float]] = None
        self._drag_pt_idx: Optional[int] = None
        self._drag_export_idx: Optional[int] = None
        self._active_interaction: bool = False
        self._hover_img_xy: Optional[tuple[float, float]] = None
        self._hover_canvas_xy: Optional[tuple[float, float]] = None

    # ---------- state setters ----------

    def set_image_bgr(
        self,
        frame_bgr: np.ndarray,
        reset_view: bool = False,
        reset_if_size_changed: bool = False,
    ) -> None:
        old_size = self.frame_rgb.shape[:2] if self.frame_rgb is not None else None
        code = cv2.COLOR_GRAY2RGB if frame_bgr.ndim == 2 else cv2.COLOR_BGR2RGB
        self.frame_rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, code))
        h, w = self.frame_rgb.shape[:2]
        self._qimg = QImage(self.frame_rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        if reset_view or (reset_if_size_changed and old_size != (h, w)):
            self.fit_to_view()
        else:
            self.update()

    def redraw(self) -> None:
        self.update()

    def set_regions_state(self, regions_data: list[dict], active_idx: int) -> None:
        self.all_regions = regions_data
        self.active_region_idx = max(0, min(active_idx, max(0, len(regions_data) - 1)))
        if regions_data:
            self.points = [[float(p[0]), float(p[1])] for p in regions_data[self.active_region_idx]["points"]]
        else:
            self.points = []
        if self.selected_pt_idx is not None and not (0 <= self.selected_pt_idx < len(self.points)):
            self.selected_pt_idx = None
            self.selectedPointChanged.emit(-1)
        self.update()

    def set_points(self, points: list[list[float]]) -> None:
        self.points = [[float(p[0]), float(p[1])] for p in points]
        if 0 <= self.active_region_idx < len(self.all_regions):
            self.all_regions[self.active_region_idx]["points"] = self.points
        if self.selected_pt_idx is not None and not (0 <= self.selected_pt_idx < len(self.points)):
            self.selected_pt_idx = None
            self.selectedPointChanged.emit(-1)
        self.update()

    def clear_selected_point(self) -> None:
        if self.selected_pt_idx is not None:
            self.selected_pt_idx = None
            self.selectedPointChanged.emit(-1)
            self.update()

    def nudge_selected_point(self, dx: float, dy: float) -> bool:
        if not self.interactive_points or self.selected_pt_idx is None:
            return False
        if not (0 <= self.selected_pt_idx < len(self.points)):
            return False
        px, py = self.points[self.selected_pt_idx]
        nx, ny = self._clamp_img_xy(px + dx, py + dy)
        nx, ny = round(nx, 2), round(ny, 2)
        self.points[self.selected_pt_idx] = [nx, ny]
        self._sync_active_points()
        self._hover_img_xy = (nx, ny)
        self._hover_canvas_xy = self.img_to_canvas(nx, ny)
        self.pointsChanged.emit(self.points)
        self.update()
        return True

    def set_ruler_enabled(self, enabled: bool) -> None:
        self.ruler_enabled = bool(enabled)
        if not self.ruler_enabled:
            self._dragging_ruler = False
            self.unsetCursor()
        self.update()

    def set_ruler_scale(self, unit_per_pixel: Optional[float], unit: Optional[str]) -> None:
        self.ruler_unit_per_pixel = unit_per_pixel
        self.ruler_unit = unit
        self.update()

    def clear_ruler(self) -> None:
        self.ruler_points = None
        self._dragging_ruler = False
        self.update()

    def set_stab_rois(self, rois: list[list[float]], show: bool = True) -> None:
        self.stab_rois = [[float(v) for v in r] for r in rois if len(r) == 4]
        self.show_stab_rois = bool(show)
        self.update()

    def set_drawing_stab_roi(self, enabled: bool) -> None:
        self.drawing_stab_roi = bool(enabled)
        if not self.drawing_stab_roi:
            self._drag_stab_roi_start = None
            self._drag_stab_roi_cur = None
        self.update()

    # ---------- view transform ----------

    def fit_to_view(self) -> None:
        if self.frame_rgb is None:
            return
        cw, ch = self.width(), self.height()
        if not self.isVisible() or cw < 20 or ch < 20:
            self._fit_pending = True
            return
        self._fit_pending = False
        ih, iw = self.frame_rgb.shape[:2]
        pad = 24
        self.scale = max(0.05, min(min((cw - pad) / iw, (ch - pad) / ih), 8.0))
        self.offset_x = (cw - iw * self.scale) / 2.0
        self.offset_y = (ch - ih * self.scale) / 2.0
        self.update()

    def img_to_canvas(self, x: float, y: float) -> tuple[float, float]:
        return self.offset_x + x * self.scale, self.offset_y + y * self.scale

    def canvas_to_img(self, cx: float, cy: float) -> tuple[float, float]:
        return (cx - self.offset_x) / self.scale, (cy - self.offset_y) / self.scale

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fit_pending and self.frame_rgb is not None:
            self.fit_to_view()

    def showEvent(self, event):
        super().showEvent(event)
        if self._fit_pending and self.frame_rgb is not None:
            self.fit_to_view()

    # ---------- hit testing ----------

    def _dist_canvas(self, ix: float, iy: float, cx: float, cy: float) -> float:
        sx, sy = self.img_to_canvas(ix, iy)
        return ((sx - cx) ** 2 + (sy - cy) ** 2) ** 0.5

    def _find_hit_point(self, cx: float, cy: float, radius: float = 13.0) -> Optional[int]:
        best_idx, best_d = None, radius
        for idx, (px, py) in enumerate(self.points):
            d = self._dist_canvas(px, py, cx, cy)
            if d <= best_d:
                best_d, best_idx = d, idx
        return best_idx

    def _find_hit_export_corner(self, cx: float, cy: float, radius: float = 13.0) -> tuple[Optional[int], float]:
        if not self.export_quad:
            return None, radius + 1.0
        best_idx, best_d = None, radius
        for idx, (px, py) in enumerate(self.export_quad):
            d = self._dist_canvas(px, py, cx, cy)
            if d <= best_d:
                best_d, best_idx = d, idx
        return best_idx, best_d

    def _pick_handle(self, cx: float, cy: float) -> tuple[str, Optional[int]]:
        """Nearest draggable handle: ("anchor"|"export"|"", idx). Anchors win ties."""
        a_idx = self._find_hit_point(cx, cy)
        e_idx, e_d = self._find_hit_export_corner(cx, cy)
        if a_idx is not None:
            a_d = self._dist_canvas(self.points[a_idx][0], self.points[a_idx][1], cx, cy)
            if e_idx is not None and e_d < a_d - 0.5:
                return "export", e_idx
            return "anchor", a_idx
        if e_idx is not None:
            return "export", e_idx
        return "", None

    def _snap_to_other_region_point(self, cx, cy, ix, iy, radius: float = 8.0) -> tuple[float, float]:
        best_xy, best_d = (ix, iy), radius
        for r_idx, reg in enumerate(self.all_regions):
            if r_idx == self.active_region_idx or not reg.get("enabled", True):
                continue
            for px, py in reg.get("points", []):
                d = self._dist_canvas(px, py, cx, cy)
                if d <= best_d:
                    best_d, best_xy = d, (float(px), float(py))
        return best_xy

    def _clamp_img_xy(self, x: float, y: float) -> tuple[float, float]:
        if self.frame_rgb is None:
            return x, y
        ih, iw = self.frame_rgb.shape[:2]
        return max(0.0, min(float(iw - 1), x)), max(0.0, min(float(ih - 1), y))

    def _sync_active_points(self) -> None:
        if 0 <= self.active_region_idx < len(self.all_regions):
            self.all_regions[self.active_region_idx]["points"] = self.points

    # ---------- mouse ----------

    def mousePressEvent(self, e):
        x, y = e.position().x(), e.position().y()
        btn = e.button()
        pan_btn = btn in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton)
        if pan_btn:
            self._pan_last = (x, y)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if btn == Qt.MouseButton.LeftButton and not self.interactive_points:
            if self.ruler_enabled and self.frame_rgb is not None:
                ix, iy = self._clamp_img_xy(*self.canvas_to_img(x, y))
                self._dragging_ruler = True
                self._ruler_start_canvas = (x, y)
                self.ruler_points = ((ix, iy), (ix, iy))
                self.update()
                return
            self._pan_last = (x, y)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if btn != Qt.MouseButton.LeftButton or self.frame_rgb is None:
            return

        if self.drawing_stab_roi:
            ix, iy = self._clamp_img_xy(*self.canvas_to_img(x, y))
            self._drag_stab_roi_start = (ix, iy)
            self._drag_stab_roi_cur = (ix, iy)
            self.update()
            return

        kind, hit = self._pick_handle(x, y)
        if kind == "export":
            self.interactionStarted.emit()
            self._active_interaction = True
            self._drag_export_idx = hit
            return
        if kind == "anchor" and hit is not None:
            self.interactionStarted.emit()
            self._active_interaction = True
            self._drag_pt_idx = hit
            self.selected_pt_idx = hit
            self.selectedPointChanged.emit(hit)
            self._hover_img_xy = (self.points[hit][0], self.points[hit][1])
            self._hover_canvas_xy = (x, y)
            self.update()
            return
        if len(self.points) < 4:
            ix, iy = self.canvas_to_img(x, y)
            ih, iw = self.frame_rgb.shape[:2]
            if 0 <= ix <= iw and 0 <= iy <= ih:
                self.interactionStarted.emit()
                self._active_interaction = True
                ix, iy = self._snap_to_other_region_point(x, y, ix, iy)
                ix, iy = self._clamp_img_xy(ix, iy)
                self.points.append([round(ix, 2), round(iy, 2)])
                self._sync_active_points()
                idx = len(self.points) - 1
                self._drag_pt_idx = idx
                self.selected_pt_idx = idx
                self.selectedPointChanged.emit(idx)
                self._hover_img_xy = (ix, iy)
                self._hover_canvas_xy = (x, y)
                self.pointsChanged.emit(self.points)
                self.update()
                return
        if self.selected_pt_idx is not None:
            self.selected_pt_idx = None
            self.selectedPointChanged.emit(-1)
            self.update()

    def mouseMoveEvent(self, e):
        x, y = e.position().x(), e.position().y()
        self._hover_canvas_xy = (x, y)
        if self._pan_last is not None:
            self.offset_x += x - self._pan_last[0]
            self.offset_y += y - self._pan_last[1]
            self._pan_last = (x, y)
            self.update()
            return
        if self.frame_rgb is None:
            return
        if not self.interactive_points:
            if self._dragging_ruler and self.ruler_points is not None:
                ix, iy = self._clamp_img_xy(*self.canvas_to_img(x, y))
                self.ruler_points = (self.ruler_points[0], (ix, iy))
                self.update()
                return
            if self.ruler_enabled:
                ix, iy = self.canvas_to_img(x, y)
                ih, iw = self.frame_rgb.shape[:2]
                if 0 <= ix < iw and 0 <= iy < ih:
                    self.setCursor(Qt.CursorShape.CrossCursor)
                else:
                    self.unsetCursor()
            return

        if self._drag_stab_roi_start is not None:
            ix, iy = self._clamp_img_xy(*self.canvas_to_img(x, y))
            self._drag_stab_roi_cur = (ix, iy)
            self._hover_img_xy = (ix, iy)
            self.update()
            return

        if self._drag_export_idx is not None:
            ix, iy = self.canvas_to_img(x, y)
            self.exportCornerChanged.emit(self._drag_export_idx, ix, iy)
            self.update()
            return
        if self._drag_pt_idx is not None:
            ix, iy = self.canvas_to_img(x, y)
            if not (e.modifiers() & Qt.KeyboardModifier.ShiftModifier):  # Shift bypasses magnetic snap
                ix, iy = self._snap_to_other_region_point(x, y, ix, iy)
            ix, iy = self._clamp_img_xy(ix, iy)
            self.points[self._drag_pt_idx] = [round(ix, 2), round(iy, 2)]
            self._sync_active_points()
            self._hover_img_xy = (ix, iy)
            self.pointsChanged.emit(self.points)
            self.update()
            return

        # hover
        ix, iy = self.canvas_to_img(x, y)
        ih, iw = self.frame_rgb.shape[:2]
        kind, _ = self._pick_handle(x, y)
        inside = 0 <= ix < iw and 0 <= iy < ih
        self._hover_img_xy = (ix, iy) if inside else None
        if self.drawing_stab_roi and inside:
            self.setCursor(Qt.CursorShape.CrossCursor)
        elif kind:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        elif inside:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.unsetCursor()
        if self.show_magnifier:
            self.update()

    def mouseReleaseEvent(self, e):
        if self._drag_stab_roi_start is not None and self._drag_stab_roi_cur is not None:
            x0, y0 = self._drag_stab_roi_start
            x1, y1 = self._drag_stab_roi_cur
            rx0, rx1 = round(min(x0, x1), 1), round(max(x0, x1), 1)
            ry0, ry1 = round(min(y0, y1), 1), round(max(y0, y1), 1)
            self._drag_stab_roi_start = None
            self._drag_stab_roi_cur = None
            if (rx1 - rx0) >= 8.0 and (ry1 - ry0) >= 8.0:
                self.stab_rois.append([rx0, ry0, rx1, ry1])
                self.stabRoisChanged.emit([list(r) for r in self.stab_rois])
            self.update()
        if self._dragging_ruler:
            if self._ruler_start_canvas is not None:
                dx = e.position().x() - self._ruler_start_canvas[0]
                dy = e.position().y() - self._ruler_start_canvas[1]
                if (dx * dx + dy * dy) ** 0.5 < 2.0:
                    self.ruler_points = None
            self._dragging_ruler = False
            self._ruler_start_canvas = None
            self.update()
        self._pan_last = None
        self._drag_pt_idx = None
        self._drag_export_idx = None
        if self._active_interaction:
            self._active_interaction = False
            self.interactionFinished.emit()
        if not self.interactive_points and self.ruler_enabled:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.unsetCursor()

    def leaveEvent(self, e):
        self._hover_img_xy = None
        self._hover_canvas_xy = None
        self.update()

    def wheelEvent(self, e):
        if self.frame_rgb is None:
            return
        dy = e.angleDelta().y()
        if dy == 0:
            return
        factor = 1.15 if dy > 0 else 1.0 / 1.15
        new_scale = max(0.05, min(self.scale * factor, 25.0))
        x, y = e.position().x(), e.position().y()
        ix, iy = self.canvas_to_img(x, y)
        self.scale = new_scale
        self.offset_x = x - ix * self.scale
        self.offset_y = y - iy * self.scale
        self.update()

    # ---------- drawing helpers ----------

    @staticmethod
    def _pen(color: str, width: float = 1.0, dash: Optional[tuple[float, float]] = None) -> QPen:
        pen = QPen(QColor(color))
        pen.setWidthF(width)
        if dash:
            w = max(width, 0.5)
            pen.setDashPattern([dash[0] / w, dash[1] / w])
        return pen

    def _line(self, p: QPainter, a, b, color: str, width: float = 1.0, dash=None) -> None:
        p.setPen(self._pen(color, width, dash))
        p.drawLine(QPointF(a[0], a[1]), QPointF(b[0], b[1]))

    def _label(self, p: QPainter, text: str, x: float, y: float, color: str, anchor: str = "w", size: int = 10) -> None:
        font = QFont(self.font())
        font.setPointSize(size)
        font.setBold(True)
        p.setFont(font)
        fm = QFontMetrics(font)
        bx = x if anchor == "w" else x - fm.horizontalAdvance(text) / 2.0
        by = y + (fm.ascent() - fm.descent()) / 2.0
        for dx, dy, col in ((1, 1, "#000000"), (0, 0, color)):
            p.setPen(QColor(col))
            p.drawText(QPointF(bx + dx, by + dy), text)

    # ---------- painting ----------

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#1e1e1e"))
        if self._qimg is None:
            msg = self.empty_hint or (
                "点击右侧「打开视频文件」加载斜槽视频\n\n"
                "操作提示：\n"
                "• 左键点击：为当前选中区域依次放置 4 个锚点（左上→右上→右下→左下），可拖动微调\n"
                "• 滚轮缩放  |  右键拖动平移  |  多区域支持自动吸附相邻转折线端点（按住 Shift 取消吸附）"
                if self.interactive_points
                else "点击「刷新矫正预览」查看透视矫正效果"
            )
            font = QFont(self.font())
            font.setPointSize(11)
            p.setFont(font)
            p.setPen(QColor("#bbbbbb"))
            p.drawText(self.rect().adjusted(20, 20, -20, -20), int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap), msg)
            p.end()
            return

        p.save()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.scale < 4.0)
        p.translate(self.offset_x, self.offset_y)
        p.scale(self.scale, self.scale)
        p.drawImage(0, 0, self._qimg)
        p.restore()

        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self.interactive_points:
            self._draw_all_regions_overlay(p)
            self._draw_export_overlay(p)
            if self.show_stab_rois or self.drawing_stab_roi:
                self._draw_stab_rois_overlay(p)
            if self.show_magnifier and self._hover_img_xy is not None:
                self._draw_magnifier(p)
        else:
            self._draw_preview_overlay(p)
        p.end()

    def _draw_stab_rois_overlay(self, p: QPainter) -> None:
        boxes = list(self.stab_rois)
        if self._drag_stab_roi_start is not None and self._drag_stab_roi_cur is not None:
            x0, y0 = self._drag_stab_roi_start
            x1, y1 = self._drag_stab_roi_cur
            boxes.append([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)])
        for idx, (x0, y0, x1, y1) in enumerate(boxes):
            cx0, cy0 = self.img_to_canvas(x0, y0)
            cx1, cy1 = self.img_to_canvas(x1, y1)
            p.setPen(self._pen("#26c6da", 2, (6, 4)))
            p.setBrush(QColor(38, 198, 218, 45))
            p.drawRect(QRectF(cx0, cy0, cx1 - cx0, cy1 - cy0))
            is_temp = self._drag_stab_roi_start is not None and idx == len(boxes) - 1
            lbl = "框选中..." if is_temp else f"稳像静止区 {idx + 1}"
            self._label(p, lbl, cx0 + 6, cy0 + 12, "#80deea", "w", 9)

    def _draw_all_regions_overlay(self, p: QPainter) -> None:
        # 1. inactive regions (dashed outline + label)
        for r_idx, reg in enumerate(self.all_regions):
            if r_idx == self.active_region_idx or not reg.get("enabled", True):
                continue
            pts = reg.get("points", [])
            if not pts:
                continue
            color = reg.get("color", "#aaaaaa")
            c_pts = [self.img_to_canvas(q[0], q[1]) for q in pts]
            n = len(c_pts)
            for i in range(n - 1):
                self._line(p, c_pts[i], c_pts[i + 1], color, 2, (6, 4))
            if n == 4:
                self._line(p, c_pts[3], c_pts[0], color, 2, (6, 4))
            for sx, sy in c_pts:
                p.setPen(self._pen("#ffffff", 1))
                p.setBrush(QColor(color))
                p.drawEllipse(QPointF(sx, sy), 4, 4)
            cx = sum(q[0] for q in c_pts) / n
            cy = sum(q[1] for q in c_pts) / n
            self._label(p, reg.get("name", f"区域{r_idx + 1}"), cx, cy, color, "c")

        # 2. active region
        n = len(self.points)
        if n == 0:
            return
        has_active = 0 <= self.active_region_idx < len(self.all_regions)
        active_color = self.all_regions[self.active_region_idx].get("color", "#00ff88") if has_active else "#00ff88"
        active_name = self.all_regions[self.active_region_idx].get("name", "") if has_active else ""

        if n == 4 and self.show_grid:
            ok, _ = validate_quad(self.points)
            if ok:
                unit_sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
                quad = np.array(self.points, dtype=np.float32)
                h_inv = cv2.getPerspectiveTransform(unit_sq, quad)
                steps = 6
                for i in range(1, steps):
                    t = i / steps
                    seg = np.array([[[0.0, t]], [[1.0, t]], [[t, 0.0]], [[t, 1.0]]], dtype=np.float32)
                    q = cv2.perspectiveTransform(seg, h_inv).reshape(-1, 2)
                    a, b, c, d = (self.img_to_canvas(v[0], v[1]) for v in q)
                    self._line(p, a, b, "#00e5ff", 1, (4, 4))
                    self._line(p, c, d, "#00e5ff", 1, (4, 4))

        canvas_pts = [self.img_to_canvas(q[0], q[1]) for q in self.points]
        for i in range(n - 1):
            self._line(p, canvas_pts[i], canvas_pts[i + 1], active_color, 2)
        if n == 4:
            self._line(p, canvas_pts[3], canvas_pts[0], active_color, 2)
            if active_name and len(self.all_regions) > 1:
                cx = sum(q[0] for q in canvas_pts) / 4.0
                cy = sum(q[1] for q in canvas_pts) / 4.0
                self._label(p, f"★ {active_name}", cx, cy, active_color, "c")

        for idx, (sx, sy) in enumerate(canvas_pts):
            color = POINT_COLORS[idx % len(POINT_COLORS)]
            if idx == self.selected_pt_idx:
                p.setPen(self._pen("#ffffff", 2, (4, 3)))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(sx, sy), 11, 11)
            p.setPen(self._pen("#ffffff", 2))
            p.setBrush(QColor(color))
            p.drawEllipse(QPointF(sx, sy), 7, 7)
            for a, b in (((sx - 12, sy), (sx - 4, sy)), ((sx + 4, sy), (sx + 12, sy)),
                         ((sx, sy - 12), (sx, sy - 4)), ((sx, sy + 4), (sx, sy + 12))):
                self._line(p, a, b, "#ffffff", 1)
            tag = f"R{self.active_region_idx + 1}-P{idx + 1}" if len(self.all_regions) > 1 else f"P{idx + 1}"
            self._label(p, tag, sx + 12, sy - 13, color, "w")

    def _draw_export_overlay(self, p: QPainter) -> None:
        """Independent export-region quad with draggable corner handles."""
        if not self.export_quad or len(self.export_quad) != 4:
            return
        c_pts = [self.img_to_canvas(q[0], q[1]) for q in self.export_quad]
        p.setPen(self._pen(EXPORT_COLOR, 3, (10, 5)))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in c_pts]))
        for sx, sy in c_pts:
            p.setPen(self._pen("#000000", 1))
            p.setBrush(QColor(EXPORT_COLOR))
            p.drawRect(QRectF(sx - 6, sy - 6, 12, 12))
        lx, ly = c_pts[0]
        self._label(p, "导出区域 (拖动方块调整)", lx + 10, ly - 14, EXPORT_COLOR, "w")

    def _draw_preview_overlay(self, p: QPainter) -> None:
        ih, iw = self.frame_rgb.shape[:2]
        if self.show_grid:
            for i in range(1, 8):
                x, y = iw * i / 8, ih * i / 8
                self._line(p, self.img_to_canvas(x, 0), self.img_to_canvas(x, ih), "#00e5ff", 1, (3, 5))
                self._line(p, self.img_to_canvas(0, y), self.img_to_canvas(iw, y), "#00e5ff", 1, (3, 5))

        if self.preview_inner_quad is not None:
            pts = [self.img_to_canvas(q[0], q[1]) for q in self.preview_inner_quad]
            for i in range(4):
                self._line(p, pts[i], pts[(i + 1) % 4], "#52c41a", 2, (6, 4))

        for name, rx, ry, rw, rh, color in self.region_boxes:
            x0, y0 = self.img_to_canvas(rx, ry)
            x1, y1 = self.img_to_canvas(rx + rw, ry + rh)
            p.setPen(self._pen(color, 2, (5, 4)))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(x0, y0, x1 - x0, y1 - y0))
            self._label(p, name, x0 + 7, y0 + 13, color, "w")

        for orient, coord in self.seam_lines:
            if orient == "vertical":
                a, b = self.img_to_canvas(coord, 0), self.img_to_canvas(coord, ih)
                self._line(p, a, b, "#ff4d4f", 2, (8, 4))
                self._label(p, f"转折拼接线 x={int(coord)}", a[0] + 6, a[1] + 28, "#ff4d4f", "w", 9)
            else:
                a, b = self.img_to_canvas(0, coord), self.img_to_canvas(iw, coord)
                self._line(p, a, b, "#ff4d4f", 2, (8, 4))
                self._label(p, f"转折拼接线 y={int(coord)}", a[0] + 10, a[1] - 10, "#ff4d4f", "w", 9)

        if self.ruler_points is not None:
            (x0, y0), (x1, y1) = self.ruler_points
            ca = self.img_to_canvas(x0, y0)
            cb = self.img_to_canvas(x1, y1)
            self._line(p, ca, cb, "#000000", 4)
            self._line(p, ca, cb, "#ffeb3b", 2)
            for cx, cy in (ca, cb):
                p.setPen(self._pen("#000000", 1.5))
                p.setBrush(QColor("#ffeb3b"))
                p.drawEllipse(QPointF(cx, cy), 4.5, 4.5)
            dx_px = x1 - x0
            dy_px = y1 - y0
            dist_px = math.hypot(dx_px, dy_px)
            angle_deg = math.degrees(math.atan2(-dy_px, dx_px))
            lines = [f"L = {dist_px:.1f} px  (θ = {angle_deg:.1f}°)"]
            if self.ruler_unit_per_pixel is not None and self.ruler_unit:
                upp = self.ruler_unit_per_pixel
                u = self.ruler_unit
                lines.append(f"{dist_px * upp:.2f} {u}  (ΔX={abs(dx_px) * upp:.1f}, ΔY={abs(dy_px) * upp:.1f} {u})")
            font = QFont("Consolas", 9)
            font.setBold(True)
            p.setFont(font)
            fm = QFontMetrics(font)
            bw = max(fm.horizontalAdvance(t) for t in lines) + 14
            bh = fm.height() * len(lines) + 10
            mx, my = (ca[0] + cb[0]) / 2.0 + 10, (ca[1] + cb[1]) / 2.0 - bh - 6
            mx = max(6.0, min(mx, max(6.0, self.width() - bw - 6)))
            my = max(6.0, min(my, max(6.0, self.height() - bh - 6)))
            box = QRectF(mx, my, bw, bh)
            p.setPen(self._pen("#ffeb3b", 1))
            p.setBrush(QColor(18, 18, 18, 210))
            p.drawRoundedRect(box, 5, 5)
            p.setPen(QColor("#fff59d"))
            for i, txt in enumerate(lines):
                p.drawText(QPointF(mx + 7, my + 5 + fm.ascent() + i * fm.height()), txt)

    def _draw_magnifier(self, p: QPainter) -> None:
        if self.frame_rgb is None or self._hover_img_xy is None:
            return
        cw = self.width()
        if cw < 220:
            return
        ix, iy = self._hover_img_xy
        ih, iw = self.frame_rgb.shape[:2]
        half, size = 16, 165
        cx_i, cy_i = int(round(ix)), int(round(iy))

        patch = np.zeros((2 * half + 1, 2 * half + 1, 3), dtype=np.uint8)
        sx0, sy0 = max(0, cx_i - half), max(0, cy_i - half)
        sx1, sy1 = min(iw, cx_i + half + 1), min(ih, cy_i + half + 1)
        dx0, dy0 = sx0 - (cx_i - half), sy0 - (cy_i - half)
        if sx1 > sx0 and sy1 > sy0:
            patch[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = self.frame_rgb[sy0:sy1, sx0:sx1]
        patch = np.ascontiguousarray(patch)
        qpatch = QImage(patch.data, patch.shape[1], patch.shape[0], 3 * patch.shape[1], QImage.Format.Format_RGB888).copy()

        lx, ly = cw - size - 14, 14
        if self._hover_canvas_xy is not None:
            hcx, hcy = self._hover_canvas_xy
            if hcx > cw - size - 40 and hcy < size + 54:
                lx, ly = 14, 14
        p.save()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        p.drawImage(QRectF(lx, ly, size, size), qpatch)
        p.restore()
        cell = size / float(2 * half + 1)
        frac_x = ix - cx_i
        frac_y = iy - cy_i
        cross_x = lx + (half + 0.5 + frac_x) * cell
        cross_y = ly + (half + 0.5 + frac_y) * cell
        self._line(p, (cross_x, ly), (cross_x, ly + size), "#ff5050", 1)
        self._line(p, (lx, cross_y), (lx + size, cross_y), "#ff5050", 1)
        p.setPen(self._pen("#ffffff", 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(QRectF(lx, ly, size, size))
        p.setPen(self._pen("#ffffff", 1))
        p.setBrush(QColor("#111111"))
        p.drawRect(QRectF(lx, ly + size, size, 24))
        font = QFont("Consolas", 9)
        font.setBold(True)
        p.setFont(font)
        p.setPen(QColor("#00ff88"))
        p.drawText(QRectF(lx, ly + size, size, 24), int(Qt.AlignmentFlag.AlignCenter), f"X: {ix:.2f}   Y: {iy:.2f}")
