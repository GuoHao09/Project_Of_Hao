"""Interactive GUI tool for single & multi-plane GoPro Linear chute video rectification (PIVlab ready)."""

from __future__ import annotations

import ctypes
import json
import os
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Optional

# Make sure sibling modules import regardless of the working directory, then verify third-party packages
# (offers to pip-install anything missing) BEFORE importing cv2 / numpy / PIL.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dependency_check import ensure_dependencies  # noqa: E402

ensure_dependencies()

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

from rectifier_core import (
    IMAGE_FORMATS,
    INTERPOLATION_MODES,
    REGION_PALETTE,
    STITCH_ALIGNMENTS,
    STITCH_DIRECTIONS,
    VIDEO_CODECS,
    MultiPlaneConfig,
    PlaneRegionConfig,
    VideoInfo,
    compose_stitched_frame,
    compute_cover_rect_uv,
    compute_output_geometry,
    compute_stitched_layout,
    estimate_export_sizes_gb,
    estimate_native_density,
    export_multi_plane,
    export_rect_corners_in_source,
    order_points_clockwise,
    probe_video,
    read_video_frame,
    rectify_frame,
    resolve_export_rect_uv,
    source_to_uv,
    validate_quad,
)


POINT_LABELS = ["1: 左上 (TL)", "2: 右上 (TR)", "3: 右下 (BR)", "4: 左下 (BL)"]
POINT_COLORS = ["#ff4d4f", "#52c41a", "#1890ff", "#faad14"]
EXPORT_COLOR = "#ffd700"


def _enable_windows_dpi_awareness() -> None:
    if os.name == "nt":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


class ScrollableFrame(ttk.Frame):
    """Vertical scrollable container for the right-side control panel."""

    def __init__(self, parent, width: int = 420, **kwargs):
        super().__init__(parent, **kwargs)
        self.canvas = tk.Canvas(self, width=width, highlightthickness=0, borderwidth=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)

        self.inner.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )
        self._win_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        self.canvas.bind(
            "<Configure>",
            lambda e: self.canvas.itemconfigure(self._win_id, width=e.width),
        )
        self.bind("<Enter>", self._bind_mousewheel)
        self.bind("<Leave>", self._unbind_mousewheel)

    def _bind_mousewheel(self, _event=None):
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

    def _unbind_mousewheel(self, _event=None):
        self.canvas.unbind_all("<MouseWheel>")

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")


class ImageViewport(tk.Canvas):
    """Zoomable, pannable image canvas with multi-region 4-point quad editor and magnifier."""

    def __init__(
        self,
        parent,
        interactive_points: bool = False,
        on_points_changed=None,
        on_export_corner_changed=None,
        empty_hint: str = "",
        **kwargs,
    ):
        super().__init__(parent, bg="#1e1e1e", highlightthickness=0, **kwargs)
        self.interactive_points = interactive_points
        self.on_points_changed = on_points_changed
        self.on_export_corner_changed = on_export_corner_changed
        self.empty_hint = empty_hint

        # Export-region quad (TL, TR, BR, BL in source pixels); None when not in custom export mode
        self.export_quad: Optional[list[list[float]]] = None
        self._drag_export_idx: Optional[int] = None

        self.frame_rgb: Optional[np.ndarray] = None
        # Multi-region overlay state for source canvas
        self.all_regions: list[dict] = []  # [{"name": str, "points": [[x,y],...], "color": str, "enabled": bool}]
        self.active_region_idx: int = 0
        self.points: list[list[float]] = []

        self.show_grid: bool = True
        self.show_magnifier: bool = interactive_points

        # Preview overlay metadata
        self.preview_inner_quad: Optional[np.ndarray] = None
        self.seam_lines: list[tuple[str, float]] = []  # [("vertical"|"horizontal", coord_px)]
        self.region_boxes: list[tuple[str, int, int, int, int, str]] = []  # (name, x, y, w, h, color)

        self.scale: float = 1.0
        self.offset_x: float = 0.0
        self.offset_y: float = 0.0
        self._fit_pending: bool = True

        self._tk_img: Optional[ImageTk.PhotoImage] = None
        self._tk_loupe: Optional[ImageTk.PhotoImage] = None
        self._pan_start: Optional[tuple[float, float]] = None
        self._drag_pt_idx: Optional[int] = None
        self._hover_img_xy: Optional[tuple[float, float]] = None

        self.bind("<Configure>", self._on_resize)
        self.bind("<MouseWheel>", self._on_wheel)
        self.bind("<ButtonPress-2>", self._on_pan_start)
        self.bind("<B2-Motion>", self._on_pan_move)
        self.bind("<ButtonRelease-2>", self._on_pan_end)
        self.bind("<ButtonPress-3>", self._on_pan_start)
        self.bind("<B3-Motion>", self._on_pan_move)
        self.bind("<ButtonRelease-3>", self._on_pan_end)

        if self.interactive_points:
            self.bind("<ButtonPress-1>", self._on_left_down)
            self.bind("<B1-Motion>", self._on_left_drag)
            self.bind("<ButtonRelease-1>", self._on_left_up)
            self.bind("<Motion>", self._on_mouse_move)
            self.bind("<Leave>", self._on_mouse_leave)
        else:
            self.bind("<ButtonPress-1>", self._on_pan_start)
            self.bind("<B1-Motion>", self._on_pan_move)
            self.bind("<ButtonRelease-1>", self._on_pan_end)

    def set_image_bgr(self, frame_bgr: np.ndarray, reset_view: bool = False) -> None:
        if frame_bgr.ndim == 2:
            self.frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2RGB)
        else:
            self.frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if reset_view:
            self.fit_to_view()
        else:
            self.redraw()

    def set_regions_state(self, regions_data: list[dict], active_idx: int) -> None:
        self.all_regions = regions_data
        self.active_region_idx = max(0, min(active_idx, max(0, len(regions_data) - 1)))
        if regions_data:
            self.points = [[float(p[0]), float(p[1])] for p in regions_data[self.active_region_idx]["points"]]
        else:
            self.points = []
        self.redraw()

    def set_points(self, points: list[list[float]]) -> None:
        self.points = [[float(p[0]), float(p[1])] for p in points]
        if 0 <= self.active_region_idx < len(self.all_regions):
            self.all_regions[self.active_region_idx]["points"] = self.points
        self.redraw()

    def fit_to_view(self) -> None:
        if self.frame_rgb is None:
            return
        cw = self.winfo_width()
        ch = self.winfo_height()
        if cw < 20 or ch < 20:
            self._fit_pending = True
            return
        self._fit_pending = False
        ih, iw = self.frame_rgb.shape[:2]
        pad = 24
        self.scale = min((cw - pad) / iw, (ch - pad) / ih)
        self.scale = max(0.05, min(self.scale, 8.0))
        self.offset_x = (cw - iw * self.scale) / 2.0
        self.offset_y = (ch - ih * self.scale) / 2.0
        self.redraw()

    def img_to_canvas(self, x: float, y: float) -> tuple[float, float]:
        return self.offset_x + x * self.scale, self.offset_y + y * self.scale

    def canvas_to_img(self, cx: float, cy: float) -> tuple[float, float]:
        return (cx - self.offset_x) / self.scale, (cy - self.offset_y) / self.scale

    def _on_resize(self, _event):
        if self._fit_pending and self.frame_rgb is not None:
            self.fit_to_view()
        else:
            self.redraw()

    def _on_wheel(self, event):
        if self.frame_rgb is None:
            return
        factor = 1.15 if event.delta > 0 else 1.0 / 1.15
        new_scale = max(0.05, min(self.scale * factor, 25.0))
        ix, iy = self.canvas_to_img(event.x, event.y)
        self.scale = new_scale
        self.offset_x = event.x - ix * self.scale
        self.offset_y = event.y - iy * self.scale
        self.redraw()

    def _on_pan_start(self, event):
        self._pan_start = (event.x, event.y)
        self.configure(cursor="fleur")

    def _on_pan_move(self, event):
        if self._pan_start is None:
            return
        dx = event.x - self._pan_start[0]
        dy = event.y - self._pan_start[1]
        self._pan_start = (event.x, event.y)
        self.offset_x += dx
        self.offset_y += dy
        self.redraw()

    def _on_pan_end(self, _event):
        self._pan_start = None
        self.configure(cursor="")

    def _find_hit_point(self, cx: float, cy: float, radius: float = 13.0) -> Optional[int]:
        best_idx = None
        best_d = radius
        for idx, (px, py) in enumerate(self.points):
            sx, sy = self.img_to_canvas(px, py)
            d = ((sx - cx) ** 2 + (sy - cy) ** 2) ** 0.5
            if d <= best_d:
                best_d = d
                best_idx = idx
        return best_idx

    def _snap_to_other_region_point(self, cx: float, cy: float, ix: float, iy: float, radius: float = 8.0) -> tuple[float, float]:
        """Magnetically snap within a small screen radius to another region's anchor point (useful on shared crease)."""
        best_xy = (ix, iy)
        best_d = radius
        for r_idx, reg in enumerate(self.all_regions):
            if r_idx == self.active_region_idx or not reg.get("enabled", True):
                continue
            for px, py in reg.get("points", []):
                sx, sy = self.img_to_canvas(px, py)
                d = ((sx - cx) ** 2 + (sy - cy) ** 2) ** 0.5
                if d <= best_d:
                    best_d = d
                    best_xy = (float(px), float(py))
        return best_xy

    def _clamp_img_xy(self, x: float, y: float) -> tuple[float, float]:
        if self.frame_rgb is None:
            return x, y
        ih, iw = self.frame_rgb.shape[:2]
        return max(0.0, min(float(iw - 1), x)), max(0.0, min(float(ih - 1), y))

    def _find_hit_export_corner(self, cx: float, cy: float, radius: float = 13.0) -> tuple[Optional[int], float]:
        if not self.export_quad:
            return None, radius + 1.0
        best_idx = None
        best_d = radius
        for idx, (px, py) in enumerate(self.export_quad):
            sx, sy = self.img_to_canvas(px, py)
            d = ((sx - cx) ** 2 + (sy - cy) ** 2) ** 0.5
            if d <= best_d:
                best_d = d
                best_idx = idx
        return best_idx, best_d

    def _pick_handle(self, cx: float, cy: float) -> tuple[str, Optional[int]]:
        """Return ("anchor"|"export"|"", idx) for the nearest draggable handle (anchors win ties)."""
        a_idx = self._find_hit_point(cx, cy)
        e_idx, e_d = self._find_hit_export_corner(cx, cy)
        if a_idx is not None:
            sx, sy = self.img_to_canvas(*self.points[a_idx])
            a_d = ((sx - cx) ** 2 + (sy - cy) ** 2) ** 0.5
            if e_idx is not None and e_d < a_d - 0.5:
                return "export", e_idx
            return "anchor", a_idx
        if e_idx is not None:
            return "export", e_idx
        return "", None

    def _on_left_down(self, event):
        if self.frame_rgb is None:
            return
        kind, hit = self._pick_handle(event.x, event.y)
        if kind == "export":
            self._drag_export_idx = hit
            return
        if kind == "anchor" and hit is not None:
            self._drag_pt_idx = hit
            self._hover_img_xy = (self.points[hit][0], self.points[hit][1])
            self.redraw()
            return
        if len(self.points) < 4:
            ix, iy = self.canvas_to_img(event.x, event.y)
            ih, iw = self.frame_rgb.shape[:2]
            if 0 <= ix <= iw and 0 <= iy <= ih:
                ix, iy = self._snap_to_other_region_point(event.x, event.y, ix, iy)
                ix, iy = self._clamp_img_xy(ix, iy)
                self.points.append([round(ix, 2), round(iy, 2)])
                if 0 <= self.active_region_idx < len(self.all_regions):
                    self.all_regions[self.active_region_idx]["points"] = self.points
                self._drag_pt_idx = len(self.points) - 1
                self._hover_img_xy = (ix, iy)
                self._notify_points()
                self.redraw()

    def _on_left_drag(self, event):
        if self._drag_export_idx is not None and self.frame_rgb is not None:
            ix, iy = self.canvas_to_img(event.x, event.y)
            if self.on_export_corner_changed:
                self.on_export_corner_changed(self._drag_export_idx, ix, iy)
            self.redraw()
            return
        if self._drag_pt_idx is None or self.frame_rgb is None:
            return
        ix, iy = self.canvas_to_img(event.x, event.y)
        # Hold Shift to bypass magnetic snap
        if not (event.state & 0x0001):
            ix, iy = self._snap_to_other_region_point(event.x, event.y, ix, iy)
        ix, iy = self._clamp_img_xy(ix, iy)
        self.points[self._drag_pt_idx] = [round(ix, 2), round(iy, 2)]
        if 0 <= self.active_region_idx < len(self.all_regions):
            self.all_regions[self.active_region_idx]["points"] = self.points
        self._hover_img_xy = (ix, iy)
        self._notify_points()
        self.redraw()

    def _on_left_up(self, _event):
        self._drag_pt_idx = None
        self._drag_export_idx = None

    def _on_mouse_move(self, event):
        if self.frame_rgb is None:
            return
        ix, iy = self.canvas_to_img(event.x, event.y)
        ih, iw = self.frame_rgb.shape[:2]
        if 0 <= ix < iw and 0 <= iy < ih:
            self._hover_img_xy = (ix, iy)
            kind, _ = self._pick_handle(event.x, event.y)
            self.configure(cursor="hand2" if kind else "crosshair")
            if self.show_magnifier:
                self._draw_magnifier()
        else:
            self._hover_img_xy = None
            kind, _ = self._pick_handle(event.x, event.y)
            self.configure(cursor="hand2" if kind else "")
            self.delete("loupe")

    def _on_mouse_leave(self, _event):
        self._hover_img_xy = None
        self.delete("loupe")

    def _notify_points(self):
        if self.on_points_changed:
            self.on_points_changed(self.points)

    def redraw(self) -> None:
        self.delete("all")
        if self.frame_rgb is None:
            cw = max(self.winfo_width(), 400)
            ch = max(self.winfo_height(), 300)
            msg = self.empty_hint or (
                "点击右侧「打开视频文件」加载斜槽视频\n\n"
                "操作提示：\n"
                "• 左键点击：为当前选中区域依次放置 4 个锚点（左上→右上→右下→左下），可拖动微调\n"
                "• 滚轮缩放  |  右键拖动平移  |  多区域支持自动吸附相邻转折线端点（按住 Shift 取消吸附）"
                if self.interactive_points
                else "点击「刷新矫正预览」查看透视矫正效果"
            )
            self.create_text(
                cw / 2, ch / 2, text=msg, fill="#bbbbbb", font=("Microsoft YaHei UI", 11), justify="center"
            )
            return

        cw = max(1, self.winfo_width())
        ch = max(1, self.winfo_height())
        ih, iw = self.frame_rgb.shape[:2]

        vx0 = max(0, int(np.floor((0 - self.offset_x) / self.scale)))
        vy0 = max(0, int(np.floor((0 - self.offset_y) / self.scale)))
        vx1 = min(iw, int(np.ceil((cw - self.offset_x) / self.scale)))
        vy1 = min(ih, int(np.ceil((ch - self.offset_y) / self.scale)))

        if vx1 > vx0 and vy1 > vy0:
            crop = self.frame_rgb[vy0:vy1, vx0:vx1]
            disp_w = max(1, int(round((vx1 - vx0) * self.scale)))
            disp_h = max(1, int(round((vy1 - vy0) * self.scale)))
            pil_crop = Image.fromarray(crop)
            resample = Image.Resampling.NEAREST if self.scale >= 4.0 else Image.Resampling.BILINEAR
            pil_resized = pil_crop.resize((disp_w, disp_h), resample)
            self._tk_img = ImageTk.PhotoImage(pil_resized)
            draw_x, draw_y = self.img_to_canvas(vx0, vy0)
            self.create_image(draw_x, draw_y, image=self._tk_img, anchor="nw")

        if self.interactive_points:
            self._draw_all_regions_overlay()
            self._draw_export_overlay()
            if self.show_magnifier and self._hover_img_xy is not None:
                self._draw_magnifier()
        else:
            self._draw_preview_overlay()

    def _draw_export_overlay(self) -> None:
        """Draw the (independent) export region quad with draggable corner handles."""
        if not self.export_quad or len(self.export_quad) != 4:
            return
        c_pts = [self.img_to_canvas(p[0], p[1]) for p in self.export_quad]
        flat = [v for pt in c_pts for v in pt]
        self.create_polygon(*flat, outline=EXPORT_COLOR, fill="", width=3, dash=(10, 5))
        for sx, sy in c_pts:
            self.create_rectangle(sx - 6, sy - 6, sx + 6, sy + 6, outline="#000000", width=1, fill=EXPORT_COLOR)
        lx, ly = c_pts[0]
        for off, col in ((1, "#000000"), (0, EXPORT_COLOR)):
            self.create_text(
                lx + 10 + off, ly - 14 + off, text="导出区域 (拖动方块调整)", fill=col,
                font=("Microsoft YaHei UI", 10, "bold"), anchor="w",
            )

    def _draw_all_regions_overlay(self) -> None:
        # 1. Draw inactive regions first (subtle dashed outline + centroid label)
        for r_idx, reg in enumerate(self.all_regions):
            if r_idx == self.active_region_idx or not reg.get("enabled", True):
                continue
            pts = reg.get("points", [])
            if not pts:
                continue
            color = reg.get("color", "#aaaaaa")
            c_pts = [self.img_to_canvas(p[0], p[1]) for p in pts]
            n = len(c_pts)
            for i in range(n - 1):
                self.create_line(
                    c_pts[i][0], c_pts[i][1], c_pts[i + 1][0], c_pts[i + 1][1],
                    fill=color, width=2, dash=(6, 4),
                )
            if n == 4:
                self.create_line(
                    c_pts[3][0], c_pts[3][1], c_pts[0][0], c_pts[0][1],
                    fill=color, width=2, dash=(6, 4),
                )
            for sx, sy in c_pts:
                self.create_oval(sx - 4, sy - 4, sx + 4, sy + 4, outline="#ffffff", width=1, fill=color)
            cx = sum(p[0] for p in c_pts) / n
            cy = sum(p[1] for p in c_pts) / n
            label = reg.get("name", f"区域{r_idx + 1}")
            self.create_text(cx + 1, cy + 1, text=label, fill="#000000", font=("Microsoft YaHei UI", 10, "bold"))
            self.create_text(cx, cy, text=label, fill=color, font=("Microsoft YaHei UI", 10, "bold"))

        # 2. Draw active region on top (solid outline + perspective grid + interactive handles)
        n = len(self.points)
        if n == 0:
            return

        active_color = (
            self.all_regions[self.active_region_idx].get("color", "#00ff88")
            if 0 <= self.active_region_idx < len(self.all_regions)
            else "#00ff88"
        )
        active_name = (
            self.all_regions[self.active_region_idx].get("name", "")
            if 0 <= self.active_region_idx < len(self.all_regions)
            else ""
        )

        if n == 4 and self.show_grid:
            valid, _ = validate_quad(self.points)
            if valid:
                unit_sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
                quad = np.array(self.points, dtype=np.float32)
                H_inv = cv2.getPerspectiveTransform(unit_sq, quad)
                steps = 6
                for i in range(1, steps):
                    t = i / steps
                    p_a = cv2.perspectiveTransform(np.array([[[0.0, t]]], dtype=np.float32), H_inv)[0, 0]
                    p_b = cv2.perspectiveTransform(np.array([[[1.0, t]]], dtype=np.float32), H_inv)[0, 0]
                    ax, ay = self.img_to_canvas(p_a[0], p_a[1])
                    bx, by = self.img_to_canvas(p_b[0], p_b[1])
                    self.create_line(ax, ay, bx, by, fill="#00e5ff", width=1, dash=(4, 4))
                    p_c = cv2.perspectiveTransform(np.array([[[t, 0.0]]], dtype=np.float32), H_inv)[0, 0]
                    p_d = cv2.perspectiveTransform(np.array([[[t, 1.0]]], dtype=np.float32), H_inv)[0, 0]
                    cx, cy = self.img_to_canvas(p_c[0], p_c[1])
                    dx, dy = self.img_to_canvas(p_d[0], p_d[1])
                    self.create_line(cx, cy, dx, dy, fill="#00e5ff", width=1, dash=(4, 4))

        canvas_pts = [self.img_to_canvas(p[0], p[1]) for p in self.points]
        for i in range(n - 1):
            self.create_line(
                canvas_pts[i][0], canvas_pts[i][1],
                canvas_pts[i + 1][0], canvas_pts[i + 1][1],
                fill=active_color, width=2,
            )
        if n == 4:
            self.create_line(
                canvas_pts[3][0], canvas_pts[3][1],
                canvas_pts[0][0], canvas_pts[0][1],
                fill=active_color, width=2,
            )
            if active_name and len(self.all_regions) > 1:
                cx = sum(p[0] for p in canvas_pts) / 4.0
                cy = sum(p[1] for p in canvas_pts) / 4.0
                self.create_text(
                    cx + 1, cy + 1, text=f"★ {active_name}", fill="#000000", font=("Microsoft YaHei UI", 10, "bold")
                )
                self.create_text(
                    cx, cy, text=f"★ {active_name}", fill=active_color, font=("Microsoft YaHei UI", 10, "bold")
                )

        for idx, (sx, sy) in enumerate(canvas_pts):
            color = POINT_COLORS[idx % len(POINT_COLORS)]
            r = 7
            self.create_oval(sx - r, sy - r, sx + r, sy + r, outline="#ffffff", width=2, fill=color)
            self.create_line(sx - 12, sy, sx - 4, sy, fill="#ffffff", width=1)
            self.create_line(sx + 4, sy, sx + 12, sy, fill="#ffffff", width=1)
            self.create_line(sx, sy - 12, sx, sy - 4, fill="#ffffff", width=1)
            self.create_line(sx, sy + 4, sx, sy + 12, fill="#ffffff", width=1)
            tag = f"R{self.active_region_idx + 1}-P{idx + 1}" if len(self.all_regions) > 1 else f"P{idx + 1}"
            self.create_text(
                sx + 13, sy - 12, text=tag, fill="#000000", font=("Microsoft YaHei UI", 10, "bold"), anchor="w"
            )
            self.create_text(
                sx + 12, sy - 13, text=tag, fill=color, font=("Microsoft YaHei UI", 10, "bold"), anchor="w"
            )

    def _draw_preview_overlay(self) -> None:
        if self.frame_rgb is None:
            return
        ih, iw = self.frame_rgb.shape[:2]
        if self.show_grid:
            steps = 8
            for i in range(1, steps):
                x = iw * i / steps
                y = ih * i / steps
                x0, y0 = self.img_to_canvas(x, 0)
                x1, y1 = self.img_to_canvas(x, ih)
                self.create_line(x0, y0, x1, y1, fill="#00e5ff", width=1, dash=(3, 5))
                gx0, gy0 = self.img_to_canvas(0, y)
                gx1, gy1 = self.img_to_canvas(iw, y)
                self.create_line(gx0, gy0, gx1, gy1, fill="#00e5ff", width=1, dash=(3, 5))

        if self.preview_inner_quad is not None:
            pts = [self.img_to_canvas(p[0], p[1]) for p in self.preview_inner_quad]
            for i in range(4):
                p0 = pts[i]
                p1 = pts[(i + 1) % 4]
                self.create_line(p0[0], p0[1], p1[0], p1[1], fill="#52c41a", width=2, dash=(6, 4))

        for name, rx, ry, rw, rh, color in self.region_boxes:
            x0, y0 = self.img_to_canvas(rx, ry)
            x1, y1 = self.img_to_canvas(rx + rw, ry + rh)
            self.create_rectangle(x0, y0, x1, y1, outline=color, width=2, dash=(5, 4))
            self.create_text(
                x0 + 8, y0 + 14, text=name, fill="#000000", font=("Microsoft YaHei UI", 10, "bold"), anchor="w"
            )
            self.create_text(
                x0 + 7, y0 + 13, text=name, fill=color, font=("Microsoft YaHei UI", 10, "bold"), anchor="w"
            )

        for orient, coord in self.seam_lines:
            if orient == "vertical":
                x0, y0 = self.img_to_canvas(coord, 0)
                x1, y1 = self.img_to_canvas(coord, ih)
                self.create_line(x0, y0, x1, y1, fill="#ff4d4f", width=2, dash=(8, 4))
                self.create_text(
                    x0 + 6, y0 + 28, text=f"转折拼接线 x={int(coord)}", fill="#ff4d4f",
                    font=("Microsoft YaHei UI", 9, "bold"), anchor="w"
                )
            else:
                x0, y0 = self.img_to_canvas(0, coord)
                x1, y1 = self.img_to_canvas(iw, coord)
                self.create_line(x0, y0, x1, y1, fill="#ff4d4f", width=2, dash=(8, 4))
                self.create_text(
                    x0 + 10, y0 - 10, text=f"转折拼接线 y={int(coord)}", fill="#ff4d4f",
                    font=("Microsoft YaHei UI", 9, "bold"), anchor="w"
                )

    def _draw_magnifier(self) -> None:
        self.delete("loupe")
        if self.frame_rgb is None or self._hover_img_xy is None:
            return
        cw = self.winfo_width()
        if cw < 220:
            return

        ix, iy = self._hover_img_xy
        ih, iw = self.frame_rgb.shape[:2]
        half = 16
        loupe_size = 165

        cx_int = int(round(ix))
        cy_int = int(round(iy))

        patch = np.zeros((2 * half + 1, 2 * half + 1, 3), dtype=np.uint8)
        sx0 = max(0, cx_int - half)
        sy0 = max(0, cy_int - half)
        sx1 = min(iw, cx_int + half + 1)
        sy1 = min(ih, cy_int + half + 1)
        dx0 = sx0 - (cx_int - half)
        dy0 = sy0 - (cy_int - half)
        patch[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = self.frame_rgb[sy0:sy1, sx0:sx1]

        pil_patch = Image.fromarray(patch).resize((loupe_size, loupe_size), Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(pil_patch)
        mid = loupe_size // 2
        draw.line([(mid, 0), (mid, loupe_size)], fill=(255, 80, 80), width=1)
        draw.line([(0, mid), (loupe_size, mid)], fill=(255, 80, 80), width=1)
        draw.rectangle([0, 0, loupe_size - 1, loupe_size - 1], outline=(255, 255, 255), width=2)

        self._tk_loupe = ImageTk.PhotoImage(pil_patch)
        lx = cw - loupe_size - 14
        ly = 14
        self.create_image(lx, ly, image=self._tk_loupe, anchor="nw", tags="loupe")
        self.create_rectangle(
            lx, ly + loupe_size, lx + loupe_size, ly + loupe_size + 24,
            fill="#111111", outline="#ffffff", width=1, tags="loupe",
        )
        self.create_text(
            lx + loupe_size / 2,
            ly + loupe_size + 12,
            text=f"X: {ix:.1f}   Y: {iy:.1f}",
            fill="#00ff88",
            font=("Consolas", 9, "bold"),
            tags="loupe",
        )


class RectifierApp(tk.Tk):
    """Main desktop GUI window supporting single-plane and multi-plane/dual-region modes."""

    def __init__(self):
        super().__init__()
        self.title("斜槽视频透视畸变矫正工具 (支持单平面 / 多平面双区域展开 · PIVlab 无损导出)")
        self.geometry("1440x900")
        self.minsize(1160, 740)

        style = ttk.Style(self)
        for theme in ("vista", "clam", "default"):
            if theme in style.theme_names():
                style.theme_use(theme)
                break
        style.configure("Section.TLabelframe.Label", font=("Microsoft YaHei UI", 9, "bold"))
        style.configure("Accent.TButton", font=("Microsoft YaHei UI", 10, "bold"))

        self.video_info: Optional[VideoInfo] = None
        self.current_frame_idx: int = 0
        self.current_frame_bgr: Optional[np.ndarray] = None
        self.cancel_event = threading.Event()
        self.export_thread: Optional[threading.Thread] = None
        self.last_output_dir: Optional[str] = None
        self._updating_ui = False
        self._suppress_overlay_redraw = False

        # Multi-region model state (starts with 1 region; 1-click switch to dual-plane!)
        self.regions: list[PlaneRegionConfig] = [PlaneRegionConfig(name="区域1_斜槽")]
        self.active_region_idx: int = 0

        self._init_vars()
        self._build_layout()
        self._load_active_region_into_ui()
        self._refresh_region_tree()
        self._sync_canvas_regions()
        self._update_mode_visibility()
        self._refresh_summary_labels()

    def _init_vars(self):
        self.var_video_path = tk.StringVar(value="未加载视频")
        self.var_video_meta = tk.StringVar(value="分辨率: --  |  帧率: --  |  总帧数: --")
        self.var_frame_label = tk.StringVar(value="帧: 0 / 0")
        self.var_show_grid = tk.BooleanVar(value=True)
        self.var_show_loupe = tk.BooleanVar(value=True)

        # Active region header & enable toggle
        self.var_active_region_title = tk.StringVar(value="当前编辑: 区域1_斜槽")
        self.var_active_region_enabled = tk.BooleanVar(value=True)

        self.pt_vars = [(tk.StringVar(value=""), tk.StringVar(value="")) for _ in range(4)]

        # Active region geometry
        self.var_size_mode = tk.StringVar(value="physical")
        self.var_phys_w = tk.StringVar(value="200")
        self.var_phys_h = tk.StringVar(value="800")
        self.var_phys_unit = tk.StringVar(value="mm")
        self.var_px_per_unit = tk.StringVar(value="2.0")

        self.var_ratio_w = tk.StringVar(value="1")
        self.var_ratio_h = tk.StringVar(value="4")
        self.var_ratio_axis = tk.StringVar(value="width")
        self.var_ratio_px = tk.StringVar(value="800")

        self.var_px_w = tk.StringVar(value="800")
        self.var_px_h = tk.StringVar(value="1600")

        self.var_margin_t = tk.StringVar(value="0")
        self.var_margin_b = tk.StringVar(value="0")
        self.var_margin_l = tk.StringVar(value="0")
        self.var_margin_r = tk.StringVar(value="0")

        # Export region (independent of calibration quad): percent of calibration rect, 0..100 = calib rect
        self.var_export_mode = tk.StringVar(value="calib")
        self.var_ex_l = tk.StringVar(value="0")
        self.var_ex_t = tk.StringVar(value="0")
        self.var_ex_r = tk.StringVar(value="100")
        self.var_ex_b = tk.StringVar(value="100")

        # Global processing & frame range
        self.var_interp = tk.StringVar(value=INTERPOLATION_MODES["cubic"][0])
        self.var_grayscale = tk.BooleanVar(value=False)
        self.var_start_frame = tk.StringVar(value="0")
        self.var_end_frame = tk.StringVar(value="0")
        self.var_frame_step = tk.StringVar(value="1")

        # Multi-plane & export settings
        self.var_out_dir = tk.StringVar(value="")
        self.var_export_separate = tk.BooleanVar(value=True)
        self.var_export_stitched = tk.BooleanVar(value=False)
        self.var_stitch_dir = tk.StringVar(value=STITCH_DIRECTIONS["horizontal"])
        self.var_stitch_align = tk.StringVar(value=STITCH_ALIGNMENTS["auto_seam"])

        self.var_export_images = tk.BooleanVar(value=True)
        self.var_img_fmt = tk.StringVar(value=IMAGE_FORMATS["tiff"][0])
        self.var_export_video = tk.BooleanVar(value=True)
        self.var_vid_codec = tk.StringVar(value=VIDEO_CODECS["raw_avi"][0])

        # Summaries & progress
        self.var_geom_summary = tk.StringVar(value="当前区域输出: 等待选择 4 个锚点")
        self.var_stitch_summary = tk.StringVar(value="")
        self.var_size_est = tk.StringVar(value="预估磁盘占用: --")
        self.var_status = tk.StringVar(value="就绪。请先打开视频并选择 4 个锚点（双坡度斜槽可点击“双平面预设”）。")
        self.var_progress = tk.DoubleVar(value=0.0)

        for v in (
            self.var_size_mode,
            self.var_phys_w,
            self.var_phys_h,
            self.var_phys_unit,
            self.var_px_per_unit,
            self.var_ratio_w,
            self.var_ratio_h,
            self.var_ratio_axis,
            self.var_ratio_px,
            self.var_px_w,
            self.var_px_h,
            self.var_margin_t,
            self.var_margin_b,
            self.var_margin_l,
            self.var_margin_r,
            self.var_export_mode,
            self.var_ex_l,
            self.var_ex_t,
            self.var_ex_r,
            self.var_ex_b,
            self.var_grayscale,
            self.var_start_frame,
            self.var_end_frame,
            self.var_frame_step,
            self.var_export_separate,
            self.var_export_stitched,
            self.var_stitch_dir,
            self.var_stitch_align,
            self.var_export_images,
            self.var_img_fmt,
            self.var_export_video,
            self.var_vid_codec,
        ):
            v.trace_add("write", lambda *_: self._on_any_param_changed())

    def _build_layout(self):
        main_pane = ttk.Panedwindow(self, orient="horizontal")
        main_pane.pack(fill="both", expand=True, padx=6, pady=6)

        # ===== LEFT PANEL: Viewports & Timeline =====
        left_frame = ttk.Frame(main_pane)
        main_pane.add(left_frame, weight=3)

        toolbar = ttk.Frame(left_frame)
        toolbar.pack(fill="x", pady=(0, 4))
        ttk.Button(toolbar, text="适应窗口", command=self._fit_current_view).pack(side="left", padx=2)
        ttk.Checkbutton(
            toolbar, text="显示辅助网格", variable=self.var_show_grid, command=self._toggle_overlay
        ).pack(side="left", padx=8)
        ttk.Checkbutton(
            toolbar, text="选点放大镜", variable=self.var_show_loupe, command=self._toggle_overlay
        ).pack(side="left", padx=4)
        ttk.Button(toolbar, text="刷新当前区域预览", command=self._refresh_region_preview).pack(side="right", padx=2)
        ttk.Button(toolbar, text="刷新展开拼接预览", command=self._refresh_stitched_preview).pack(side="right", padx=2)

        self.notebook = ttk.Notebook(left_frame)
        self.notebook.pack(fill="both", expand=True)
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        tab_src = ttk.Frame(self.notebook)
        tab_prev = ttk.Frame(self.notebook)
        tab_stitch = ttk.Frame(self.notebook)
        self.notebook.add(tab_src, text="  1. 原视频选点 (多区域标注)  ")
        self.notebook.add(tab_prev, text="  2. 当前区域矫正预览  ")
        self.notebook.add(tab_stitch, text="  3. 多区域展开拼接预览  ")

        self.src_canvas = ImageViewport(
            tab_src,
            interactive_points=True,
            on_points_changed=self._on_canvas_points_changed,
            on_export_corner_changed=self._on_export_corner_dragged,
        )
        self.src_canvas.pack(fill="both", expand=True)

        self.prev_canvas = ImageViewport(
            tab_prev, interactive_points=False, empty_hint="点击「刷新当前区域预览」查看当前选中区域的矩形矫正效果"
        )
        self.prev_canvas.pack(fill="both", expand=True)

        self.stitch_canvas = ImageViewport(
            tab_stitch,
            interactive_points=False,
            empty_hint="启用至少 2 个区域并完成标定后，点击「刷新展开拼接预览」查看多平面展开拼接全景",
        )
        self.stitch_canvas.pack(fill="both", expand=True)

        # Bottom timeline scrubber
        timeline = ttk.Frame(left_frame)
        timeline.pack(fill="x", pady=(6, 0))
        ttk.Button(timeline, text="◀ 上一帧", width=8, command=lambda: self._step_frame(-1)).pack(side="left", padx=2)
        ttk.Button(timeline, text="下一帧 ▶", width=8, command=lambda: self._step_frame(1)).pack(side="left", padx=2)
        self.frame_slider = ttk.Scale(
            timeline, from_=0, to=0, orient="horizontal", command=self._on_slider_move
        )
        self.frame_slider.pack(side="left", fill="x", expand=True, padx=8)
        ttk.Label(timeline, textvariable=self.var_frame_label, width=18, anchor="e").pack(side="left", padx=4)
        ttk.Button(timeline, text="设为起始帧", command=self._set_current_as_start).pack(side="left", padx=2)
        ttk.Button(timeline, text="设为结束帧", command=self._set_current_as_end).pack(side="left", padx=2)

        # ===== RIGHT PANEL: Controls =====
        right_scroll = ScrollableFrame(main_pane, width=445)
        main_pane.add(right_scroll, weight=1)
        ctrl = right_scroll.inner

        # 1. Video File
        sec_vid = ttk.LabelFrame(ctrl, text="1. 视频文件 (GoPro Linear)", style="Section.TLabelframe", padding=8)
        sec_vid.pack(fill="x", padx=4, pady=4)
        row_v1 = ttk.Frame(sec_vid)
        row_v1.pack(fill="x")
        ttk.Button(row_v1, text="打开视频文件...", command=self._open_video).pack(side="left")
        ttk.Label(row_v1, textvariable=self.var_video_path, foreground="#333333").pack(
            side="left", padx=8, fill="x", expand=True
        )
        ttk.Label(sec_vid, textvariable=self.var_video_meta, foreground="#555555").pack(anchor="w", pady=(5, 0))

        # 2. Multi-Plane Region Manager
        sec_mgr = ttk.LabelFrame(ctrl, text="2. 区域管理 (单平面 / 双平面多区域)", style="Section.TLabelframe", padding=8)
        sec_mgr.pack(fill="x", padx=4, pady=4)

        cols = ("name", "status", "pts", "size")
        self.region_tree = ttk.Treeview(sec_mgr, columns=cols, show="headings", height=3, selectmode="browse")
        self.region_tree.heading("name", text="区域名称")
        self.region_tree.heading("status", text="状态")
        self.region_tree.heading("pts", text="锚点")
        self.region_tree.heading("size", text="输出尺寸")
        self.region_tree.column("name", width=135, anchor="w")
        self.region_tree.column("status", width=55, anchor="center")
        self.region_tree.column("pts", width=55, anchor="center")
        self.region_tree.column("size", width=115, anchor="center")
        self.region_tree.pack(fill="x")
        self.region_tree.bind("<<TreeviewSelect>>", self._on_region_tree_select)

        mgr_r1 = ttk.Frame(sec_mgr)
        mgr_r1.pack(fill="x", pady=(6, 2))
        ttk.Button(mgr_r1, text="双平面预设(斜槽+平板)", command=self._apply_dual_plane_preset).pack(side="left", padx=2)
        ttk.Button(mgr_r1, text="+ 添加区域", command=self._add_region).pack(side="left", padx=2)
        ttk.Button(mgr_r1, text="重命名", command=self._rename_active_region).pack(side="left", padx=2)
        ttk.Button(mgr_r1, text="删除", command=self._delete_active_region).pack(side="left", padx=2)

        mgr_r2 = ttk.Frame(sec_mgr)
        mgr_r2.pack(fill="x", pady=(2, 0))
        ttk.Checkbutton(
            mgr_r2, text="启用当前区域", variable=self.var_active_region_enabled, command=self._toggle_active_enabled
        ).pack(side="left", padx=2)
        ttk.Button(mgr_r2, text="↑ 上移", width=6, command=lambda: self._move_active_region(-1)).pack(side="left", padx=4)
        ttk.Button(mgr_r2, text="↓ 下移", width=6, command=lambda: self._move_active_region(1)).pack(side="left", padx=2)
        ttk.Button(mgr_r2, text="保存配置", command=self._save_config).pack(side="right", padx=2)
        ttk.Button(mgr_r2, text="加载配置", command=self._load_config).pack(side="right", padx=2)

        # 3. Active Region 4 Anchor Points
        sec_pts = ttk.LabelFrame(ctrl, text="3. 当前区域锚点 (左上→右上→右下→左下)", style="Section.TLabelframe", padding=8)
        sec_pts.pack(fill="x", padx=4, pady=4)

        ttk.Label(
            sec_pts, textvariable=self.var_active_region_title, foreground="#0066cc", font=("Microsoft YaHei UI", 9, "bold")
        ).pack(anchor="w", pady=(0, 4))

        pts_grid = ttk.Frame(sec_pts)
        pts_grid.pack(fill="x")
        ttk.Label(pts_grid, text="锚点", width=12).grid(row=0, column=0, sticky="w")
        ttk.Label(pts_grid, text="X (px)", width=11).grid(row=0, column=1, sticky="w", padx=3)
        ttk.Label(pts_grid, text="Y (px)", width=11).grid(row=0, column=2, sticky="w", padx=3)

        for idx in range(4):
            lbl = tk.Label(pts_grid, text=POINT_LABELS[idx], fg=POINT_COLORS[idx], font=("Microsoft YaHei UI", 9, "bold"))
            lbl.grid(row=idx + 1, column=0, sticky="w", pady=2)
            ex = ttk.Entry(pts_grid, textvariable=self.pt_vars[idx][0], width=11)
            ey = ttk.Entry(pts_grid, textvariable=self.pt_vars[idx][1], width=11)
            ex.grid(row=idx + 1, column=1, padx=3, pady=2)
            ey.grid(row=idx + 1, column=2, padx=3, pady=2)
            ex.bind("<Return>", self._apply_point_entries)
            ey.bind("<Return>", self._apply_point_entries)
            ex.bind("<FocusOut>", self._apply_point_entries)
            ey.bind("<FocusOut>", self._apply_point_entries)

        row_pb1 = ttk.Frame(sec_pts)
        row_pb1.pack(fill="x", pady=(6, 2))
        ttk.Button(row_pb1, text="自动顺时针排序", command=self._auto_order_points).pack(side="left", padx=2)
        ttk.Button(row_pb1, text="撤销一点", command=self._undo_point).pack(side="left", padx=2)
        ttk.Button(row_pb1, text="清空重选", command=self._clear_points).pack(side="left", padx=2)

        row_pb2 = ttk.Frame(sec_pts)
        row_pb2.pack(fill="x", pady=(2, 0))
        ttk.Button(
            row_pb2, text="承接上一区域转折线 (自动填 P1/P4)", command=self._inherit_prev_seam_points
        ).pack(side="left", padx=2)

        # 4. Active Region Target Rectangle Proportion & Resolution
        sec_geo = ttk.LabelFrame(ctrl, text="4. 当前区域矩形比例与分辨率", style="Section.TLabelframe", padding=8)
        sec_geo.pack(fill="x", padx=4, pady=4)

        mode_row = ttk.Frame(sec_geo)
        mode_row.pack(fill="x", pady=(0, 6))
        ttk.Radiobutton(
            mode_row, text="物理尺寸 (推荐)", variable=self.var_size_mode, value="physical", command=self._update_mode_visibility
        ).pack(side="left", padx=2)
        ttk.Radiobutton(
            mode_row, text="自定义比例", variable=self.var_size_mode, value="ratio", command=self._update_mode_visibility
        ).pack(side="left", padx=6)
        ttk.Radiobutton(
            mode_row, text="指定像素", variable=self.var_size_mode, value="pixels", command=self._update_mode_visibility
        ).pack(side="left", padx=2)

        # Subframe: Physical
        self.frm_physical = ttk.Frame(sec_geo)
        ttk.Label(self.frm_physical, text="实测宽 W:").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Entry(self.frm_physical, textvariable=self.var_phys_w, width=9).grid(row=0, column=1, padx=3)
        ttk.Label(self.frm_physical, text="实测高 H:").grid(row=0, column=2, sticky="w", padx=(6, 0))
        ttk.Entry(self.frm_physical, textvariable=self.var_phys_h, width=9).grid(row=0, column=3, padx=3)
        ttk.Combobox(
            self.frm_physical, textvariable=self.var_phys_unit, values=["mm", "cm", "m"], width=4, state="readonly"
        ).grid(row=0, column=4, padx=2)

        ttk.Label(self.frm_physical, text="像素密度:").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(self.frm_physical, textvariable=self.var_px_per_unit, width=9).grid(row=1, column=1, padx=3)
        ttk.Label(self.frm_physical, text="px/单位").grid(row=1, column=2, sticky="w")
        ttk.Button(
            self.frm_physical, text="自动匹配原图密度", command=self._auto_match_density
        ).grid(row=1, column=3, columnspan=2, sticky="e", padx=2)

        ttk.Button(
            self.frm_physical, text="同步当前像素密度到全部区域 (多平面必用)", command=self._sync_density_all_regions
        ).grid(row=2, column=0, columnspan=5, sticky="we", pady=(2, 0))

        # Subframe: Custom Ratio
        self.frm_ratio = ttk.Frame(sec_geo)
        ttk.Label(self.frm_ratio, text="目标比例 宽:高 =").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Entry(self.frm_ratio, textvariable=self.var_ratio_w, width=7).grid(row=0, column=1, padx=2)
        ttk.Label(self.frm_ratio, text=":").grid(row=0, column=2)
        ttk.Entry(self.frm_ratio, textvariable=self.var_ratio_h, width=7).grid(row=0, column=3, padx=2)

        ttk.Label(self.frm_ratio, text="基准边:").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Combobox(
            self.frm_ratio, textvariable=self.var_ratio_axis, values=["width", "height"], width=7, state="readonly"
        ).grid(row=1, column=1, padx=2)
        ttk.Label(self.frm_ratio, text="像素:").grid(row=1, column=2, sticky="e")
        ttk.Entry(self.frm_ratio, textvariable=self.var_ratio_px, width=8).grid(row=1, column=3, padx=2)

        # Subframe: Direct Pixels
        self.frm_pixels = ttk.Frame(sec_geo)
        ttk.Label(self.frm_pixels, text="矩形宽 (px):").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Entry(self.frm_pixels, textvariable=self.var_px_w, width=10).grid(row=0, column=1, padx=4)
        ttk.Label(self.frm_pixels, text="矩形高 (px):").grid(row=0, column=2, sticky="w", padx=(6, 0))
        ttk.Entry(self.frm_pixels, textvariable=self.var_px_h, width=10).grid(row=0, column=3, padx=4)

        margin_row = None  # margins moved into section 4b (export region)

        interp_row = ttk.Frame(sec_geo)
        interp_row.pack(fill="x", pady=(4, 2))
        ttk.Label(interp_row, text="插值算法:").pack(side="left")
        ttk.Combobox(
            interp_row,
            textvariable=self.var_interp,
            values=[v[0] for v in INTERPOLATION_MODES.values()],
            state="readonly",
            width=30,
        ).pack(side="left", padx=6, fill="x", expand=True)

        ttk.Label(
            sec_geo, textvariable=self.var_geom_summary, foreground="#0066cc", font=("Microsoft YaHei UI", 9, "bold"),
            wraplength=395,
        ).pack(anchor="w", pady=(6, 0))

        # 4b. Export region (decoupled from calibration quad)
        sec_ex = ttk.LabelFrame(
            ctrl, text="4b. 导出区域 (可与矫正区域分开选择)", style="Section.TLabelframe", padding=8
        )
        sec_ex.pack(fill="x", padx=4, pady=4)
        ttk.Label(
            sec_ex,
            text="锚点只用于标定(如A4纸)；导出范围可单独设定，不必局限于锚点围成的区域。",
            foreground="#555555",
            wraplength=395,
        ).pack(anchor="w", pady=(0, 4))
        ex_mode_row = ttk.Frame(sec_ex)
        ex_mode_row.pack(fill="x")
        ttk.Radiobutton(
            ex_mode_row, text="同标定区域 (可外扩边距)", variable=self.var_export_mode, value="calib",
            command=self._on_export_mode_changed,
        ).pack(side="left", padx=2)
        ttk.Radiobutton(
            ex_mode_row, text="自定义导出区域", variable=self.var_export_mode, value="custom",
            command=self._on_export_mode_changed,
        ).pack(side="left", padx=8)

        # Mode "calib": legacy outward margins
        self.frm_ex_calib = ttk.Frame(sec_ex)
        ttk.Label(self.frm_ex_calib, text="外扩边距(%):").pack(side="left")
        for lbl_txt, var in (
            ("上", self.var_margin_t),
            ("下", self.var_margin_b),
            ("左", self.var_margin_l),
            ("右", self.var_margin_r),
        ):
            ttk.Label(self.frm_ex_calib, text=lbl_txt).pack(side="left", padx=(6, 1))
            ttk.Entry(self.frm_ex_calib, textvariable=var, width=5).pack(side="left")

        # Mode "custom": explicit export rectangle in the rectified plane
        self.frm_ex_custom = ttk.Frame(sec_ex)
        ttk.Label(
            self.frm_ex_custom,
            text=(
                "以标定矩形为参照 (0% ~ 100% = 标定矩形边界)。左/上 < 0% 或 右/下 > 100% 表示向标定区域外延伸，"
                "也可在「1. 原视频选点」画面中拖动金色方块直接调整。"
            ),
            foreground="#555555",
            wraplength=395,
        ).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 4))
        for col, (lbl_txt, var) in enumerate(
            (
                ("左 (%)", self.var_ex_l),
                ("上 (%)", self.var_ex_t),
                ("右 (%)", self.var_ex_r),
                ("下 (%)", self.var_ex_b),
            )
        ):
            ttk.Label(self.frm_ex_custom, text=lbl_txt).grid(row=1, column=col, sticky="w", padx=3)
            ttk.Entry(self.frm_ex_custom, textvariable=var, width=8).grid(row=2, column=col, padx=3, pady=(0, 4))
        ex_btns = ttk.Frame(self.frm_ex_custom)
        ex_btns.grid(row=3, column=0, columnspan=4, sticky="we")
        ttk.Button(ex_btns, text="覆盖整个视频画面", command=self._export_cover_frame).pack(side="left", padx=2)
        ttk.Button(ex_btns, text="重置为标定区域", command=self._export_reset_to_calib).pack(side="left", padx=2)

        # 5. Frame Range & Color
        sec_rng = ttk.LabelFrame(ctrl, text="6. 帧范围与色彩", style="Section.TLabelframe", padding=8)
        sec_rng.pack(fill="x", padx=4, pady=4)
        rng_row = ttk.Frame(sec_rng)
        rng_row.pack(fill="x")
        ttk.Label(rng_row, text="起始帧:").pack(side="left")
        ttk.Entry(rng_row, textvariable=self.var_start_frame, width=8).pack(side="left", padx=3)
        ttk.Label(rng_row, text="结束帧:").pack(side="left", padx=(6, 0))
        ttk.Entry(rng_row, textvariable=self.var_end_frame, width=8).pack(side="left", padx=3)
        ttk.Label(rng_row, text="步长:").pack(side="left", padx=(6, 0))
        ttk.Entry(rng_row, textvariable=self.var_frame_step, width=5).pack(side="left", padx=3)

        ttk.Checkbutton(
            sec_rng,
            text="转为 8 位灰度输出 (PIVlab 推荐：零精度损失，体积减至 1/3)",
            variable=self.var_grayscale,
        ).pack(anchor="w", pady=(6, 0))

        # 6. Export Settings (including Multi-Plane options)
        sec_exp = ttk.LabelFrame(ctrl, text="7. 无损导出设置 (支持多平面独立 + 展开拼接)", style="Section.TLabelframe", padding=8)
        sec_exp.pack(fill="x", padx=4, pady=4)

        out_row = ttk.Frame(sec_exp)
        out_row.pack(fill="x", pady=(0, 6))
        ttk.Label(out_row, text="输出目录:").pack(side="left")
        ttk.Entry(out_row, textvariable=self.var_out_dir).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(out_row, text="浏览...", width=7, command=self._choose_output_dir).pack(side="left")

        # Multi-plane mode box
        self.frm_multi_opts = ttk.Frame(sec_exp)
        self.frm_multi_opts.pack(fill="x", pady=(0, 6))
        ttk.Checkbutton(
            self.frm_multi_opts,
            text="方案 A：分别导出各独立区域 (PIVlab 定量最严谨)",
            variable=self.var_export_separate,
        ).pack(anchor="w")
        ttk.Checkbutton(
            self.frm_multi_opts,
            text="方案 B：导出展开拼接全景 (含 PIVlab 掩膜与转折线坐标)",
            variable=self.var_export_stitched,
        ).pack(anchor="w", pady=(2, 2))

        st_row1 = ttk.Frame(self.frm_multi_opts)
        st_row1.pack(fill="x", padx=(20, 0), pady=2)
        ttk.Label(st_row1, text="拼接方向:").pack(side="left")
        ttk.Combobox(
            st_row1,
            textvariable=self.var_stitch_dir,
            values=list(STITCH_DIRECTIONS.values()),
            state="readonly",
        ).pack(side="left", fill="x", expand=True, padx=(4, 0))

        st_row2 = ttk.Frame(self.frm_multi_opts)
        st_row2.pack(fill="x", padx=(20, 0), pady=2)
        ttk.Label(st_row2, text="接缝对齐:").pack(side="left")
        ttk.Combobox(
            st_row2,
            textvariable=self.var_stitch_align,
            values=list(STITCH_ALIGNMENTS.values()),
            state="readonly",
        ).pack(side="left", fill="x", expand=True, padx=(4, 0))

        ttk.Label(
            self.frm_multi_opts,
            textvariable=self.var_stitch_summary,
            foreground="#00796b",
            wraplength=390,
        ).pack(anchor="w", padx=(20, 0), pady=(2, 0))

        ttk.Separator(sec_exp, orient="horizontal").pack(fill="x", pady=4)

        ttk.Checkbutton(sec_exp, text="导出无损图片序列 (PIVlab 最稳定)", variable=self.var_export_images).pack(anchor="w")
        ttk.Combobox(
            sec_exp,
            textvariable=self.var_img_fmt,
            values=[v[0] for v in IMAGE_FORMATS.values()],
            state="readonly",
        ).pack(fill="x", padx=(20, 0), pady=(2, 6))

        ttk.Checkbutton(sec_exp, text="导出无损/高质量视频文件", variable=self.var_export_video).pack(anchor="w")
        ttk.Combobox(
            sec_exp,
            textvariable=self.var_vid_codec,
            values=[v[0] for v in VIDEO_CODECS.values()],
            state="readonly",
        ).pack(fill="x", padx=(20, 0), pady=(2, 6))

        ttk.Label(sec_exp, textvariable=self.var_size_est, foreground="#8c5400", wraplength=395).pack(anchor="w")

        # 7. Actions & Progress
        sec_run = ttk.LabelFrame(ctrl, text="8. 执行导出", style="Section.TLabelframe", padding=8)
        sec_run.pack(fill="x", padx=4, pady=4)

        btn_row = ttk.Frame(sec_run)
        btn_row.pack(fill="x")
        self.btn_export = ttk.Button(
            btn_row, text="开始批量矫正并导出", style="Accent.TButton", command=self._start_export
        )
        self.btn_export.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.btn_cancel = ttk.Button(btn_row, text="取消", state="disabled", command=self._cancel_export)
        self.btn_cancel.pack(side="left", padx=2)
        self.btn_open_out = ttk.Button(btn_row, text="打开目录", command=self._open_output_dir)
        self.btn_open_out.pack(side="left", padx=(4, 0))

        self.progress_bar = ttk.Progressbar(sec_run, variable=self.var_progress, maximum=100.0)
        self.progress_bar.pack(fill="x", pady=(8, 4))
        ttk.Label(sec_run, textvariable=self.var_status, wraplength=395).pack(anchor="w")

    # ---------- Region Model <-> UI Sync ----------

    def _active_region(self) -> PlaneRegionConfig:
        self.active_region_idx = max(0, min(self.active_region_idx, len(self.regions) - 1))
        return self.regions[self.active_region_idx]

    def _save_ui_to_active_region(self) -> None:
        if self._updating_ui or not self.regions:
            return
        reg = self._active_region()

        def _f(var: tk.StringVar, default: float) -> float:
            try:
                return float(var.get().strip())
            except ValueError:
                return default

        def _i(var: tk.StringVar, default: int) -> int:
            try:
                return int(round(float(var.get().strip())))
            except ValueError:
                return default

        reg.enabled = self.var_active_region_enabled.get()
        reg.size_mode = self.var_size_mode.get()
        reg.physical_width = _f(self.var_phys_w, reg.physical_width)
        reg.physical_height = _f(self.var_phys_h, reg.physical_height)
        reg.physical_unit = self.var_phys_unit.get()
        reg.pixels_per_unit = _f(self.var_px_per_unit, reg.pixels_per_unit)
        reg.ratio_w = _f(self.var_ratio_w, reg.ratio_w)
        reg.ratio_h = _f(self.var_ratio_h, reg.ratio_h)
        reg.ratio_ref_axis = self.var_ratio_axis.get()
        reg.ratio_ref_pixels = _i(self.var_ratio_px, reg.ratio_ref_pixels)
        reg.pixel_width = _i(self.var_px_w, reg.pixel_width)
        reg.pixel_height = _i(self.var_px_h, reg.pixel_height)
        reg.margin_top_pct = max(0.0, _f(self.var_margin_t, reg.margin_top_pct))
        reg.margin_bottom_pct = max(0.0, _f(self.var_margin_b, reg.margin_bottom_pct))
        reg.margin_left_pct = max(0.0, _f(self.var_margin_l, reg.margin_left_pct))
        reg.margin_right_pct = max(0.0, _f(self.var_margin_r, reg.margin_right_pct))
        reg.export_mode = self.var_export_mode.get()
        reg.export_rect = [
            _f(self.var_ex_l, reg.export_rect[0] * 100.0) / 100.0,
            _f(self.var_ex_t, reg.export_rect[1] * 100.0) / 100.0,
            _f(self.var_ex_r, reg.export_rect[2] * 100.0) / 100.0,
            _f(self.var_ex_b, reg.export_rect[3] * 100.0) / 100.0,
        ]

    def _load_active_region_into_ui(self) -> None:
        reg = self._active_region()
        self._updating_ui = True
        try:
            self.var_active_region_title.set(f"当前编辑: [{self.active_region_idx + 1}] {reg.name}")
            self.var_active_region_enabled.set(reg.enabled)
            for i in range(4):
                if i < len(reg.src_points):
                    self.pt_vars[i][0].set(f"{reg.src_points[i][0]:.2f}")
                    self.pt_vars[i][1].set(f"{reg.src_points[i][1]:.2f}")
                else:
                    self.pt_vars[i][0].set("")
                    self.pt_vars[i][1].set("")
            self.var_size_mode.set(reg.size_mode)
            self.var_phys_w.set(str(reg.physical_width))
            self.var_phys_h.set(str(reg.physical_height))
            self.var_phys_unit.set(reg.physical_unit)
            self.var_px_per_unit.set(str(reg.pixels_per_unit))
            self.var_ratio_w.set(str(reg.ratio_w))
            self.var_ratio_h.set(str(reg.ratio_h))
            self.var_ratio_axis.set(reg.ratio_ref_axis)
            self.var_ratio_px.set(str(reg.ratio_ref_pixels))
            self.var_px_w.set(str(reg.pixel_width))
            self.var_px_h.set(str(reg.pixel_height))
            self.var_margin_t.set(str(reg.margin_top_pct))
            self.var_margin_b.set(str(reg.margin_bottom_pct))
            self.var_margin_l.set(str(reg.margin_left_pct))
            self.var_margin_r.set(str(reg.margin_right_pct))
            self.var_export_mode.set(reg.export_mode)
            self._set_export_vars(reg.export_rect)
        finally:
            self._updating_ui = False
        self._update_mode_visibility()
        self._update_export_mode_visibility()
        self._sync_canvas_regions()

    def _set_export_vars(self, rect) -> None:
        """Write export rect (calib units) into the percent entry boxes (no side effects)."""
        prev = self._updating_ui
        self._updating_ui = True
        try:
            for var, val in zip((self.var_ex_l, self.var_ex_t, self.var_ex_r, self.var_ex_b), rect):
                var.set(f"{float(val) * 100.0:.2f}")
        finally:
            self._updating_ui = prev

    def _update_export_mode_visibility(self) -> None:
        self.frm_ex_calib.pack_forget()
        self.frm_ex_custom.pack_forget()
        if self.var_export_mode.get() == "custom":
            self.frm_ex_custom.pack(fill="x", pady=(6, 0))
        else:
            self.frm_ex_calib.pack(fill="x", pady=(6, 0))

    def _on_export_mode_changed(self) -> None:
        self._save_ui_to_active_region()
        reg = self._active_region()
        if reg.export_mode == "custom" and all(abs(a - b) < 1e-9 for a, b in zip(reg.export_rect, [0, 0, 1, 1])):
            # Start from something visibly different from the anchors so the handles are draggable
            reg.export_rect = [-0.5, -0.5, 1.5, 1.5]
            if self.video_info is not None and len(reg.src_points) == 4:
                try:
                    reg.export_rect = compute_cover_rect_uv(reg, self.video_info.width, self.video_info.height)
                except Exception:
                    pass
            self._set_export_vars(reg.export_rect)
        self._update_export_mode_visibility()
        self._refresh_region_tree()
        self._refresh_summary_labels()

    def _export_cover_frame(self) -> None:
        self._save_ui_to_active_region()
        reg = self._active_region()
        if self.video_info is None:
            messagebox.showinfo("提示", "请先加载视频文件。")
            return
        try:
            reg.export_rect = compute_cover_rect_uv(reg, self.video_info.width, self.video_info.height)
        except Exception as exc:
            messagebox.showwarning("无法计算", str(exc))
            return
        reg.export_mode = "custom"
        self._set_export_vars(reg.export_rect)  # must precede the mode var (its trace re-saves UI -> region)
        self.var_export_mode.set("custom")
        self._set_export_vars(reg.export_rect)
        self._update_export_mode_visibility()
        self._refresh_region_tree()
        self._refresh_summary_labels()
        self.var_status.set("导出区域已设为覆盖整个视频画面 (落在平面范围内的部分)；可拖动金色方块微调。")

    def _export_reset_to_calib(self) -> None:
        reg = self._active_region()
        reg.export_rect = [0.0, 0.0, 1.0, 1.0]
        self._set_export_vars(reg.export_rect)
        self._refresh_region_tree()
        self._refresh_summary_labels()

    def _refresh_export_overlay(self, redraw: bool = True) -> None:
        """Compute the export quad (in source pixels) for the active region and hand it to the canvas."""
        quad = None
        reg = self._active_region()
        if reg.export_mode == "custom" and len(reg.src_points) == 4:
            try:
                quad = export_rect_corners_in_source(reg.src_points, resolve_export_rect_uv(reg))
            except Exception:
                quad = None
        if quad != self.src_canvas.export_quad:
            self.src_canvas.export_quad = quad
            if redraw:
                self.src_canvas.redraw()

    def _on_export_corner_dragged(self, idx: int, ix: float, iy: float) -> None:
        reg = self._active_region()
        if reg.export_mode != "custom" or len(reg.src_points) != 4:
            return
        uv = source_to_uv(reg.src_points, ix, iy)
        if uv is None:
            return
        u0, v0, u1, v1 = reg.export_rect
        u, v = uv
        gap = 0.01
        if idx in (0, 3):
            u0 = min(u, u1 - gap)
        else:
            u1 = max(u, u0 + gap)
        if idx in (0, 1):
            v0 = min(v, v1 - gap)
        else:
            v1 = max(v, v0 + gap)
        reg.export_rect = [u0, v0, u1, v1]
        self._set_export_vars(reg.export_rect)
        self._suppress_overlay_redraw = True
        try:
            self._refresh_region_tree()
            self._refresh_summary_labels()
        finally:
            self._suppress_overlay_redraw = False

    def _sync_canvas_regions(self) -> None:
        data = []
        for idx, r in enumerate(self.regions):
            data.append(
                {
                    "name": r.name,
                    "points": [[float(p[0]), float(p[1])] for p in r.src_points],
                    "color": REGION_PALETTE[idx % len(REGION_PALETTE)],
                    "enabled": r.enabled,
                }
            )
        self.src_canvas.set_regions_state(data, self.active_region_idx)
        self._refresh_export_overlay()

    def _refresh_region_tree(self) -> None:
        prev_updating = self._updating_ui
        self._updating_ui = True
        try:
            for item in self.region_tree.get_children():
                self.region_tree.delete(item)
            for idx, r in enumerate(self.regions):
                status_str = "✓ 启用" if r.enabled else "停用"
                pts_str = f"{len(r.src_points)}/4"
                try:
                    g = compute_output_geometry(r, ensure_even_for_video=self.var_export_video.get())
                    size_str = f"{g['out_w']}×{g['out_h']}"
                except Exception:
                    size_str = "--"
                iid = str(idx)
                self.region_tree.insert("", "end", iid=iid, values=(r.name, status_str, pts_str, size_str))
            sel_iid = str(self.active_region_idx)
            if self.region_tree.exists(sel_iid):
                self.region_tree.selection_set(sel_iid)
                self.region_tree.see(sel_iid)
        finally:
            self._updating_ui = prev_updating

    def _on_region_tree_select(self, _event=None):
        if self._updating_ui:
            return
        sel = self.region_tree.selection()
        if not sel:
            return
        new_idx = int(sel[0])
        if new_idx == self.active_region_idx:
            return
        self._save_ui_to_active_region()
        self.active_region_idx = new_idx
        self._load_active_region_into_ui()
        self._refresh_summary_labels()

    def _apply_dual_plane_preset(self):
        self._save_ui_to_active_region()
        base_unit = self.regions[0].physical_unit
        base_dens = self.regions[0].pixels_per_unit
        if len(self.regions) == 1:
            self.regions[0].name = "区域1_斜槽"
            self.regions[0].enabled = True
            self.regions.append(
                PlaneRegionConfig(
                    name="区域2_堆积板",
                    enabled=True,
                    size_mode="physical",
                    physical_width=500.0,
                    physical_height=600.0,
                    physical_unit=base_unit,
                    pixels_per_unit=base_dens,
                )
            )
            self.active_region_idx = 1 if len(self.regions[0].src_points) == 4 else 0
        else:
            self.regions[0].name = "区域1_斜槽"
            self.regions[1].name = "区域2_堆积板"
            self.regions[0].enabled = True
            self.regions[1].enabled = True
        self.var_export_separate.set(True)
        self.var_export_stitched.set(True)
        self._load_active_region_into_ui()
        self._refresh_region_tree()
        self._refresh_summary_labels()
        self.var_status.set("已切换为双平面模式：请分别标定「区域1_斜槽」与「区域2_堆积板」的 4 个锚点，并统一像素密度。")

    def _add_region(self):
        self._save_ui_to_active_region()
        cur = self._active_region()
        new_idx = len(self.regions) + 1
        default_name = "区域2_堆积板" if new_idx == 2 else f"区域{new_idx}"
        self.regions.append(
            PlaneRegionConfig(
                name=default_name,
                enabled=True,
                size_mode=cur.size_mode,
                physical_width=cur.physical_width,
                physical_height=cur.physical_height,
                physical_unit=cur.physical_unit,
                pixels_per_unit=cur.pixels_per_unit,
            )
        )
        self.active_region_idx = len(self.regions) - 1
        self._load_active_region_into_ui()
        self._refresh_region_tree()
        self._refresh_summary_labels()

    def _rename_active_region(self):
        reg = self._active_region()
        new_name = simpledialog.askstring("重命名区域", "输入新的区域名称：", initialvalue=reg.name, parent=self)
        if new_name and new_name.strip():
            reg.name = new_name.strip()
            self.var_active_region_title.set(f"当前编辑: [{self.active_region_idx + 1}] {reg.name}")
            self._refresh_region_tree()
            self._sync_canvas_regions()

    def _delete_active_region(self):
        if len(self.regions) <= 1:
            messagebox.showinfo("提示", "至少需保留 1 个区域。")
            return
        reg = self._active_region()
        if not messagebox.askyesno("确认删除", f"确定删除区域「{reg.name}」吗？"):
            return
        self.regions.pop(self.active_region_idx)
        self.active_region_idx = max(0, min(self.active_region_idx, len(self.regions) - 1))
        self._load_active_region_into_ui()
        self._refresh_region_tree()
        self._refresh_summary_labels()

    def _move_active_region(self, delta: int):
        self._save_ui_to_active_region()
        new_idx = self.active_region_idx + delta
        if 0 <= new_idx < len(self.regions):
            self.regions[self.active_region_idx], self.regions[new_idx] = (
                self.regions[new_idx],
                self.regions[self.active_region_idx],
            )
            self.active_region_idx = new_idx
            self._load_active_region_into_ui()
            self._refresh_region_tree()
            self._refresh_summary_labels()

    def _toggle_active_enabled(self):
        self._active_region().enabled = self.var_active_region_enabled.get()
        self._refresh_region_tree()
        self._sync_canvas_regions()
        self._refresh_summary_labels()

    def _inherit_prev_seam_points(self):
        """Pre-fill current region's shared seam vertices from the previous region for convenience."""
        if self.active_region_idx == 0:
            messagebox.showinfo("提示", "请先切换到第 2 个（或后续）区域后再使用此功能。")
            return
        prev_reg = self.regions[self.active_region_idx - 1]
        if len(prev_reg.src_points) != 4:
            messagebox.showinfo("提示", f"上一区域「{prev_reg.name}」尚未选满 4 个锚点。")
            return
        prev_pts = order_points_clockwise(prev_reg.src_points)
        direction = self._key_from_value(STITCH_DIRECTIONS, self.var_stitch_dir.get(), "horizontal")
        if direction == "horizontal":
            # Left region's right edge (TR=1, BR=2) becomes right region's left edge (TL=0, BL=3)
            # We place P1=prev TR, P2=offset right, P3=offset right, P4=prev BR
            tr, br = prev_pts[1], prev_pts[2]
            dx = max(80.0, abs(prev_pts[1][0] - prev_pts[0][0]) * 0.8)
            iw = self.video_info.width - 1 if self.video_info else 1920
            new_pts = [
                [round(tr[0], 2), round(tr[1], 2)],
                [round(min(iw, tr[0] + dx), 2), round(tr[1], 2)],
                [round(min(iw, br[0] + dx), 2), round(br[1], 2)],
                [round(br[0], 2), round(br[1], 2)],
            ]
        else:
            bl, br = prev_pts[3], prev_pts[2]
            dy = max(80.0, abs(prev_pts[3][1] - prev_pts[0][1]) * 0.8)
            ih = self.video_info.height - 1 if self.video_info else 1080
            new_pts = [
                [round(bl[0], 2), round(bl[1], 2)],
                [round(br[0], 2), round(br[1], 2)],
                [round(br[0], 2), round(min(ih, br[1] + dy), 2)],
                [round(bl[0], 2), round(min(ih, bl[1] + dy), 2)],
            ]
        self._active_region().src_points = new_pts
        self._load_active_region_into_ui()
        self._refresh_region_tree()
        self._refresh_summary_labels()
        self.var_status.set("已沿上一区域转折线生成初始锚点，请在左侧画面拖动调整四角至精确位置。")

    def _sync_density_all_regions(self):
        self._save_ui_to_active_region()
        cur = self._active_region()
        for r in self.regions:
            r.size_mode = "physical"
            r.physical_unit = cur.physical_unit
            r.pixels_per_unit = cur.pixels_per_unit
        self._refresh_region_tree()
        self._refresh_summary_labels()
        self.var_status.set(f"已将全部区域的像素密度统一为 {cur.pixels_per_unit} px/{cur.physical_unit}。")

    # ---------- Helpers & UI Updates ----------

    def _on_any_param_changed(self):
        if self._updating_ui:
            return
        self._save_ui_to_active_region()
        self._refresh_region_tree()
        self._refresh_summary_labels()

    def _update_mode_visibility(self):
        for frm in (self.frm_physical, self.frm_ratio, self.frm_pixels):
            frm.pack_forget()
        mode = self.var_size_mode.get()
        target = {"physical": self.frm_physical, "ratio": self.frm_ratio, "pixels": self.frm_pixels}[mode]
        children = self.frm_physical.master.winfo_children()
        target.pack(fill="x", after=children[0], pady=(2, 2))
        if not self._updating_ui:
            self._save_ui_to_active_region()
            self._refresh_region_tree()
            self._refresh_summary_labels()

    def _fit_current_view(self):
        idx = self.notebook.index("current")
        (self.src_canvas, self.prev_canvas, self.stitch_canvas)[idx].fit_to_view()

    def _toggle_overlay(self):
        g = self.var_show_grid.get()
        self.src_canvas.show_grid = g
        self.prev_canvas.show_grid = g
        self.stitch_canvas.show_grid = g
        self.src_canvas.show_magnifier = self.var_show_loupe.get()
        self.src_canvas.redraw()
        self.prev_canvas.redraw()
        self.stitch_canvas.redraw()

    def _on_tab_changed(self, _event=None):
        idx = self.notebook.index("current")
        if idx == 1:
            self._refresh_region_preview(switch_tab=False)
        elif idx == 2:
            self._refresh_stitched_preview(switch_tab=False)

    def _open_video(self):
        path = filedialog.askopenfilename(
            title="选择 GoPro 斜槽视频",
            filetypes=[
                ("视频文件", "*.mp4 *.mov *.avi *.mkv *.m4v *.mts *.mpg"),
                ("所有文件", "*.*"),
            ],
        )
        if not path:
            return
        try:
            info = probe_video(path)
            frame = read_video_frame(path, 0)
        except Exception as exc:
            messagebox.showerror("加载失败", str(exc))
            return

        self.video_info = info
        self.current_frame_idx = 0
        self.current_frame_bgr = frame

        self.var_video_path.set(Path(path).name)
        self.var_video_meta.set(
            f"分辨率: {info.width}×{info.height}  |  帧率: {info.fps:.3f} fps  |  "
            f"共 {info.frame_count} 帧 ({info.duration_sec:.1f}s)"
        )
        self._updating_ui = True
        self.frame_slider.configure(from_=0, to=max(0, info.frame_count - 1))
        self.frame_slider.set(0)
        self._updating_ui = False
        self.var_frame_label.set(f"帧: 0 / {info.frame_count - 1}")
        self.var_start_frame.set("0")
        self.var_end_frame.set(str(max(0, info.frame_count - 1)))

        default_out = str(Path(path).parent / f"{Path(path).stem}_rectified")
        self.var_out_dir.set(default_out)

        self.src_canvas.set_image_bgr(frame, reset_view=True)
        self.var_status.set("视频加载成功。请为当前区域标注 4 个锚点（双坡度斜槽可点击「双平面预设」）。")
        self._refresh_summary_labels()

    def _load_frame(self, idx: int):
        if self.video_info is None:
            return
        idx = max(0, min(int(idx), self.video_info.frame_count - 1))
        if idx == self.current_frame_idx and self.current_frame_bgr is not None:
            return
        try:
            frame = read_video_frame(self.video_info.path, idx)
        except Exception as exc:
            self.var_status.set(f"读取第 {idx} 帧失败: {exc}")
            return
        self.current_frame_idx = idx
        self.current_frame_bgr = frame
        self.var_frame_label.set(f"帧: {idx} / {self.video_info.frame_count - 1}")
        self.src_canvas.set_image_bgr(frame, reset_view=False)
        tab = self.notebook.index("current")
        if tab == 1:
            self._refresh_region_preview(switch_tab=False)
        elif tab == 2:
            self._refresh_stitched_preview(switch_tab=False)

    def _on_slider_move(self, val):
        if self._updating_ui or self.video_info is None:
            return
        idx = int(round(float(val)))
        if idx != self.current_frame_idx:
            self._load_frame(idx)

    def _step_frame(self, delta: int):
        if self.video_info is None:
            return
        new_idx = max(0, min(self.current_frame_idx + delta, self.video_info.frame_count - 1))
        self._updating_ui = True
        self.frame_slider.set(new_idx)
        self._updating_ui = False
        self._load_frame(new_idx)

    def _set_current_as_start(self):
        if self.video_info is not None:
            self.var_start_frame.set(str(self.current_frame_idx))

    def _set_current_as_end(self):
        if self.video_info is not None:
            self.var_end_frame.set(str(self.current_frame_idx))

    # ---------- Point Editing ----------

    def _on_canvas_points_changed(self, points: list[list[float]]):
        self._active_region().src_points = [[float(p[0]), float(p[1])] for p in points]
        self._updating_ui = True
        for i in range(4):
            if i < len(points):
                self.pt_vars[i][0].set(f"{points[i][0]:.2f}")
                self.pt_vars[i][1].set(f"{points[i][1]:.2f}")
            else:
                self.pt_vars[i][0].set("")
                self.pt_vars[i][1].set("")
        self._updating_ui = False
        self._suppress_overlay_redraw = True
        try:
            self._refresh_region_tree()
            self._refresh_summary_labels()
        finally:
            self._suppress_overlay_redraw = False

    def _apply_point_entries(self, _event=None):
        if self._updating_ui:
            return
        pts = []
        for i in range(4):
            sx = self.pt_vars[i][0].get().strip()
            sy = self.pt_vars[i][1].get().strip()
            if sx == "" and sy == "":
                continue
            try:
                pts.append([float(sx), float(sy)])
            except ValueError:
                return
        self._active_region().src_points = pts
        self.src_canvas.set_points(pts)
        self._refresh_region_tree()
        self._refresh_summary_labels()

    def _auto_order_points(self):
        reg = self._active_region()
        if len(reg.src_points) != 4:
            messagebox.showinfo("提示", "请先为当前区域选择满 4 个锚点后再排序。")
            return
        ordered = order_points_clockwise(reg.src_points)
        reg.src_points = ordered
        self.src_canvas.set_points(ordered)
        self._on_canvas_points_changed(ordered)

    def _undo_point(self):
        reg = self._active_region()
        if reg.src_points:
            reg.src_points.pop()
            self.src_canvas.set_points(reg.src_points)
            self._on_canvas_points_changed(reg.src_points)

    def _clear_points(self):
        self._active_region().src_points = []
        self.src_canvas.set_points([])
        self._on_canvas_points_changed([])

    def _auto_match_density(self):
        reg = self._active_region()
        if len(reg.src_points) != 4:
            messagebox.showinfo("提示", "请先为当前区域选择 4 个锚点。")
            return
        try:
            pw = float(self.var_phys_w.get())
            ph = float(self.var_phys_h.get())
        except ValueError:
            messagebox.showwarning("参数错误", "请先填写有效的实测物理宽高。")
            return
        ordered = order_points_clockwise(reg.src_points)
        density = estimate_native_density(ordered, pw, ph)
        self.var_px_per_unit.set(str(density))
        self._save_ui_to_active_region()
        self._refresh_region_tree()
        self._refresh_summary_labels()

    # ---------- Config Building & Serialization ----------

    def _key_from_display(self, mapping: dict, display_text: str, default_key: str) -> str:
        for k, v in mapping.items():
            if v[0] == display_text:
                return k
        return default_key

    def _key_from_value(self, mapping: dict, display_text: str, default_key: str) -> str:
        for k, v in mapping.items():
            if v == display_text:
                return k
        return default_key

    def _build_multi_config(self) -> MultiPlaneConfig:
        self._save_ui_to_active_region()

        def _i(var: tk.StringVar, default: int) -> int:
            try:
                return int(round(float(var.get().strip())))
            except ValueError:
                return default

        return MultiPlaneConfig(
            regions=[PlaneRegionConfig.from_dict(r.to_dict()) for r in self.regions],
            interpolation=self._key_from_display(INTERPOLATION_MODES, self.var_interp.get(), "cubic"),
            grayscale=self.var_grayscale.get(),
            start_frame=max(0, _i(self.var_start_frame, 0)),
            end_frame=max(0, _i(self.var_end_frame, 0)),
            frame_step=max(1, _i(self.var_frame_step, 1)),
            export_images=self.var_export_images.get(),
            image_format=self._key_from_display(IMAGE_FORMATS, self.var_img_fmt.get(), "tiff"),
            export_video=self.var_export_video.get(),
            video_codec=self._key_from_display(VIDEO_CODECS, self.var_vid_codec.get(), "raw_avi"),
            export_separate_regions=self.var_export_separate.get(),
            export_stitched=self.var_export_stitched.get(),
            stitch_direction=self._key_from_value(STITCH_DIRECTIONS, self.var_stitch_dir.get(), "horizontal"),
            stitch_align=self._key_from_value(STITCH_ALIGNMENTS, self.var_stitch_align.get(), "auto_seam"),
        )

    def _apply_multi_config_to_ui(self, cfg: MultiPlaneConfig):
        self._updating_ui = True
        try:
            self.regions = [PlaneRegionConfig.from_dict(r.to_dict()) for r in cfg.regions] or [PlaneRegionConfig()]
            self.active_region_idx = 0
            self.var_interp.set(INTERPOLATION_MODES.get(cfg.interpolation, INTERPOLATION_MODES["cubic"])[0])
            self.var_grayscale.set(cfg.grayscale)
            self.var_export_images.set(cfg.export_images)
            self.var_img_fmt.set(IMAGE_FORMATS.get(cfg.image_format, IMAGE_FORMATS["tiff"])[0])
            self.var_export_video.set(cfg.export_video)
            self.var_vid_codec.set(VIDEO_CODECS.get(cfg.video_codec, VIDEO_CODECS["raw_avi"])[0])
            self.var_export_separate.set(cfg.export_separate_regions)
            self.var_export_stitched.set(cfg.export_stitched)
            self.var_stitch_dir.set(STITCH_DIRECTIONS.get(cfg.stitch_direction, STITCH_DIRECTIONS["horizontal"]))
            self.var_stitch_align.set(STITCH_ALIGNMENTS.get(cfg.stitch_align, STITCH_ALIGNMENTS["auto_seam"]))
        finally:
            self._updating_ui = False
        self._load_active_region_into_ui()
        self._refresh_region_tree()
        self._refresh_summary_labels()

    def _save_config(self):
        path = filedialog.asksaveasfilename(
            title="保存标定配置 (支持单区域与多平面)",
            defaultextension=".json",
            filetypes=[("JSON 配置文件", "*.json")],
            initialfile="chute_multiplane_calibration.json",
        )
        if not path:
            return
        cfg = self._build_multi_config()
        Path(path).write_text(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        self.var_status.set(f"标定配置已保存: {Path(path).name}")

    def _load_config(self):
        path = filedialog.askopenfilename(
            title="加载标定配置",
            filetypes=[("JSON 配置文件", "*.json"), ("所有文件", "*.*")],
        )
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            cfg = MultiPlaneConfig.from_dict(data)
            self._apply_multi_config_to_ui(cfg)
            self.var_status.set(f"已加载标定配置 ({len(cfg.regions)} 个区域): {Path(path).name}")
        except Exception as exc:
            messagebox.showerror("加载失败", f"配置文件解析失败:\n{exc}")

    def _refresh_summary_labels(self):
        cfg = self._build_multi_config()
        reg = self._active_region()

        if len(reg.src_points) != 4:
            self.var_geom_summary.set(f"[{reg.name}] 已选 {len(reg.src_points)} / 4 个锚点")
        else:
            try:
                geom = compute_output_geometry(reg, ensure_even_for_video=cfg.export_video)
                scale_txt = (
                    f" | 标定: {geom['unit_per_pixel']:.4f} {geom['unit']}/px"
                    if geom["unit_per_pixel"] is not None
                    else ""
                )
                self.var_geom_summary.set(
                    f"[{reg.name}] 输出: {geom['out_w']} × {geom['out_h']} px{scale_txt}"
                    + (" | 导出区域: 自定义" if reg.export_mode == "custom" else "")
                )
            except Exception as exc:
                self.var_geom_summary.set(f"[{reg.name}] 参数提示: {exc}")

        self._refresh_export_overlay(redraw=not self._suppress_overlay_redraw)
        enabled = [r for r in cfg.regions if r.enabled]
        is_multi = len(enabled) >= 2

        # Stitch summary
        stitch_layout = None
        if is_multi and cfg.export_stitched:
            try:
                stitch_layout = compute_stitched_layout(
                    enabled,
                    direction=cfg.stitch_direction,
                    align=cfg.stitch_align,
                    ensure_even_for_video=cfg.export_video,
                )
                warn = f" | {' '.join(stitch_layout['warnings'])}" if stitch_layout["warnings"] else ""
                u_txt = (
                    f" | 统一标定 {stitch_layout['unified_unit_per_pixel']:.4f} {stitch_layout['unified_unit']}/px"
                    if stitch_layout["unified_unit_per_pixel"] is not None
                    else ""
                )
                self.var_stitch_summary.set(
                    f"拼接全景: {stitch_layout['out_w']} × {stitch_layout['out_h']} px{u_txt}{warn}"
                )
            except Exception as exc:
                self.var_stitch_summary.set(f"拼接预览待就绪: {exc}")
        elif not is_multi:
            self.var_stitch_summary.set("单区域模式（点击上方「双平面预设」或「+ 添加区域」可启用多平面拼接）")
        else:
            self.var_stitch_summary.set("已勾选多区域，可勾选方案 B 开启展开拼接。")

        # Estimate total disk size across all enabled output streams
        n_frames = 1
        if self.video_info is not None:
            s = max(0, min(cfg.start_frame, self.video_info.frame_count - 1))
            e = max(s, min(cfg.end_frame, self.video_info.frame_count - 1))
            n_frames = (e - s) // max(1, cfg.frame_step) + 1

        total_img_gb = 0.0
        total_vid_gb = 0.0
        valid_streams = 0
        do_sep = cfg.export_separate_regions or not is_multi
        if do_sep:
            for r in enabled:
                if len(r.src_points) == 4:
                    try:
                        g = compute_output_geometry(r, ensure_even_for_video=cfg.export_video)
                        est = estimate_export_sizes_gb(
                            g["out_w"], g["out_h"], n_frames, cfg.grayscale,
                            cfg.export_images, cfg.image_format, cfg.export_video, cfg.video_codec,
                        )
                        total_img_gb += est["images_gb"]
                        total_vid_gb += est["video_gb"]
                        valid_streams += 1
                    except Exception:
                        pass
        if is_multi and cfg.export_stitched and stitch_layout is not None:
            est = estimate_export_sizes_gb(
                stitch_layout["out_w"], stitch_layout["out_h"], n_frames, cfg.grayscale,
                cfg.export_images, cfg.image_format, cfg.export_video, cfg.video_codec,
            )
            total_img_gb += est["images_gb"]
            total_vid_gb += est["video_gb"]
            valid_streams += 1

        if valid_streams == 0:
            self.var_size_est.set("预估磁盘占用: 等待区域锚点完成")
        else:
            self.var_size_est.set(
                f"共导出 {n_frames} 帧 ({valid_streams} 路输出) | 预估占用: 图片 {total_img_gb:.2f} GB + "
                f"视频 {total_vid_gb:.2f} GB ≈ {total_img_gb + total_vid_gb:.2f} GB"
            )

    # ---------- Preview & Export ----------

    def _refresh_region_preview(self, switch_tab: bool = True):
        if self.current_frame_bgr is None:
            if switch_tab:
                messagebox.showinfo("提示", "请先加载视频文件。")
            return
        cfg = self._build_multi_config()
        reg = cfg.regions[self.active_region_idx]
        try:
            geom = compute_output_geometry(reg, ensure_even_for_video=cfg.export_video)
            rect = rectify_frame(
                self.current_frame_bgr,
                H=geom["H"],
                out_w=geom["out_w"],
                out_h=geom["out_h"],
                interpolation=cfg.interpolation,
                grayscale=cfg.grayscale,
            )
        except Exception as exc:
            if switch_tab:
                messagebox.showwarning("无法生成区域预览", f"[{reg.name}] {exc}")
            return

        self.prev_canvas.preview_inner_quad = geom["dst_quad"]
        self.prev_canvas.seam_lines = []
        self.prev_canvas.region_boxes = []
        self.prev_canvas.set_image_bgr(rect, reset_view=True)
        if switch_tab:
            self.notebook.select(1)

    def _refresh_stitched_preview(self, switch_tab: bool = True):
        if self.current_frame_bgr is None:
            if switch_tab:
                messagebox.showinfo("提示", "请先加载视频文件。")
            return
        cfg = self._build_multi_config()
        enabled = [r for r in cfg.regions if r.enabled]
        try:
            layout = compute_stitched_layout(
                enabled,
                direction=cfg.stitch_direction,
                align=cfg.stitch_align,
                ensure_even_for_video=cfg.export_video,
            )
            parts = []
            for pl in layout["placements"]:
                g = pl["geom"]
                parts.append(
                    rectify_frame(
                        self.current_frame_bgr,
                        H=g["H"],
                        out_w=g["out_w"],
                        out_h=g["out_h"],
                        interpolation=cfg.interpolation,
                        grayscale=cfg.grayscale,
                    )
                )
            stitched = compose_stitched_frame(parts, layout, grayscale=cfg.grayscale)
        except Exception as exc:
            if switch_tab:
                messagebox.showwarning("无法生成拼接预览", str(exc))
            return

        self.stitch_canvas.preview_inner_quad = None
        orient = "vertical" if layout["direction"] == "horizontal" else "horizontal"
        self.stitch_canvas.seam_lines = [(orient, float(c)) for c in layout["seam_coords"]]
        self.stitch_canvas.region_boxes = [
            (
                pl["name"],
                pl["x"],
                pl["y"],
                pl["w"],
                pl["h"],
                REGION_PALETTE[idx % len(REGION_PALETTE)],
            )
            for idx, pl in enumerate(layout["placements"])
        ]
        self.stitch_canvas.set_image_bgr(stitched, reset_view=True)
        if switch_tab:
            self.notebook.select(2)

    def _choose_output_dir(self):
        d = filedialog.askdirectory(title="选择导出目录")
        if d:
            self.var_out_dir.set(d)

    def _open_output_dir(self):
        target = self.last_output_dir or self.var_out_dir.get().strip()
        if target and os.path.isdir(target):
            if sys.platform.startswith("win"):
                os.startfile(target)  # type: ignore[attr-defined]
            else:
                import subprocess

                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", target])
        else:
            messagebox.showinfo("提示", "输出目录尚不存在。")

    def _start_export(self):
        if self.video_info is None:
            messagebox.showwarning("未加载视频", "请先打开需要矫正的视频文件。")
            return
        cfg = self._build_multi_config()
        enabled = [r for r in cfg.regions if r.enabled]
        if not enabled:
            messagebox.showwarning("无启用区域", "请至少启用 1 个区域。")
            return
        for r in enabled:
            valid, msg = validate_quad(r.src_points)
            if not valid:
                messagebox.showwarning("锚点无效", f"区域「{r.name}」: {msg}")
                return
        if not cfg.export_images and not cfg.export_video:
            messagebox.showwarning("未选择输出格式", "请至少勾选“导出无损图片序列”或“导出视频文件”。")
            return
        is_multi = len(enabled) >= 2
        if is_multi and not cfg.export_separate_regions and not cfg.export_stitched:
            messagebox.showwarning("未选择多平面方案", "请至少勾选“方案 A（分别导出各区域）”或“方案 B（导出展开拼接全景）”。")
            return

        out_dir = self.var_out_dir.get().strip()
        if not out_dir:
            messagebox.showwarning("未设置输出目录", "请选择输出文件夹。")
            return

        # Pre-validate geometry / stitch layout
        try:
            for r in enabled:
                compute_output_geometry(r, ensure_even_for_video=cfg.export_video)
            if is_multi and cfg.export_stitched:
                compute_stitched_layout(
                    enabled,
                    direction=cfg.stitch_direction,
                    align=cfg.stitch_align,
                    ensure_even_for_video=cfg.export_video,
                )
        except Exception as exc:
            messagebox.showwarning("参数错误", str(exc))
            return

        self.cancel_event.clear()
        self.btn_export.configure(state="disabled")
        self.btn_cancel.configure(state="normal")
        self.var_progress.set(0.0)
        self.var_status.set("正在初始化导出任务...")

        def _worker():
            try:
                result = export_multi_plane(
                    video_path=self.video_info.path,
                    output_dir=out_dir,
                    config=cfg,
                    progress_callback=self._on_export_progress,
                    cancel_event=self.cancel_event,
                )
                self.after(0, lambda: self._on_export_done(result))
            except Exception as exc:
                self.after(0, lambda e=exc: self._on_export_error(e))

        self.export_thread = threading.Thread(target=_worker, daemon=True)
        self.export_thread.start()

    def _cancel_export(self):
        self.cancel_event.set()
        self.var_status.set("正在取消，等待当前帧写入完成...")
        self.btn_cancel.configure(state="disabled")

    def _on_export_progress(self, done: int, total: int, fps_proc: float, eta_sec: float):
        pct = 100.0 * done / max(1, total)
        msg = f"处理中: {done} / {total} 帧 ({pct:.1f}%) | 速度 {fps_proc:.1f} fps | 预计剩余 {eta_sec:.1f}s"
        self.after(0, lambda: (self.var_progress.set(pct), self.var_status.set(msg)))

    def _on_export_done(self, result: dict):
        self.btn_export.configure(state="normal")
        self.btn_cancel.configure(state="disabled")
        self.last_output_dir = result["output_dir"]
        if result["cancelled"]:
            self.var_status.set(f"已取消，已写入 {result['written_frames']} 帧。")
            return
        self.var_progress.set(100.0)
        self.var_status.set(
            f"导出完成！共 {result['written_frames']} 帧，耗时 {result['elapsed_sec']:.1f}s。"
        )
        details = [
            f"输出目录: {result['output_dir']}",
            f"PIVlab 标定信息: {Path(result['metadata_path']).name}",
        ]
        for reg_res in result.get("regions", []):
            ow, oh = reg_res["output_resolution"]
            details.append(f"• 独立区域 [{reg_res['name']}] ({ow}×{oh} px)")
            if reg_res.get("image_sequence_dir"):
                details.append(f"    图片: {Path(reg_res['image_sequence_dir']).name}")
            if reg_res.get("video_file"):
                details.append(f"    视频: {Path(reg_res['video_file']).name}")
        st = result.get("stitched")
        if st:
            ow, oh = st["output_resolution"]
            details.append(f"• 展开拼接全景 ({ow}×{oh} px, 转折线={st['seam_coords_px']})")
            if st.get("image_sequence_dir"):
                details.append(f"    图片: {Path(st['image_sequence_dir']).name}")
            if st.get("video_file"):
                details.append(f"    视频: {Path(st['video_file']).name}")
            if st.get("pivlab_mask_file"):
                details.append(f"    掩膜: {Path(st['pivlab_mask_file']).name}")
        messagebox.showinfo("导出完成", "\n".join(details))

    def _on_export_error(self, exc: Exception):
        self.btn_export.configure(state="normal")
        self.btn_cancel.configure(state="disabled")
        self.var_status.set(f"导出失败: {exc}")
        messagebox.showerror("导出出错", str(exc))


def _selftest() -> int:
    """Headless smoke test (CI on the packaged exe). Result goes to stdout and, if set, $RECTIFIER_SELFTEST_LOG."""
    try:
        code, msg = _selftest_impl()
    except Exception as exc:  # never raise: a windowed exe would pop up a blocking error dialog
        code, msg = 1, f"SELFTEST FAIL: {type(exc).__name__}: {exc}"
    print(msg)
    log = os.environ.get("RECTIFIER_SELFTEST_LOG")
    if log:
        Path(log).write_text(msg + "\n", encoding="utf-8")
    return code


def _selftest_impl() -> tuple[int, str]:
    import tempfile

    from rectifier_core import MultiPlaneConfig as _Cfg, PlaneRegionConfig as _Reg, find_ffmpeg_executable

    ffmpeg = find_ffmpeg_executable()
    if not ffmpeg:
        return 1, "SELFTEST FAIL: ffmpeg not found"
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "in.avi")
        writer = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 240))
        for i in range(5):
            frame = np.full((240, 320, 3), 40 + 20 * i, np.uint8)
            cv2.rectangle(frame, (100, 80), (220, 180), (255, 255, 255), -1)
            writer.write(frame)
        writer.release()
        reg = _Reg(
            src_points=[[100, 80], [220, 80], [220, 180], [100, 180]],
            size_mode="pixels", pixel_width=120, pixel_height=100,
            export_mode="custom", export_rect=[-0.5, -0.5, 1.5, 1.5],
        )
        cfg = _Cfg(regions=[reg], end_frame=4, export_images=True, export_video=True, video_codec="raw_avi")
        res = export_multi_plane(src, os.path.join(tmp, "out"), cfg)
        ok = res["written_frames"] == 5 and (res["out_w"], res["out_h"]) == (240, 200)
        ok = ok and bool(res["video_path"]) and os.path.getsize(res["video_path"]) > 0
        msg = f"SELFTEST {'OK' if ok else 'FAIL'}: {res['written_frames']} frames, {res['out_w']}x{res['out_h']}"
        return (0 if ok else 1), msg


def main():
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    _enable_windows_dpi_awareness()
    app = RectifierApp()
    app.mainloop()


if __name__ == "__main__":
    main()
