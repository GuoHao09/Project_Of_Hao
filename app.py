"""Interactive GUI tool for GoPro Linear chute video perspective rectification (PIVlab ready)."""

from __future__ import annotations

import ctypes
import json
import os
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

from rectifier_core import (
    IMAGE_FORMATS,
    INTERPOLATION_MODES,
    VIDEO_CODECS,
    RectificationConfig,
    VideoInfo,
    compute_output_geometry,
    estimate_export_sizes_gb,
    estimate_native_density,
    export_rectified,
    order_points_clockwise,
    probe_video,
    read_video_frame,
    rectify_frame,
    validate_quad,
)


POINT_LABELS = ["1: 左上 (TL)", "2: 右上 (TR)", "3: 右下 (BR)", "4: 左下 (BL)"]
POINT_COLORS = ["#ff4d4f", "#52c41a", "#1890ff", "#faad14"]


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

    def __init__(self, parent, width: int = 390, **kwargs):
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
    """Zoomable, pannable image canvas with optional 4-point quad editor and magnifier."""

    def __init__(
        self,
        parent,
        interactive_points: bool = False,
        on_points_changed=None,
        **kwargs,
    ):
        super().__init__(parent, bg="#1e1e1e", highlightthickness=0, **kwargs)
        self.interactive_points = interactive_points
        self.on_points_changed = on_points_changed

        self.frame_rgb: Optional[np.ndarray] = None
        self.points: list[list[float]] = []
        self.show_grid: bool = True
        self.show_magnifier: bool = interactive_points
        self.preview_inner_quad: Optional[np.ndarray] = None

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
            # In preview mode, left-drag also pans for convenience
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

    def set_points(self, points: list[list[float]]) -> None:
        self.points = [[float(p[0]), float(p[1])] for p in points]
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

    def _clamp_img_xy(self, x: float, y: float) -> tuple[float, float]:
        if self.frame_rgb is None:
            return x, y
        ih, iw = self.frame_rgb.shape[:2]
        return max(0.0, min(float(iw - 1), x)), max(0.0, min(float(ih - 1), y))

    def _on_left_down(self, event):
        if self.frame_rgb is None:
            return
        hit = self._find_hit_point(event.x, event.y)
        if hit is not None:
            self._drag_pt_idx = hit
            self._hover_img_xy = (self.points[hit][0], self.points[hit][1])
            self.redraw()
            return
        if len(self.points) < 4:
            ix, iy = self.canvas_to_img(event.x, event.y)
            ih, iw = self.frame_rgb.shape[:2]
            if 0 <= ix <= iw and 0 <= iy <= ih:
                ix, iy = self._clamp_img_xy(ix, iy)
                self.points.append([round(ix, 2), round(iy, 2)])
                self._drag_pt_idx = len(self.points) - 1
                self._hover_img_xy = (ix, iy)
                self._notify_points()
                self.redraw()

    def _on_left_drag(self, event):
        if self._drag_pt_idx is None or self.frame_rgb is None:
            return
        ix, iy = self.canvas_to_img(event.x, event.y)
        ix, iy = self._clamp_img_xy(ix, iy)
        self.points[self._drag_pt_idx] = [round(ix, 2), round(iy, 2)]
        self._hover_img_xy = (ix, iy)
        self._notify_points()
        self.redraw()

    def _on_left_up(self, _event):
        self._drag_pt_idx = None

    def _on_mouse_move(self, event):
        if self.frame_rgb is None:
            return
        ix, iy = self.canvas_to_img(event.x, event.y)
        ih, iw = self.frame_rgb.shape[:2]
        if 0 <= ix < iw and 0 <= iy < ih:
            self._hover_img_xy = (ix, iy)
            hit = self._find_hit_point(event.x, event.y)
            self.configure(cursor="hand2" if hit is not None else "crosshair")
            if self.show_magnifier:
                self._draw_magnifier()
        else:
            self._hover_img_xy = None
            self.configure(cursor="")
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
            msg = (
                "点击右侧「打开视频文件」加载斜槽视频\n\n"
                "操作提示：\n"
                "• 左键点击：依次放置 4 个锚点（左上→右上→右下→左下），可拖动微调\n"
                "• 鼠标滚轮：缩放画面  |  右键拖动：平移画面"
                if self.interactive_points
                else "点击「刷新矫正预览」查看透视矫正后的矩形画面"
            )
            self.create_text(
                cw / 2, ch / 2, text=msg, fill="#bbbbbb", font=("Microsoft YaHei UI", 11), justify="center"
            )
            return

        cw = max(1, self.winfo_width())
        ch = max(1, self.winfo_height())
        ih, iw = self.frame_rgb.shape[:2]

        # Crop only the visible image rectangle for crisp & fast rendering even at 15x zoom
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
            self._draw_quad_overlay()
            if self.show_magnifier and self._hover_img_xy is not None:
                self._draw_magnifier()
        else:
            self._draw_preview_overlay()

    def _draw_quad_overlay(self) -> None:
        n = len(self.points)
        if n == 0:
            return

        # Draw projected perspective grid if 4 valid points exist
        if n == 4 and self.show_grid:
            valid, _ = validate_quad(self.points)
            if valid:
                unit_sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
                quad = np.array(self.points, dtype=np.float32)
                H_inv = cv2.getPerspectiveTransform(unit_sq, quad)
                steps = 6
                for i in range(1, steps):
                    t = i / steps
                    # Horizontal grid line
                    p_a = cv2.perspectiveTransform(np.array([[[0.0, t]]], dtype=np.float32), H_inv)[0, 0]
                    p_b = cv2.perspectiveTransform(np.array([[[1.0, t]]], dtype=np.float32), H_inv)[0, 0]
                    ax, ay = self.img_to_canvas(p_a[0], p_a[1])
                    bx, by = self.img_to_canvas(p_b[0], p_b[1])
                    self.create_line(ax, ay, bx, by, fill="#00e5ff", width=1, dash=(4, 4))
                    # Vertical grid line
                    p_c = cv2.perspectiveTransform(np.array([[[t, 0.0]]], dtype=np.float32), H_inv)[0, 0]
                    p_d = cv2.perspectiveTransform(np.array([[[t, 1.0]]], dtype=np.float32), H_inv)[0, 0]
                    cx, cy = self.img_to_canvas(p_c[0], p_c[1])
                    dx, dy = self.img_to_canvas(p_d[0], p_d[1])
                    self.create_line(cx, cy, dx, dy, fill="#00e5ff", width=1, dash=(4, 4))

        # Draw polygon edges
        canvas_pts = [self.img_to_canvas(p[0], p[1]) for p in self.points]
        for i in range(n - 1):
            self.create_line(
                canvas_pts[i][0], canvas_pts[i][1],
                canvas_pts[i + 1][0], canvas_pts[i + 1][1],
                fill="#00ff88", width=2,
            )
        if n == 4:
            self.create_line(
                canvas_pts[3][0], canvas_pts[3][1],
                canvas_pts[0][0], canvas_pts[0][1],
                fill="#00ff88", width=2,
            )

        # Draw anchor markers
        for idx, (sx, sy) in enumerate(canvas_pts):
            color = POINT_COLORS[idx % len(POINT_COLORS)]
            r = 7
            self.create_oval(sx - r, sy - r, sx + r, sy + r, outline="#ffffff", width=2, fill=color)
            self.create_line(sx - 12, sy, sx - 4, sy, fill="#ffffff", width=1)
            self.create_line(sx + 4, sy, sx + 12, sy, fill="#ffffff", width=1)
            self.create_line(sx, sy - 12, sx, sy - 4, fill="#ffffff", width=1)
            self.create_line(sx, sy + 4, sx, sy + 12, fill="#ffffff", width=1)
            tag = f"P{idx + 1}"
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

    def _draw_magnifier(self) -> None:
        self.delete("loupe")
        if self.frame_rgb is None or self._hover_img_xy is None:
            return
        cw = self.winfo_width()
        if cw < 220:
            return

        ix, iy = self._hover_img_xy
        ih, iw = self.frame_rgb.shape[:2]
        half = 16  # 33x33 source pixel window zoomed ~5x -> 165x165 loupe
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
    """Main desktop GUI window."""

    def __init__(self):
        super().__init__()
        self.title("斜槽视频透视畸变矫正工具 (GoPro Linear → PIVlab 无损导出)")
        self.geometry("1380x860")
        self.minsize(1120, 720)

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

        self._init_vars()
        self._build_layout()
        self._update_mode_visibility()
        self._refresh_summary_labels()

    def _init_vars(self):
        self.var_video_path = tk.StringVar(value="未加载视频")
        self.var_video_meta = tk.StringVar(value="分辨率: --  |  帧率: --  |  总帧数: --")
        self.var_frame_idx = tk.IntVar(value=0)
        self.var_frame_label = tk.StringVar(value="帧: 0 / 0")
        self.var_show_grid = tk.BooleanVar(value=True)
        self.var_show_loupe = tk.BooleanVar(value=True)

        self.pt_vars = [(tk.StringVar(value=""), tk.StringVar(value="")) for _ in range(4)]

        # Geometry settings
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

        self.var_interp = tk.StringVar(value=INTERPOLATION_MODES["cubic"][0])
        self.var_grayscale = tk.BooleanVar(value=False)

        # Frame range
        self.var_start_frame = tk.StringVar(value="0")
        self.var_end_frame = tk.StringVar(value="0")
        self.var_frame_step = tk.StringVar(value="1")

        # Output
        self.var_out_dir = tk.StringVar(value="")
        self.var_export_images = tk.BooleanVar(value=True)
        self.var_img_fmt = tk.StringVar(value=IMAGE_FORMATS["tiff"][0])
        self.var_export_video = tk.BooleanVar(value=True)
        self.var_vid_codec = tk.StringVar(value=VIDEO_CODECS["raw_avi"][0])

        # Status
        self.var_geom_summary = tk.StringVar(value="输出尺寸: 等待选择 4 个锚点")
        self.var_size_est = tk.StringVar(value="预估磁盘占用: --")
        self.var_status = tk.StringVar(value="就绪。请先打开视频并选择 4 个锚点。")
        self.var_progress = tk.DoubleVar(value=0.0)

        # Auto-refresh summary when geometry/export vars change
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
            self.var_grayscale,
            self.var_start_frame,
            self.var_end_frame,
            self.var_frame_step,
            self.var_export_images,
            self.var_img_fmt,
            self.var_export_video,
            self.var_vid_codec,
        ):
            v.trace_add("write", lambda *_: self._refresh_summary_labels())

    def _build_layout(self):
        main_pane = ttk.Panedwindow(self, orient="horizontal")
        main_pane.pack(fill="both", expand=True, padx=6, pady=6)

        # ===== LEFT PANEL: Viewports & Timeline =====
        left_frame = ttk.Frame(main_pane)
        main_pane.add(left_frame, weight=3)

        # Top toolbar over canvas
        toolbar = ttk.Frame(left_frame)
        toolbar.pack(fill="x", pady=(0, 4))
        ttk.Button(toolbar, text="适应窗口", command=self._fit_current_view).pack(side="left", padx=2)
        ttk.Checkbutton(
            toolbar, text="显示辅助网格", variable=self.var_show_grid, command=self._toggle_overlay
        ).pack(side="left", padx=8)
        ttk.Checkbutton(
            toolbar, text="选点放大镜", variable=self.var_show_loupe, command=self._toggle_overlay
        ).pack(side="left", padx=4)
        ttk.Button(toolbar, text="刷新矫正预览", command=self._refresh_preview).pack(side="right", padx=2)

        # Notebook with Source & Rectified Preview tabs
        self.notebook = ttk.Notebook(left_frame)
        self.notebook.pack(fill="both", expand=True)
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        tab_src = ttk.Frame(self.notebook)
        tab_prev = ttk.Frame(self.notebook)
        self.notebook.add(tab_src, text="  1. 原视频选点 (锚点标注)  ")
        self.notebook.add(tab_prev, text="  2. 矫正矩形效果预览  ")

        self.src_canvas = ImageViewport(
            tab_src, interactive_points=True, on_points_changed=self._on_canvas_points_changed
        )
        self.src_canvas.pack(fill="both", expand=True)

        self.prev_canvas = ImageViewport(tab_prev, interactive_points=False)
        self.prev_canvas.pack(fill="both", expand=True)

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
        right_scroll = ScrollableFrame(main_pane, width=410)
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

        # 2. 4 Anchor Points
        sec_pts = ttk.LabelFrame(ctrl, text="2. 4 个锚点坐标 (左上→右上→右下→左下)", style="Section.TLabelframe", padding=8)
        sec_pts.pack(fill="x", padx=4, pady=4)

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
        ttk.Button(row_pb2, text="保存标定配置 (JSON)", command=self._save_config).pack(side="left", padx=2)
        ttk.Button(row_pb2, text="加载标定配置 (JSON)", command=self._load_config).pack(side="left", padx=2)

        # 3. Target Rectangle Proportion & Resolution
        sec_geo = ttk.LabelFrame(ctrl, text="3. 矫正后矩形比例与分辨率", style="Section.TLabelframe", padding=8)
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

        # Margin & Interpolation
        margin_row = ttk.Frame(sec_geo)
        margin_row.pack(fill="x", pady=(6, 2))
        ttk.Label(margin_row, text="外扩边距(%):").pack(side="left")
        for lbl_txt, var in (
            ("上", self.var_margin_t),
            ("下", self.var_margin_b),
            ("左", self.var_margin_l),
            ("右", self.var_margin_r),
        ):
            ttk.Label(margin_row, text=lbl_txt).pack(side="left", padx=(6, 1))
            ttk.Entry(margin_row, textvariable=var, width=4).pack(side="left")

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
            sec_geo, textvariable=self.var_geom_summary, foreground="#0066cc", font=("Microsoft YaHei UI", 9, "bold")
        ).pack(anchor="w", pady=(6, 0))

        # 4. Frame Range & Color
        sec_rng = ttk.LabelFrame(ctrl, text="4. 帧范围与色彩", style="Section.TLabelframe", padding=8)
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

        # 5. Export Settings
        sec_exp = ttk.LabelFrame(ctrl, text="5. 无损导出设置 (可同时输出图片与视频)", style="Section.TLabelframe", padding=8)
        sec_exp.pack(fill="x", padx=4, pady=4)

        out_row = ttk.Frame(sec_exp)
        out_row.pack(fill="x", pady=(0, 6))
        ttk.Label(out_row, text="输出目录:").pack(side="left")
        ttk.Entry(out_row, textvariable=self.var_out_dir).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(out_row, text="浏览...", width=7, command=self._choose_output_dir).pack(side="left")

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

        ttk.Label(sec_exp, textvariable=self.var_size_est, foreground="#8c5400").pack(anchor="w")

        # 6. Actions & Progress
        sec_run = ttk.LabelFrame(ctrl, text="6. 执行导出", style="Section.TLabelframe", padding=8)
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
        ttk.Label(sec_run, textvariable=self.var_status, wraplength=360).pack(anchor="w")

    # ---------- Helpers & UI Updates ----------

    def _update_mode_visibility(self):
        for frm in (self.frm_physical, self.frm_ratio, self.frm_pixels):
            frm.pack_forget()
        mode = self.var_size_mode.get()
        target = {"physical": self.frm_physical, "ratio": self.frm_ratio, "pixels": self.frm_pixels}[mode]
        # Pack immediately after mode_row (which is the first child of sec_geo)
        children = self.frm_physical.master.winfo_children()
        target.pack(fill="x", after=children[0], pady=(2, 2))
        self._refresh_summary_labels()

    def _fit_current_view(self):
        if self.notebook.index("current") == 0:
            self.src_canvas.fit_to_view()
        else:
            self.prev_canvas.fit_to_view()

    def _toggle_overlay(self):
        self.src_canvas.show_grid = self.var_show_grid.get()
        self.prev_canvas.show_grid = self.var_show_grid.get()
        self.src_canvas.show_magnifier = self.var_show_loupe.get()
        self.src_canvas.redraw()
        self.prev_canvas.redraw()

    def _on_tab_changed(self, _event=None):
        if self.notebook.index("current") == 1:
            self._refresh_preview(switch_tab=False)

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
        self.var_status.set("视频加载成功。请在左侧画面上依次点击 4 个锚点（左上→右上→右下→左下）。")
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
        if self.notebook.index("current") == 1:
            self._refresh_preview(switch_tab=False)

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
        self._updating_ui = True
        for i in range(4):
            if i < len(points):
                self.pt_vars[i][0].set(f"{points[i][0]:.2f}")
                self.pt_vars[i][1].set(f"{points[i][1]:.2f}")
            else:
                self.pt_vars[i][0].set("")
                self.pt_vars[i][1].set("")
        self._updating_ui = False
        self._refresh_summary_labels()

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
        self.src_canvas.set_points(pts)
        self._refresh_summary_labels()

    def _auto_order_points(self):
        if len(self.src_canvas.points) != 4:
            messagebox.showinfo("提示", "请先选择满 4 个锚点后再排序。")
            return
        ordered = order_points_clockwise(self.src_canvas.points)
        self.src_canvas.set_points(ordered)
        self._on_canvas_points_changed(ordered)

    def _undo_point(self):
        if self.src_canvas.points:
            self.src_canvas.points.pop()
            self.src_canvas.redraw()
            self._on_canvas_points_changed(self.src_canvas.points)

    def _clear_points(self):
        self.src_canvas.set_points([])
        self._on_canvas_points_changed([])

    def _auto_match_density(self):
        if len(self.src_canvas.points) != 4:
            messagebox.showinfo("提示", "请先在画面中选择 4 个锚点。")
            return
        try:
            pw = float(self.var_phys_w.get())
            ph = float(self.var_phys_h.get())
        except ValueError:
            messagebox.showwarning("参数错误", "请先填写有效的实测物理宽高。")
            return
        ordered = order_points_clockwise(self.src_canvas.points)
        density = estimate_native_density(ordered, pw, ph)
        self.var_px_per_unit.set(str(density))
        self._refresh_summary_labels()

    # ---------- Config Building & Serialization ----------

    def _key_from_display(self, mapping: dict, display_text: str, default_key: str) -> str:
        for k, v in mapping.items():
            if v[0] == display_text:
                return k
        return default_key

    def _build_config(self) -> RectificationConfig:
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

        return RectificationConfig(
            src_points=[[float(p[0]), float(p[1])] for p in self.src_canvas.points],
            size_mode=self.var_size_mode.get(),
            physical_width=_f(self.var_phys_w, 200.0),
            physical_height=_f(self.var_phys_h, 800.0),
            physical_unit=self.var_phys_unit.get(),
            pixels_per_unit=_f(self.var_px_per_unit, 2.0),
            ratio_w=_f(self.var_ratio_w, 1.0),
            ratio_h=_f(self.var_ratio_h, 4.0),
            ratio_ref_axis=self.var_ratio_axis.get(),
            ratio_ref_pixels=_i(self.var_ratio_px, 800),
            pixel_width=_i(self.var_px_w, 800),
            pixel_height=_i(self.var_px_h, 1600),
            margin_top_pct=max(0.0, _f(self.var_margin_t, 0.0)),
            margin_bottom_pct=max(0.0, _f(self.var_margin_b, 0.0)),
            margin_left_pct=max(0.0, _f(self.var_margin_l, 0.0)),
            margin_right_pct=max(0.0, _f(self.var_margin_r, 0.0)),
            interpolation=self._key_from_display(INTERPOLATION_MODES, self.var_interp.get(), "cubic"),
            grayscale=self.var_grayscale.get(),
            start_frame=max(0, _i(self.var_start_frame, 0)),
            end_frame=max(0, _i(self.var_end_frame, 0)),
            frame_step=max(1, _i(self.var_frame_step, 1)),
            export_images=self.var_export_images.get(),
            image_format=self._key_from_display(IMAGE_FORMATS, self.var_img_fmt.get(), "tiff"),
            export_video=self.var_export_video.get(),
            video_codec=self._key_from_display(VIDEO_CODECS, self.var_vid_codec.get(), "raw_avi"),
        )

    def _apply_config_to_ui(self, cfg: RectificationConfig):
        self.src_canvas.set_points(cfg.src_points)
        self._on_canvas_points_changed(cfg.src_points)
        self.var_size_mode.set(cfg.size_mode)
        self.var_phys_w.set(str(cfg.physical_width))
        self.var_phys_h.set(str(cfg.physical_height))
        self.var_phys_unit.set(cfg.physical_unit)
        self.var_px_per_unit.set(str(cfg.pixels_per_unit))
        self.var_ratio_w.set(str(cfg.ratio_w))
        self.var_ratio_h.set(str(cfg.ratio_h))
        self.var_ratio_axis.set(cfg.ratio_ref_axis)
        self.var_ratio_px.set(str(cfg.ratio_ref_pixels))
        self.var_px_w.set(str(cfg.pixel_width))
        self.var_px_h.set(str(cfg.pixel_height))
        self.var_margin_t.set(str(cfg.margin_top_pct))
        self.var_margin_b.set(str(cfg.margin_bottom_pct))
        self.var_margin_l.set(str(cfg.margin_left_pct))
        self.var_margin_r.set(str(cfg.margin_right_pct))
        self.var_interp.set(INTERPOLATION_MODES.get(cfg.interpolation, INTERPOLATION_MODES["cubic"])[0])
        self.var_grayscale.set(cfg.grayscale)
        self.var_export_images.set(cfg.export_images)
        self.var_img_fmt.set(IMAGE_FORMATS.get(cfg.image_format, IMAGE_FORMATS["tiff"])[0])
        self.var_export_video.set(cfg.export_video)
        self.var_vid_codec.set(VIDEO_CODECS.get(cfg.video_codec, VIDEO_CODECS["raw_avi"])[0])
        self._update_mode_visibility()
        self._refresh_summary_labels()

    def _save_config(self):
        path = filedialog.asksaveasfilename(
            title="保存标定配置",
            defaultextension=".json",
            filetypes=[("JSON 配置文件", "*.json")],
            initialfile="chute_calibration.json",
        )
        if not path:
            return
        cfg = self._build_config()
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
            cfg = RectificationConfig.from_dict(data)
            self._apply_config_to_ui(cfg)
            self.var_status.set(f"已加载标定配置: {Path(path).name}")
        except Exception as exc:
            messagebox.showerror("加载失败", f"配置文件解析失败:\n{exc}")

    def _refresh_summary_labels(self):
        cfg = self._build_config()
        if len(cfg.src_points) != 4:
            self.var_geom_summary.set(f"已选 {len(cfg.src_points)} / 4 个锚点")
            self.var_size_est.set("预估磁盘占用: 等待锚点完成")
            return
        try:
            geom = compute_output_geometry(cfg, ensure_even_for_video=cfg.export_video)
        except Exception as exc:
            self.var_geom_summary.set(f"参数提示: {exc}")
            self.var_size_est.set("预估磁盘占用: --")
            return

        scale_txt = (
            f" | 标定: {geom['unit_per_pixel']:.4f} {geom['unit']}/px"
            if geom["unit_per_pixel"] is not None
            else ""
        )
        self.var_geom_summary.set(
            f"输出尺寸: {geom['out_w']} × {geom['out_h']} px{scale_txt}"
        )

        n_frames = 1
        if self.video_info is not None:
            s = max(0, min(cfg.start_frame, self.video_info.frame_count - 1))
            e = max(s, min(cfg.end_frame, self.video_info.frame_count - 1))
            n_frames = (e - s) // max(1, cfg.frame_step) + 1

        est = estimate_export_sizes_gb(
            geom["out_w"],
            geom["out_h"],
            n_frames,
            cfg.grayscale,
            cfg.export_images,
            cfg.image_format,
            cfg.export_video,
            cfg.video_codec,
        )
        self.var_size_est.set(
            f"共导出 {n_frames} 帧 | 预估占用: 图片 {est['images_gb']:.2f} GB + "
            f"视频 {est['video_gb']:.2f} GB ≈ {est['total_gb']:.2f} GB"
        )

    # ---------- Preview & Export ----------

    def _refresh_preview(self, switch_tab: bool = True):
        if self.current_frame_bgr is None:
            if switch_tab:
                messagebox.showinfo("提示", "请先加载视频文件。")
            return
        cfg = self._build_config()
        try:
            geom = compute_output_geometry(cfg, ensure_even_for_video=cfg.export_video)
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
                messagebox.showwarning("无法生成预览", str(exc))
            return

        self.prev_canvas.preview_inner_quad = geom["dst_quad"]
        self.prev_canvas.set_image_bgr(rect, reset_view=True)
        if switch_tab:
            self.notebook.select(1)

    def _choose_output_dir(self):
        d = filedialog.askdirectory(title="选择导出目录")
        if d:
            self.var_out_dir.set(d)

    def _open_output_dir(self):
        target = self.last_output_dir or self.var_out_dir.get().strip()
        if target and os.path.isdir(target):
            os.startfile(target)
        else:
            messagebox.showinfo("提示", "输出目录尚不存在。")

    def _start_export(self):
        if self.video_info is None:
            messagebox.showwarning("未加载视频", "请先打开需要矫正的视频文件。")
            return
        cfg = self._build_config()
        valid, msg = validate_quad(cfg.src_points)
        if not valid:
            messagebox.showwarning("锚点无效", msg)
            return
        if not cfg.export_images and not cfg.export_video:
            messagebox.showwarning("未选择输出", "请至少勾选“导出无损图片序列”或“导出视频文件”。")
            return
        out_dir = self.var_out_dir.get().strip()
        if not out_dir:
            messagebox.showwarning("未设置输出目录", "请选择输出文件夹。")
            return

        try:
            compute_output_geometry(cfg, ensure_even_for_video=cfg.export_video)
        except Exception as exc:
            messagebox.showwarning("几何参数错误", str(exc))
            return

        self.cancel_event.clear()
        self.btn_export.configure(state="disabled")
        self.btn_cancel.configure(state="normal")
        self.var_progress.set(0.0)
        self.var_status.set("正在初始化导出任务...")

        def _worker():
            try:
                result = export_rectified(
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
            f"导出完成！共 {result['written_frames']} 帧 ({result['out_w']}×{result['out_h']} px)，"
            f"耗时 {result['elapsed_sec']:.1f}s。"
        )
        details = [
            f"输出目录: {result['output_dir']}",
            f"PIVlab 标定信息: {Path(result['metadata_path']).name}",
        ]
        if result["image_dir"]:
            details.append(f"图片序列目录: {Path(result['image_dir']).name}")
        if result["video_path"]:
            details.append(f"视频文件: {Path(result['video_path']).name}")
        messagebox.showinfo("导出完成", "\n".join(details))

    def _on_export_error(self, exc: Exception):
        self.btn_export.configure(state="normal")
        self.btn_cancel.configure(state="disabled")
        self.var_status.set(f"导出失败: {exc}")
        messagebox.showerror("导出出错", str(exc))


def main():
    _enable_windows_dpi_awareness()
    app = RectifierApp()
    app.mainloop()


if __name__ == "__main__":
    main()
