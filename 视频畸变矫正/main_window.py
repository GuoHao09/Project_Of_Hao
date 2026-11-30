"""Qt (PySide6) main window for the chute video rectification tool (single & multi-plane, PIVlab-ready export)."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import QObject, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from qt_viewport import POINT_COLORS, ImageViewport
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
HINT_STYLE = "color: #666666;"
BLUE_STYLE = "color: #1565c0; font-weight: bold;"
APP_QSS = """
QGroupBox {
    font-weight: bold;
    border: 1px solid palette(mid);
    border-radius: 5px;
    margin-top: 8px;
    padding-top: 8px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
}
"""


class _NoWheelComboBox(QComboBox):
    """ComboBox that ignores accidental mouse-wheel scrolling while browsing the scrollable sidebar."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event):
        if self.view().isVisible():
            super().wheelEvent(event)
        else:
            event.ignore()


class _ExportBridge(QObject):
    """Thread-safe signals from the export worker thread to the GUI thread."""

    progress = Signal(int, int, float, float)
    finished = Signal(object)
    failed = Signal(str)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("斜槽视频透视畸变矫正工具 (支持单平面 / 多平面双区域展开 · PIVlab 无损导出)")
        self.resize(1460, 900)
        self.setMinimumSize(1160, 720)
        self.setStyleSheet(APP_QSS)

        self.video_info: Optional[VideoInfo] = None
        self.current_frame_idx = 0
        self.current_frame_bgr: Optional[np.ndarray] = None
        self.cancel_event = threading.Event()
        self.export_thread: Optional[threading.Thread] = None
        self.last_output_dir: Optional[str] = None
        self._updating_ui = True  # suppress change handlers while the UI is being built

        self.regions: list[PlaneRegionConfig] = [PlaneRegionConfig(name="区域1_斜槽")]
        self.active_region_idx = 0

        self._bridge = _ExportBridge()
        self._bridge.progress.connect(self._on_export_progress)
        self._bridge.finished.connect(self._on_export_done)
        self._bridge.failed.connect(self._on_export_error)

        self._build_ui()
        self._updating_ui = False
        self._load_active_region_into_ui()
        self._refresh_region_tree()
        self._sync_canvas_regions()
        self._refresh_summary_labels()

    # ====================================================================== UI construction

    @staticmethod
    def _edit(text: str = "", width: int = 72) -> QLineEdit:
        e = QLineEdit(text)
        e.setFixedWidth(width)
        return e

    @staticmethod
    def _combo(items: list[tuple[str, str]]) -> QComboBox:
        cb = _NoWheelComboBox()
        for label, key in items:
            cb.addItem(label, key)
        return cb

    @staticmethod
    def _hint(text: str) -> QLabel:
        lb = QLabel(text)
        lb.setWordWrap(True)
        lb.setStyleSheet(HINT_STYLE)
        return lb

    def _group(self, title: str, parent_layout: QVBoxLayout) -> QVBoxLayout:
        box = QGroupBox(title)
        lay = QVBoxLayout(box)
        lay.setSpacing(6)
        parent_layout.addWidget(box)
        return lay

    def _watch(self, *widgets) -> None:
        """Route any change of these widgets to the parameter-changed handler."""
        for w in widgets:
            if isinstance(w, QLineEdit):
                w.textChanged.connect(self._on_any_param_changed)
            elif isinstance(w, QComboBox):
                w.currentIndexChanged.connect(self._on_any_param_changed)
            elif isinstance(w, QCheckBox):
                w.toggled.connect(self._on_any_param_changed)

    def _make_radio_group(self, options: list[tuple[str, str]]) -> tuple[QButtonGroup, dict[str, QRadioButton]]:
        grp = QButtonGroup(self)
        buttons: dict[str, QRadioButton] = {}
        for text, key in options:
            rb = QRadioButton(text)
            grp.addButton(rb)
            buttons[key] = rb
        return grp, buttons

    @staticmethod
    def _checked_key(buttons: dict[str, QRadioButton], default: str) -> str:
        for k, rb in buttons.items():
            if rb.isChecked():
                return k
        return default

    @staticmethod
    def _set_checked_key(buttons: dict[str, QRadioButton], key: str) -> None:
        if key in buttons:
            buttons[key].setChecked(True)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)
        split = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(split)

        # ---------------- left: viewports + timeline ----------------
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)

        tb = QHBoxLayout()
        btn_fit = QPushButton("适应窗口")
        btn_fit.clicked.connect(self._fit_current_view)
        self.chk_grid = QCheckBox("显示辅助网格")
        self.chk_grid.setChecked(True)
        self.chk_loupe = QCheckBox("选点放大镜")
        self.chk_loupe.setChecked(True)
        self.chk_grid.toggled.connect(self._toggle_overlay)
        self.chk_loupe.toggled.connect(self._toggle_overlay)
        btn_prev = QPushButton("刷新当前区域预览")
        btn_prev.clicked.connect(lambda: self._refresh_region_preview(True))
        btn_stitch = QPushButton("刷新展开拼接预览")
        btn_stitch.clicked.connect(lambda: self._refresh_stitched_preview(True))
        for w in (btn_fit, self.chk_grid, self.chk_loupe):
            tb.addWidget(w)
        tb.addStretch(1)
        tb.addWidget(btn_stitch)
        tb.addWidget(btn_prev)
        ll.addLayout(tb)

        self.tabs = QTabWidget()
        self.src_canvas = ImageViewport(interactive_points=True)
        self.src_canvas.pointsChanged.connect(self._on_canvas_points_changed)
        self.src_canvas.exportCornerChanged.connect(self._on_export_corner_dragged)
        self.prev_canvas = ImageViewport(
            interactive_points=False, empty_hint="点击「刷新当前区域预览」查看当前选中区域的矩形矫正效果"
        )
        self.stitch_canvas = ImageViewport(
            interactive_points=False,
            empty_hint="启用至少 2 个区域并完成标定后，点击「刷新展开拼接预览」查看多平面展开拼接全景",
        )
        self.tabs.addTab(self.src_canvas, "  1. 原视频选点 (多区域标注)  ")
        self.tabs.addTab(self.prev_canvas, "  2. 当前区域矫正预览  ")
        self.tabs.addTab(self.stitch_canvas, "  3. 多区域展开拼接预览  ")
        self.tabs.currentChanged.connect(self._on_tab_changed)
        ll.addWidget(self.tabs, 1)

        tl = QHBoxLayout()
        b_prev = QPushButton("◀ 上一帧")
        b_prev.clicked.connect(lambda: self._step_frame(-1))
        b_next = QPushButton("下一帧 ▶")
        b_next.clicked.connect(lambda: self._step_frame(1))
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.valueChanged.connect(self._on_slider_moved)
        self.lbl_frame = QLabel("帧: 0 / 0")
        self.lbl_frame.setMinimumWidth(110)
        self.lbl_frame.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        b_start = QPushButton("设为起始帧")
        b_start.clicked.connect(self._set_current_as_start)
        b_end = QPushButton("设为结束帧")
        b_end.clicked.connect(self._set_current_as_end)
        tl.addWidget(b_prev)
        tl.addWidget(b_next)
        tl.addWidget(self.frame_slider, 1)
        tl.addWidget(self.lbl_frame)
        tl.addWidget(b_start)
        tl.addWidget(b_end)
        ll.addLayout(tl)
        split.addWidget(left)

        # ---------------- right: controls ----------------
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setMinimumWidth(475)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(4, 2, 10, 8)
        rl.setSpacing(6)
        self._build_video_section(rl)
        self._build_region_manager_section(rl)
        self._build_points_section(rl)
        self._build_geometry_section(rl)
        self._build_export_region_section(rl)
        self._build_range_section(rl)
        self._build_export_settings_section(rl)
        self._build_run_section(rl)
        rl.addStretch(1)
        scroll.setWidget(right)
        split.addWidget(scroll)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([965, 495])

    # ---- 1. video ----
    def _build_video_section(self, rl: QVBoxLayout) -> None:
        lay = self._group("1. 视频文件 (GoPro Linear)", rl)
        row = QHBoxLayout()
        btn = QPushButton("打开视频文件...")
        btn.clicked.connect(self._open_video)
        self.lbl_video_path = QLabel("未加载视频")
        row.addWidget(btn)
        row.addWidget(self.lbl_video_path, 1)
        lay.addLayout(row)
        self.lbl_video_meta = QLabel("分辨率: --  |  帧率: --  |  总帧数: --")
        self.lbl_video_meta.setStyleSheet(HINT_STYLE)
        lay.addWidget(self.lbl_video_meta)

    # ---- 2. region manager ----
    def _build_region_manager_section(self, rl: QVBoxLayout) -> None:
        lay = self._group("2. 区域管理 (单平面 / 双平面多区域)", rl)
        self.region_tree = QTreeWidget()
        self.region_tree.setHeaderLabels(["区域名称", "状态", "锚点", "输出尺寸"])
        self.region_tree.setRootIsDecorated(False)
        self.region_tree.setFixedHeight(100)
        self.region_tree.setColumnWidth(0, 150)
        self.region_tree.setColumnWidth(1, 60)
        self.region_tree.setColumnWidth(2, 50)
        self.region_tree.itemSelectionChanged.connect(self._on_region_tree_select)
        lay.addWidget(self.region_tree)

        r1 = QHBoxLayout()
        for text, fn in (
            ("双平面预设(斜槽+平板)", self._apply_dual_plane_preset),
            ("+ 添加区域", self._add_region),
            ("重命名", self._rename_active_region),
            ("删除", self._delete_active_region),
        ):
            b = QPushButton(text)
            b.clicked.connect(fn)
            r1.addWidget(b)
        lay.addLayout(r1)

        r2 = QHBoxLayout()
        self.chk_region_enabled = QCheckBox("启用当前区域")
        self.chk_region_enabled.toggled.connect(self._toggle_active_enabled)
        b_up = QPushButton("↑ 上移")
        b_up.clicked.connect(lambda: self._move_active_region(-1))
        b_dn = QPushButton("↓ 下移")
        b_dn.clicked.connect(lambda: self._move_active_region(1))
        b_load = QPushButton("加载配置")
        b_load.clicked.connect(self._load_config)
        b_save = QPushButton("保存配置")
        b_save.clicked.connect(self._save_config)
        r2.addWidget(self.chk_region_enabled)
        r2.addWidget(b_up)
        r2.addWidget(b_dn)
        r2.addStretch(1)
        r2.addWidget(b_load)
        r2.addWidget(b_save)
        lay.addLayout(r2)

    # ---- 3. anchor points ----
    def _build_points_section(self, rl: QVBoxLayout) -> None:
        lay = self._group("3. 当前区域锚点 (左上→右上→右下→左下)", rl)
        self.lbl_active_title = QLabel("当前编辑: 区域1_斜槽")
        self.lbl_active_title.setStyleSheet(BLUE_STYLE)
        lay.addWidget(self.lbl_active_title)

        grid = QGridLayout()
        grid.addWidget(QLabel("锚点"), 0, 0)
        grid.addWidget(QLabel("X (px)"), 0, 1)
        grid.addWidget(QLabel("Y (px)"), 0, 2)
        self.pt_edits: list[tuple[QLineEdit, QLineEdit]] = []
        for i in range(4):
            lb = QLabel(POINT_LABELS[i])
            lb.setStyleSheet(f"color: {POINT_COLORS[i]}; font-weight: bold;")
            ex, ey = self._edit("", 92), self._edit("", 92)
            ex.editingFinished.connect(self._apply_point_entries)
            ey.editingFinished.connect(self._apply_point_entries)
            grid.addWidget(lb, i + 1, 0)
            grid.addWidget(ex, i + 1, 1)
            grid.addWidget(ey, i + 1, 2)
            self.pt_edits.append((ex, ey))
        grid.setColumnStretch(3, 1)
        lay.addLayout(grid)

        r1 = QHBoxLayout()
        for text, fn in (
            ("自动顺时针排序", self._auto_order_points),
            ("撤销一点", self._undo_point),
            ("清空重选", self._clear_points),
        ):
            b = QPushButton(text)
            b.clicked.connect(fn)
            r1.addWidget(b)
        r1.addStretch(1)
        lay.addLayout(r1)
        b_inh = QPushButton("承接上一区域转折线 (自动填 P1/P4)")
        b_inh.clicked.connect(self._inherit_prev_seam_points)
        lay.addWidget(b_inh)

    # ---- 4. geometry ----
    def _build_geometry_section(self, rl: QVBoxLayout) -> None:
        lay = self._group("4. 当前区域矩形比例与分辨率", rl)

        self.grp_size, self.rb_size = self._make_radio_group(
            [("物理尺寸 (推荐)", "physical"), ("自定义比例", "ratio"), ("指定像素", "pixels")]
        )
        mode_row = QHBoxLayout()
        for rb in self.rb_size.values():
            mode_row.addWidget(rb)
        mode_row.addStretch(1)
        lay.addLayout(mode_row)
        self.rb_size["physical"].setChecked(True)
        self.grp_size.buttonToggled.connect(self._on_size_mode_toggled)

        # Sub-widget: physical
        self.frm_physical = QWidget()
        g = QGridLayout(self.frm_physical)
        g.setContentsMargins(0, 0, 0, 0)
        self.ed_phys_w, self.ed_phys_h = self._edit("200", 80), self._edit("800", 80)
        self.cb_unit = self._combo([("mm", "mm"), ("cm", "cm"), ("m", "m")])
        self.ed_ppu = self._edit("2.0", 80)
        g.addWidget(QLabel("实测宽 W:"), 0, 0)
        g.addWidget(self.ed_phys_w, 0, 1)
        g.addWidget(QLabel("实测高 H:"), 0, 2)
        g.addWidget(self.ed_phys_h, 0, 3)
        g.addWidget(self.cb_unit, 0, 4)
        g.addWidget(QLabel("像素密度:"), 1, 0)
        g.addWidget(self.ed_ppu, 1, 1)
        g.addWidget(QLabel("px/单位"), 1, 2)
        b_auto = QPushButton("自动匹配原图密度")
        b_auto.clicked.connect(self._auto_match_density)
        g.addWidget(b_auto, 1, 3, 1, 2)
        b_sync = QPushButton("同步当前像素密度到全部区域 (多平面必用)")
        b_sync.clicked.connect(self._sync_density_all_regions)
        g.addWidget(b_sync, 2, 0, 1, 5)
        lay.addWidget(self.frm_physical)

        # Sub-widget: ratio
        self.frm_ratio = QWidget()
        g = QGridLayout(self.frm_ratio)
        g.setContentsMargins(0, 0, 0, 0)
        self.ed_ratio_w, self.ed_ratio_h = self._edit("1", 60), self._edit("4", 60)
        self.cb_ratio_axis = self._combo([("width", "width"), ("height", "height")])
        self.ed_ratio_px = self._edit("800", 80)
        g.addWidget(QLabel("目标比例 宽:高 ="), 0, 0)
        g.addWidget(self.ed_ratio_w, 0, 1)
        g.addWidget(QLabel(":"), 0, 2)
        g.addWidget(self.ed_ratio_h, 0, 3)
        g.addWidget(QLabel("基准边:"), 1, 0)
        g.addWidget(self.cb_ratio_axis, 1, 1)
        g.addWidget(QLabel("像素:"), 1, 2)
        g.addWidget(self.ed_ratio_px, 1, 3)
        g.setColumnStretch(4, 1)
        lay.addWidget(self.frm_ratio)

        # Sub-widget: direct pixels
        self.frm_pixels = QWidget()
        g = QGridLayout(self.frm_pixels)
        g.setContentsMargins(0, 0, 0, 0)
        self.ed_px_w, self.ed_px_h = self._edit("800", 80), self._edit("1600", 80)
        g.addWidget(QLabel("矩形宽 (px):"), 0, 0)
        g.addWidget(self.ed_px_w, 0, 1)
        g.addWidget(QLabel("矩形高 (px):"), 0, 2)
        g.addWidget(self.ed_px_h, 0, 3)
        g.setColumnStretch(4, 1)
        lay.addWidget(self.frm_pixels)

        ir = QHBoxLayout()
        ir.addWidget(QLabel("插值算法:"))
        self.cb_interp = self._combo([(v[0], k) for k, v in INTERPOLATION_MODES.items()])
        ir.addWidget(self.cb_interp, 1)
        lay.addLayout(ir)

        self.lbl_geom = QLabel("当前区域输出: 等待选择 4 个锚点")
        self.lbl_geom.setWordWrap(True)
        self.lbl_geom.setStyleSheet(BLUE_STYLE)
        lay.addWidget(self.lbl_geom)

        self._watch(
            self.ed_phys_w, self.ed_phys_h, self.cb_unit, self.ed_ppu, self.ed_ratio_w, self.ed_ratio_h,
            self.cb_ratio_axis, self.ed_ratio_px, self.ed_px_w, self.ed_px_h, self.cb_interp,
        )

    # ---- 4b. export region ----
    def _build_export_region_section(self, rl: QVBoxLayout) -> None:
        lay = self._group("4b. 导出区域 (可与矫正区域分开选择)", rl)
        lay.addWidget(self._hint("锚点只用于标定(如A4纸)；导出范围可单独设定，不必局限于锚点围成的区域。"))

        self.grp_export, self.rb_export = self._make_radio_group(
            [("同标定区域 (可外扩边距)", "calib"), ("自定义导出区域", "custom")]
        )
        row = QHBoxLayout()
        for rb in self.rb_export.values():
            row.addWidget(rb)
        row.addStretch(1)
        lay.addLayout(row)
        self.rb_export["calib"].setChecked(True)
        self.grp_export.buttonClicked.connect(self._on_export_mode_clicked)
        self.grp_export.buttonToggled.connect(self._on_any_param_changed)

        # Sub-widget: legacy margins
        self.frm_ex_calib = QWidget()
        h = QHBoxLayout(self.frm_ex_calib)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(QLabel("外扩边距(%):"))
        self.ed_mt, self.ed_mb = self._edit("0", 48), self._edit("0", 48)
        self.ed_ml, self.ed_mr = self._edit("0", 48), self._edit("0", 48)
        for txt, ed in (("上", self.ed_mt), ("下", self.ed_mb), ("左", self.ed_ml), ("右", self.ed_mr)):
            h.addWidget(QLabel(txt))
            h.addWidget(ed)
        h.addStretch(1)
        lay.addWidget(self.frm_ex_calib)

        # Sub-widget: custom rect
        self.frm_ex_custom = QWidget()
        g = QGridLayout(self.frm_ex_custom)
        g.setContentsMargins(0, 0, 0, 0)
        g.addWidget(
            self._hint(
                "以标定矩形为参照 (0% ~ 100% = 标定矩形边界)。左/上 < 0% 或 右/下 > 100% 表示向标定区域外延伸，"
                "也可在「1. 原视频选点」画面中拖动金色方块直接调整。"
            ),
            0, 0, 1, 4,
        )
        self.ed_ex_l, self.ed_ex_t = self._edit("0", 80), self._edit("0", 80)
        self.ed_ex_r, self.ed_ex_b = self._edit("100", 80), self._edit("100", 80)
        for col, (txt, ed) in enumerate(
            (("左 (%)", self.ed_ex_l), ("上 (%)", self.ed_ex_t), ("右 (%)", self.ed_ex_r), ("下 (%)", self.ed_ex_b))
        ):
            g.addWidget(QLabel(txt), 1, col)
            g.addWidget(ed, 2, col)
        btns = QHBoxLayout()
        b_cover = QPushButton("覆盖整个视频画面")
        b_cover.clicked.connect(self._export_cover_frame)
        b_reset = QPushButton("重置为标定区域")
        b_reset.clicked.connect(self._export_reset_to_calib)
        btns.addWidget(b_cover)
        btns.addWidget(b_reset)
        btns.addStretch(1)
        g.addLayout(btns, 3, 0, 1, 4)
        lay.addWidget(self.frm_ex_custom)

        self._watch(self.ed_mt, self.ed_mb, self.ed_ml, self.ed_mr, self.ed_ex_l, self.ed_ex_t, self.ed_ex_r, self.ed_ex_b)

    # ---- 6. frame range ----
    def _build_range_section(self, rl: QVBoxLayout) -> None:
        lay = self._group("6. 帧范围与色彩", rl)
        row = QHBoxLayout()
        self.ed_start, self.ed_end, self.ed_step = self._edit("0", 72), self._edit("0", 72), self._edit("1", 52)
        for txt, ed in (("起始帧:", self.ed_start), ("结束帧:", self.ed_end), ("步长:", self.ed_step)):
            row.addWidget(QLabel(txt))
            row.addWidget(ed)
        row.addStretch(1)
        lay.addLayout(row)
        self.chk_gray = QCheckBox("转为 8 位灰度输出 (PIVlab 推荐：零精度损失，体积减至 1/3)")
        lay.addWidget(self.chk_gray)
        self._watch(self.ed_start, self.ed_end, self.ed_step, self.chk_gray)

    # ---- 7. export settings ----
    def _build_export_settings_section(self, rl: QVBoxLayout) -> None:
        lay = self._group("7. 无损导出设置 (支持多平面独立 + 展开拼接)", rl)
        row = QHBoxLayout()
        row.addWidget(QLabel("输出目录:"))
        self.ed_out_dir = QLineEdit()
        b = QPushButton("浏览...")
        b.clicked.connect(self._choose_output_dir)
        row.addWidget(self.ed_out_dir, 1)
        row.addWidget(b)
        lay.addLayout(row)

        self.chk_separate = QCheckBox("方案 A：分别导出各独立区域 (PIVlab 定量最严谨)")
        self.chk_separate.setChecked(True)
        self.chk_stitched = QCheckBox("方案 B：导出展开拼接全景 (含 PIVlab 掩膜与转折线坐标)")
        lay.addWidget(self.chk_separate)
        lay.addWidget(self.chk_stitched)
        r1 = QHBoxLayout()
        r1.setContentsMargins(20, 0, 0, 0)
        r1.addWidget(QLabel("拼接方向:"))
        self.cb_stitch_dir = self._combo([(v, k) for k, v in STITCH_DIRECTIONS.items()])
        r1.addWidget(self.cb_stitch_dir, 1)
        lay.addLayout(r1)
        r2 = QHBoxLayout()
        r2.setContentsMargins(20, 0, 0, 0)
        r2.addWidget(QLabel("接缝对齐:"))
        self.cb_stitch_align = self._combo([(v, k) for k, v in STITCH_ALIGNMENTS.items()])
        r2.addWidget(self.cb_stitch_align, 1)
        lay.addLayout(r2)
        self.lbl_stitch = QLabel("")
        self.lbl_stitch.setWordWrap(True)
        self.lbl_stitch.setStyleSheet("color: #00796b;")
        lay.addWidget(self.lbl_stitch)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setFrameShadow(QFrame.Shadow.Sunken)
        lay.addWidget(sep)

        self.chk_images = QCheckBox("导出无损图片序列 (PIVlab 最稳定)")
        self.chk_images.setChecked(True)
        self.cb_img_fmt = self._combo([(v[0], k) for k, v in IMAGE_FORMATS.items()])
        self.chk_video = QCheckBox("导出无损/高质量视频文件")
        self.chk_video.setChecked(True)
        self.cb_codec = self._combo([(v[0], k) for k, v in VIDEO_CODECS.items()])
        lay.addWidget(self.chk_images)
        lay.addWidget(self.cb_img_fmt)
        lay.addWidget(self.chk_video)
        lay.addWidget(self.cb_codec)
        self.lbl_size_est = QLabel("预估磁盘占用: --")
        self.lbl_size_est.setWordWrap(True)
        self.lbl_size_est.setStyleSheet("color: #d84315;")
        lay.addWidget(self.lbl_size_est)

        self._watch(
            self.chk_separate, self.chk_stitched, self.cb_stitch_dir, self.cb_stitch_align,
            self.chk_images, self.cb_img_fmt, self.chk_video, self.cb_codec,
        )

    # ---- 8. run ----
    def _build_run_section(self, rl: QVBoxLayout) -> None:
        lay = self._group("8. 执行导出", rl)
        row = QHBoxLayout()
        self.btn_export = QPushButton("开始批量矫正并导出")
        self.btn_export.setStyleSheet("font-weight: bold;")
        self.btn_export.setMinimumHeight(34)
        self.btn_export.clicked.connect(self._start_export)
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_export)
        self.btn_open_out = QPushButton("打开目录")
        self.btn_open_out.clicked.connect(self._open_output_dir)
        row.addWidget(self.btn_export, 1)
        row.addWidget(self.btn_cancel)
        row.addWidget(self.btn_open_out)
        lay.addLayout(row)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setTextVisible(False)
        lay.addWidget(self.progress_bar)
        self.lbl_status = QLabel("就绪。请先打开视频并选择 4 个锚点（双坡度斜槽可点击“双平面预设”）。")
        self.lbl_status.setWordWrap(True)
        lay.addWidget(self.lbl_status)

    def _set_status(self, text: str) -> None:
        self.lbl_status.setText(text)

    def _update_size_mode_visibility(self, mode: str) -> None:
        self.frm_physical.setVisible(mode == "physical")
        self.frm_ratio.setVisible(mode == "ratio")
        self.frm_pixels.setVisible(mode == "pixels")

    def _update_export_mode_visibility(self, mode: str) -> None:
        self.frm_ex_calib.setVisible(mode != "custom")
        self.frm_ex_custom.setVisible(mode == "custom")

    # ====================================================================== region model <-> UI

    def _active_region(self) -> PlaneRegionConfig:
        self.active_region_idx = max(0, min(self.active_region_idx, len(self.regions) - 1))
        return self.regions[self.active_region_idx]

    @staticmethod
    def _f(edit: QLineEdit, default: float) -> float:
        try:
            return float(edit.text().strip())
        except ValueError:
            return default

    @staticmethod
    def _i(edit: QLineEdit, default: int) -> int:
        try:
            return int(round(float(edit.text().strip())))
        except ValueError:
            return default

    def _save_ui_to_active_region(self) -> None:
        if self._updating_ui or not self.regions:
            return
        reg = self._active_region()
        f, i = self._f, self._i
        reg.enabled = self.chk_region_enabled.isChecked()
        reg.size_mode = self._checked_key(self.rb_size, "physical")
        reg.physical_width = f(self.ed_phys_w, reg.physical_width)
        reg.physical_height = f(self.ed_phys_h, reg.physical_height)
        reg.physical_unit = self.cb_unit.currentData()
        reg.pixels_per_unit = f(self.ed_ppu, reg.pixels_per_unit)
        reg.ratio_w = f(self.ed_ratio_w, reg.ratio_w)
        reg.ratio_h = f(self.ed_ratio_h, reg.ratio_h)
        reg.ratio_ref_axis = self.cb_ratio_axis.currentData()
        reg.ratio_ref_pixels = i(self.ed_ratio_px, reg.ratio_ref_pixels)
        reg.pixel_width = i(self.ed_px_w, reg.pixel_width)
        reg.pixel_height = i(self.ed_px_h, reg.pixel_height)
        reg.margin_top_pct = max(0.0, f(self.ed_mt, reg.margin_top_pct))
        reg.margin_bottom_pct = max(0.0, f(self.ed_mb, reg.margin_bottom_pct))
        reg.margin_left_pct = max(0.0, f(self.ed_ml, reg.margin_left_pct))
        reg.margin_right_pct = max(0.0, f(self.ed_mr, reg.margin_right_pct))
        reg.export_mode = self._checked_key(self.rb_export, "calib")
        reg.export_rect = [
            f(self.ed_ex_l, reg.export_rect[0] * 100.0) / 100.0,
            f(self.ed_ex_t, reg.export_rect[1] * 100.0) / 100.0,
            f(self.ed_ex_r, reg.export_rect[2] * 100.0) / 100.0,
            f(self.ed_ex_b, reg.export_rect[3] * 100.0) / 100.0,
        ]

    def _load_active_region_into_ui(self) -> None:
        reg = self._active_region()
        prev = self._updating_ui
        self._updating_ui = True
        try:
            self.lbl_active_title.setText(f"当前编辑: [{self.active_region_idx + 1}] {reg.name}")
            self.chk_region_enabled.setChecked(reg.enabled)
            for k in range(4):
                if k < len(reg.src_points):
                    self.pt_edits[k][0].setText(f"{reg.src_points[k][0]:.2f}")
                    self.pt_edits[k][1].setText(f"{reg.src_points[k][1]:.2f}")
                else:
                    self.pt_edits[k][0].setText("")
                    self.pt_edits[k][1].setText("")
            self._set_checked_key(self.rb_size, reg.size_mode)
            self.ed_phys_w.setText(str(reg.physical_width))
            self.ed_phys_h.setText(str(reg.physical_height))
            self.cb_unit.setCurrentIndex(max(0, self.cb_unit.findData(reg.physical_unit)))
            self.ed_ppu.setText(str(reg.pixels_per_unit))
            self.ed_ratio_w.setText(str(reg.ratio_w))
            self.ed_ratio_h.setText(str(reg.ratio_h))
            self.cb_ratio_axis.setCurrentIndex(max(0, self.cb_ratio_axis.findData(reg.ratio_ref_axis)))
            self.ed_ratio_px.setText(str(reg.ratio_ref_pixels))
            self.ed_px_w.setText(str(reg.pixel_width))
            self.ed_px_h.setText(str(reg.pixel_height))
            self.ed_mt.setText(str(reg.margin_top_pct))
            self.ed_mb.setText(str(reg.margin_bottom_pct))
            self.ed_ml.setText(str(reg.margin_left_pct))
            self.ed_mr.setText(str(reg.margin_right_pct))
            self._set_checked_key(self.rb_export, reg.export_mode)
            self._set_export_edits(reg.export_rect)
            self._update_size_mode_visibility(reg.size_mode)
            self._update_export_mode_visibility(reg.export_mode)
        finally:
            self._updating_ui = prev
        self._sync_canvas_regions()

    def _set_export_edits(self, rect) -> None:
        prev = self._updating_ui
        self._updating_ui = True
        try:
            for ed, val in zip((self.ed_ex_l, self.ed_ex_t, self.ed_ex_r, self.ed_ex_b), rect):
                ed.setText(f"{float(val) * 100.0:.2f}")
        finally:
            self._updating_ui = prev

    def _sync_canvas_regions(self) -> None:
        data = [
            {
                "name": r.name,
                "points": [[float(p[0]), float(p[1])] for p in r.src_points],
                "color": REGION_PALETTE[idx % len(REGION_PALETTE)],
                "enabled": r.enabled,
            }
            for idx, r in enumerate(self.regions)
        ]
        self.src_canvas.set_regions_state(data, self.active_region_idx)
        self._refresh_export_overlay()

    def _refresh_region_tree(self) -> None:
        prev = self._updating_ui
        self._updating_ui = True
        try:
            self.region_tree.clear()
            for r in self.regions:
                try:
                    g = compute_output_geometry(r, ensure_even_for_video=self.chk_video.isChecked())
                    size_str = f"{g['out_w']}×{g['out_h']}"
                except Exception:
                    size_str = "--"
                item = QTreeWidgetItem([r.name, "✓ 启用" if r.enabled else "停用", f"{len(r.src_points)}/4", size_str])
                self.region_tree.addTopLevelItem(item)
            item = self.region_tree.topLevelItem(self.active_region_idx)
            if item is not None:
                self.region_tree.setCurrentItem(item)
        finally:
            self._updating_ui = prev

    def _on_region_tree_select(self) -> None:
        if self._updating_ui:
            return
        item = self.region_tree.currentItem()
        if item is None:
            return
        new_idx = self.region_tree.indexOfTopLevelItem(item)
        if new_idx < 0 or new_idx == self.active_region_idx:
            return
        self._save_ui_to_active_region()
        self.active_region_idx = new_idx
        self._load_active_region_into_ui()
        self._refresh_summary_labels()

    # ---- region operations ----

    def _apply_dual_plane_preset(self) -> None:
        self._save_ui_to_active_region()
        base_unit = self.regions[0].physical_unit
        base_dens = self.regions[0].pixels_per_unit
        if len(self.regions) == 1:
            self.regions[0].name = "区域1_斜槽"
            self.regions[0].enabled = True
            self.regions.append(
                PlaneRegionConfig(
                    name="区域2_堆积板", enabled=True, size_mode="physical", physical_width=500.0,
                    physical_height=600.0, physical_unit=base_unit, pixels_per_unit=base_dens,
                )
            )
            self.active_region_idx = 1 if len(self.regions[0].src_points) == 4 else 0
        else:
            self.regions[0].name = "区域1_斜槽"
            self.regions[1].name = "区域2_堆积板"
            self.regions[0].enabled = True
            self.regions[1].enabled = True
        self.chk_separate.setChecked(True)
        self.chk_stitched.setChecked(True)
        self._load_active_region_into_ui()
        self._refresh_region_tree()
        self._refresh_summary_labels()
        self._set_status("已切换为双平面模式：请分别标定「区域1_斜槽」与「区域2_堆积板」的 4 个锚点，并统一像素密度。")

    def _add_region(self) -> None:
        self._save_ui_to_active_region()
        cur = self._active_region()
        new_idx = len(self.regions) + 1
        self.regions.append(
            PlaneRegionConfig(
                name="区域2_堆积板" if new_idx == 2 else f"区域{new_idx}",
                enabled=True, size_mode=cur.size_mode, physical_width=cur.physical_width,
                physical_height=cur.physical_height, physical_unit=cur.physical_unit,
                pixels_per_unit=cur.pixels_per_unit,
            )
        )
        self.active_region_idx = len(self.regions) - 1
        self._load_active_region_into_ui()
        self._refresh_region_tree()
        self._refresh_summary_labels()

    def _rename_active_region(self) -> None:
        reg = self._active_region()
        name, ok = QInputDialog.getText(self, "重命名区域", "输入新的区域名称：", text=reg.name)
        if ok and name.strip():
            reg.name = name.strip()
            self.lbl_active_title.setText(f"当前编辑: [{self.active_region_idx + 1}] {reg.name}")
            self._refresh_region_tree()
            self._sync_canvas_regions()

    def _delete_active_region(self) -> None:
        if len(self.regions) <= 1:
            QMessageBox.information(self, "提示", "至少需保留 1 个区域。")
            return
        reg = self._active_region()
        if QMessageBox.question(self, "确认删除", f"确定删除区域「{reg.name}」吗？") != QMessageBox.StandardButton.Yes:
            return
        self.regions.pop(self.active_region_idx)
        self.active_region_idx = max(0, min(self.active_region_idx, len(self.regions) - 1))
        self._load_active_region_into_ui()
        self._refresh_region_tree()
        self._refresh_summary_labels()

    def _move_active_region(self, delta: int) -> None:
        self._save_ui_to_active_region()
        new_idx = self.active_region_idx + delta
        if 0 <= new_idx < len(self.regions):
            self.regions[self.active_region_idx], self.regions[new_idx] = (
                self.regions[new_idx], self.regions[self.active_region_idx],
            )
            self.active_region_idx = new_idx
            self._load_active_region_into_ui()
            self._refresh_region_tree()
            self._refresh_summary_labels()

    def _toggle_active_enabled(self) -> None:
        if self._updating_ui:
            return
        self._active_region().enabled = self.chk_region_enabled.isChecked()
        self._refresh_region_tree()
        self._sync_canvas_regions()
        self._refresh_summary_labels()

    def _inherit_prev_seam_points(self) -> None:
        """Pre-fill current region's shared seam vertices from the previous region."""
        if self.active_region_idx == 0:
            QMessageBox.information(self, "提示", "请先切换到第 2 个（或后续）区域后再使用此功能。")
            return
        prev_reg = self.regions[self.active_region_idx - 1]
        if len(prev_reg.src_points) != 4:
            QMessageBox.information(self, "提示", f"上一区域「{prev_reg.name}」尚未选满 4 个锚点。")
            return
        pp = order_points_clockwise(prev_reg.src_points)
        direction = self.cb_stitch_dir.currentData() or "horizontal"
        if direction == "horizontal":
            tr, br = pp[1], pp[2]
            dx = max(80.0, abs(pp[1][0] - pp[0][0]) * 0.8)
            iw = self.video_info.width - 1 if self.video_info else 1920
            new_pts = [
                [round(tr[0], 2), round(tr[1], 2)],
                [round(min(iw, tr[0] + dx), 2), round(tr[1], 2)],
                [round(min(iw, br[0] + dx), 2), round(br[1], 2)],
                [round(br[0], 2), round(br[1], 2)],
            ]
        else:
            bl, br = pp[3], pp[2]
            dy = max(80.0, abs(pp[3][1] - pp[0][1]) * 0.8)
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
        self._set_status("已沿上一区域转折线生成初始锚点，请在左侧画面拖动调整四角至精确位置。")

    def _sync_density_all_regions(self) -> None:
        self._save_ui_to_active_region()
        cur = self._active_region()
        for r in self.regions:
            r.size_mode = "physical"
            r.physical_unit = cur.physical_unit
            r.pixels_per_unit = cur.pixels_per_unit
        self._load_active_region_into_ui()
        self._refresh_region_tree()
        self._refresh_summary_labels()
        self._set_status(f"已将全部区域的像素密度统一为 {cur.pixels_per_unit} px/{cur.physical_unit}。")

    # ====================================================================== change handlers

    def _on_any_param_changed(self, *_args) -> None:
        if self._updating_ui:
            return
        self._save_ui_to_active_region()
        self._refresh_region_tree()
        self._refresh_summary_labels()

    def _on_size_mode_toggled(self, _button, checked: bool) -> None:
        if not checked:
            return
        mode = self._checked_key(self.rb_size, "physical")
        self._update_size_mode_visibility(mode)
        self._on_any_param_changed()

    def _fit_current_view(self) -> None:
        (self.src_canvas, self.prev_canvas, self.stitch_canvas)[self.tabs.currentIndex()].fit_to_view()

    def _toggle_overlay(self, *_args) -> None:
        g = self.chk_grid.isChecked()
        self.src_canvas.show_magnifier = self.chk_loupe.isChecked()
        for c in (self.src_canvas, self.prev_canvas, self.stitch_canvas):
            c.show_grid = g
            c.update()

    def _on_tab_changed(self, idx: int) -> None:
        if idx == 1:
            self._refresh_region_preview(switch_tab=False)
        elif idx == 2:
            self._refresh_stitched_preview(switch_tab=False)

    # ====================================================================== export region

    def _on_export_mode_clicked(self, *_args) -> None:
        """User clicked one of the export-mode radio buttons."""
        self._save_ui_to_active_region()
        reg = self._active_region()
        self._update_export_mode_visibility(reg.export_mode)
        if reg.export_mode == "custom" and all(abs(a - b) < 1e-9 for a, b in zip(reg.export_rect, [0, 0, 1, 1])):
            reg.export_rect = [-0.5, -0.5, 1.5, 1.5]
            if self.video_info is not None and len(reg.src_points) == 4:
                try:
                    reg.export_rect = compute_cover_rect_uv(reg, self.video_info.width, self.video_info.height)
                except Exception:
                    pass
            self._set_export_edits(reg.export_rect)
        self._refresh_region_tree()
        self._refresh_summary_labels()

    def _export_cover_frame(self) -> None:
        self._save_ui_to_active_region()
        reg = self._active_region()
        if self.video_info is None:
            QMessageBox.information(self, "提示", "请先加载视频文件。")
            return
        try:
            reg.export_rect = compute_cover_rect_uv(reg, self.video_info.width, self.video_info.height)
        except Exception as exc:
            QMessageBox.warning(self, "无法计算", str(exc))
            return
        reg.export_mode = "custom"
        prev = self._updating_ui
        self._updating_ui = True
        try:
            self.rb_export["custom"].setChecked(True)
        finally:
            self._updating_ui = prev
        self._set_export_edits(reg.export_rect)
        self._update_export_mode_visibility("custom")
        self._refresh_region_tree()
        self._refresh_summary_labels()
        self._set_status("导出区域已设为覆盖整个视频画面 (落在平面范围内的部分)；可拖动金色方块微调。")

    def _export_reset_to_calib(self) -> None:
        reg = self._active_region()
        reg.export_rect = [0.0, 0.0, 1.0, 1.0]
        self._set_export_edits(reg.export_rect)
        self._refresh_region_tree()
        self._refresh_summary_labels()

    def _refresh_export_overlay(self) -> None:
        quad = None
        reg = self._active_region()
        if reg.export_mode == "custom" and len(reg.src_points) == 4:
            try:
                quad = export_rect_corners_in_source(reg.src_points, resolve_export_rect_uv(reg))
            except Exception:
                quad = None
        if quad != self.src_canvas.export_quad:
            self.src_canvas.export_quad = quad
            self.src_canvas.update()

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
        self._set_export_edits(reg.export_rect)
        self._refresh_region_tree()
        self._refresh_summary_labels()

    # ====================================================================== video & frames

    def _open_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 GoPro 斜槽视频", "", "视频文件 (*.mp4 *.mov *.avi *.mkv *.m4v *.mts *.mpg);;所有文件 (*.*)"
        )
        if not path:
            return
        try:
            info = probe_video(path)
            frame = read_video_frame(path, 0)
        except Exception as exc:
            QMessageBox.critical(self, "加载失败", str(exc))
            return
        self.video_info = info
        self.current_frame_idx = 0
        self.current_frame_bgr = frame
        self.lbl_video_path.setText(Path(path).name)
        self.lbl_video_meta.setText(
            f"分辨率: {info.width}×{info.height}  |  帧率: {info.fps:.3f} fps  |  "
            f"共 {info.frame_count} 帧 ({info.duration_sec:.1f}s)"
        )
        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, max(0, info.frame_count - 1))
        self.frame_slider.setValue(0)
        self.frame_slider.blockSignals(False)
        self.lbl_frame.setText(f"帧: 0 / {info.frame_count - 1}")
        self.ed_start.setText("0")
        self.ed_end.setText(str(max(0, info.frame_count - 1)))
        self.ed_out_dir.setText(str(Path(path).parent / f"{Path(path).stem}_rectified"))
        self.src_canvas.set_image_bgr(frame, reset_view=True)
        self._set_status("视频加载成功。请为当前区域标注 4 个锚点（双坡度斜槽可点击「双平面预设」）。")
        self._refresh_summary_labels()

    def _load_frame(self, idx: int) -> None:
        if self.video_info is None:
            return
        idx = max(0, min(int(idx), self.video_info.frame_count - 1))
        if idx == self.current_frame_idx and self.current_frame_bgr is not None:
            return
        try:
            frame = read_video_frame(self.video_info.path, idx)
        except Exception as exc:
            self._set_status(f"读取第 {idx} 帧失败: {exc}")
            return
        self.current_frame_idx = idx
        self.current_frame_bgr = frame
        self.lbl_frame.setText(f"帧: {idx} / {self.video_info.frame_count - 1}")
        self.src_canvas.set_image_bgr(frame, reset_view=False)
        tab = self.tabs.currentIndex()
        if tab == 1:
            self._refresh_region_preview(switch_tab=False)
        elif tab == 2:
            self._refresh_stitched_preview(switch_tab=False)

    def _on_slider_moved(self, val: int) -> None:
        if self.video_info is None:
            return
        if int(val) != self.current_frame_idx:
            self._load_frame(int(val))

    def _step_frame(self, delta: int) -> None:
        if self.video_info is None:
            return
        new_idx = max(0, min(self.current_frame_idx + delta, self.video_info.frame_count - 1))
        self.frame_slider.blockSignals(True)
        self.frame_slider.setValue(new_idx)
        self.frame_slider.blockSignals(False)
        self._load_frame(new_idx)

    def _set_current_as_start(self) -> None:
        if self.video_info is not None:
            self.ed_start.setText(str(self.current_frame_idx))

    def _set_current_as_end(self) -> None:
        if self.video_info is not None:
            self.ed_end.setText(str(self.current_frame_idx))

    # ====================================================================== point editing

    def _on_canvas_points_changed(self, points: list) -> None:
        self._active_region().src_points = [[float(p[0]), float(p[1])] for p in points]
        prev = self._updating_ui
        self._updating_ui = True
        for k in range(4):
            if k < len(points):
                self.pt_edits[k][0].setText(f"{points[k][0]:.2f}")
                self.pt_edits[k][1].setText(f"{points[k][1]:.2f}")
            else:
                self.pt_edits[k][0].setText("")
                self.pt_edits[k][1].setText("")
        self._updating_ui = prev
        self._refresh_region_tree()
        self._refresh_summary_labels()

    def _apply_point_entries(self) -> None:
        if self._updating_ui:
            return
        pts = []
        for ex, ey in self.pt_edits:
            sx, sy = ex.text().strip(), ey.text().strip()
            if sx == "" and sy == "":
                continue
            try:
                pts.append([float(sx), float(sy)])
            except ValueError:
                return
        if pts == self._active_region().src_points:
            return
        self._active_region().src_points = pts
        self.src_canvas.set_points(pts)
        self._refresh_region_tree()
        self._refresh_summary_labels()

    def _auto_order_points(self) -> None:
        reg = self._active_region()
        if len(reg.src_points) != 4:
            QMessageBox.information(self, "提示", "请先为当前区域选择满 4 个锚点后再排序。")
            return
        ordered = order_points_clockwise(reg.src_points)
        self.src_canvas.set_points(ordered)
        self._on_canvas_points_changed(ordered)

    def _undo_point(self) -> None:
        reg = self._active_region()
        if reg.src_points:
            reg.src_points.pop()
            self.src_canvas.set_points(reg.src_points)
            self._on_canvas_points_changed(reg.src_points)

    def _clear_points(self) -> None:
        self._active_region().src_points = []
        self.src_canvas.set_points([])
        self._on_canvas_points_changed([])

    def _auto_match_density(self) -> None:
        reg = self._active_region()
        if len(reg.src_points) != 4:
            QMessageBox.information(self, "提示", "请先为当前区域选择 4 个锚点。")
            return
        try:
            pw, ph = float(self.ed_phys_w.text()), float(self.ed_phys_h.text())
        except ValueError:
            QMessageBox.warning(self, "参数错误", "请先填写有效的实测物理宽高。")
            return
        density = estimate_native_density(order_points_clockwise(reg.src_points), pw, ph)
        self.ed_ppu.setText(str(density))  # triggers save + refresh

    # ====================================================================== config

    def _build_multi_config(self) -> MultiPlaneConfig:
        self._save_ui_to_active_region()
        return MultiPlaneConfig(
            regions=[PlaneRegionConfig.from_dict(r.to_dict()) for r in self.regions],
            interpolation=self.cb_interp.currentData() or "cubic",
            grayscale=self.chk_gray.isChecked(),
            start_frame=max(0, self._i(self.ed_start, 0)),
            end_frame=max(0, self._i(self.ed_end, 0)),
            frame_step=max(1, self._i(self.ed_step, 1)),
            export_images=self.chk_images.isChecked(),
            image_format=self.cb_img_fmt.currentData() or "tiff",
            export_video=self.chk_video.isChecked(),
            video_codec=self.cb_codec.currentData() or "raw_avi",
            export_separate_regions=self.chk_separate.isChecked(),
            export_stitched=self.chk_stitched.isChecked(),
            stitch_direction=self.cb_stitch_dir.currentData() or "horizontal",
            stitch_align=self.cb_stitch_align.currentData() or "auto_seam",
        )

    def _apply_multi_config_to_ui(self, cfg: MultiPlaneConfig) -> None:
        prev = self._updating_ui
        self._updating_ui = True
        try:
            self.regions = [PlaneRegionConfig.from_dict(r.to_dict()) for r in cfg.regions] or [PlaneRegionConfig()]
            self.active_region_idx = 0
            for cb, key in (
                (self.cb_interp, cfg.interpolation), (self.cb_img_fmt, cfg.image_format),
                (self.cb_codec, cfg.video_codec), (self.cb_stitch_dir, cfg.stitch_direction),
                (self.cb_stitch_align, cfg.stitch_align),
            ):
                cb.setCurrentIndex(max(0, cb.findData(key)))
            self.chk_gray.setChecked(cfg.grayscale)
            self.chk_images.setChecked(cfg.export_images)
            self.chk_video.setChecked(cfg.export_video)
            self.chk_separate.setChecked(cfg.export_separate_regions)
            self.chk_stitched.setChecked(cfg.export_stitched)
        finally:
            self._updating_ui = prev
        self._load_active_region_into_ui()
        self._refresh_region_tree()
        self._refresh_summary_labels()

    def _save_config(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "保存标定配置 (支持单区域与多平面)", "chute_multiplane_calibration.json", "JSON 配置文件 (*.json)"
        )
        if not path:
            return
        cfg = self._build_multi_config()
        Path(path).write_text(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        self._set_status(f"标定配置已保存: {Path(path).name}")

    def _load_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "加载标定配置", "", "JSON 配置文件 (*.json);;所有文件 (*.*)")
        if not path:
            return
        try:
            cfg = MultiPlaneConfig.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
            self._apply_multi_config_to_ui(cfg)
            self._set_status(f"已加载标定配置 ({len(cfg.regions)} 个区域): {Path(path).name}")
        except Exception as exc:
            QMessageBox.critical(self, "加载失败", f"配置文件解析失败:\n{exc}")

    # ====================================================================== summaries

    def _refresh_summary_labels(self) -> None:
        cfg = self._build_multi_config()
        reg = self._active_region()

        if len(reg.src_points) != 4:
            self.lbl_geom.setText(f"[{reg.name}] 已选 {len(reg.src_points)} / 4 个锚点")
        else:
            try:
                geom = compute_output_geometry(reg, ensure_even_for_video=cfg.export_video)
                scale_txt = (
                    f" | 标定: {geom['unit_per_pixel']:.4f} {geom['unit']}/px" if geom["unit_per_pixel"] is not None else ""
                )
                self.lbl_geom.setText(
                    f"[{reg.name}] 输出: {geom['out_w']} × {geom['out_h']} px{scale_txt}"
                    + (" | 导出区域: 自定义" if reg.export_mode == "custom" else "")
                )
            except Exception as exc:
                self.lbl_geom.setText(f"[{reg.name}] 参数提示: {exc}")

        self._refresh_export_overlay()

        enabled = [r for r in cfg.regions if r.enabled]
        is_multi = len(enabled) >= 2

        stitch_layout = None
        if is_multi and cfg.export_stitched:
            try:
                stitch_layout = compute_stitched_layout(
                    enabled, direction=cfg.stitch_direction, align=cfg.stitch_align,
                    ensure_even_for_video=cfg.export_video,
                )
                warn = f" | {' '.join(stitch_layout['warnings'])}" if stitch_layout["warnings"] else ""
                u_txt = (
                    f" | 统一标定 {stitch_layout['unified_unit_per_pixel']:.4f} {stitch_layout['unified_unit']}/px"
                    if stitch_layout["unified_unit_per_pixel"] is not None
                    else ""
                )
                self.lbl_stitch.setText(f"拼接全景: {stitch_layout['out_w']} × {stitch_layout['out_h']} px{u_txt}{warn}")
            except Exception as exc:
                self.lbl_stitch.setText(f"拼接预览待就绪: {exc}")
        elif not is_multi:
            self.lbl_stitch.setText("单区域模式（点击上方「双平面预设」或「+ 添加区域」可启用多平面拼接）")
        else:
            self.lbl_stitch.setText("已勾选多区域，可勾选方案 B 开启展开拼接。")

        n_frames = 1
        if self.video_info is not None:
            s = max(0, min(cfg.start_frame, self.video_info.frame_count - 1))
            e = max(s, min(cfg.end_frame, self.video_info.frame_count - 1))
            n_frames = (e - s) // max(1, cfg.frame_step) + 1

        total_img = total_vid = 0.0
        streams = 0
        if cfg.export_separate_regions or not is_multi:
            for r in enabled:
                if len(r.src_points) == 4:
                    try:
                        g = compute_output_geometry(r, ensure_even_for_video=cfg.export_video)
                        est = estimate_export_sizes_gb(
                            g["out_w"], g["out_h"], n_frames, cfg.grayscale, cfg.export_images,
                            cfg.image_format, cfg.export_video, cfg.video_codec,
                        )
                        total_img += est["images_gb"]
                        total_vid += est["video_gb"]
                        streams += 1
                    except Exception:
                        pass
        if is_multi and cfg.export_stitched and stitch_layout is not None:
            est = estimate_export_sizes_gb(
                stitch_layout["out_w"], stitch_layout["out_h"], n_frames, cfg.grayscale, cfg.export_images,
                cfg.image_format, cfg.export_video, cfg.video_codec,
            )
            total_img += est["images_gb"]
            total_vid += est["video_gb"]
            streams += 1

        if streams == 0:
            self.lbl_size_est.setText("预估磁盘占用: 等待区域锚点完成")
        else:
            self.lbl_size_est.setText(
                f"共导出 {n_frames} 帧 ({streams} 路输出) | 预估占用: 图片 {total_img:.2f} GB + "
                f"视频 {total_vid:.2f} GB ≈ {total_img + total_vid:.2f} GB"
            )

    # ====================================================================== preview

    def _refresh_region_preview(self, switch_tab: bool = True) -> None:
        if self.current_frame_bgr is None:
            if switch_tab:
                QMessageBox.information(self, "提示", "请先加载视频文件。")
            return
        cfg = self._build_multi_config()
        reg = cfg.regions[self.active_region_idx]
        try:
            geom = compute_output_geometry(reg, ensure_even_for_video=cfg.export_video)
            rect = rectify_frame(
                self.current_frame_bgr, H=geom["H"], out_w=geom["out_w"], out_h=geom["out_h"],
                interpolation=cfg.interpolation, grayscale=cfg.grayscale,
            )
        except Exception as exc:
            if switch_tab:
                QMessageBox.warning(self, "无法生成区域预览", f"[{reg.name}] {exc}")
            return
        self.prev_canvas.preview_inner_quad = geom["dst_quad"]
        self.prev_canvas.seam_lines = []
        self.prev_canvas.region_boxes = []
        self.prev_canvas.set_image_bgr(rect, reset_view=True)
        if switch_tab:
            self.tabs.setCurrentIndex(1)

    def _refresh_stitched_preview(self, switch_tab: bool = True) -> None:
        if self.current_frame_bgr is None:
            if switch_tab:
                QMessageBox.information(self, "提示", "请先加载视频文件。")
            return
        cfg = self._build_multi_config()
        enabled = [r for r in cfg.regions if r.enabled]
        try:
            layout = compute_stitched_layout(
                enabled, direction=cfg.stitch_direction, align=cfg.stitch_align,
                ensure_even_for_video=cfg.export_video,
            )
            parts = [
                rectify_frame(
                    self.current_frame_bgr, H=pl["geom"]["H"], out_w=pl["geom"]["out_w"], out_h=pl["geom"]["out_h"],
                    interpolation=cfg.interpolation, grayscale=cfg.grayscale,
                )
                for pl in layout["placements"]
            ]
            stitched = compose_stitched_frame(parts, layout, grayscale=cfg.grayscale)
        except Exception as exc:
            if switch_tab:
                QMessageBox.warning(self, "无法生成拼接预览", str(exc))
            return
        self.stitch_canvas.preview_inner_quad = None
        orient = "vertical" if layout["direction"] == "horizontal" else "horizontal"
        self.stitch_canvas.seam_lines = [(orient, float(c)) for c in layout["seam_coords"]]
        self.stitch_canvas.region_boxes = [
            (pl["name"], pl["x"], pl["y"], pl["w"], pl["h"], REGION_PALETTE[idx % len(REGION_PALETTE)])
            for idx, pl in enumerate(layout["placements"])
        ]
        self.stitch_canvas.set_image_bgr(stitched, reset_view=True)
        if switch_tab:
            self.tabs.setCurrentIndex(2)

    # ====================================================================== export

    def _choose_output_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择导出目录")
        if d:
            self.ed_out_dir.setText(d)

    def _open_output_dir(self) -> None:
        target = self.last_output_dir or self.ed_out_dir.text().strip()
        if target and Path(target).is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(target))
        else:
            QMessageBox.information(self, "提示", "输出目录尚不存在。")

    def _start_export(self) -> None:
        if self.video_info is None:
            QMessageBox.warning(self, "未加载视频", "请先打开需要矫正的视频文件。")
            return
        cfg = self._build_multi_config()
        enabled = [r for r in cfg.regions if r.enabled]
        if not enabled:
            QMessageBox.warning(self, "无启用区域", "请至少启用 1 个区域。")
            return
        for r in enabled:
            ok, msg = validate_quad(r.src_points)
            if not ok:
                QMessageBox.warning(self, "锚点无效", f"区域「{r.name}」: {msg}")
                return
        if not cfg.export_images and not cfg.export_video:
            QMessageBox.warning(self, "未选择输出格式", "请至少勾选“导出无损图片序列”或“导出视频文件”。")
            return
        is_multi = len(enabled) >= 2
        if is_multi and not cfg.export_separate_regions and not cfg.export_stitched:
            QMessageBox.warning(self, "未选择多平面方案", "请至少勾选“方案 A（分别导出各区域）”或“方案 B（导出展开拼接全景）”。")
            return
        out_dir = self.ed_out_dir.text().strip()
        if not out_dir:
            QMessageBox.warning(self, "未设置输出目录", "请选择输出文件夹。")
            return
        try:
            for r in enabled:
                compute_output_geometry(r, ensure_even_for_video=cfg.export_video)
            if is_multi and cfg.export_stitched:
                compute_stitched_layout(
                    enabled, direction=cfg.stitch_direction, align=cfg.stitch_align,
                    ensure_even_for_video=cfg.export_video,
                )
        except Exception as exc:
            QMessageBox.warning(self, "参数错误", str(exc))
            return

        self.cancel_event.clear()
        self.btn_export.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.progress_bar.setValue(0)
        self._set_status("正在初始化导出任务...")
        bridge, video_path, cancel = self._bridge, self.video_info.path, self.cancel_event

        def _worker() -> None:
            try:
                result = export_multi_plane(
                    video_path=video_path, output_dir=out_dir, config=cfg,
                    progress_callback=lambda d, t, f, e: bridge.progress.emit(int(d), int(t), float(f), float(e)),
                    cancel_event=cancel,
                )
                bridge.finished.emit(result)
            except Exception as exc:
                bridge.failed.emit(str(exc))

        self.export_thread = threading.Thread(target=_worker, daemon=True)
        self.export_thread.start()

    def _cancel_export(self) -> None:
        self.cancel_event.set()
        self._set_status("正在取消，等待当前帧写入完成...")
        self.btn_cancel.setEnabled(False)

    def _on_export_progress(self, done: int, total: int, fps_proc: float, eta_sec: float) -> None:
        pct = 100.0 * done / max(1, total)
        self.progress_bar.setValue(int(pct * 10))
        self._set_status(f"处理中: {done} / {total} 帧 ({pct:.1f}%) | 速度 {fps_proc:.1f} fps | 预计剩余 {eta_sec:.1f}s")

    def _on_export_done(self, result: dict) -> None:
        self.btn_export.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.last_output_dir = result["output_dir"]
        if result["cancelled"]:
            self._set_status(f"已取消，已写入 {result['written_frames']} 帧。")
            return
        self.progress_bar.setValue(1000)
        self._set_status(f"导出完成！共 {result['written_frames']} 帧，耗时 {result['elapsed_sec']:.1f}s。")
        details = [f"输出目录: {result['output_dir']}", f"PIVlab 标定信息: {Path(result['metadata_path']).name}"]
        for rr in result.get("regions", []):
            ow, oh = rr["output_resolution"]
            details.append(f"• 独立区域 [{rr['name']}] ({ow}×{oh} px)")
            if rr.get("image_sequence_dir"):
                details.append(f"    图片: {Path(rr['image_sequence_dir']).name}")
            if rr.get("video_file"):
                details.append(f"    视频: {Path(rr['video_file']).name}")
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
        QMessageBox.information(self, "导出完成", "\n".join(details))

    def _on_export_error(self, message: str) -> None:
        self.btn_export.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self._set_status(f"导出失败: {message}")
        QMessageBox.critical(self, "导出出错", message)

    def closeEvent(self, event) -> None:
        if self.export_thread is not None and self.export_thread.is_alive():
            ans = QMessageBox.question(
                self, "导出进行中", "当前正在执行批量导出，是否取消导出并退出？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.cancel_event.set()
            self.export_thread.join(timeout=3.0)
        event.accept()


def run() -> int:
    """Create the QApplication and show the main window."""
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    if sys.platform.startswith("win"):
        app.setFont(QFont("Microsoft YaHei UI", 9))
    win = MainWindow()
    win.show()
    return app.exec()
