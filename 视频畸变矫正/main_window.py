"""Qt (PySide6) main window for the chute video rectification tool (single & multi-plane, PIVlab-ready export)."""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QObject, QSettings, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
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
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from batch_dialog import BatchExportDialog
from qt_viewport import POINT_COLORS, ImageViewport
from stabilizer import (
    STABILIZE_MOTION_MODES,
    STABILIZE_REF_MODES,
    STABILIZE_ROI_MODES,
    FrameStabilizer,
    StabilizeFrameResult,
    make_identity_result,
)
from rectifier_core import (
    BG_SUB_METHODS,
    BG_SUB_MODES,
    FRAME_NUMBERING_MODES,
    IMAGE_FILE_EXTS,
    IMAGE_FORMATS,
    INTERPOLATION_MODES,
    REGION_PALETTE,
    STITCH_ALIGNMENTS,
    STITCH_DIRECTIONS,
    VIDEO_CODECS,
    VIDEO_FILE_EXTS,
    MultiPlaneConfig,
    PlaneRegionConfig,
    StaticBackgroundModel,
    VideoInfo,
    VideoReader,
    build_static_background,
    check_free_disk_gb,
    compose_stitched_frame,
    compute_cover_rect_uv,
    compute_output_geometry,
    compute_stitched_layout,
    create_clahe,
    estimate_export_sizes_gb,
    estimate_frame_shift_px,
    estimate_native_density,
    export_multi_plane,
    export_rect_corners_in_source,
    find_existing_frame_files,
    make_red_cyan_overlay,
    order_points_clockwise,
    postprocess_rectified_frame,
    read_image_unicode_safe,
    rectify_frame,
    resolve_export_rect_uv,
    rotate_quad_clockwise,
    source_to_uv,
    validate_quad,
)

POINT_LABELS = ["1: 左上 (TL)", "2: 右上 (TR)", "3: 右下 (BR)", "4: 左下 (BL)"]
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
        self.setWindowTitle("斜槽视频透视畸变矫正工具 (支持标定/实验双素材 · 单/多平面展开 · PIVlab 无损导出)")
        self.resize(1480, 920)
        self.setMinimumSize(1160, 720)
        self.setStyleSheet(APP_QSS)
        self.setAcceptDrops(True)

        is_dark = self.palette().window().color().lightness() < 128
        self._hint_style = "color: #a8b0b8;" if is_dark else "color: #666666;"
        self._blue_style = "color: #64b5f6; font-weight: bold;" if is_dark else "color: #1565c0; font-weight: bold;"
        self._teal_style = "color: #4db6ac;" if is_dark else "color: #00796b;"
        self._warn_style = "color: #ffab91;" if is_dark else "color: #d84315;"

        self.video_info: Optional[VideoInfo] = None
        self.video_reader: Optional[VideoReader] = None
        self.current_frame_idx = 0
        self.current_frame_bgr: Optional[np.ndarray] = None
        self.single_ref_frame_bgr: Optional[np.ndarray] = None

        self.calib_ref_path: str = ""
        self.calib_video_info: Optional[VideoInfo] = None
        self.calib_video_reader: Optional[VideoReader] = None
        self.calib_ref_frame_idx = 0
        self.calib_frame_bgr: Optional[np.ndarray] = None

        self.cancel_event = threading.Event()
        self.export_thread: Optional[threading.Thread] = None
        self.last_output_dir: Optional[str] = None
        self._last_dir: str = ""
        self._updating_ui = True  # suppress change handlers while the UI is being built

        self.regions: list[PlaneRegionConfig] = [PlaneRegionConfig(name="区域1_斜槽")]
        self.active_region_idx = 0

        self._stab_rois: list[list[float]] = []
        self._preview_stabilizer: Optional[FrameStabilizer] = None
        self._preview_stab_key: Optional[tuple] = None
        self._stab_ref_cache: dict[tuple, np.ndarray] = {}
        self._preview_bg_model: Optional[StaticBackgroundModel] = None
        self._preview_bg_key: Optional[tuple] = None

        self._undo_stack: list[tuple] = []
        self._redo_stack: list[tuple] = []
        self._pending_snapshot: Optional[tuple] = None

        self._scrub_timer = QTimer(self)
        self._scrub_timer.setSingleShot(True)
        self._scrub_timer.setInterval(35)
        self._scrub_timer.timeout.connect(self._flush_scrub_frame)

        self._preprocess_preview_timer = QTimer(self)
        self._preprocess_preview_timer.setSingleShot(True)
        self._preprocess_preview_timer.setInterval(150)
        self._preprocess_preview_timer.timeout.connect(self._refresh_active_preview_if_visible)

        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._on_play_tick)
        self._is_playing = False

        self._bridge = _ExportBridge()
        self._bridge.progress.connect(self._on_export_progress)
        self._bridge.finished.connect(self._on_export_done)
        self._bridge.failed.connect(self._on_export_error)

        self._build_ui()
        self._restore_preferences()
        self._updating_ui = False
        self._load_active_region_into_ui()
        self._refresh_region_tree()
        self._sync_canvas_regions()
        self._update_toolbar_visibility()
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

    def _hint(self, text: str) -> QLabel:
        lb = QLabel(text)
        lb.setWordWrap(True)
        lb.setStyleSheet(self._hint_style)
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
        btn_fit = QPushButton("适应窗口 (F)")
        btn_fit.clicked.connect(self._fit_current_view)
        self.chk_grid = QCheckBox("辅助网格")
        self.chk_grid.setChecked(True)
        self.chk_loupe = QCheckBox("放大镜")
        self.chk_loupe.setChecked(True)
        self.chk_grid.toggled.connect(self._toggle_overlay)
        self.chk_loupe.toggled.connect(self._toggle_overlay)

        self.cb_src_display = _NoWheelComboBox()
        self.cb_src_display.addItem("显示: 实验视频", "video")
        self.cb_src_display.addItem("显示: 标定参考(带标定板)", "calib")
        self.cb_src_display.addItem("显示: 红青叠图(机位偏移检查)", "diff")
        self.cb_src_display.currentIndexChanged.connect(self._on_src_display_changed)

        self.btn_set_single_ref = QPushButton("设当前帧为对比基准")
        self.btn_set_single_ref.setToolTip("在单视频模式下将当前帧存为参考帧，用于红青叠图检查机位是否碰歪")
        self.btn_set_single_ref.clicked.connect(self._set_single_ref_frame)

        self.cb_prev_source = _NoWheelComboBox()
        self.cb_prev_source.addItem("预览: 实验视频", "video")
        self.cb_prev_source.addItem("预览: 标定参考", "calib")
        self.cb_prev_source.currentIndexChanged.connect(self._on_prev_source_changed)
        self._set_calib_display_enabled(False)

        self.btn_ruler = QPushButton("📏 测量尺")
        self.btn_ruler.setCheckable(True)
        self.btn_ruler.setToolTip("开启后在矫正预览图上按住左键拖拽测量像素与物理距离（右键/中键仍可平移）")
        self.btn_ruler.toggled.connect(self._toggle_ruler)

        btn_prev = QPushButton("刷新当前区域预览")
        btn_prev.clicked.connect(lambda: self._refresh_region_preview(True))
        btn_stitch = QPushButton("刷新展开拼接预览")
        btn_stitch.clicked.connect(lambda: self._refresh_stitched_preview(True))

        for w in (
            btn_fit,
            self.chk_grid,
            self.chk_loupe,
            self.cb_src_display,
            self.btn_set_single_ref,
            self.cb_prev_source,
            self.btn_ruler,
        ):
            tb.addWidget(w)
        tb.addStretch(1)
        tb.addWidget(btn_stitch)
        tb.addWidget(btn_prev)
        ll.addLayout(tb)

        self.tabs = QTabWidget()
        self.src_canvas = ImageViewport(
            interactive_points=True,
            empty_hint=(
                "点击右侧「打开实验视频」或「打开标定照片/视频」（也支持直接拖入文件）\n\n"
                "提示：可先加载带标定板的照片/视频选好 4 个锚点，再加载无标定板的正式实验视频预览与导出！\n"
                "• 左键放置/拖动锚点（选中后可用方向键亚像素微调） | 滚轮缩放 | 右键平移 | Ctrl+Z 撤销"
            ),
        )
        self.src_canvas.pointsChanged.connect(self._on_canvas_points_changed)
        self.src_canvas.exportCornerChanged.connect(self._on_export_corner_dragged)
        self.src_canvas.interactionStarted.connect(self._on_canvas_interaction_started)
        self.src_canvas.interactionFinished.connect(self._on_canvas_interaction_finished)
        self.src_canvas.stabRoisChanged.connect(self._on_stab_rois_changed)
        self.prev_canvas = ImageViewport(
            interactive_points=False, empty_hint="点击「刷新当前区域预览」查看当前选中区域的矩形矫正效果"
        )
        self.stitch_canvas = ImageViewport(
            interactive_points=False,
            empty_hint="启用至少 2 个区域并完成标定后，点击「刷新展开拼接预览」查看多平面展开拼接全景",
        )
        self.tabs.addTab(self.src_canvas, "  1. 选点标定 (标定板/实验帧)  ")
        self.tabs.addTab(self.prev_canvas, "  2. 当前区域矫正预览  ")
        self.tabs.addTab(self.stitch_canvas, "  3. 多区域展开拼接预览  ")
        self.tabs.currentChanged.connect(self._on_tab_changed)
        ll.addWidget(self.tabs, 1)

        tl = QHBoxLayout()
        self.btn_play = QPushButton("▶ 播放")
        self.btn_play.setToolTip("播放 / 暂停实验视频 (快捷键: Space)")
        self.btn_play.clicked.connect(self._toggle_play)
        b_back10 = QPushButton("« 10")
        b_back10.setToolTip("后退 10 帧 (Shift+←)")
        b_back10.clicked.connect(lambda: self._step_frame(-10))
        b_prev = QPushButton("◀")
        b_prev.setToolTip("上一帧 (←)")
        b_prev.clicked.connect(lambda: self._step_frame(-1))
        b_next = QPushButton("▶")
        b_next.setToolTip("下一帧 (→)")
        b_next.clicked.connect(lambda: self._step_frame(1))
        b_fwd10 = QPushButton("10 »")
        b_fwd10.setToolTip("前进 10 帧 (Shift+→)")
        b_fwd10.clicked.connect(lambda: self._step_frame(10))
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.valueChanged.connect(self._on_slider_moved)
        self.frame_slider.sliderReleased.connect(self._flush_scrub_frame)
        self.spn_frame = QSpinBox()
        self.spn_frame.setRange(0, 0)
        self.spn_frame.setFixedWidth(74)
        self.spn_frame.setToolTip("输入帧号直接跳转")
        self.spn_frame.valueChanged.connect(self._on_spin_frame_changed)
        self.lbl_frame = QLabel("/ 0  (00:00.000)")
        self.lbl_frame.setMinimumWidth(145)
        b_start = QPushButton("设为起始帧")
        b_start.clicked.connect(self._set_current_as_start)
        b_end = QPushButton("设为结束帧")
        b_end.clicked.connect(self._set_current_as_end)
        for w in (self.btn_play, b_back10, b_prev, b_next, b_fwd10):
            tl.addWidget(w)
        tl.addWidget(self.frame_slider, 1)
        tl.addWidget(QLabel("帧:"))
        tl.addWidget(self.spn_frame)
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
        self._build_stabilize_section(rl)
        self._build_range_section(rl)
        self._build_preprocess_section(rl)
        self._build_export_settings_section(rl)
        self._build_run_section(rl)
        rl.addStretch(1)
        scroll.setWidget(right)
        split.addWidget(scroll)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([985, 495])

    # ---- 1. video & calibration reference ----
    def _build_video_section(self, rl: QVBoxLayout) -> None:
        lay = self._group("1. 实验视频与标定参考 (GoPro Linear)", rl)
        row = QHBoxLayout()
        btn = QPushButton("打开实验视频...")
        btn.clicked.connect(self._open_video)
        self.lbl_video_path = QLabel("未加载实验视频")
        row.addWidget(btn)
        row.addWidget(self.lbl_video_path, 1)
        lay.addLayout(row)
        self.lbl_video_meta = QLabel("分辨率: --  |  帧率: --  |  总帧数: --")
        self.lbl_video_meta.setStyleSheet(self._hint_style)
        lay.addWidget(self.lbl_video_meta)

        row_cal = QHBoxLayout()
        btn_cal = QPushButton("打开标定照片/视频...")
        btn_cal.setToolTip("可选：导入带标定板的单独照片或视频用于选点，正式实验视频无需含标定板")
        btn_cal.clicked.connect(self._open_calib_ref)
        self.btn_clear_calib = QPushButton("清除")
        self.btn_clear_calib.setEnabled(False)
        self.btn_clear_calib.clicked.connect(self._clear_calib_ref)
        self.lbl_calib_path = QLabel("未单独加载 (直接用实验视频选点)")
        self.lbl_calib_path.setStyleSheet(self._hint_style)
        row_cal.addWidget(btn_cal)
        row_cal.addWidget(self.btn_clear_calib)
        row_cal.addWidget(self.lbl_calib_path, 1)
        lay.addLayout(row_cal)

        self.frm_calib_timeline = QWidget()
        ct = QHBoxLayout(self.frm_calib_timeline)
        ct.setContentsMargins(0, 0, 0, 0)
        ct.addWidget(QLabel("标定视频帧:"))
        b_cp = QPushButton("◀")
        b_cp.setFixedWidth(28)
        b_cp.clicked.connect(lambda: self._step_calib_frame(-1))
        b_cn = QPushButton("▶")
        b_cn.setFixedWidth(28)
        b_cn.clicked.connect(lambda: self._step_calib_frame(1))
        self.calib_slider = QSlider(Qt.Orientation.Horizontal)
        self.calib_slider.setRange(0, 0)
        self.calib_slider.valueChanged.connect(self._on_calib_slider_changed)
        self.spn_calib_frame = QSpinBox()
        self.spn_calib_frame.setRange(0, 0)
        self.spn_calib_frame.setFixedWidth(68)
        self.spn_calib_frame.valueChanged.connect(self._on_calib_spin_changed)
        ct.addWidget(b_cp)
        ct.addWidget(self.calib_slider, 1)
        ct.addWidget(self.spn_calib_frame)
        ct.addWidget(b_cn)
        self.frm_calib_timeline.setVisible(False)
        lay.addWidget(self.frm_calib_timeline)

        self.lbl_res_warn = QLabel("")
        self.lbl_res_warn.setWordWrap(True)
        self.lbl_res_warn.setStyleSheet(self._warn_style)
        self.lbl_res_warn.setVisible(False)
        lay.addWidget(self.lbl_res_warn)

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
        self.lbl_active_title.setStyleSheet(self._blue_style)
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
            ("顺时针旋转90°", self._rotate_points_cw),
            ("撤销一点", self._undo_point),
            ("清空重选", self._clear_points),
        ):
            b = QPushButton(text)
            b.clicked.connect(fn)
            r1.addWidget(b)
        r1.addStretch(1)
        lay.addLayout(r1)

        r2 = QHBoxLayout()
        b_inh = QPushButton("承接上一区域转折线 (自动填 P1/P4)")
        b_inh.clicked.connect(self._inherit_prev_seam_points)
        self.btn_undo = QPushButton("撤销 (Ctrl+Z)")
        self.btn_undo.setEnabled(False)
        self.btn_undo.clicked.connect(self._undo)
        self.btn_redo = QPushButton("重做 (Ctrl+Y)")
        self.btn_redo.setEnabled(False)
        self.btn_redo.clicked.connect(self._redo)
        r2.addWidget(b_inh, 1)
        r2.addWidget(self.btn_undo)
        r2.addWidget(self.btn_redo)
        lay.addLayout(r2)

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
        self.lbl_geom.setStyleSheet(self._blue_style)
        lay.addWidget(self.lbl_geom)

        self._watch(
            self.ed_phys_w, self.ed_phys_h, self.cb_unit, self.ed_ppu, self.ed_ratio_w, self.ed_ratio_h,
            self.cb_ratio_axis, self.ed_ratio_px, self.ed_px_w, self.ed_px_h, self.cb_interp,
        )

    # ---- 5. export region ----
    def _build_export_region_section(self, rl: QVBoxLayout) -> None:
        lay = self._group("5. 导出区域 (可与标定区域分开选择)", rl)
        lay.addWidget(self._hint("锚点只用于标定(如标定板/A4纸)；导出范围可单独设定，不必局限于锚点围成的区域。"))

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
                "也可在「1. 选点标定」画面中拖动金色方块直接调整。"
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

    # ---- 6. camera shake stabilization ----
    def _build_stabilize_section(self, rl: QVBoxLayout) -> None:
        lay = self._group("6. 机位抖动矫正 / 稳像 (可选，单次重采样)", rl)
        self.chk_stabilize = QCheckBox("启用机位抖动矫正 (静态背景锁定，单次重采样无损)")
        self.chk_stabilize.toggled.connect(self._on_stabilize_toggled)
        lay.addWidget(self.chk_stabilize)

        self.frm_stab_opts = QWidget()
        v = QVBoxLayout(self.frm_stab_opts)
        v.setContentsMargins(14, 2, 0, 0)
        v.setSpacing(5)
        v.addWidget(self._hint("追踪斜槽外的静止背景特征，将每帧姿态单次合并进透视矩阵，不引入二次重采样。"))

        g = QGridLayout()
        g.setContentsMargins(0, 0, 0, 0)
        self.cb_stab_motion = self._combo([(val, k) for k, val in STABILIZE_MOTION_MODES.items()])
        self.cb_stab_ref = self._combo([(val, k) for k, val in STABILIZE_REF_MODES.items()])
        self.cb_stab_roi_mode = self._combo([(val, k) for k, val in STABILIZE_ROI_MODES.items()])
        self.cb_stab_roi_mode.currentIndexChanged.connect(self._on_stab_roi_mode_changed)
        g.addWidget(QLabel("运动模型:"), 0, 0)
        g.addWidget(self.cb_stab_motion, 0, 1)
        g.addWidget(QLabel("锁定基准:"), 1, 0)
        g.addWidget(self.cb_stab_ref, 1, 1)
        g.addWidget(QLabel("静止参考区:"), 2, 0)
        g.addWidget(self.cb_stab_roi_mode, 2, 1)
        g.setColumnStretch(1, 1)
        v.addLayout(g)

        self.frm_stab_rois = QWidget()
        rr = QHBoxLayout(self.frm_stab_rois)
        rr.setContentsMargins(0, 0, 0, 0)
        self.btn_draw_stab_roi = QPushButton("+ 框选静止背景区")
        self.btn_draw_stab_roi.setCheckable(True)
        self.btn_draw_stab_roi.setToolTip("开启后在「1. 选点标定」左键拖拽框选完全不动的支架/墙面/桌面")
        self.btn_draw_stab_roi.toggled.connect(self._toggle_draw_stab_roi)
        b_undo_roi = QPushButton("撤销一框")
        b_undo_roi.clicked.connect(self._undo_stab_roi)
        b_clr_roi = QPushButton("清空")
        b_clr_roi.clicked.connect(self._clear_stab_rois)
        self.lbl_stab_roi_count = QLabel("已框选 0 个静止区")
        self.lbl_stab_roi_count.setStyleSheet(self._hint_style)
        for w in (self.btn_draw_stab_roi, b_undo_roi, b_clr_roi, self.lbl_stab_roi_count):
            rr.addWidget(w)
        rr.addStretch(1)
        self.frm_stab_rois.setVisible(False)
        v.addWidget(self.frm_stab_rois)

        tr = QHBoxLayout()
        b_test_stab = QPushButton("测试当前帧稳像偏移")
        b_test_stab.clicked.connect(self._test_current_stabilization)
        self.lbl_stab_info = QLabel("未测试（切至预览页或红青叠图也会自动预览稳像）")
        self.lbl_stab_info.setWordWrap(True)
        self.lbl_stab_info.setStyleSheet(self._teal_style)
        tr.addWidget(b_test_stab)
        tr.addWidget(self.lbl_stab_info, 1)
        v.addLayout(tr)

        self.frm_stab_opts.setVisible(False)
        lay.addWidget(self.frm_stab_opts)

        self._watch(self.chk_stabilize, self.cb_stab_motion, self.cb_stab_ref, self.cb_stab_roi_mode)

    # ---- 7. frame range & numbering ----
    def _build_range_section(self, rl: QVBoxLayout) -> None:
        lay = self._group("7. 帧范围与色彩", rl)
        row = QHBoxLayout()
        self.ed_start, self.ed_end, self.ed_step = self._edit("0", 72), self._edit("0", 72), self._edit("1", 52)
        for txt, ed in (("起始帧:", self.ed_start), ("结束帧:", self.ed_end), ("步长:", self.ed_step)):
            row.addWidget(QLabel(txt))
            row.addWidget(ed)
        row.addStretch(1)
        lay.addLayout(row)

        nr = QHBoxLayout()
        nr.addWidget(QLabel("图片帧号命名:"))
        self.cb_frame_num = self._combo([(v, k) for k, v in FRAME_NUMBERING_MODES.items()])
        nr.addWidget(self.cb_frame_num, 1)
        lay.addLayout(nr)

        self.chk_gray = QCheckBox("转为 8 位灰度输出 (PIVlab 推荐：零精度损失，体积减至 1/3)")
        self.chk_gray.toggled.connect(self._schedule_preprocess_preview)
        lay.addWidget(self.chk_gray)
        self.chk_valid_mask = QCheckBox("自动导出有效像素 Mask (PIVlab 屏蔽黑边)")
        self.chk_valid_mask.setChecked(True)
        lay.addWidget(self.chk_valid_mask)
        self._watch(self.ed_start, self.ed_end, self.ed_step, self.cb_frame_num, self.chk_gray, self.chk_valid_mask)

    # ---- 8. preprocessing (static background subtraction & CLAHE) ----
    def _build_preprocess_section(self, rl: QVBoxLayout) -> None:
        lay = self._group("8. 导出预处理：静态背景扣除与 CLAHE 增强 (可选)", rl)

        self.chk_bg_sub = QCheckBox("启用静态背景扣除 (去除静止斜槽底板/反光)")
        self.chk_bg_sub.toggled.connect(self._on_bg_sub_toggled)
        lay.addWidget(self.chk_bg_sub)

        self.frm_bg_opts = QWidget()
        bv = QVBoxLayout(self.frm_bg_opts)
        bv.setContentsMargins(14, 2, 0, 0)
        bv.setSpacing(5)
        bv.addWidget(self._hint("对拉直画面做静态背景扣除，可消除静止底板/固定反光造成的 PIV 零位移锁死。"))

        r_mode = QHBoxLayout()
        r_mode.addWidget(QLabel("背景来源:"))
        self.cb_bg_mode = self._combo([(v, k) for k, v in BG_SUB_MODES.items()])
        idx_med = self.cb_bg_mode.findData("median_first_n")
        if idx_med >= 0:
            self.cb_bg_mode.setCurrentIndex(idx_med)
        self.cb_bg_mode.currentIndexChanged.connect(self._on_bg_mode_changed)
        r_mode.addWidget(self.cb_bg_mode, 1)
        bv.addLayout(r_mode)

        self.frm_bg_single = QWidget()
        r_single = QHBoxLayout(self.frm_bg_single)
        r_single.setContentsMargins(0, 0, 0, 0)
        r_single.addWidget(QLabel("静止帧号:"))
        self.spn_bg_frame = QSpinBox()
        self.spn_bg_frame.setRange(0, 0)
        self.spn_bg_frame.setFixedWidth(84)
        self.spn_bg_frame.valueChanged.connect(self._schedule_preprocess_preview)
        self.btn_set_bg_frame = QPushButton("设为当前帧")
        self.btn_set_bg_frame.clicked.connect(self._set_current_as_bg_frame)
        r_single.addWidget(self.spn_bg_frame)
        r_single.addWidget(self.btn_set_bg_frame)
        r_single.addStretch(1)
        bv.addWidget(self.frm_bg_single)

        self.frm_bg_median = QWidget()
        r_med = QHBoxLayout(self.frm_bg_median)
        r_med.setContentsMargins(0, 0, 0, 0)
        r_med.addWidget(QLabel("中值帧数 N:"))
        self.spn_bg_median_n = QSpinBox()
        self.spn_bg_median_n.setRange(1, 300)
        self.spn_bg_median_n.setValue(30)
        self.spn_bg_median_n.setFixedWidth(72)
        self.spn_bg_median_n.valueChanged.connect(self._schedule_preprocess_preview)
        r_med.addWidget(self.spn_bg_median_n)
        r_med.addWidget(self._hint("(推荐 15~50 帧)"))
        r_med.addStretch(1)
        bv.addWidget(self.frm_bg_median)

        r_method = QHBoxLayout()
        r_method.addWidget(QLabel("扣除方式:"))
        self.cb_bg_method = self._combo([(v, k) for k, v in BG_SUB_METHODS.items()])
        self.cb_bg_method.currentIndexChanged.connect(self._schedule_preprocess_preview)
        r_method.addWidget(self.cb_bg_method, 1)
        bv.addLayout(r_method)

        self.lbl_bg_info = QLabel("将在矫正预览与导出时应用（背景模型自动缓存）")
        self.lbl_bg_info.setWordWrap(True)
        self.lbl_bg_info.setStyleSheet(self._teal_style)
        bv.addWidget(self.lbl_bg_info)

        self.frm_bg_opts.setVisible(False)
        lay.addWidget(self.frm_bg_opts)
        self._update_bg_mode_visibility()

        self.chk_clahe = QCheckBox("启用 CLAHE 局部对比度增强 (提升暗部/颗粒纹理)")
        self.chk_clahe.toggled.connect(self._on_clahe_toggled)
        lay.addWidget(self.chk_clahe)

        self.frm_clahe_opts = QWidget()
        cv_lay = QVBoxLayout(self.frm_clahe_opts)
        cv_lay.setContentsMargins(14, 2, 0, 0)
        cv_lay.setSpacing(5)
        cv_lay.addWidget(self._hint("在背景扣除之后执行；彩色图仅增强明度通道 (Lab L)，不改变色彩。"))
        r_clahe = QHBoxLayout()
        r_clahe.addWidget(QLabel("clipLimit:"))
        self.spn_clahe_clip = QDoubleSpinBox()
        self.spn_clahe_clip.setRange(0.5, 40.0)
        self.spn_clahe_clip.setSingleStep(0.5)
        self.spn_clahe_clip.setDecimals(1)
        self.spn_clahe_clip.setValue(2.0)
        self.spn_clahe_clip.setFixedWidth(72)
        self.spn_clahe_clip.valueChanged.connect(self._schedule_preprocess_preview)
        r_clahe.addWidget(self.spn_clahe_clip)
        r_clahe.addWidget(QLabel("网格:"))
        self.spn_clahe_tile = QSpinBox()
        self.spn_clahe_tile.setRange(2, 64)
        self.spn_clahe_tile.setValue(8)
        self.spn_clahe_tile.setFixedWidth(64)
        self.spn_clahe_tile.valueChanged.connect(self._schedule_preprocess_preview)
        r_clahe.addWidget(self.spn_clahe_tile)
        r_clahe.addWidget(self._hint("×N (默认 2.0, 8×8)"))
        r_clahe.addStretch(1)
        cv_lay.addLayout(r_clahe)

        self.frm_clahe_opts.setVisible(False)
        lay.addWidget(self.frm_clahe_opts)

    # ---- 9. export settings ----
    def _build_export_settings_section(self, rl: QVBoxLayout) -> None:
        lay = self._group("9. 无损导出设置 (支持多平面独立 + 展开拼接)", rl)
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
        self.lbl_stitch.setStyleSheet(self._teal_style)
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
        self.lbl_size_est.setStyleSheet(self._warn_style)
        lay.addWidget(self.lbl_size_est)

        self._watch(
            self.chk_separate, self.chk_stitched, self.cb_stitch_dir, self.cb_stitch_align,
            self.chk_images, self.cb_img_fmt, self.chk_video, self.cb_codec,
        )

    # ---- 10. run ----
    def _build_run_section(self, rl: QVBoxLayout) -> None:
        lay = self._group("10. 执行导出", rl)
        row = QHBoxLayout()
        self.btn_export = QPushButton("开始批量矫正并导出")
        self.btn_export.setStyleSheet("font-weight: bold;")
        self.btn_export.setMinimumHeight(34)
        self.btn_export.clicked.connect(self._start_export)
        self.btn_batch = QPushButton("批量队列导出...")
        self.btn_batch.setMinimumHeight(34)
        self.btn_batch.setToolTip("复用当前标定参数，一次排队导出同机位的多组实验视频")
        self.btn_batch.clicked.connect(self._open_batch_dialog)
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_export)
        self.btn_open_out = QPushButton("打开目录")
        self.btn_open_out.clicked.connect(self._open_output_dir)
        row.addWidget(self.btn_export, 1)
        row.addWidget(self.btn_batch)
        row.addWidget(self.btn_cancel)
        row.addWidget(self.btn_open_out)
        lay.addLayout(row)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setTextVisible(False)
        lay.addWidget(self.progress_bar)
        self.lbl_status = QLabel("就绪。请先打开实验视频（或先打开带标定板的照片/视频选点）。")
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

    # ====================================================================== preferences & undo/redo

    def _restore_preferences(self) -> None:
        if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            return
        try:
            s = QSettings("ChuteRectifier", "MainWindow")
            geom = s.value("geometry")
            if geom is not None:
                self.restoreGeometry(geom)
            self._last_dir = str(s.value("last_dir", "") or "")
            if s.contains("grayscale"):
                self.chk_gray.setChecked(bool(s.value("grayscale", False, type=bool)))
            if s.contains("export_valid_mask"):
                self.chk_valid_mask.setChecked(bool(s.value("export_valid_mask", True, type=bool)))
            for cb, key in (
                (self.cb_img_fmt, s.value("image_format", "")),
                (self.cb_codec, s.value("video_codec", "")),
                (self.cb_frame_num, s.value("frame_numbering", "")),
            ):
                if key:
                    idx = cb.findData(str(key))
                    if idx >= 0:
                        cb.setCurrentIndex(idx)
        except Exception:
            pass

    def _save_preferences(self) -> None:
        if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            return
        try:
            s = QSettings("ChuteRectifier", "MainWindow")
            s.setValue("geometry", self.saveGeometry())
            s.setValue("last_dir", self._last_dir)
            s.setValue("grayscale", self.chk_gray.isChecked())
            s.setValue("export_valid_mask", self.chk_valid_mask.isChecked())
            s.setValue("image_format", self.cb_img_fmt.currentData())
            s.setValue("video_codec", self.cb_codec.currentData())
            s.setValue("frame_numbering", self.cb_frame_num.currentData())
        except Exception:
            pass

    def _capture_snapshot(self) -> tuple:
        reg = self._active_region()
        return (
            self.active_region_idx,
            [[float(p[0]), float(p[1])] for p in reg.src_points],
            reg.export_mode,
            [float(x) for x in reg.export_rect],
        )

    def _update_undo_buttons(self) -> None:
        self.btn_undo.setEnabled(bool(self._undo_stack))
        self.btn_redo.setEnabled(bool(self._redo_stack))

    def _push_undo_snapshot(self, snap: Optional[tuple] = None) -> None:
        s = snap if snap is not None else self._capture_snapshot()
        if self._undo_stack and self._undo_stack[-1] == s:
            return
        self._undo_stack.append(s)
        if len(self._undo_stack) > 50:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self._update_undo_buttons()

    def _apply_snapshot(self, snap: tuple) -> None:
        idx, pts, mode, rect = snap
        if not (0 <= idx < len(self.regions)):
            return
        self.active_region_idx = idx
        reg = self.regions[idx]
        reg.src_points = [[float(p[0]), float(p[1])] for p in pts]
        reg.export_mode = mode
        reg.export_rect = [float(x) for x in rect]
        self._load_active_region_into_ui()
        self._refresh_region_tree()
        self._refresh_summary_labels()

    def _on_canvas_interaction_started(self) -> None:
        self._pending_snapshot = self._capture_snapshot()

    def _on_canvas_interaction_finished(self) -> None:
        if self._pending_snapshot is not None:
            if self._pending_snapshot != self._capture_snapshot():
                self._push_undo_snapshot(self._pending_snapshot)
            self._pending_snapshot = None

    def _undo(self) -> None:
        if not self._undo_stack:
            return
        cur = self._capture_snapshot()
        snap = self._undo_stack.pop()
        self._redo_stack.append(cur)
        self._apply_snapshot(snap)
        self._update_undo_buttons()
        self._set_status("已撤销上一步锚点/导出区域操作。")

    def _redo(self) -> None:
        if not self._redo_stack:
            return
        cur = self._capture_snapshot()
        snap = self._redo_stack.pop()
        self._undo_stack.append(cur)
        self._apply_snapshot(snap)
        self._update_undo_buttons()
        self._set_status("已重做锚点/导出区域操作。")

    def _inherit_prev_seam_points(self) -> None:
        """Pre-fill current region's shared seam vertices from the previous region."""
        if self.active_region_idx == 0:
            QMessageBox.information(self, "提示", "请先切换到第 2 个（或后续）区域后再使用此功能。")
            return
        prev_reg = self.regions[self.active_region_idx - 1]
        if len(prev_reg.src_points) != 4:
            QMessageBox.information(self, "提示", f"上一区域「{prev_reg.name}」尚未选满 4 个锚点。")
            return
        self._push_undo_snapshot()
        pp = order_points_clockwise(prev_reg.src_points)
        direction = self.cb_stitch_dir.currentData() or "horizontal"
        wh = self._get_active_source_wh()
        iw = (wh[0] - 1) if wh else 1920
        ih = (wh[1] - 1) if wh else 1080
        if direction == "horizontal":
            tr, br = pp[1], pp[2]
            dx = max(80.0, abs(pp[1][0] - pp[0][0]) * 0.8)
            new_pts = [
                [round(tr[0], 2), round(tr[1], 2)],
                [round(min(iw, tr[0] + dx), 2), round(tr[1], 2)],
                [round(min(iw, br[0] + dx), 2), round(br[1], 2)],
                [round(br[0], 2), round(br[1], 2)],
            ]
        else:
            bl, br = pp[3], pp[2]
            dy = max(80.0, abs(pp[3][1] - pp[0][1]) * 0.8)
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

    # ====================================================================== change handlers & toolbar

    def _on_any_param_changed(self, *_args) -> None:
        if self._updating_ui:
            return
        self._save_ui_to_active_region()
        self._refresh_region_tree()
        self._refresh_summary_labels()

    # ---- stabilization handlers & live preview cache ----

    def _invalidate_preview_stabilizer(self) -> None:
        self._preview_stabilizer = None
        self._preview_stab_key = None
        self._preview_bg_model = None
        self._preview_bg_key = None

    def _invalidate_preview_bg_model(self) -> None:
        self._preview_bg_model = None
        self._preview_bg_key = None

    def _update_bg_mode_visibility(self) -> None:
        mode = self.cb_bg_mode.currentData() or "median_first_n"
        self.frm_bg_single.setVisible(mode == "single_frame")
        self.frm_bg_median.setVisible(mode != "single_frame")

    def _refresh_active_preview_if_visible(self) -> None:
        if self._updating_ui:
            return
        tab = self.tabs.currentIndex()
        if tab == 1:
            self._refresh_region_preview(switch_tab=False)
        elif tab == 2:
            self._refresh_stitched_preview(switch_tab=False)

    def _schedule_preprocess_preview(self, *_args) -> None:
        if self._updating_ui:
            return
        tab = self.tabs.currentIndex()
        if tab in (1, 2):
            self._preprocess_preview_timer.start()

    def _on_bg_sub_toggled(self, checked: bool) -> None:
        self.frm_bg_opts.setVisible(checked)
        if not checked:
            self._invalidate_preview_bg_model()
        if self._updating_ui:
            return
        self._refresh_active_preview_if_visible()

    def _on_bg_mode_changed(self, *_args) -> None:
        self._update_bg_mode_visibility()
        self._invalidate_preview_bg_model()
        if self._updating_ui:
            return
        self._refresh_active_preview_if_visible()

    def _on_clahe_toggled(self, checked: bool) -> None:
        self.frm_clahe_opts.setVisible(checked)
        if self._updating_ui:
            return
        self._refresh_active_preview_if_visible()

    def _set_current_as_bg_frame(self) -> None:
        if self.video_info is None:
            QMessageBox.information(self, "提示", "请先加载实验视频。")
            return
        self.spn_bg_frame.setValue(self.current_frame_idx)
        self._set_status(f"已将第 {self.current_frame_idx} 帧设为静态背景扣除参考帧。")

    def _sync_stab_roi_ui(self) -> None:
        show = self.chk_stabilize.isChecked() and (self.cb_stab_roi_mode.currentData() == "custom_rois")
        self.frm_stab_rois.setVisible(show)
        self.lbl_stab_roi_count.setText(f"已框选 {len(self._stab_rois)} 个静止区")
        self.src_canvas.set_stab_rois(self._stab_rois, show=show)
        if not show and self.btn_draw_stab_roi.isChecked():
            self.btn_draw_stab_roi.setChecked(False)

    def _on_stabilize_toggled(self, checked: bool) -> None:
        self.frm_stab_opts.setVisible(checked)
        self._sync_stab_roi_ui()
        if self._updating_ui:
            return
        tab = self.tabs.currentIndex()
        if tab == 0 and self.cb_src_display.currentData() == "diff":
            self._refresh_src_canvas(reset_view=False)
        elif tab == 1:
            self._refresh_region_preview(switch_tab=False)
        elif tab == 2:
            self._refresh_stitched_preview(switch_tab=False)

    def _on_stab_roi_mode_changed(self, *_args) -> None:
        self._sync_stab_roi_ui()
        self._invalidate_preview_stabilizer()

    def _toggle_draw_stab_roi(self, checked: bool) -> None:
        self.src_canvas.set_drawing_stab_roi(checked)
        if checked:
            self.tabs.setCurrentIndex(0)
            self._set_status("静止区框选已开启：请在左侧画面用左键拖拽框选静止背景（如支架/墙面/桌面）。")

    def _on_stab_rois_changed(self, rois: list) -> None:
        self._stab_rois = [[float(v) for v in r] for r in rois]
        self._invalidate_preview_stabilizer()
        self._sync_stab_roi_ui()

    def _undo_stab_roi(self) -> None:
        if self._stab_rois:
            self._stab_rois.pop()
            self._invalidate_preview_stabilizer()
            self._sync_stab_roi_ui()

    def _clear_stab_rois(self) -> None:
        if self._stab_rois:
            self._stab_rois.clear()
            self._invalidate_preview_stabilizer()
            self._sync_stab_roi_ui()

    def _get_stab_reference_frame(self, cfg: MultiPlaneConfig) -> Optional[tuple[np.ndarray, int, tuple]]:
        if (
            cfg.stabilize_ref_mode == "calib_or_start"
            and self.calib_frame_bgr is not None
            and self.video_info is not None
            and self.calib_frame_bgr.shape[:2] == (self.video_info.height, self.video_info.width)
        ):
            return self.calib_frame_bgr, -1, ("calib", self.calib_ref_path, self.calib_ref_frame_idx)
        if self.video_info is None or self.video_reader is None:
            return None
        ref_idx = 0 if cfg.stabilize_ref_mode == "first_frame" else max(0, min(cfg.start_frame, self.video_info.frame_count - 1))
        if ref_idx == self.current_frame_idx and self.current_frame_bgr is not None:
            return self.current_frame_bgr, ref_idx, ("video", self.video_info.path, ref_idx)
        cache_key = (self.video_info.path, ref_idx)
        if cache_key not in self._stab_ref_cache:
            try:
                self._stab_ref_cache[cache_key] = self.video_reader.read(ref_idx)
            except Exception:
                return None
        return self._stab_ref_cache[cache_key], ref_idx, ("video", self.video_info.path, ref_idx)

    def _ensure_preview_stabilizer(
        self, cfg: MultiPlaneConfig
    ) -> Optional[tuple[FrameStabilizer, int, np.ndarray]]:
        """Ensure preview FrameStabilizer is initialized and return (stabilizer, ref_idx, ref_bgr)."""
        ref_pack = self._get_stab_reference_frame(cfg)
        if ref_pack is None:
            return None
        ref_bgr, ref_idx, ref_id = ref_pack
        enabled = [r for r in cfg.regions if r.enabled]
        polys_key = tuple(
            tuple((round(float(p[0]), 1), round(float(p[1]), 1)) for p in r.src_points)
            for r in enabled
        )
        rois_key = tuple(tuple(round(float(v), 1) for v in r) for r in self._stab_rois)
        key = (ref_id, cfg.stabilize_motion, cfg.stabilize_roi_mode, rois_key, polys_key)
        if self._preview_stabilizer is None or self._preview_stab_key != key:
            self._preview_stabilizer = FrameStabilizer(
                ref_bgr,
                motion=cfg.stabilize_motion,
                roi_mode=cfg.stabilize_roi_mode,
                exclude_polygons=[r.src_points for r in enabled],
                custom_rois=self._stab_rois,
                max_shift_px=cfg.stabilize_max_shift_px,
            )
            self._preview_stab_key = key
        return self._preview_stabilizer, ref_idx, ref_bgr

    def _estimate_current_frame_stabilization(
        self, cfg: Optional[MultiPlaneConfig] = None
    ) -> Optional[tuple[StabilizeFrameResult, np.ndarray]]:
        """Return (StabilizeFrameResult, ref_bgr) for current experiment frame, or None."""
        if self.current_frame_bgr is None:
            return None
        if cfg is None:
            cfg = self._build_multi_config()
        pack = self._ensure_preview_stabilizer(cfg)
        if pack is None:
            return None
        stabilizer, ref_idx, ref_bgr = pack
        if ref_idx >= 0 and self.current_frame_idx == ref_idx:
            return make_identity_result(), ref_bgr
        res = stabilizer.estimate(self.current_frame_bgr, use_temporal_hint=False)
        return res, ref_bgr

    def _get_preview_bg_model(self, cfg: MultiPlaneConfig) -> Optional[StaticBackgroundModel]:
        """Build or return cached StaticBackgroundModel for live preview."""
        if not cfg.bg_sub_enabled or self.video_info is None:
            return None
        stabilizer: Optional[FrameStabilizer] = None
        stab_ref_idx: Optional[int] = None
        if cfg.stabilize_enabled:
            pack = self._ensure_preview_stabilizer(cfg)
            if pack is not None:
                stabilizer, stab_ref_idx, _ = pack
        key = (
            self.video_info.path,
            cfg.bg_sub_mode,
            cfg.bg_sub_frame if cfg.bg_sub_mode == "single_frame" else None,
            cfg.bg_sub_median_n if cfg.bg_sub_mode != "single_frame" else None,
            cfg.start_frame if cfg.bg_sub_mode == "median_start_n" else None,
            cfg.grayscale,
            cfg.stabilize_enabled,
            self._preview_stab_key if cfg.stabilize_enabled else None,
            stab_ref_idx if cfg.stabilize_enabled else None,
        )
        if self._preview_bg_model is None or self._preview_bg_key != key:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                bg_model, bg_warnings = build_static_background(
                    self.video_info.path,
                    cfg,
                    info=self.video_info,
                    stabilizer=stabilizer,
                    stab_ref_idx=stab_ref_idx,
                )
            finally:
                QApplication.restoreOverrideCursor()
            self._preview_bg_model = bg_model
            self._preview_bg_key = key
            if bg_model is not None:
                if len(bg_model.frame_indices) == 1:
                    info_txt = f"已缓存静止帧: 第 {bg_model.frame_indices[0]} 帧"
                else:
                    info_txt = (
                        f"已缓存中值背景: {len(bg_model.frame_indices)} 帧 "
                        f"(第 {bg_model.frame_indices[0]}~{bg_model.frame_indices[-1]} 帧)"
                    )
                if bg_warnings:
                    info_txt += f" | {bg_warnings[0]}"
                self.lbl_bg_info.setText(info_txt)
        return self._preview_bg_model

    def _format_stab_info(self, res: StabilizeFrameResult) -> str:
        if res.method == "identity":
            return "当前帧即稳像基准帧 (位移 0.00 px)"
        if res.fallback:
            return "⚠ 当前帧静态背景特征不足，稳像回退（建议框选更多静止背景）"
        return (
            f"ΔX={res.dx_px:+.2f} px, ΔY={res.dy_px:+.2f} px, 旋转={res.rot_deg:+.2f}° | "
            f"内点={res.inliers}, 残差={res.reproj_rmse_px:.2f} px ({res.method})"
        )

    def _test_current_stabilization(self) -> None:
        if self.current_frame_bgr is None:
            QMessageBox.information(self, "提示", "请先加载实验视频。")
            return
        cfg = self._build_multi_config()
        out = self._estimate_current_frame_stabilization(cfg)
        if out is None:
            self.lbl_stab_info.setText("无法获取稳像基准帧。")
            return
        res, _ref_bgr = out
        txt = self._format_stab_info(res)
        self.lbl_stab_info.setText(txt)
        self._set_status(f"稳像测试: {txt}")
        tab = self.tabs.currentIndex()
        if tab == 0 and self.cb_src_display.currentData() == "diff":
            self._refresh_src_canvas(reset_view=False)
        elif tab == 1:
            self._refresh_region_preview(switch_tab=False)
        elif tab == 2:
            self._refresh_stitched_preview(switch_tab=False)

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

    def _toggle_ruler(self, checked: bool) -> None:
        self.prev_canvas.set_ruler_enabled(checked)
        self.stitch_canvas.set_ruler_enabled(checked)
        if checked:
            self._set_status("已开启物理测量尺：在预览图上按住左键拖动可测像素与物理距离（按 Esc 清除标尺）。")

    def _set_calib_display_enabled(self, enabled: bool) -> None:
        for cb in (self.cb_src_display, self.cb_prev_source):
            idx = cb.findData("calib")
            if idx >= 0:
                item = cb.model().item(idx)
                if item is not None:
                    item.setEnabled(enabled)

    def _update_toolbar_visibility(self) -> None:
        tab = self.tabs.currentIndex()
        is_src = tab == 0
        self.chk_loupe.setVisible(is_src)
        self.cb_src_display.setVisible(is_src)
        self.btn_set_single_ref.setVisible(is_src and self.calib_frame_bgr is None)
        self.cb_prev_source.setVisible(not is_src)
        self.btn_ruler.setVisible(not is_src)

    def _on_tab_changed(self, idx: int) -> None:
        self._update_toolbar_visibility()
        if idx == 1:
            self._refresh_region_preview(switch_tab=False)
        elif idx == 2:
            self._refresh_stitched_preview(switch_tab=False)

    def _on_src_display_changed(self, *_args) -> None:
        if self._updating_ui:
            return
        self._refresh_src_canvas(reset_view=False)

    def _on_prev_source_changed(self, *_args) -> None:
        if self._updating_ui:
            return
        tab = self.tabs.currentIndex()
        if tab == 1:
            self._refresh_region_preview(switch_tab=False)
        elif tab == 2:
            self._refresh_stitched_preview(switch_tab=False)

    def _get_active_source_wh(self) -> Optional[tuple[int, int]]:
        if self.calib_frame_bgr is not None:
            h, w = self.calib_frame_bgr.shape[:2]
            return w, h
        if self.video_info is not None:
            return self.video_info.width, self.video_info.height
        return None

    # ====================================================================== export region

    def _on_export_mode_clicked(self, *_args) -> None:
        """User clicked one of the export-mode radio buttons."""
        self._save_ui_to_active_region()
        reg = self._active_region()
        self._update_export_mode_visibility(reg.export_mode)
        wh = self._get_active_source_wh()
        if reg.export_mode == "custom" and all(abs(a - b) < 1e-9 for a, b in zip(reg.export_rect, [0, 0, 1, 1])):
            reg.export_rect = [-0.5, -0.5, 1.5, 1.5]
            if wh is not None and len(reg.src_points) == 4:
                try:
                    reg.export_rect = compute_cover_rect_uv(reg, wh[0], wh[1])
                except Exception:
                    pass
            self._set_export_edits(reg.export_rect)
        self._refresh_region_tree()
        self._refresh_summary_labels()

    def _export_cover_frame(self) -> None:
        self._save_ui_to_active_region()
        reg = self._active_region()
        wh = self._get_active_source_wh()
        if wh is None:
            QMessageBox.information(self, "提示", "请先加载视频或标定参考文件。")
            return
        self._push_undo_snapshot()
        try:
            reg.export_rect = compute_cover_rect_uv(reg, wh[0], wh[1])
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
        self._push_undo_snapshot()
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

    # ====================================================================== video, calib ref & frames

    @staticmethod
    def _format_timecode(frame_idx: int, fps: float) -> str:
        if fps <= 0:
            return "00:00.000"
        sec = max(0.0, float(frame_idx) / fps)
        mins, rem = divmod(sec, 60.0)
        hrs, mins = divmod(int(mins), 60)
        if hrs > 0:
            return f"{hrs:02d}:{int(mins):02d}:{rem:06.3f}"
        return f"{int(mins):02d}:{rem:06.3f}"

    def _update_frame_labels(self, idx: int) -> None:
        if self.video_info is None:
            self.lbl_frame.setText("/ 0  (00:00.000)")
            return
        max_f = max(0, self.video_info.frame_count - 1)
        tc = self._format_timecode(idx, self.video_info.fps)
        self.lbl_frame.setText(f"/ {max_f}  ({tc})")
        self.spn_frame.blockSignals(True)
        self.spn_frame.setValue(idx)
        self.spn_frame.blockSignals(False)

    def _update_resolution_warning(self) -> None:
        if self.calib_frame_bgr is not None and self.video_info is not None:
            ch, cw = self.calib_frame_bgr.shape[:2]
            vw, vh = self.video_info.width, self.video_info.height
            if (cw, ch) != (vw, vh):
                self.lbl_res_warn.setText(
                    f"⚠ 注意：标定参考 ({cw}×{ch}) 与实验视频 ({vw}×{vh}) 分辨率不一致！像素坐标可能错位。"
                )
                self.lbl_res_warn.setVisible(True)
                return
        self.lbl_res_warn.setVisible(False)

    def _refresh_src_canvas(self, reset_view: bool = False) -> None:
        mode = self.cb_src_display.currentData() or "video"
        img: Optional[np.ndarray] = None
        if mode == "calib" and self.calib_frame_bgr is not None:
            img = self.calib_frame_bgr
        elif mode == "diff":
            ref = self.calib_frame_bgr if self.calib_frame_bgr is not None else self.single_ref_frame_bgr
            cur = self.current_frame_bgr
            if ref is not None and cur is not None:
                if ref.shape[:2] != cur.shape[:2]:
                    self._set_status("⚠ 标定参考与实验视频分辨率不一致，无法生成红青叠图对比。")
                    img = cur
                else:
                    if self.chk_stabilize.isChecked():
                        cfg = self._build_multi_config()
                        out = self._estimate_current_frame_stabilization(cfg)
                        if out is not None:
                            stab_res, stab_ref = out
                            self.lbl_stab_info.setText(self._format_stab_info(stab_res))
                            cur_aligned = cv2.warpPerspective(
                                cur, stab_res.M, (cur.shape[1], cur.shape[0]), flags=cv2.INTER_LINEAR
                            )
                            cmp_ref = stab_ref if stab_ref.shape[:2] == cur_aligned.shape[:2] else ref
                            img = make_red_cyan_overlay(cmp_ref, cur_aligned)
                            post_shift = estimate_frame_shift_px(cmp_ref, cur_aligned)
                            post_txt = (
                                f"稳像后残留 ΔX={post_shift[0]:+.2f}, ΔY={post_shift[1]:+.2f} px"
                                if post_shift is not None
                                else ""
                            )
                            self._set_status(
                                f"红青叠图 (已稳像: 原偏移 ΔX={stab_res.dx_px:+.2f}, ΔY={stab_res.dy_px:+.2f} px, "
                                f"旋转={stab_res.rot_deg:+.2f}° | {post_txt})"
                            )
                    if img is None:
                        img = make_red_cyan_overlay(ref, cur)
                        shift = estimate_frame_shift_px(ref, cur)
                        if shift is not None:
                            self._set_status(
                                f"机位偏移检查 (红=参考, 青=当前帧): 估计全局位移 ΔX={shift[0]:+.2f} px, ΔY={shift[1]:+.2f} px"
                            )
                        else:
                            self._set_status("机位偏移检查 (红=参考, 青=当前帧): 静止背景应呈灰色，重影说明机位发生移动。")
            elif cur is not None:
                img = cur
                self._set_status("红青叠图提示：请先加载标定参考或在单视频模式下点击「设当前帧为对比基准」。")
            elif ref is not None:
                img = ref
        if img is None:
            img = self.current_frame_bgr if self.current_frame_bgr is not None else self.calib_frame_bgr
        if img is not None:
            self.src_canvas.set_image_bgr(img, reset_view=reset_view, reset_if_size_changed=True)

    def _get_preview_frame_bgr(self) -> Optional[np.ndarray]:
        src_mode = self.cb_prev_source.currentData() or "video"
        if src_mode == "calib" and self.calib_frame_bgr is not None:
            return self.calib_frame_bgr
        if self.current_frame_bgr is not None:
            return self.current_frame_bgr
        return self.calib_frame_bgr

    def _open_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择正式实验视频 (GoPro Linear)",
            self._last_dir,
            "视频文件 (*.mp4 *.mov *.avi *.mkv *.m4v *.mts *.mpg);;所有文件 (*.*)",
        )
        if path:
            self._load_experiment_video_path(path)

    def _load_experiment_video_path(self, path: str) -> None:
        self._stop_play()
        try:
            reader = VideoReader(path)
            frame = reader.read(0)
        except Exception as exc:
            QMessageBox.critical(self, "加载失败", str(exc))
            return
        if self.video_reader is not None:
            self.video_reader.close()
        self.video_reader = reader
        info = reader.info
        self.video_info = info
        self.current_frame_idx = 0
        self.current_frame_bgr = frame
        self.single_ref_frame_bgr = frame.copy()
        self._stab_ref_cache.clear()
        self._invalidate_preview_stabilizer()
        self._last_dir = str(Path(path).parent)

        self.lbl_video_path.setText(Path(path).name)
        self.lbl_video_path.setToolTip(path)
        self.lbl_video_meta.setText(
            f"分辨率: {info.width}×{info.height}  |  帧率: {info.fps:.3f} fps  |  "
            f"共 {info.frame_count} 帧 ({info.duration_sec:.1f}s)"
        )
        max_f = max(0, info.frame_count - 1)
        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, max_f)
        self.frame_slider.setValue(0)
        self.frame_slider.blockSignals(False)
        self.spn_frame.blockSignals(True)
        self.spn_frame.setRange(0, max_f)
        self.spn_frame.setValue(0)
        self.spn_frame.blockSignals(False)
        self._update_frame_labels(0)

        self.ed_start.setText("0")
        self.ed_end.setText(str(max_f))
        self.spn_bg_frame.blockSignals(True)
        self.spn_bg_frame.setRange(0, max_f)
        self.spn_bg_frame.setValue(min(self.spn_bg_frame.value(), max_f))
        self.spn_bg_frame.blockSignals(False)
        self.lbl_bg_info.setText("将在矫正预览与导出时应用（背景模型自动缓存）")
        self.ed_out_dir.setText(str(Path(path).parent / f"{Path(path).stem}_rectified"))

        # Default preview source to experiment video; keep Tab 1 on calibration ref if loaded
        prev_u = self._updating_ui
        self._updating_ui = True
        try:
            self.cb_prev_source.setCurrentIndex(max(0, self.cb_prev_source.findData("video")))
            if self.calib_frame_bgr is None:
                self.cb_src_display.setCurrentIndex(max(0, self.cb_src_display.findData("video")))
        finally:
            self._updating_ui = prev_u

        self._update_resolution_warning()
        self._update_toolbar_visibility()
        self._refresh_src_canvas(reset_view=(self.calib_frame_bgr is None))
        tab = self.tabs.currentIndex()
        if tab == 1:
            self._refresh_region_preview(switch_tab=False)
        elif tab == 2:
            self._refresh_stitched_preview(switch_tab=False)
        if self.calib_frame_bgr is not None:
            self._set_status("实验视频已加载，已保留标定锚点；可切至预览页查看实验视频矫正效果或直接导出。")
        else:
            self._set_status("实验视频加载成功。请为当前区域标注 4 个锚点（双坡度斜槽可点击「双平面预设」）。")
        self._refresh_summary_labels()

    def _open_calib_ref(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择标定照片或标定视频",
            self._last_dir,
            "标定照片或视频 (*.jpg *.jpeg *.png *.tif *.tiff *.bmp *.webp *.mp4 *.mov *.avi *.mkv *.m4v *.mts *.mpg);;"
            "图片 (*.jpg *.jpeg *.png *.tif *.tiff *.bmp *.webp);;"
            "视频 (*.mp4 *.mov *.avi *.mkv *.m4v *.mts *.mpg);;所有文件 (*.*)",
        )
        if path:
            self._load_calib_ref_path(path)

    def _load_calib_ref_path(self, path: str) -> None:
        ext = Path(path).suffix.lower()
        new_reader: Optional[VideoReader] = None
        new_info: Optional[VideoInfo] = None
        try:
            if ext in IMAGE_FILE_EXTS:
                frame = read_image_unicode_safe(path)
            else:
                new_reader = VideoReader(path)
                new_info = new_reader.info
                frame = new_reader.read(0)
        except Exception as exc:
            if new_reader is not None:
                new_reader.close()
            QMessageBox.critical(self, "加载标定参考失败", str(exc))
            return

        if self.calib_video_reader is not None:
            self.calib_video_reader.close()
        self.calib_video_reader = new_reader
        self.calib_video_info = new_info
        self.calib_ref_path = path
        self.calib_ref_frame_idx = 0
        self.calib_frame_bgr = frame
        self._invalidate_preview_stabilizer()
        self._last_dir = str(Path(path).parent)

        h, w = frame.shape[:2]
        if new_info is not None:
            max_cf = max(0, new_info.frame_count - 1)
            self.lbl_calib_path.setText(f"{Path(path).name} ({w}×{h}, {new_info.frame_count}帧)")
            self.calib_slider.blockSignals(True)
            self.calib_slider.setRange(0, max_cf)
            self.calib_slider.setValue(0)
            self.calib_slider.blockSignals(False)
            self.spn_calib_frame.blockSignals(True)
            self.spn_calib_frame.setRange(0, max_cf)
            self.spn_calib_frame.setValue(0)
            self.spn_calib_frame.blockSignals(False)
            self.frm_calib_timeline.setVisible(True)
        else:
            self.lbl_calib_path.setText(f"{Path(path).name} ({w}×{h} 照片)")
            self.frm_calib_timeline.setVisible(False)
        self.lbl_calib_path.setToolTip(path)
        self.btn_clear_calib.setEnabled(True)
        self._set_calib_display_enabled(True)

        prev_u = self._updating_ui
        self._updating_ui = True
        try:
            self.cb_src_display.setCurrentIndex(max(0, self.cb_src_display.findData("calib")))
            if self.video_info is None:
                self.cb_prev_source.setCurrentIndex(max(0, self.cb_prev_source.findData("calib")))
        finally:
            self._updating_ui = prev_u

        self._update_resolution_warning()
        self._update_toolbar_visibility()
        self._refresh_src_canvas(reset_view=(self.src_canvas.frame_rgb is None))
        tab = self.tabs.currentIndex()
        if tab == 1:
            self._refresh_region_preview(switch_tab=False)
        elif tab == 2:
            self._refresh_stitched_preview(switch_tab=False)
        self._set_status("已加载标定参考（当前显示带标定板画面）：请选好 4 个锚点，并可随时预览或导出正式实验视频。")

    def _clear_calib_ref(self) -> None:
        if self.calib_video_reader is not None:
            self.calib_video_reader.close()
            self.calib_video_reader = None
        self.calib_video_info = None
        self.calib_ref_path = ""
        self.calib_ref_frame_idx = 0
        self.calib_frame_bgr = None
        self._invalidate_preview_stabilizer()
        self.frm_calib_timeline.setVisible(False)
        self.lbl_calib_path.setText("未单独加载 (直接用实验视频选点)")
        self.lbl_calib_path.setToolTip("")
        self.btn_clear_calib.setEnabled(False)
        self._set_calib_display_enabled(False)

        prev_u = self._updating_ui
        self._updating_ui = True
        try:
            self.cb_src_display.setCurrentIndex(max(0, self.cb_src_display.findData("video")))
            self.cb_prev_source.setCurrentIndex(max(0, self.cb_prev_source.findData("video")))
        finally:
            self._updating_ui = prev_u

        self._update_resolution_warning()
        self._update_toolbar_visibility()
        self._refresh_src_canvas(reset_view=False)
        tab = self.tabs.currentIndex()
        if tab == 1:
            self._refresh_region_preview(switch_tab=False)
        elif tab == 2:
            self._refresh_stitched_preview(switch_tab=False)
        self._set_status("已清除独立标定参考，切换回直接显示实验视频。")

    def _load_calib_frame(self, idx: int) -> None:
        if self.calib_video_reader is None or self.calib_video_info is None:
            return
        idx = max(0, min(int(idx), self.calib_video_info.frame_count - 1))
        try:
            frame = self.calib_video_reader.read(idx)
        except Exception as exc:
            self._set_status(f"读取标定视频第 {idx} 帧失败: {exc}")
            return
        self.calib_ref_frame_idx = idx
        self.calib_frame_bgr = frame
        self._invalidate_preview_stabilizer()
        self.calib_slider.blockSignals(True)
        self.calib_slider.setValue(idx)
        self.calib_slider.blockSignals(False)
        self.spn_calib_frame.blockSignals(True)
        self.spn_calib_frame.setValue(idx)
        self.spn_calib_frame.blockSignals(False)
        if (self.cb_src_display.currentData() or "video") in ("calib", "diff"):
            self._refresh_src_canvas(reset_view=False)
        tab = self.tabs.currentIndex()
        if tab == 1 and self.cb_prev_source.currentData() == "calib":
            self._refresh_region_preview(switch_tab=False)
        elif tab == 2 and self.cb_prev_source.currentData() == "calib":
            self._refresh_stitched_preview(switch_tab=False)

    def _on_calib_slider_changed(self, val: int) -> None:
        if int(val) != self.calib_ref_frame_idx:
            self._load_calib_frame(int(val))

    def _on_calib_spin_changed(self, val: int) -> None:
        if int(val) != self.calib_ref_frame_idx:
            self._load_calib_frame(int(val))

    def _step_calib_frame(self, delta: int) -> None:
        if self.calib_video_info is None:
            return
        self._load_calib_frame(self.calib_ref_frame_idx + delta)

    def _set_single_ref_frame(self) -> None:
        if self.current_frame_bgr is None:
            QMessageBox.information(self, "提示", "请先加载实验视频。")
            return
        self.single_ref_frame_bgr = self.current_frame_bgr.copy()
        self._set_status(f"已将第 {self.current_frame_idx} 帧设为单视频红青对比基准帧。")
        if self.cb_src_display.currentData() == "diff":
            self._refresh_src_canvas(reset_view=False)

    def _load_frame(self, idx: int) -> None:
        if self.video_info is None or self.video_reader is None:
            return
        idx = max(0, min(int(idx), self.video_info.frame_count - 1))
        if idx == self.current_frame_idx and self.current_frame_bgr is not None:
            return
        try:
            frame = self.video_reader.read(idx)
        except Exception as exc:
            self._stop_play()
            self._set_status(f"读取第 {idx} 帧失败: {exc}")
            return
        self.current_frame_idx = idx
        self.current_frame_bgr = frame
        self._update_frame_labels(idx)
        self.frame_slider.blockSignals(True)
        self.frame_slider.setValue(idx)
        self.frame_slider.blockSignals(False)

        mode = self.cb_src_display.currentData() or "video"
        if mode in ("video", "diff"):
            self._refresh_src_canvas(reset_view=False)
        tab = self.tabs.currentIndex()
        if tab == 1:
            self._refresh_region_preview(switch_tab=False)
        elif tab == 2:
            self._refresh_stitched_preview(switch_tab=False)

    def _on_slider_moved(self, val: int) -> None:
        if self.video_info is None:
            return
        self._update_frame_labels(int(val))
        if int(val) != self.current_frame_idx:
            self._scrub_timer.start()

    def _flush_scrub_frame(self) -> None:
        self._scrub_timer.stop()
        if self.video_info is not None:
            self._load_frame(self.frame_slider.value())

    def _on_spin_frame_changed(self, val: int) -> None:
        if self.video_info is None:
            return
        if int(val) != self.current_frame_idx:
            self._scrub_timer.stop()
            self._load_frame(int(val))

    def _step_frame(self, delta: int) -> None:
        if self.video_info is None:
            return
        self._stop_play()
        self._scrub_timer.stop()
        new_idx = max(0, min(self.current_frame_idx + delta, self.video_info.frame_count - 1))
        self._load_frame(new_idx)

    def _toggle_play(self) -> None:
        if self.video_info is None or self.video_reader is None:
            return
        if self._is_playing:
            self._stop_play()
            return
        if self.current_frame_idx >= self.video_info.frame_count - 1:
            self._load_frame(0)
        fps = max(1.0, min(self.video_info.fps, 60.0))
        self._is_playing = True
        self.btn_play.setText("⏸ 暂停")
        self._play_timer.start(max(16, int(round(1000.0 / fps))))

    def _stop_play(self) -> None:
        if self._is_playing:
            self._is_playing = False
            self._play_timer.stop()
            self.btn_play.setText("▶ 播放")

    def _on_play_tick(self) -> None:
        if self.video_info is None:
            self._stop_play()
            return
        if self.current_frame_idx >= self.video_info.frame_count - 1:
            self._stop_play()
            self._set_status("已播放至实验视频最后一帧。")
            return
        self._load_frame(self.current_frame_idx + 1)

    def _set_current_as_start(self) -> None:
        if self.video_info is not None:
            self.ed_start.setText(str(self.current_frame_idx))

    def _set_current_as_end(self) -> None:
        if self.video_info is not None:
            self.ed_end.setText(str(self.current_frame_idx))

    # ====================================================================== point editing & shortcuts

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
        self._push_undo_snapshot()
        self._active_region().src_points = pts
        self.src_canvas.set_points(pts)
        self._refresh_region_tree()
        self._refresh_summary_labels()

    def _auto_order_points(self) -> None:
        reg = self._active_region()
        if len(reg.src_points) != 4:
            QMessageBox.information(self, "提示", "请先为当前区域选择满 4 个锚点后再排序。")
            return
        self._push_undo_snapshot()
        ordered = order_points_clockwise(reg.src_points)
        self.src_canvas.set_points(ordered)
        self._on_canvas_points_changed(ordered)

    def _rotate_points_cw(self) -> None:
        reg = self._active_region()
        if len(reg.src_points) != 4:
            QMessageBox.information(self, "提示", "请先为当前区域选择满 4 个锚点后再旋转。")
            return
        self._push_undo_snapshot()
        rotated = rotate_quad_clockwise(reg.src_points)
        reg.physical_width, reg.physical_height = reg.physical_height, reg.physical_width
        reg.ratio_w, reg.ratio_h = reg.ratio_h, reg.ratio_w
        reg.pixel_width, reg.pixel_height = reg.pixel_height, reg.pixel_width
        reg.src_points = rotated
        self._load_active_region_into_ui()
        self._refresh_region_tree()
        self._refresh_summary_labels()
        self._set_status("已顺时针旋转锚点 90°（并同步互换目标矩形宽高）。")

    def _undo_point(self) -> None:
        reg = self._active_region()
        if reg.src_points:
            self._push_undo_snapshot()
            reg.src_points.pop()
            self.src_canvas.set_points(reg.src_points)
            self._on_canvas_points_changed(reg.src_points)

    def _clear_points(self) -> None:
        if self._active_region().src_points:
            self._push_undo_snapshot()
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

    def keyPressEvent(self, event) -> None:
        mods = event.modifiers()
        key = event.key()
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        focus_in_input = isinstance(QApplication.focusWidget(), (QLineEdit, QAbstractSpinBox))

        if ctrl and key == Qt.Key.Key_Z:
            if shift:
                self._redo()
            else:
                self._undo()
            return
        if ctrl and key == Qt.Key.Key_Y:
            self._redo()
            return
        if ctrl and key == Qt.Key.Key_S:
            self._save_config()
            return
        if ctrl and key == Qt.Key.Key_O:
            self._open_video()
            return

        if key == Qt.Key.Key_Escape:
            if self.tabs.currentIndex() == 0:
                if self.btn_draw_stab_roi.isChecked():
                    self.btn_draw_stab_roi.setChecked(False)
                else:
                    self.src_canvas.clear_selected_point()
            elif self.tabs.currentIndex() == 1:
                self.prev_canvas.clear_ruler()
            else:
                self.stitch_canvas.clear_ruler()
            return

        if focus_in_input:
            super().keyPressEvent(event)
            return

        if key == Qt.Key.Key_Space:
            self._toggle_play()
            return
        if key == Qt.Key.Key_F:
            self._fit_current_view()
            return
        if key in (Qt.Key.Key_1, Qt.Key.Key_2, Qt.Key.Key_3):
            self.tabs.setCurrentIndex(key - Qt.Key.Key_1)
            return

        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down):
            if self.tabs.currentIndex() == 0 and self.src_canvas.selected_pt_idx is not None:
                step = 0.1 if shift else (2.0 if ctrl else 0.5)
                dx = (-step if key == Qt.Key.Key_Left else (step if key == Qt.Key.Key_Right else 0.0))
                dy = (-step if key == Qt.Key.Key_Up else (step if key == Qt.Key.Key_Down else 0.0))
                self._push_undo_snapshot()
                self.src_canvas.nudge_selected_point(dx, dy)
                return
            if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
                f_step = 10 if shift else 1
                self._step_frame(-f_step if key == Qt.Key.Key_Left else f_step)
                return

        super().keyPressEvent(event)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    ext = Path(url.toLocalFile()).suffix.lower()
                    if ext == ".json" or ext in IMAGE_FILE_EXTS or ext in VIDEO_FILE_EXTS:
                        event.acceptProposedAction()
                        return
        event.ignore()

    def dropEvent(self, event) -> None:
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if not paths:
            return
        videos = [p for p in paths if Path(p).suffix.lower() in VIDEO_FILE_EXTS]
        if len(videos) >= 2:
            self._open_batch_dialog(initial_videos=videos)
            return
        for p in paths:
            ext = Path(p).suffix.lower()
            if ext == ".json":
                self._load_config_path(p)
            elif ext in IMAGE_FILE_EXTS:
                self._load_calib_ref_path(p)
            elif ext in VIDEO_FILE_EXTS:
                self._load_experiment_video_path(p)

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
            frame_numbering=self.cb_frame_num.currentData() or "sequential",
            export_valid_mask=self.chk_valid_mask.isChecked(),
            calibration_reference_path=self.calib_ref_path,
            calibration_reference_frame=self.calib_ref_frame_idx,
            stabilize_enabled=self.chk_stabilize.isChecked(),
            stabilize_motion=self.cb_stab_motion.currentData() or "rigid",
            stabilize_ref_mode=self.cb_stab_ref.currentData() or "calib_or_start",
            stabilize_roi_mode=self.cb_stab_roi_mode.currentData() or "auto_outside",
            stabilize_rois=[list(r) for r in self._stab_rois],
            bg_sub_enabled=self.chk_bg_sub.isChecked(),
            bg_sub_mode=self.cb_bg_mode.currentData() or "median_first_n",
            bg_sub_frame=int(self.spn_bg_frame.value()),
            bg_sub_median_n=int(self.spn_bg_median_n.value()),
            bg_sub_method=self.cb_bg_method.currentData() or "absdiff",
            clahe_enabled=self.chk_clahe.isChecked(),
            clahe_clip_limit=float(self.spn_clahe_clip.value()),
            clahe_tile_grid=int(self.spn_clahe_tile.value()),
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
                (self.cb_stitch_align, cfg.stitch_align), (self.cb_frame_num, cfg.frame_numbering),
                (self.cb_stab_motion, cfg.stabilize_motion), (self.cb_stab_ref, cfg.stabilize_ref_mode),
                (self.cb_stab_roi_mode, cfg.stabilize_roi_mode),
                (self.cb_bg_mode, cfg.bg_sub_mode), (self.cb_bg_method, cfg.bg_sub_method),
            ):
                cb.setCurrentIndex(max(0, cb.findData(key)))
            self.chk_gray.setChecked(cfg.grayscale)
            self.chk_valid_mask.setChecked(cfg.export_valid_mask)
            self.chk_images.setChecked(cfg.export_images)
            self.chk_video.setChecked(cfg.export_video)
            self.chk_separate.setChecked(cfg.export_separate_regions)
            self.chk_stitched.setChecked(cfg.export_stitched)
            self.chk_stabilize.setChecked(cfg.stabilize_enabled)
            self.frm_stab_opts.setVisible(cfg.stabilize_enabled)
            self._stab_rois = [[float(v) for v in r] for r in (cfg.stabilize_rois or []) if len(r) == 4]
            self.chk_bg_sub.setChecked(cfg.bg_sub_enabled)
            self.frm_bg_opts.setVisible(cfg.bg_sub_enabled)
            self._update_bg_mode_visibility()
            max_bg_f = self.spn_bg_frame.maximum()
            bg_f_val = max(0, int(cfg.bg_sub_frame))
            if self.video_info is not None:
                bg_f_val = min(bg_f_val, max_bg_f)
            elif bg_f_val > max_bg_f:
                self.spn_bg_frame.setMaximum(bg_f_val)
            self.spn_bg_frame.setValue(bg_f_val)
            self.spn_bg_median_n.setValue(max(1, min(300, int(cfg.bg_sub_median_n))))
            self.chk_clahe.setChecked(cfg.clahe_enabled)
            self.frm_clahe_opts.setVisible(cfg.clahe_enabled)
            self.spn_clahe_clip.setValue(max(0.5, min(40.0, float(cfg.clahe_clip_limit))))
            self.spn_clahe_tile.setValue(max(2, min(64, int(cfg.clahe_tile_grid))))
            self.ed_step.setText(str(max(1, int(cfg.frame_step))))
            if self.video_info is None:
                self.ed_start.setText(str(max(0, int(cfg.start_frame))))
                self.ed_end.setText(str(max(0, int(cfg.end_frame))))
        finally:
            self._updating_ui = prev
        self._invalidate_preview_stabilizer()
        self._sync_stab_roi_ui()
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._update_undo_buttons()
        self._load_active_region_into_ui()
        self._refresh_region_tree()
        self._refresh_summary_labels()

    def _save_config(self) -> None:
        default_path = str(Path(self._last_dir) / "chute_multiplane_calibration.json") if self._last_dir else "chute_multiplane_calibration.json"
        path, _ = QFileDialog.getSaveFileName(
            self, "保存标定配置 (支持单区域与多平面)", default_path, "JSON 配置文件 (*.json)"
        )
        if not path:
            return
        self._last_dir = str(Path(path).parent)
        cfg = self._build_multi_config()
        Path(path).write_text(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        self._set_status(f"标定配置已保存: {Path(path).name}")

    def _load_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "加载标定配置", self._last_dir, "JSON 配置文件 (*.json);;所有文件 (*.*)"
        )
        if path:
            self._load_config_path(path)

    def _load_config_path(self, path: str) -> None:
        try:
            cfg = MultiPlaneConfig.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
            self._last_dir = str(Path(path).parent)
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

    def _rectify_for_preview(
        self,
        frame: np.ndarray,
        geom: dict,
        cfg: MultiPlaneConfig,
        stab_m: Optional[np.ndarray],
        bg_model: Optional[StaticBackgroundModel],
        clahe_obj,
        is_video_source: bool,
    ) -> np.ndarray:
        h_use = geom["H"].astype(np.float64) @ stab_m if stab_m is not None else geom["H"]
        rect = rectify_frame(
            frame,
            H=h_use,
            out_w=geom["out_w"],
            out_h=geom["out_h"],
            interpolation=cfg.interpolation,
            grayscale=cfg.grayscale,
        )
        apply_bg = bool(cfg.bg_sub_enabled and is_video_source and bg_model is not None)
        if not (apply_bg or cfg.clahe_enabled):
            return rect
        bg_rect: Optional[np.ndarray] = None
        if apply_bg and bg_model is not None:
            h_bg = geom["H"].astype(np.float64) @ bg_model.M_to_ref if bg_model.M_to_ref is not None else geom["H"]
            bg_rect = rectify_frame(
                bg_model.frame,
                H=h_bg,
                out_w=geom["out_w"],
                out_h=geom["out_h"],
                interpolation=cfg.interpolation,
                grayscale=cfg.grayscale,
            )
        vm = cv2.warpPerspective(
            np.full(frame.shape[:2], 255, dtype=np.uint8),
            h_use,
            (geom["out_w"], geom["out_h"]),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        return postprocess_rectified_frame(
            rect,
            cfg,
            bg_rect=bg_rect,
            clahe_obj=clahe_obj,
            valid_mask=vm,
        )

    def _refresh_region_preview(self, switch_tab: bool = True) -> None:
        frame = self._get_preview_frame_bgr()
        if frame is None:
            if switch_tab:
                QMessageBox.information(self, "提示", "请先加载实验视频或标定参考文件。")
            return
        cfg = self._build_multi_config()
        reg = cfg.regions[self.active_region_idx]
        is_video_source = (self.cb_prev_source.currentData() or "video") == "video" and frame is self.current_frame_bgr
        stab_m: Optional[np.ndarray] = None
        if cfg.stabilize_enabled and is_video_source:
            try:
                out = self._estimate_current_frame_stabilization(cfg)
                if out is not None:
                    stab_res, _ = out
                    stab_m = stab_res.M
                    self.lbl_stab_info.setText(self._format_stab_info(stab_res))
            except Exception:
                stab_m = None
        bg_model: Optional[StaticBackgroundModel] = None
        if cfg.bg_sub_enabled and is_video_source:
            try:
                bg_model = self._get_preview_bg_model(cfg)
            except Exception as exc:
                self.lbl_bg_info.setText(f"⚠ 背景模型构建失败: {exc}")
                bg_model = None
        clahe_obj = create_clahe(cfg.clahe_clip_limit, cfg.clahe_tile_grid) if cfg.clahe_enabled else None
        try:
            geom = compute_output_geometry(reg, ensure_even_for_video=cfg.export_video)
            rect = self._rectify_for_preview(frame, geom, cfg, stab_m, bg_model, clahe_obj, is_video_source)
        except Exception as exc:
            if switch_tab:
                QMessageBox.warning(self, "无法生成区域预览", f"[{reg.name}] {exc}")
            return
        self.prev_canvas.preview_inner_quad = geom["dst_quad"]
        self.prev_canvas.seam_lines = []
        self.prev_canvas.region_boxes = []
        self.prev_canvas.set_ruler_scale(geom["unit_per_pixel"], geom["unit"])
        self.prev_canvas.set_image_bgr(rect, reset_view=False, reset_if_size_changed=True)
        if switch_tab:
            self.tabs.setCurrentIndex(1)

    def _refresh_stitched_preview(self, switch_tab: bool = True) -> None:
        frame = self._get_preview_frame_bgr()
        if frame is None:
            if switch_tab:
                QMessageBox.information(self, "提示", "请先加载实验视频或标定参考文件。")
            return
        cfg = self._build_multi_config()
        enabled = [r for r in cfg.regions if r.enabled]
        is_video_source = (self.cb_prev_source.currentData() or "video") == "video" and frame is self.current_frame_bgr
        stab_m: Optional[np.ndarray] = None
        if cfg.stabilize_enabled and is_video_source:
            try:
                out = self._estimate_current_frame_stabilization(cfg)
                if out is not None:
                    stab_res, _ = out
                    stab_m = stab_res.M
                    self.lbl_stab_info.setText(self._format_stab_info(stab_res))
            except Exception:
                stab_m = None
        bg_model: Optional[StaticBackgroundModel] = None
        if cfg.bg_sub_enabled and is_video_source:
            try:
                bg_model = self._get_preview_bg_model(cfg)
            except Exception as exc:
                self.lbl_bg_info.setText(f"⚠ 背景模型构建失败: {exc}")
                bg_model = None
        clahe_obj = create_clahe(cfg.clahe_clip_limit, cfg.clahe_tile_grid) if cfg.clahe_enabled else None
        try:
            layout = compute_stitched_layout(
                enabled, direction=cfg.stitch_direction, align=cfg.stitch_align,
                ensure_even_for_video=cfg.export_video,
            )
            parts = [
                self._rectify_for_preview(frame, pl["geom"], cfg, stab_m, bg_model, clahe_obj, is_video_source)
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
        self.stitch_canvas.set_ruler_scale(layout["unified_unit_per_pixel"], layout["unified_unit"])
        self.stitch_canvas.set_image_bgr(stitched, reset_view=False, reset_if_size_changed=True)
        if switch_tab:
            self.tabs.setCurrentIndex(2)

    # ====================================================================== export & batch

    def _validate_config_for_export(self) -> Optional[MultiPlaneConfig]:
        cfg = self._build_multi_config()
        enabled = [r for r in cfg.regions if r.enabled]
        if not enabled:
            QMessageBox.warning(self, "无启用区域", "请至少启用 1 个区域。")
            return None
        for r in enabled:
            ok, msg = validate_quad(r.src_points)
            if not ok:
                QMessageBox.warning(self, "锚点无效", f"区域「{r.name}」: {msg}")
                return None
        if not cfg.export_images and not cfg.export_video:
            QMessageBox.warning(self, "未选择输出格式", "请至少勾选“导出无损图片序列”或“导出视频文件”。")
            return None
        is_multi = len(enabled) >= 2
        if is_multi and not cfg.export_separate_regions and not cfg.export_stitched:
            QMessageBox.warning(self, "未选择多平面方案", "请至少勾选“方案 A（分别导出各区域）”或“方案 B（导出展开拼接全景）”。")
            return None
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
            return None
        return cfg

    def _open_batch_dialog(self, initial_videos: Optional[list[str]] = None) -> None:
        cfg = self._validate_config_for_export()
        if cfg is None:
            return
        init_list = list(initial_videos) if initial_videos else ([self.video_info.path] if self.video_info else None)
        dlg = BatchExportDialog(
            self,
            base_config=cfg,
            ref_resolution=self._get_active_source_wh(),
            initial_videos=init_list,
            default_out_root="",
        )
        dlg.exec()

    def _choose_output_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择导出目录", self.ed_out_dir.text().strip() or self._last_dir)
        if d:
            self.ed_out_dir.setText(d)

    def _open_output_dir(self) -> None:
        target = self.last_output_dir or self.ed_out_dir.text().strip()
        if target and Path(target).is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(target))
        else:
            QMessageBox.information(self, "提示", "输出目录尚不存在。")

    def _start_export(self) -> None:
        self._stop_play()
        if self.video_info is None:
            QMessageBox.warning(self, "未加载实验视频", "请先打开需要导出矫正的实验视频文件。")
            return
        cfg = self._validate_config_for_export()
        if cfg is None:
            return
        out_dir = self.ed_out_dir.text().strip()
        if not out_dir:
            QMessageBox.warning(self, "未设置输出目录", "请选择输出文件夹。")
            return

        if self.calib_frame_bgr is not None:
            ch, cw = self.calib_frame_bgr.shape[:2]
            if (cw, ch) != (self.video_info.width, self.video_info.height):
                ans = QMessageBox.question(
                    self,
                    "分辨率不一致警告",
                    f"标定参考 ({cw}×{ch}) 与实验视频 ({self.video_info.width}×{self.video_info.height}) 分辨率不一致。\n"
                    "是否仍继续导出？",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if ans != QMessageBox.StandardButton.Yes:
                    return

        # Pre-export disk space check
        enabled = [r for r in cfg.regions if r.enabled]
        is_multi = len(enabled) >= 2
        s = max(0, min(cfg.start_frame, self.video_info.frame_count - 1))
        e = max(s, min(cfg.end_frame, self.video_info.frame_count - 1))
        n_frames = (e - s) // max(1, cfg.frame_step) + 1
        est_total_gb = 0.0
        if cfg.export_separate_regions or not is_multi:
            for r in enabled:
                g = compute_output_geometry(r, ensure_even_for_video=cfg.export_video)
                est_total_gb += estimate_export_sizes_gb(
                    g["out_w"], g["out_h"], n_frames, cfg.grayscale, cfg.export_images,
                    cfg.image_format, cfg.export_video, cfg.video_codec,
                )["total_gb"]
        if is_multi and cfg.export_stitched:
            layout = compute_stitched_layout(
                enabled, direction=cfg.stitch_direction, align=cfg.stitch_align,
                ensure_even_for_video=cfg.export_video,
            )
            est_total_gb += estimate_export_sizes_gb(
                layout["out_w"], layout["out_h"], n_frames, cfg.grayscale, cfg.export_images,
                cfg.image_format, cfg.export_video, cfg.video_codec,
            )["total_gb"]
        free_gb = check_free_disk_gb(out_dir)
        if free_gb is not None and est_total_gb > 0.05 and free_gb < est_total_gb * 1.05:
            ans = QMessageBox.question(
                self,
                "磁盘空间不足预警",
                f"预估需要约 {est_total_gb:.2f} GB，当前目标盘剩余 {free_gb:.2f} GB。\n是否仍继续导出？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return

        # Pre-export old frame sequence check
        if cfg.export_images:
            old_frames = find_existing_frame_files(out_dir)
            if old_frames:
                ans = QMessageBox.question(
                    self,
                    "输出目录已有旧图像序列",
                    f"检测到输出目录中已存在 {len(old_frames)} 个旧帧文件 (frame_*.tif/png)。\n"
                    "• 是 (Yes)：先清空旧帧再导出（推荐，防止混入 PIVlab）\n"
                    "• 否 (No)：直接覆盖写入\n"
                    "• 取消 (Cancel)：放弃本次导出",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Yes,
                )
                if ans == QMessageBox.StandardButton.Cancel:
                    return
                if ans == QMessageBox.StandardButton.Yes:
                    for fp in old_frames:
                        try:
                            fp.unlink()
                        except Exception:
                            pass

        self.cancel_event.clear()
        self.btn_export.setEnabled(False)
        self.btn_batch.setEnabled(False)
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
        self.btn_batch.setEnabled(True)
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
            if rr.get("pivlab_mask_file"):
                details.append(f"    掩膜: {Path(rr['pivlab_mask_file']).name}")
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
        stab = result.get("stabilization")
        if stab:
            details.append(
                f"• 机位抖动矫正 ({stab['motion']}, 最大偏移={stab['max_shift_px']} px, "
                f"最大旋转={stab['max_rot_deg']}°, 回退帧={stab['fallback_frames']})"
            )
            details.append(f"    轨迹日志: {Path(stab['trace_csv']).name}")
        prep = result.get("preprocessing")
        if prep:
            bg_p = prep.get("static_background_subtraction") or {}
            if bg_p.get("enabled"):
                rng = bg_p.get("used_frame_range")
                rng_txt = f"第{rng[0]}帧" if rng and rng[0] == rng[1] else (f"第{rng[0]}~{rng[1]}帧({bg_p.get('used_frames_count')}帧)" if rng else "")
                details.append(f"• 静态背景扣除 ({bg_p.get('mode')}, {bg_p.get('method')}, {rng_txt})")
            cl_p = prep.get("clahe") or {}
            if cl_p.get("enabled"):
                tg = cl_p.get("tile_grid_size") or [8, 8]
                details.append(f"• CLAHE 局部增强 (clipLimit={cl_p.get('clip_limit')}, 网格={tg[0]}×{tg[1]})")
        QMessageBox.information(self, "导出完成", "\n".join(details))

    def _on_export_error(self, message: str) -> None:
        self.btn_export.setEnabled(True)
        self.btn_batch.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self._set_status(f"导出失败: {message}")
        QMessageBox.critical(self, "导出出错", message)

    def closeEvent(self, event) -> None:
        self._stop_play()
        self._scrub_timer.stop()
        self._preprocess_preview_timer.stop()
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
        if self.video_reader is not None:
            self.video_reader.close()
            self.video_reader = None
        if self.calib_video_reader is not None:
            self.calib_video_reader.close()
            self.calib_video_reader = None
        self._save_preferences()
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
