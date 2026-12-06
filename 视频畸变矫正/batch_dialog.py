"""Batch video queue dialog for exporting multiple chute experiment videos with shared calibration."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QObject, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from rectifier_core import (
    VIDEO_FILE_EXTS,
    MultiPlaneConfig,
    VideoInfo,
    check_free_disk_gb,
    compute_output_geometry,
    compute_stitched_layout,
    estimate_export_sizes_gb,
    export_multi_plane,
    probe_video,
)


class _BatchBridge(QObject):
    """Thread-safe signals from the batch worker thread to the dialog UI thread."""

    jobStarted = Signal(int, int, int, str)  # row, job_num, total_jobs, filename
    jobProgress = Signal(int, int, int, float, float)  # row, done, total, fps, eta
    jobFinished = Signal(int, object)  # row, result
    jobFailed = Signal(int, str)  # row, error
    queueDone = Signal(bool, int, int)  # cancelled, ok_count, fail_count


class BatchExportDialog(QDialog):
    """Modal dialog for queuing and exporting multiple experiment videos using a shared calibration."""

    def __init__(
        self,
        parent=None,
        base_config: Optional[MultiPlaneConfig] = None,
        ref_resolution: Optional[tuple[int, int]] = None,
        initial_videos: Optional[list[str]] = None,
        default_out_root: str = "",
    ):
        super().__init__(parent)
        self.setWindowTitle("批量视频队列导出 (复用当前标定配置)")
        self.resize(980, 620)
        self.setMinimumSize(780, 480)
        self.setAcceptDrops(True)

        self.base_config = (
            MultiPlaneConfig.from_dict(base_config.to_dict())
            if base_config is not None
            else MultiPlaneConfig()
        )
        self.ref_resolution = ref_resolution
        self.cancel_event = threading.Event()
        self.worker_thread: Optional[threading.Thread] = None
        self._running = False
        self._last_out_dir: Optional[str] = None
        self._row_infos: list[VideoInfo] = []

        self._bridge = _BatchBridge()
        self._bridge.jobStarted.connect(self._on_job_started)
        self._bridge.jobProgress.connect(self._on_job_progress)
        self._bridge.jobFinished.connect(self._on_job_finished)
        self._bridge.jobFailed.connect(self._on_job_failed)
        self._bridge.queueDone.connect(self._on_queue_done)

        self._build_ui(default_out_root)
        if initial_videos:
            self.add_videos(initial_videos)
        self._update_disk_estimate()

    def _build_ui(self, default_out_root: str) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(8)

        enabled = [r for r in self.base_config.regions if r.enabled]
        reg_names = "、".join(r.name for r in enabled) or "无"
        fmt_parts = []
        if self.base_config.export_images:
            fmt_parts.append(f"图片({self.base_config.image_format.upper()})")
        if self.base_config.export_video:
            fmt_parts.append(f"视频({self.base_config.video_codec})")
        ref_txt = f" | 标定基准分辨率: {self.ref_resolution[0]}×{self.ref_resolution[1]}" if self.ref_resolution else ""
        stab_txt = f" | 已启用稳像({self.base_config.stabilize_motion})" if self.base_config.stabilize_enabled else ""
        prep_parts = []
        if self.base_config.bg_sub_enabled:
            if self.base_config.bg_sub_mode == "single_frame":
                src_desc = f"第{self.base_config.bg_sub_frame}帧"
            elif self.base_config.bg_sub_mode == "median_start_n":
                src_desc = f"起始前{self.base_config.bg_sub_median_n}帧中值"
            else:
                src_desc = f"前{self.base_config.bg_sub_median_n}帧中值"
            prep_parts.append(f"背景扣除({src_desc}/{self.base_config.bg_sub_method})")
        if self.base_config.clahe_enabled:
            prep_parts.append(
                f"CLAHE({self.base_config.clahe_clip_limit:.1f},{self.base_config.clahe_tile_grid}×{self.base_config.clahe_tile_grid})"
            )
        prep_txt = f" | {' + '.join(prep_parts)}" if prep_parts else ""
        lbl_summary = QLabel(
            f"当前复用标定配置：{len(enabled)} 个启用区域 [{reg_names}] | "
            f"输出格式：{' + '.join(fmt_parts) or '未选'}{ref_txt}{stab_txt}{prep_txt}（支持直接拖入多个视频文件）"
        )
        lbl_summary.setWordWrap(True)
        root.addWidget(lbl_summary)

        out_row = QHBoxLayout()
        out_row.addWidget(QLabel("统一输出根目录:"))
        self.ed_out_root = QLineEdit(default_out_root)
        self.ed_out_root.setPlaceholderText("留空则输出到每个原视频同级目录下的 <视频名>_rectified 文件夹")
        b_browse = QPushButton("浏览...")
        b_browse.clicked.connect(self._choose_out_root)
        b_clear_dir = QPushButton("留空(随原视频)")
        b_clear_dir.clicked.connect(lambda: self.ed_out_root.setText(""))
        out_row.addWidget(self.ed_out_root, 1)
        out_row.addWidget(b_browse)
        out_row.addWidget(b_clear_dir)
        root.addLayout(out_row)

        tb = QHBoxLayout()
        self.btn_add = QPushButton("+ 添加视频(多选)...")
        self.btn_add.clicked.connect(self._pick_videos)
        self.btn_remove = QPushButton("移除选中")
        self.btn_remove.clicked.connect(self._remove_selected)
        self.btn_clear = QPushButton("清空列表")
        self.btn_clear.clicked.connect(self._clear_all)
        self.btn_reset_full = QPushButton("全部重置为全段")
        self.btn_reset_full.clicked.connect(self._reset_all_full_range)
        for b in (self.btn_add, self.btn_remove, self.btn_clear, self.btn_reset_full):
            tb.addWidget(b)
        tb.addStretch(1)
        root.addLayout(tb)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["启用", "视频文件", "分辨率 / 帧率 / 总帧数", "起始帧", "结束帧", "步长", "状态"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemChanged.connect(self._on_table_item_changed)
        root.addWidget(self.table, 1)

        self.lbl_disk = QLabel("预估总占用: --")
        self.lbl_disk.setWordWrap(True)
        root.addWidget(self.lbl_disk)

        self.lbl_cur = QLabel("当前任务: 就绪")
        self.pb_cur = QProgressBar()
        self.pb_cur.setRange(0, 1000)
        self.lbl_total = QLabel("总进度: 0 / 0")
        self.pb_total = QProgressBar()
        self.pb_total.setRange(0, 100)
        root.addWidget(self.lbl_cur)
        root.addWidget(self.pb_cur)
        root.addWidget(self.lbl_total)
        root.addWidget(self.pb_total)

        bot = QHBoxLayout()
        self.btn_start = QPushButton("开始批量导出")
        self.btn_start.setStyleSheet("font-weight: bold;")
        self.btn_start.setMinimumHeight(32)
        self.btn_start.clicked.connect(self._start_queue)
        self.btn_cancel = QPushButton("取消队列")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_queue)
        self.btn_open_out = QPushButton("打开输出目录")
        self.btn_open_out.clicked.connect(self._open_out_dir)
        self.btn_close = QPushButton("关闭")
        self.btn_close.clicked.connect(self.close)
        bot.addWidget(self.btn_start)
        bot.addWidget(self.btn_cancel)
        bot.addStretch(1)
        bot.addWidget(self.btn_open_out)
        bot.addWidget(self.btn_close)
        root.addLayout(bot)

    # ---------- drag & drop ----------

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in VIDEO_FILE_EXTS:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event) -> None:
        if self._running:
            return
        paths = [
            url.toLocalFile()
            for url in event.mimeData().urls()
            if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in VIDEO_FILE_EXTS
        ]
        if paths:
            self.add_videos(paths)

    # ---------- list management ----------

    def _choose_out_root(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择统一输出根目录", self.ed_out_root.text().strip())
        if d:
            self.ed_out_root.setText(d)
            self._update_disk_estimate()

    def _pick_videos(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "添加待批量处理的实验视频",
            "",
            "视频文件 (*.mp4 *.mov *.avi *.mkv *.m4v *.mts *.mpg);;所有文件 (*.*)",
        )
        if paths:
            self.add_videos(paths)

    def add_videos(self, paths: list[str]) -> None:
        existing = {
            self.table.item(r, 1).data(Qt.ItemDataRole.UserRole)
            for r in range(self.table.rowCount())
            if self.table.item(r, 1) is not None
        }
        errors: list[str] = []
        self.table.blockSignals(True)
        try:
            for p in paths:
                norm = str(Path(p))
                if norm in existing:
                    continue
                try:
                    info = probe_video(norm)
                except Exception as exc:
                    errors.append(f"{Path(norm).name}: {exc}")
                    continue
                existing.add(norm)
                row = self.table.rowCount()
                self.table.insertRow(row)
                self._row_infos.append(info)

                chk_item = QTableWidgetItem()
                chk_item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                chk_item.setCheckState(Qt.CheckState.Checked)

                name_item = QTableWidgetItem(Path(norm).name)
                name_item.setToolTip(norm)
                name_item.setData(Qt.ItemDataRole.UserRole, norm)
                name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)

                mismatch = (
                    self.ref_resolution is not None
                    and (info.width, info.height) != self.ref_resolution
                )
                meta_txt = f"{info.width}×{info.height} | {info.fps:.2f} fps | {info.frame_count} 帧"
                if mismatch:
                    meta_txt += " (分辨率不一致!)"
                meta_item = QTableWidgetItem(meta_txt)
                meta_item.setFlags(meta_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if mismatch:
                    meta_item.setForeground(QColor("#e65100"))

                start_item = QTableWidgetItem("0")
                end_item = QTableWidgetItem(str(max(0, info.frame_count - 1)))
                step_item = QTableWidgetItem(str(max(1, int(self.base_config.frame_step))))

                status_item = QTableWidgetItem("等待")
                status_item.setFlags(status_item.flags() & ~Qt.ItemFlag.ItemIsEditable)

                for col, it in enumerate(
                    (chk_item, name_item, meta_item, start_item, end_item, step_item, status_item)
                ):
                    self.table.setItem(row, col, it)
        finally:
            self.table.blockSignals(False)

        self._update_disk_estimate()
        if errors:
            QMessageBox.warning(self, "部分视频未能加入", "\n".join(errors))

    def _remove_selected(self) -> None:
        if self._running:
            return
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.table.removeRow(r)
            if 0 <= r < len(self._row_infos):
                self._row_infos.pop(r)
        self._update_disk_estimate()

    def _clear_all(self) -> None:
        if self._running:
            return
        self.table.setRowCount(0)
        self._row_infos.clear()
        self._update_disk_estimate()

    def _reset_all_full_range(self) -> None:
        if self._running:
            return
        self.table.blockSignals(True)
        try:
            for r, info in enumerate(self._row_infos):
                self.table.item(r, 3).setText("0")
                self.table.item(r, 4).setText(str(max(0, info.frame_count - 1)))
        finally:
            self.table.blockSignals(False)
        self._update_disk_estimate()

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() in (0, 3, 4, 5):
            self._update_disk_estimate()

    def _row_frame_range(self, row: int) -> tuple[int, int, int]:
        info = self._row_infos[row]
        max_f = max(0, info.frame_count - 1)
        try:
            s = int(round(float(self.table.item(row, 3).text().strip())))
        except Exception:
            s = 0
        try:
            e = int(round(float(self.table.item(row, 4).text().strip())))
        except Exception:
            e = max_f
        try:
            step = int(round(float(self.table.item(row, 5).text().strip())))
        except Exception:
            step = 1
        s = max(0, min(s, max_f))
        e = max(s, min(e, max_f))
        step = max(1, step)
        return s, e, step

    def _estimate_total_gb(self) -> tuple[int, float]:
        enabled_regions = [r for r in self.base_config.regions if r.enabled]
        is_multi = len(enabled_regions) >= 2
        do_sep = self.base_config.export_separate_regions or not is_multi
        do_stitch = self.base_config.export_stitched and is_multi

        stream_sizes: list[tuple[int, int]] = []
        if do_sep:
            for r in enabled_regions:
                try:
                    g = compute_output_geometry(r, ensure_even_for_video=self.base_config.export_video)
                    stream_sizes.append((g["out_w"], g["out_h"]))
                except Exception:
                    pass
        if do_stitch:
            try:
                layout = compute_stitched_layout(
                    enabled_regions,
                    direction=self.base_config.stitch_direction,
                    align=self.base_config.stitch_align,
                    ensure_even_for_video=self.base_config.export_video,
                )
                stream_sizes.append((layout["out_w"], layout["out_h"]))
            except Exception:
                pass

        total_gb = 0.0
        job_count = 0
        for r in range(self.table.rowCount()):
            if self.table.item(r, 0).checkState() != Qt.CheckState.Checked:
                continue
            job_count += 1
            s, e, step = self._row_frame_range(r)
            n_frames = (e - s) // step + 1
            for ow, oh in stream_sizes:
                est = estimate_export_sizes_gb(
                    ow,
                    oh,
                    n_frames,
                    self.base_config.grayscale,
                    self.base_config.export_images,
                    self.base_config.image_format,
                    self.base_config.export_video,
                    self.base_config.video_codec,
                )
                total_gb += est["total_gb"]
        return job_count, total_gb

    def _update_disk_estimate(self) -> None:
        jobs, est_gb = self._estimate_total_gb()
        if jobs == 0:
            self.lbl_disk.setText("预估总占用: 请添加并勾选至少 1 个视频")
            return
        root_txt = self.ed_out_root.text().strip()
        probe_dir = root_txt or (str(Path(self._row_infos[0].path).parent) if self._row_infos else ".")
        free_gb = check_free_disk_gb(probe_dir)
        free_str = f" | 目标盘可用空间: {free_gb:.1f} GB" if free_gb is not None else ""
        self.lbl_disk.setText(f"已选 {jobs} 个视频 | 预估总占用 ≈ {est_gb:.2f} GB{free_str}")

    # ---------- queue execution ----------

    def _set_controls_running(self, running: bool) -> None:
        self._running = running
        self.btn_start.setEnabled(not running)
        self.btn_add.setEnabled(not running)
        self.btn_remove.setEnabled(not running)
        self.btn_clear.setEnabled(not running)
        self.btn_reset_full.setEnabled(not running)
        self.ed_out_root.setEnabled(not running)
        self.btn_cancel.setEnabled(running)

    def _start_queue(self) -> None:
        if self._running:
            return
        jobs: list[tuple[int, str, str, int, int, int]] = []
        root_txt = self.ed_out_root.text().strip()
        mismatches: list[str] = []
        for r in range(self.table.rowCount()):
            if self.table.item(r, 0).checkState() != Qt.CheckState.Checked:
                continue
            vpath = str(self.table.item(r, 1).data(Qt.ItemDataRole.UserRole))
            s, e, step = self._row_frame_range(r)
            out_dir = (
                str(Path(root_txt) / f"{Path(vpath).stem}_rectified")
                if root_txt
                else str(Path(vpath).parent / f"{Path(vpath).stem}_rectified")
            )
            info = self._row_infos[r]
            if self.ref_resolution is not None and (info.width, info.height) != self.ref_resolution:
                mismatches.append(f"• {Path(vpath).name}: {info.width}×{info.height}")
            jobs.append((r, vpath, out_dir, s, e, step))

        if not jobs:
            QMessageBox.information(self, "提示", "请先添加并勾选至少 1 个视频。")
            return

        if mismatches:
            ans = QMessageBox.question(
                self,
                "分辨率不一致提示",
                f"以下视频与标定基准分辨率 ({self.ref_resolution[0]}×{self.ref_resolution[1]}) 不一致：\n"
                + "\n".join(mismatches[:8])
                + ("\n..." if len(mismatches) > 8 else "")
                + "\n\n是否仍继续批量导出？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return

        _, est_gb = self._estimate_total_gb()
        probe_dir = root_txt or str(Path(jobs[0][1]).parent)
        free_gb = check_free_disk_gb(probe_dir)
        if free_gb is not None and est_gb > 0.05 and free_gb < est_gb * 1.05:
            ans = QMessageBox.question(
                self,
                "磁盘空间预警",
                f"预估总导出大小约 {est_gb:.2f} GB，而目标磁盘可用空间仅剩 {free_gb:.2f} GB。\n是否仍要继续？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return

        for r, *_ in jobs:
            self.table.item(r, 6).setText("排队中")
            self.table.item(r, 6).setForeground(QColor("#555555"))

        self.cancel_event.clear()
        self.pb_cur.setValue(0)
        self.pb_total.setRange(0, len(jobs))
        self.pb_total.setValue(0)
        self.lbl_total.setText(f"总进度: 0 / {len(jobs)}")
        self._set_controls_running(True)

        base_dict = self.base_config.to_dict()
        bridge = self._bridge
        cancel = self.cancel_event

        def _worker() -> None:
            ok_cnt = 0
            fail_cnt = 0
            total = len(jobs)
            for idx, (row, vpath, out_dir, s, e, step) in enumerate(jobs, start=1):
                if cancel.is_set():
                    break
                bridge.jobStarted.emit(row, idx, total, Path(vpath).name)
                cfg = MultiPlaneConfig.from_dict(base_dict)
                cfg.start_frame = s
                cfg.end_frame = e
                cfg.frame_step = step
                try:
                    res = export_multi_plane(
                        video_path=vpath,
                        output_dir=out_dir,
                        config=cfg,
                        progress_callback=lambda d, t, f, eta, _row=row: bridge.jobProgress.emit(
                            _row, int(d), int(t), float(f), float(eta)
                        ),
                        cancel_event=cancel,
                    )
                    bridge.jobFinished.emit(row, res)
                    if not res.get("cancelled"):
                        ok_cnt += 1
                except Exception as exc:
                    fail_cnt += 1
                    bridge.jobFailed.emit(row, str(exc))
            bridge.queueDone.emit(cancel.is_set(), ok_cnt, fail_cnt)

        self.worker_thread = threading.Thread(target=_worker, daemon=True)
        self.worker_thread.start()

    def _cancel_queue(self) -> None:
        self.cancel_event.set()
        self.btn_cancel.setEnabled(False)
        self.lbl_cur.setText("正在取消队列，等待当前帧写入完成...")

    def _on_job_started(self, row: int, job_num: int, total_jobs: int, filename: str) -> None:
        self.lbl_cur.setText(f"当前任务 ({job_num}/{total_jobs}): {filename}")
        self.pb_cur.setValue(0)
        it = self.table.item(row, 6)
        if it is not None:
            it.setText("处理中 0%")
            it.setForeground(QColor("#1565c0"))
        self.table.scrollToItem(self.table.item(row, 1))

    def _on_job_progress(self, row: int, done: int, total: int, fps_proc: float, eta: float) -> None:
        pct = 100.0 * done / max(1, total)
        self.pb_cur.setValue(int(pct * 10))
        it = self.table.item(row, 6)
        if it is not None:
            it.setText(f"处理中 {pct:.0f}% ({fps_proc:.1f} fps)")

    def _on_job_finished(self, row: int, res: dict) -> None:
        self._last_out_dir = res.get("output_dir") or self._last_out_dir
        it = self.table.item(row, 6)
        if it is not None:
            if res.get("cancelled"):
                it.setText(f"已取消 ({res.get('written_frames', 0)}帧)")
                it.setForeground(QColor("#ef6c00"))
            else:
                it.setText(f"✓ 完成 ({res.get('written_frames', 0)}帧, {res.get('elapsed_sec', 0):.1f}s)")
                it.setForeground(QColor("#2e7d32"))
        self.pb_total.setValue(self.pb_total.value() + 1)
        self.lbl_total.setText(f"总进度: {self.pb_total.value()} / {self.pb_total.maximum()}")

    def _on_job_failed(self, row: int, err: str) -> None:
        it = self.table.item(row, 6)
        if it is not None:
            it.setText("✗ 失败")
            it.setToolTip(err)
            it.setForeground(QColor("#c62828"))
        self.pb_total.setValue(self.pb_total.value() + 1)
        self.lbl_total.setText(f"总进度: {self.pb_total.value()} / {self.pb_total.maximum()}")

    def _on_queue_done(self, cancelled: bool, ok_cnt: int, fail_cnt: int) -> None:
        self._set_controls_running(False)
        if cancelled:
            self.lbl_cur.setText(f"队列已取消：完成 {ok_cnt} 个，失败 {fail_cnt} 个。")
            return
        self.pb_cur.setValue(1000)
        self.lbl_cur.setText(f"批量导出完成：成功 {ok_cnt} 个，失败 {fail_cnt} 个。")
        QMessageBox.information(
            self,
            "批量队列完成",
            f"批量导出已结束！\n成功: {ok_cnt} 个\n失败: {fail_cnt} 个",
        )

    def _open_out_dir(self) -> None:
        target = self.ed_out_root.text().strip() or self._last_out_dir
        if not target and self._row_infos:
            target = str(Path(self._row_infos[0].path).parent)
        if target and Path(target).is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(target))
        else:
            QMessageBox.information(self, "提示", "输出目录尚不存在。")

    def closeEvent(self, event) -> None:
        if self._running and self.worker_thread is not None and self.worker_thread.is_alive():
            ans = QMessageBox.question(
                self,
                "批量导出进行中",
                "当前正在执行批量队列导出，是否取消并关闭窗口？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.cancel_event.set()
            self.worker_thread.join(timeout=3.0)
        event.accept()
