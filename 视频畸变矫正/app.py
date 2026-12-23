"""Entry point for the Qt6 (PySide6) chute video perspective rectification & PIVlab export tool."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

def _configure_safe_stdio() -> None:
    """Ensure stdout/stderr never crash with UnicodeEncodeError on non-UTF-8 streams (e.g. Windows cp1252)."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="backslashreplace")
            except Exception:
                pass


_configure_safe_stdio()

# Ensure sibling modules resolve regardless of cwd, then verify/install dependencies BEFORE importing PySide6/cv2/numpy.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dependency_check import ensure_dependencies  # noqa: E402

ensure_dependencies()


def _run_cli(cli_args: list[str]) -> int:
    """Headless batch rectification mode without initializing Qt."""
    _configure_safe_stdio()
    from rectifier_core import BG_SUB_METHODS, BG_SUB_MODES, MultiPlaneConfig, export_multi_plane, probe_video

    parser = argparse.ArgumentParser(prog="ChuteRectifier", description="斜槽视频透视畸变矫正批处理模式")
    parser.add_argument("--config", required=True, help="标定配置 JSON 文件路径")
    parser.add_argument("--input", required=True, nargs="+", help="一个或多个待矫正视频路径")
    parser.add_argument("--output", required=True, help="输出目录")
    parser.add_argument("--start", type=int, default=None, help="覆盖起始帧 (可选)")
    parser.add_argument("--end", type=int, default=None, help="覆盖结束帧 (可选)")
    parser.add_argument("--step", type=int, default=None, help="覆盖帧步长 (可选)")
    parser.add_argument("--bg-sub", choices=list(BG_SUB_MODES.keys()), default=None, help="启用静态背景扣除模式")
    parser.add_argument("--bg-frame", type=int, default=None, help="静态背景静止帧号 (single_frame 模式)")
    parser.add_argument("--bg-median-n", type=int, default=None, help="静态背景中值帧数 N")
    parser.add_argument("--bg-method", choices=list(BG_SUB_METHODS.keys()), default=None, help="静态背景扣除方式")
    parser.add_argument("--clahe", action="store_true", help="启用 CLAHE 局部对比度增强")
    parser.add_argument("--clahe-clip", type=float, default=None, help="CLAHE clipLimit (默认 2.0)")
    parser.add_argument("--clahe-tile", type=int, default=None, help="CLAHE 网格大小 N×N (默认 8)")
    args = parser.parse_args(cli_args)

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        print(f"CLI ERROR: 配置文件不存在: {cfg_path}", file=sys.stderr)
        return 1

    base_cfg = MultiPlaneConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
    if args.bg_sub is not None:
        base_cfg.bg_sub_enabled = True
        base_cfg.bg_sub_mode = args.bg_sub
    if args.bg_frame is not None:
        base_cfg.bg_sub_frame = max(0, args.bg_frame)
    if args.bg_median_n is not None:
        base_cfg.bg_sub_median_n = max(1, args.bg_median_n)
    if args.bg_method is not None:
        base_cfg.bg_sub_method = args.bg_method
    if args.clahe:
        base_cfg.clahe_enabled = True
    if args.clahe_clip is not None:
        base_cfg.clahe_clip_limit = float(args.clahe_clip)
    if args.clahe_tile is not None:
        base_cfg.clahe_tile_grid = max(2, args.clahe_tile)
    multi_inputs = len(args.input) > 1
    out_root = Path(args.output)

    for idx, vpath in enumerate(args.input, start=1):
        vp = Path(vpath)
        if not vp.is_file():
            print(f"CLI ERROR: 输入视频不存在: {vp}", file=sys.stderr)
            return 1
        cfg = MultiPlaneConfig.from_dict(base_cfg.to_dict())
        info = probe_video(str(vp))
        if args.start is not None:
            cfg.start_frame = max(0, args.start)
        if args.end is not None:
            cfg.end_frame = max(cfg.start_frame, args.end)
        elif cfg.end_frame <= 0:
            cfg.end_frame = max(0, info.frame_count - 1)
        if args.step is not None:
            cfg.frame_step = max(1, args.step)

        target_dir = (out_root / f"{vp.stem}_rectified") if multi_inputs else out_root
        print(f"[{idx}/{len(args.input)}] 正在导出 {vp.name} -> {target_dir}")
        res = export_multi_plane(str(vp), str(target_dir), cfg)
        print(
            f"  完成: {res['written_frames']} 帧, 耗时 {res['elapsed_sec']:.2f}s, "
            f"标定文件: {Path(res['metadata_path']).name}"
        )
    return 0


def _selftest() -> int:
    """End-to-end smoke test (used by CI on source & packaged exe): verifies Qt6 UI rendering + FFmpeg export."""
    _configure_safe_stdio()
    try:
        code, msg = _selftest_impl()
    except Exception as exc:  # never raise: a windowed exe would otherwise block on an unhandled-exception dialog
        code, msg = 1, f"SELFTEST FAIL: {type(exc).__name__}: {exc}"
    log = os.environ.get("RECTIFIER_SELFTEST_LOG")
    if log:
        Path(log).write_text(msg + "\n", encoding="utf-8")
    try:
        print(msg)
    except Exception:
        pass
    return code


def _selftest_impl() -> tuple[int, str]:
    import tempfile

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtWidgets import QApplication
    import cv2
    import numpy as np

    from batch_dialog import BatchExportDialog
    from main_window import MainWindow
    from rectifier_core import (
        MultiPlaneConfig,
        PlaneRegionConfig,
        apply_clahe,
        build_rectify_plan,
        build_static_background,
        compute_output_geometry,
        estimate_frame_shift_px,
        export_multi_plane,
        find_ffmpeg_executable,
        make_red_cyan_overlay,
        postprocess_rectified_frame,
        rectify_frame,
        rectify_frame_with_plan,
        subtract_static_background,
    )

    ffmpeg = find_ffmpeg_executable()
    if not ffmpeg:
        return 1, "SELFTEST FAIL: ffmpeg not found"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        calib_img_path = tmp_path / "calib_board.png"
        calib_img = np.full((240, 320, 3), 30, dtype=np.uint8)
        cv2.rectangle(calib_img, (90, 60), (230, 190), (235, 235, 235), 2)
        cv2.line(calib_img, (90, 60), (230, 190), (180, 220, 255), 2)
        cv2.imencode(".png", calib_img)[1].tofile(str(calib_img_path))

        exp_vid_path = tmp_path / "exp_run.avi"
        writer = cv2.VideoWriter(str(exp_vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 240))
        for i in range(5):
            frame = np.full((240, 320, 3), 35 + 15 * i, np.uint8)
            cv2.rectangle(frame, (94, 62), (234, 192), (255, 255, 255), -1)
            writer.write(frame)
        writer.release()

        # 1. Verify Qt6 UI, dual media (calib photo + experiment video), undo/redo, nudge, diff, ruler, batch dialog
        app = QApplication.instance() or QApplication(sys.argv[:1])
        win = MainWindow()
        win._load_calib_ref_path(str(calib_img_path))
        win._load_experiment_video_path(str(exp_vid_path))
        win.regions[0].src_points = [[90.0, 60.0], [230.0, 60.0], [230.0, 190.0], [90.0, 190.0]]
        win.regions[0].export_mode = "custom"
        win.regions[0].export_rect = [-0.5, -0.5, 1.5, 1.5]
        win._load_active_region_into_ui()
        win._refresh_region_tree()
        win._refresh_summary_labels()

        # Exercise Undo / Redo + point nudge
        win.src_canvas.selected_pt_idx = 0
        win._push_undo_snapshot()
        win.src_canvas.nudge_selected_point(1.5, -1.0)
        if abs(win.regions[0].src_points[0][0] - 91.5) > 1e-4:
            return 1, "SELFTEST FAIL: point nudge failed"
        win._undo()
        if abs(win.regions[0].src_points[0][0] - 90.0) > 1e-4:
            return 1, "SELFTEST FAIL: undo failed"
        win._redo()
        if abs(win.regions[0].src_points[0][0] - 91.5) > 1e-4:
            return 1, "SELFTEST FAIL: redo failed"
        win._undo()

        # Exercise diff mode & shift estimate
        overlay = make_red_cyan_overlay(calib_img, win.current_frame_bgr)
        shift = estimate_frame_shift_px(calib_img, win.current_frame_bgr)
        if overlay.shape != (240, 320, 3) or shift is None:
            return 1, "SELFTEST FAIL: red/cyan overlay or shift estimate failed"
        diff_idx = win.cb_src_display.findData("diff")
        win.cb_src_display.setCurrentIndex(diff_idx)

        # Exercise Tab 2 preview (with stabilization, BG subtraction, CLAHE toggled) + ruler + Tab 3 batch dialog
        win.chk_stabilize.setChecked(True)
        win.chk_bg_sub.setChecked(True)
        win.cb_bg_mode.setCurrentIndex(win.cb_bg_mode.findData("single_frame"))
        win.spn_bg_frame.setValue(0)
        win._refresh_region_preview(switch_tab=True)
        win.cb_bg_mode.setCurrentIndex(win.cb_bg_mode.findData("median_first_n"))
        win.spn_bg_median_n.setValue(3)
        win.chk_clahe.setChecked(True)
        win._refresh_region_preview(switch_tab=True)
        win.btn_ruler.setChecked(True)
        win.prev_canvas.ruler_points = ((10.0, 10.0), (110.0, 10.0))
        win.prev_canvas.update()
        pix = win.grab()

        cfg_for_batch = win._validate_config_for_export()
        win.chk_stabilize.setChecked(False)
        win.chk_bg_sub.setChecked(False)
        win.chk_clahe.setChecked(False)
        if cfg_for_batch is None:
            return 1, "SELFTEST FAIL: config validation returned None"
        dlg = BatchExportDialog(
            win,
            base_config=cfg_for_batch,
            ref_resolution=(320, 240),
            initial_videos=[str(exp_vid_path)],
        )
        dlg_pix = dlg.grab()
        dlg.close()
        win.close()
        if pix.isNull() or dlg_pix.isNull():
            return 1, "SELFTEST FAIL: Qt window/dialog grab returned null pixmap"

        # 2. Verify cv2.remap plan parity vs warpPerspective + int16 guard + valid_mask
        reg_tilt = PlaneRegionConfig(
            src_points=[[90, 55], [235, 70], [250, 190], [70, 180]],
            size_mode="pixels",
            pixel_width=120,
            pixel_height=100,
            export_mode="custom",
            export_rect=[-0.6, -0.6, 1.6, 1.6],
        )
        geom = compute_output_geometry(reg_tilt)
        plan = build_rectify_plan(geom["H"], geom["dst_quad"], 320, 240, geom["out_w"], geom["out_h"])
        interior = cv2.erode(plan.valid_mask, np.ones((5, 5), dtype=np.uint8)) > 0
        exterior = cv2.erode((plan.valid_mask == 0).astype(np.uint8), np.ones((9, 9), dtype=np.uint8)) > 0
        if not np.any(interior) or not np.any(exterior):
            return 1, "SELFTEST FAIL: valid_mask did not mark both interior and out-of-frame areas"

        ref_lin = rectify_frame(calib_img, geom["H"], geom["out_w"], geom["out_h"], "linear", False)
        remap_lin = rectify_frame_with_plan(calib_img, plan, "linear", False)
        lin_diffs = np.abs(ref_lin[interior].astype(np.int16) - remap_lin[interior].astype(np.int16))
        max_lin_diff = int(np.max(lin_diffs))
        mean_lin_diff = float(np.mean(lin_diffs))
        # Independent coordinate rounding can differ by one 1/32-pixel interpolation
        # step per axis: at full contrast this is at most 2 * 255 / 32 ~= 16.
        if mean_lin_diff > 0.5 or max_lin_diff > 16:
            return 1, f"SELFTEST FAIL: linear remap vs warpPerspective mean_diff={mean_lin_diff:.3f}, max_diff={max_lin_diff}"

        ref_warp = rectify_frame(calib_img, geom["H"], geom["out_w"], geom["out_h"], "cubic", False)
        remap_out = rectify_frame_with_plan(calib_img, plan, "cubic", False)
        cub_diffs = np.abs(ref_warp[interior].astype(np.int16) - remap_out[interior].astype(np.int16))
        max_diff = int(np.max(cub_diffs))
        mean_diff = float(np.mean(cub_diffs))
        if mean_diff > 0.5 or max_diff > 12:
            return 1, f"SELFTEST FAIL: cubic remap vs warpPerspective mean_diff={mean_diff:.3f}, max_diff={max_diff}"
        if int(np.max(remap_out[exterior])) != 0:
            return 1, "SELFTEST FAIL: out-of-frame remap leaked non-zero pixels"

        # 3. Single-plane custom export with source frame numbering + valid mask
        reg_single = PlaneRegionConfig(
            src_points=[[90, 60], [230, 60], [230, 190], [90, 190]],
            size_mode="pixels",
            pixel_width=120,
            pixel_height=100,
            export_mode="custom",
            export_rect=[-0.5, -0.5, 1.5, 1.5],
        )
        cfg1 = MultiPlaneConfig(
            regions=[reg_single],
            start_frame=1,
            end_frame=4,
            export_images=True,
            export_video=True,
            video_codec="raw_avi",
            frame_numbering="source",
            export_valid_mask=True,
            calibration_reference_path=str(calib_img_path),
        )
        out1 = tmp_path / "out_single"
        res1 = export_multi_plane(str(exp_vid_path), str(out1), cfg1)
        ok1 = (
            res1["written_frames"] == 4
            and (res1["out_w"], res1["out_h"]) == (240, 200)
            and bool(res1["video_path"])
            and os.path.getsize(res1["video_path"]) > 0
            and (Path(res1["image_dir"]) / "frame_000001.tif").is_file()
            and (Path(res1["image_dir"]) / "frame_000004.tif").is_file()
            and bool(res1["regions"][0].get("pivlab_mask_file"))
            and Path(res1["regions"][0]["pivlab_mask_file"]).is_file()
        )
        if not ok1:
            return 1, "SELFTEST FAIL: single-plane source numbering / mask / video check failed"

        # 4. Multi-plane odd-size simultaneous separate + stitched export + v2 JSON round-trip
        r1 = PlaneRegionConfig(
            name="区域1_斜槽",
            src_points=[[60, 60], [160, 60], [160, 180], [60, 180]],
            size_mode="pixels",
            pixel_width=121,
            pixel_height=101,
        )
        r2 = PlaneRegionConfig(
            name="区域2_堆积板",
            src_points=[[160, 60], [270, 60], [270, 180], [160, 180]],
            size_mode="pixels",
            pixel_width=101,
            pixel_height=101,
        )
        cfg2 = MultiPlaneConfig(
            regions=[r1, r2],
            start_frame=0,
            end_frame=2,
            export_images=True,
            export_video=True,
            video_codec="raw_avi",
            export_separate_regions=True,
            export_stitched=True,
            stitch_direction="horizontal",
            stitch_align="auto_seam",
            frame_numbering="source",
            export_valid_mask=True,
        )
        cfg2_rt = MultiPlaneConfig.from_dict(json.loads(json.dumps(cfg2.to_dict())))
        if cfg2_rt.frame_numbering != "source" or len(cfg2_rt.regions) != 2:
            return 1, "SELFTEST FAIL: v2 JSON round-trip failed"
        res2 = export_multi_plane(str(exp_vid_path), str(tmp_path / "out_multi"), cfg2_rt)
        st = res2.get("stitched") or {}
        ok2 = (
            res2["written_frames"] == 3
            and len(res2["regions"]) == 2
            and res2["regions"][0]["output_resolution"] == [122, 102]
            and bool(st.get("video_file"))
            and os.path.getsize(st["video_file"]) > 0
            and bool(st.get("pivlab_mask_file"))
            and Path(st["pivlab_mask_file"]).is_file()
        )
        if not ok2:
            return 1, "SELFTEST FAIL: multi-plane odd-size stitched export failed"

        # 5. Headless CLI smoke test
        cli_cfg_path = tmp_path / "cli_cfg.json"
        cli_cfg_path.write_text(json.dumps(cfg1.to_dict()), encoding="utf-8")
        cli_out = tmp_path / "out_cli"
        cli_rc = _run_cli(["--config", str(cli_cfg_path), "--input", str(exp_vid_path), "--output", str(cli_out), "--start", "0", "--end", "1"])
        if cli_rc != 0 or not (cli_out / "exp_run_pivlab_calibration.json").is_file():
            return 1, "SELFTEST FAIL: headless CLI export failed"

        # 6. Camera shake stabilization selftest (known shift +5.0, -3.5 px, rot +1.2 deg + moving debris blob)
        from stabilizer import FrameStabilizer

        rng = np.random.default_rng(42)
        bg = np.zeros((480, 640, 3), dtype=np.uint8)
        for _ in range(180):
            cx, cy = int(rng.integers(30, 610)), int(rng.integers(30, 450))
            rad = int(rng.integers(4, 14))
            col = tuple(int(v) for v in rng.integers(80, 240, size=3))
            cv2.circle(bg, (cx, cy), rad, col, -1)
        for gx in range(40, 620, 48):
            for gy in range(40, 460, 48):
                cv2.rectangle(bg, (gx, gy), (gx + 14, gy + 14), (210, 210, 210), 2)
        # Clear central chute region so debris moves cleanly inside chute
        chute_poly = [[220.0, 120.0], [420.0, 120.0], [420.0, 380.0], [220.0, 380.0]]
        cv2.rectangle(bg, (220, 120), (420, 380), (45, 45, 45), -1)

        ang = np.deg2rad(1.2)
        rot2 = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], dtype=np.float64)
        c_pt = np.array([320.0, 240.0], dtype=np.float64)
        t_vec = np.array([5.0, -3.5], dtype=np.float64)
        m_ref2cur = np.zeros((2, 3), dtype=np.float64)
        m_ref2cur[:2, :2] = rot2
        m_ref2cur[:2, 2] = c_pt + t_vec - rot2 @ c_pt

        shake_vid = tmp_path / "shake_run.avi"
        sw = cv2.VideoWriter(str(shake_vid), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (640, 480))
        shaken_frames = []
        for i in range(6):
            if i == 0:
                f = bg.copy()
            else:
                f = cv2.warpAffine(bg, m_ref2cur, (640, 480), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            # Moving debris blob inside chute (+25 px/frame)
            cv2.circle(f, (320, 150 + i * 25), 18, (255, 255, 255), -1)
            sw.write(f)
            shaken_frames.append(f)
        sw.release()

        stab_rigid = FrameStabilizer(shaken_frames[0], motion="rigid", roi_mode="auto_outside", exclude_polygons=[chute_poly])
        sr = stab_rigid.estimate(shaken_frames[1], use_temporal_hint=False)
        if sr.fallback or abs(sr.dx_px - 5.0) > 0.5 or abs(sr.dy_px - (-3.5)) > 0.5 or abs(sr.rot_deg - 1.2) > 0.25:
            return 1, f"SELFTEST FAIL: rigid stab recovery dx={sr.dx_px:.2f}, dy={sr.dy_px:.2f}, rot={sr.rot_deg:.2f}"

        stab_roi = FrameStabilizer(
            shaken_frames[0], motion="rigid", roi_mode="custom_rois", custom_rois=[[20.0, 20.0, 190.0, 450.0]]
        )
        sr_roi = stab_roi.estimate(shaken_frames[2], use_temporal_hint=False)
        if sr_roi.fallback or abs(sr_roi.dx_px - 5.0) > 0.5 or abs(sr_roi.dy_px - (-3.5)) > 0.5:
            return 1, f"SELFTEST FAIL: custom_rois stab recovery dx={sr_roi.dx_px:.2f}, dy={sr_roi.dy_px:.2f}"

        for m_mode in ("translation", "homography"):
            st_m = FrameStabilizer(shaken_frames[0], motion=m_mode, roi_mode="auto_outside", exclude_polygons=[chute_poly])
            res_m = st_m.estimate(shaken_frames[1], use_temporal_hint=False)
            if res_m.fallback:
                return 1, f"SELFTEST FAIL: {m_mode} stab fell back unexpectedly"

        reg_stab = PlaneRegionConfig(
            src_points=chute_poly,
            size_mode="pixels",
            pixel_width=200,
            pixel_height=260,
        )
        cfg_stab = MultiPlaneConfig(
            regions=[reg_stab],
            start_frame=0,
            end_frame=5,
            export_images=True,
            export_video=True,
            video_codec="raw_avi",
            stabilize_enabled=True,
            stabilize_motion="rigid",
            stabilize_ref_mode="first_frame",
            stabilize_roi_mode="auto_outside",
        )
        res_stab = export_multi_plane(str(shake_vid), str(tmp_path / "out_stab"), cfg_stab)
        stab_info = res_stab.get("stabilization") or {}
        trace_csv = Path(stab_info.get("trace_csv", ""))
        trace_lines = trace_csv.read_text(encoding="utf-8").strip().splitlines() if trace_csv.is_file() else []
        meta_stab = json.loads(Path(res_stab["metadata_path"]).read_text(encoding="utf-8")).get("stabilization") or {}
        ok_stab = (
            res_stab["written_frames"] == 6
            and len(trace_lines) == 7
            and stab_info.get("fallback_frames", 1) == 0
            and abs(stab_info.get("max_rot_deg", 0.0) - 1.2) <= 0.25
            and meta_stab.get("enabled") is True
        )
        if not ok_stab:
            return 1, f"SELFTEST FAIL: stabilized export check failed ({stab_info})"

        # 7. Static background subtraction (single_frame + first-N median) & CLAHE selftest
        base_bg = np.full((240, 320, 3), 120, dtype=np.uint8)
        # Subtle smooth low-contrast textured block in bottom-left for CLAHE check
        for yy in range(150, 220):
            val = 100 + ((yy - 150) % 16)
            base_bg[yy, 30:110] = (val, val, val)
        # Static background bar at top-left
        cv2.rectangle(base_bg, (25, 25), (95, 65), (185, 185, 185), -1)

        prep_vid_path = tmp_path / "prep_run.avi"
        pw = cv2.VideoWriter(str(prep_vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 240))
        for i in range(8):
            f = base_bg.copy()
            if i == 2:
                # Transient outlier in frame 2 (must be ignored by median_first_n=5)
                cv2.circle(f, (80, 110), 10, (255, 255, 255), -1)
            if i >= 5:
                # Moving bright particle and dark particle
                cv2.circle(f, (150 + (i - 5) * 10, 90), 12, (250, 250, 250), -1)
                cv2.circle(f, (230 + (i - 5) * 10, 90), 12, (10, 10, 10), -1)
            pw.write(f)
        pw.release()

        # Verify median_first_n ignores frame-2 outlier and matches clean static background
        cfg_med = MultiPlaneConfig(bg_sub_enabled=True, bg_sub_mode="median_first_n", bg_sub_median_n=5, grayscale=True)
        bg_med, _ = build_static_background(str(prep_vid_path), cfg_med)
        if bg_med is None or len(bg_med.frame_indices) != 5:
            return 1, "SELFTEST FAIL: median_first_n background build failed"
        if int(bg_med.frame[110, 80]) > 135:
            return 1, f"SELFTEST FAIL: median_first_n did not reject transient outlier ({int(bg_med.frame[110, 80])})"

        # Verify single_frame and median_start_n background modes
        cfg_sf = MultiPlaneConfig(bg_sub_enabled=True, bg_sub_mode="single_frame", bg_sub_frame=0, grayscale=False)
        bg_sf, _ = build_static_background(str(prep_vid_path), cfg_sf)
        cfg_sn = MultiPlaneConfig(bg_sub_enabled=True, bg_sub_mode="median_start_n", bg_sub_median_n=3, start_frame=5, grayscale=True)
        bg_sn, _ = build_static_background(str(prep_vid_path), cfg_sn, start_f=5)
        if bg_sf is None or bg_sf.frame_indices != [0] or bg_sn is None or bg_sn.frame_indices != [5, 6, 7]:
            return 1, "SELFTEST FAIL: single_frame / median_start_n indices mismatch"

        # Verify subtraction methods on clean moving particles (exact uint8)
        f6_clean = base_bg.copy()
        cv2.circle(f6_clean, (160, 90), 12, (250, 250, 250), -1)
        cv2.circle(f6_clean, (240, 90), 12, (10, 10, 10), -1)
        f6_gray = cv2.cvtColor(f6_clean, cv2.COLOR_BGR2GRAY)
        bg_gray = cv2.cvtColor(base_bg, cv2.COLOR_BGR2GRAY)
        for meth in ("absdiff", "bright", "dark", "signed"):
            sub_g = subtract_static_background(f6_gray, bg_gray, meth)
            sub_c = subtract_static_background(f6_clean, base_bg, meth)
            if sub_g.shape != f6_gray.shape or sub_c.shape != f6_clean.shape:
                return 1, f"SELFTEST FAIL: subtract shape mismatch for {meth}"
            static_val = int(sub_g[45, 50])
            bright_val = int(sub_g[90, 160])
            dark_val = int(sub_g[90, 240])
            if meth == "absdiff" and not (static_val == 0 and bright_val > 100 and dark_val > 90):
                return 1, f"SELFTEST FAIL: absdiff values {(static_val, bright_val, dark_val)}"
            if meth == "bright" and not (static_val == 0 and bright_val > 100 and dark_val == 0):
                return 1, f"SELFTEST FAIL: bright values {(static_val, bright_val, dark_val)}"
            if meth == "dark" and not (static_val == 0 and bright_val == 0 and dark_val > 90):
                return 1, f"SELFTEST FAIL: dark values {(static_val, bright_val, dark_val)}"
            if meth == "signed" and not (static_val == 128 and bright_val > 200 and dark_val < 40):
                return 1, f"SELFTEST FAIL: signed values {(static_val, bright_val, dark_val)}"

        # Verify CLAHE increases local contrast on gray & BGR, and out-of-frame border remains 0
        raw_patch = bg_gray[150:220, 30:110]
        clahe_g = apply_clahe(bg_gray, clip_limit=3.0, tile_grid=8)
        clahe_c = apply_clahe(base_bg, clip_limit=3.0, tile_grid=8)
        if float(np.std(clahe_g[150:220, 30:110])) <= float(np.std(raw_patch)) * 1.3 or clahe_c.shape != base_bg.shape:
            return 1, "SELFTEST FAIL: CLAHE contrast enhancement check failed"

        zero_border_mask = np.zeros_like(bg_gray)
        zero_border_mask[20:220, 20:300] = 255
        cfg_mask_guard = MultiPlaneConfig(
            bg_sub_enabled=True, bg_sub_method="signed", clahe_enabled=True, clahe_clip_limit=2.0, clahe_tile_grid=8
        )
        guarded = postprocess_rectified_frame(
            f6_gray, cfg_mask_guard, bg_rect=bg_gray, valid_mask=zero_border_mask
        )
        if int(np.max(guarded[zero_border_mask == 0])) != 0:
            return 1, "SELFTEST FAIL: postprocess leaked non-zero pixels into invalid border"

        # End-to-end export with bg_sub + CLAHE + JSON round-trip + CLI flags
        reg_prep = PlaneRegionConfig(
            src_points=[[40.0, 40.0], [280.0, 40.0], [280.0, 210.0], [40.0, 210.0]],
            size_mode="pixels",
            pixel_width=240,
            pixel_height=170,
        )
        cfg_prep = MultiPlaneConfig(
            regions=[reg_prep],
            start_frame=5,
            end_frame=7,
            grayscale=True,
            export_images=True,
            export_video=False,
            bg_sub_enabled=True,
            bg_sub_mode="median_first_n",
            bg_sub_median_n=5,
            bg_sub_method="absdiff",
            clahe_enabled=True,
            clahe_clip_limit=2.5,
            clahe_tile_grid=8,
        )
        cfg_prep_rt = MultiPlaneConfig.from_dict(json.loads(json.dumps(cfg_prep.to_dict())))
        res_prep = export_multi_plane(str(prep_vid_path), str(tmp_path / "out_prep"), cfg_prep_rt)
        meta_prep = json.loads(Path(res_prep["metadata_path"]).read_text(encoding="utf-8")).get("preprocessing") or {}
        bg_meta = meta_prep.get("static_background_subtraction") or {}
        cl_meta = meta_prep.get("clahe") or {}
        if (
            res_prep["written_frames"] != 3
            or bg_meta.get("used_frames_count") != 5
            or cl_meta.get("enabled") is not True
            or cl_meta.get("tile_grid_size") != [8, 8]
        ):
            return 1, f"SELFTEST FAIL: preprocessing export metadata mismatch ({meta_prep})"

        cli_prep_out = tmp_path / "out_cli_prep"
        cli_prep_rc = _run_cli(
            [
                "--config",
                str(cli_cfg_path),
                "--input",
                str(prep_vid_path),
                "--output",
                str(cli_prep_out),
                "--start",
                "5",
                "--end",
                "6",
                "--bg-sub",
                "median_first_n",
                "--bg-median-n",
                "3",
                "--bg-method",
                "absdiff",
                "--clahe",
                "--clahe-clip",
                "2.0",
                "--clahe-tile",
                "8",
            ]
        )
        cli_prep_meta = json.loads((cli_prep_out / "prep_run_pivlab_calibration.json").read_text(encoding="utf-8"))
        cli_bg_cnt = (cli_prep_meta.get("preprocessing") or {}).get("static_background_subtraction", {}).get("used_frames_count")
        if cli_prep_rc != 0 or cli_bg_cnt != 3:
            return 1, f"SELFTEST FAIL: CLI preprocessing override failed (rc={cli_prep_rc}, bg_cnt={cli_bg_cnt})"

        return 0, (
            f"SELFTEST OK: dual-media Qt6 UI, remap(lin<={max_lin_diff},cub_mean={mean_diff:.2f}), "
            f"single({res1['written_frames']}f), multi-odd-stitched({st['output_resolution'][0]}x{st['output_resolution'][1]}), "
            f"stab(dx={sr.dx_px:.2f},dy={sr.dy_px:.2f},rot={sr.rot_deg:.2f}), bg_sub+CLAHE OK, CLI OK"
        )


def main() -> None:
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    if "--config" in sys.argv or "--input" in sys.argv:
        sys.exit(_run_cli(sys.argv[1:]))
    from main_window import run

    sys.exit(run())


if __name__ == "__main__":
    main()
