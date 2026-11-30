"""Entry point for the Qt6 (PySide6) chute video perspective rectification & PIVlab export tool."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure sibling modules resolve regardless of cwd, then verify/install dependencies BEFORE importing PySide6/cv2/numpy.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dependency_check import ensure_dependencies  # noqa: E402

ensure_dependencies()


def _selftest() -> int:
    """End-to-end smoke test (used by CI on source & packaged exe): verifies Qt6 UI rendering + FFmpeg export."""
    try:
        code, msg = _selftest_impl()
    except Exception as exc:  # never raise: a windowed exe would otherwise block on an unhandled-exception dialog
        code, msg = 1, f"SELFTEST FAIL: {type(exc).__name__}: {exc}"
    print(msg)
    log = os.environ.get("RECTIFIER_SELFTEST_LOG")
    if log:
        Path(log).write_text(msg + "\n", encoding="utf-8")
    return code


def _selftest_impl() -> tuple[int, str]:
    import tempfile

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtWidgets import QApplication
    import cv2
    import numpy as np

    from main_window import MainWindow
    from rectifier_core import MultiPlaneConfig, PlaneRegionConfig, export_multi_plane, find_ffmpeg_executable

    # 1. Verify Qt6 widgets, viewport rendering, and independent export-region UI logic
    app = QApplication.instance() or QApplication(sys.argv[:1])
    win = MainWindow()
    synth = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(synth, (100, 80), (220, 180), (255, 255, 255), -1)
    win.current_frame_bgr = synth
    win.src_canvas.set_image_bgr(synth, reset_view=True)
    win.regions[0].src_points = [[100, 80], [220, 80], [220, 180], [100, 180]]
    win.regions[0].export_mode = "custom"
    win.regions[0].export_rect = [-0.5, -0.5, 1.5, 1.5]
    win._load_active_region_into_ui()
    win._refresh_region_tree()
    win._refresh_summary_labels()
    win._refresh_region_preview(switch_tab=False)
    pix = win.grab()
    win.close()
    if pix.isNull():
        return 1, "SELFTEST FAIL: Qt window grab returned null pixmap"

    # 2. Verify perspective rectification + FFmpeg lossless video export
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
        reg = PlaneRegionConfig(
            src_points=[[100, 80], [220, 80], [220, 180], [100, 180]],
            size_mode="pixels",
            pixel_width=120,
            pixel_height=100,
            export_mode="custom",
            export_rect=[-0.5, -0.5, 1.5, 1.5],
        )
        cfg = MultiPlaneConfig(regions=[reg], end_frame=4, export_images=True, export_video=True, video_codec="raw_avi")
        res = export_multi_plane(src, os.path.join(tmp, "out"), cfg)
        ok = res["written_frames"] == 5 and (res["out_w"], res["out_h"]) == (240, 200)
        ok = ok and bool(res["video_path"]) and os.path.getsize(res["video_path"]) > 0
        msg = f"SELFTEST {'OK' if ok else 'FAIL'}: {res['written_frames']} frames, {res['out_w']}x{res['out_h']}, Qt6 OK"
        return (0 if ok else 1), msg


def main() -> None:
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    from main_window import run

    sys.exit(run())


if __name__ == "__main__":
    main()
