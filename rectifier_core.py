"""Core perspective rectification and lossless export engine for chute PIV videos."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

import cv2
import numpy as np


INTERPOLATION_MODES = {
    "cubic": ("双三次插值 INTER_CUBIC (推荐 PIV)", cv2.INTER_CUBIC),
    "lanczos4": ("Lanczos4 插值 (纹理最锐利)", cv2.INTER_LANCZOS4),
    "linear": ("双线性插值 INTER_LINEAR (速度最快)", cv2.INTER_LINEAR),
}

IMAGE_FORMATS = {
    "tiff": ("TIFF (完全无压缩, PIVlab 首选)", ".tif"),
    "png": ("PNG (无损压缩, 体积更小)", ".png"),
}

VIDEO_CODECS = {
    "raw_avi": (
        "AVI - 完全无压缩 Rawvideo (零压缩, 体积最大)",
        ".avi",
        "rawvideo",
    ),
    "mjpeg_avi": (
        "AVI - MJPEG 极高质量 q=1 (几乎无损, MATLAB 兼容性极佳)",
        ".avi",
        "mjpeg",
    ),
    "ffv1_mkv": (
        "MKV - FFV1 数学无损 (100% 无损, 压缩率高)",
        ".mkv",
        "ffv1",
    ),
    "h264_lossless_mkv": (
        "MKV - H.264 Lossless RGB (CRF=0, 100% 无损)",
        ".mkv",
        "libx264rgb",
    ),
}


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int

    @property
    def duration_sec(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0


@dataclass
class RectificationConfig:
    # Source anchor points in order: TL, TR, BR, BL (pixel coordinates in source frame)
    src_points: list[list[float]] = field(default_factory=list)

    # Size mode: "physical" | "ratio" | "pixels"
    size_mode: str = "physical"

    # Mode "physical": real-world width & height of the 4-point rectangle
    physical_width: float = 200.0
    physical_height: float = 800.0
    physical_unit: str = "mm"  # "mm" | "cm" | "m"
    pixels_per_unit: float = 2.0

    # Mode "ratio": custom W:H ratio + target size on one axis
    ratio_w: float = 1.0
    ratio_h: float = 4.0
    ratio_ref_axis: str = "width"  # "width" | "height"
    ratio_ref_pixels: int = 800

    # Mode "pixels": direct pixel width & height of the 4-point rectangle
    pixel_width: int = 800
    pixel_height: int = 1600

    # Margins around the rectified rectangle (percentage of rect width / height)
    margin_top_pct: float = 0.0
    margin_bottom_pct: float = 0.0
    margin_left_pct: float = 0.0
    margin_right_pct: float = 0.0

    # Processing options
    interpolation: str = "cubic"
    grayscale: bool = False
    start_frame: int = 0
    end_frame: int = 0
    frame_step: int = 1

    # Export options
    export_images: bool = True
    image_format: str = "tiff"  # "tiff" | "png"
    png_compression: int = 1  # 0-9, lossless; 1 is very fast

    export_video: bool = True
    video_codec: str = "raw_avi"  # key of VIDEO_CODECS

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RectificationConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


def find_ffmpeg_executable() -> Optional[str]:
    """Locate ffmpeg executable (prefer bundled imageio_ffmpeg, fallback to PATH)."""
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg")


def probe_video(video_path: str) -> VideoInfo:
    """Read video metadata using OpenCV (Unicode path safe on modern OpenCV)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频文件: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or math.isnan(fps):
            fps = 30.0
        if width <= 0 or height <= 0:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("无法从视频中读取有效帧。")
            height, width = frame.shape[:2]
        return VideoInfo(
            path=video_path,
            width=width,
            height=height,
            fps=fps,
            frame_count=max(frame_count, 1),
        )
    finally:
        cap.release()


def read_video_frame(video_path: str, frame_index: int) -> np.ndarray:
    """Read a specific BGR frame from video_path."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频文件: {video_path}")
    try:
        frame_index = max(0, int(frame_index))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok or frame is None:
            # Fallback: seek to 0 and step if container doesn't support exact seek
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            for _ in range(frame_index + 1):
                ok, frame = cap.read()
                if not ok:
                    break
        if not ok or frame is None:
            raise RuntimeError(f"无法读取第 {frame_index} 帧。")
        return frame
    finally:
        cap.release()


def order_points_clockwise(points: Sequence[Sequence[float]]) -> list[list[float]]:
    """Sort 4 points into [Top-Left, Top-Right, Bottom-Right, Bottom-Left]."""
    if len(points) != 4:
        raise ValueError("需要恰好 4 个锚点。")
    pts = np.array(points, dtype=np.float64)
    # Sort by angle around centroid to avoid self-intersection, then rotate so TL is first
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]
    # Rotate so the point with smallest (x + y) is index 0 (top-left)
    tl_idx = int(np.argmin(ordered[:, 0] + ordered[:, 1]))
    ordered = np.roll(ordered, -tl_idx, axis=0)
    # Ensure clockwise orientation in image coordinates (x right, y down):
    # cross product of (TR - TL) x (BL - TL) should be positive
    v1 = ordered[1] - ordered[0]
    v2 = ordered[3] - ordered[0]
    if v1[0] * v2[1] - v1[1] * v2[0] < 0:
        ordered = np.array([ordered[0], ordered[3], ordered[2], ordered[1]])
    return [[float(p[0]), float(p[1])] for p in ordered]


def validate_quad(points: Sequence[Sequence[float]]) -> Tuple[bool, str]:
    """Check whether 4 points form a valid convex non-degenerate quadrilateral."""
    if len(points) != 4:
        return False, "请先选择 4 个锚点。"
    pts = np.array(points, dtype=np.float64)
    area = 0.5 * abs(
        sum(
            pts[i, 0] * pts[(i + 1) % 4, 1] - pts[(i + 1) % 4, 0] * pts[i, 1]
            for i in range(4)
        )
    )
    if area < 10.0:
        return False, "4 个锚点面积过小或共线，请重新选择。"
    # Check convexity via consistent cross-product signs
    signs = []
    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i + 1) % 4]
        p2 = pts[(i + 2) % 4]
        cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
        if abs(cross) < 1e-6:
            return False, "存在三点共线，请调整锚点位置。"
        signs.append(cross > 0)
    if not (all(signs) or not any(signs)):
        return False, "4 个锚点构成凹四边形或交叉顺序，请点击“自动排序”或重新调整。"
    return True, "OK"


def estimate_native_density(
    points: Sequence[Sequence[float]],
    physical_width: float,
    physical_height: float,
) -> float:
    """Estimate a balanced pixels_per_unit matching the source image pixel density."""
    if len(points) != 4 or physical_width <= 0 or physical_height <= 0:
        return 1.0
    pts = np.array(points, dtype=np.float64)
    top_len = np.linalg.norm(pts[1] - pts[0])
    bot_len = np.linalg.norm(pts[2] - pts[3])
    left_len = np.linalg.norm(pts[3] - pts[0])
    right_len = np.linalg.norm(pts[2] - pts[1])
    px_w = max(top_len, bot_len)
    px_h = max(left_len, right_len)
    density = max(px_w / physical_width, px_h / physical_height)
    return round(float(density), 3)


def compute_output_geometry(
    config: RectificationConfig,
    ensure_even_for_video: bool = False,
) -> dict:
    """Compute target rectangle size, margins, total output size, and homography matrix."""
    valid, msg = validate_quad(config.src_points)
    if not valid:
        raise ValueError(msg)

    if config.size_mode == "physical":
        if config.physical_width <= 0 or config.physical_height <= 0 or config.pixels_per_unit <= 0:
            raise ValueError("物理尺寸和比例尺必须大于 0。")
        rect_w = float(config.physical_width) * float(config.pixels_per_unit)
        rect_h = float(config.physical_height) * float(config.pixels_per_unit)
        unit_per_pixel = 1.0 / float(config.pixels_per_unit)
    elif config.size_mode == "ratio":
        if config.ratio_w <= 0 or config.ratio_h <= 0 or config.ratio_ref_pixels <= 0:
            raise ValueError("自定义比例与基准像素必须大于 0。")
        if config.ratio_ref_axis == "width":
            rect_w = float(config.ratio_ref_pixels)
            rect_h = rect_w * (float(config.ratio_h) / float(config.ratio_w))
        else:
            rect_h = float(config.ratio_ref_pixels)
            rect_w = rect_h * (float(config.ratio_w) / float(config.ratio_h))
        unit_per_pixel = None
    elif config.size_mode == "pixels":
        if config.pixel_width <= 0 or config.pixel_height <= 0:
            raise ValueError("目标像素宽高必须大于 0。")
        rect_w = float(config.pixel_width)
        rect_h = float(config.pixel_height)
        unit_per_pixel = None
    else:
        raise ValueError(f"未知的尺寸模式: {config.size_mode}")

    margin_l = rect_w * max(0.0, float(config.margin_left_pct)) / 100.0
    margin_r = rect_w * max(0.0, float(config.margin_right_pct)) / 100.0
    margin_t = rect_h * max(0.0, float(config.margin_top_pct)) / 100.0
    margin_b = rect_h * max(0.0, float(config.margin_bottom_pct)) / 100.0

    out_w = max(2, int(round(rect_w + margin_l + margin_r)))
    out_h = max(2, int(round(rect_h + margin_t + margin_b)))

    # Video codecs (like H.264 / MJPEG) work cleanly when dimensions are even.
    # Padding 1px on the right/bottom does NOT distort the homography ratio at all!
    if ensure_even_for_video:
        if out_w % 2 != 0:
            out_w += 1
        if out_h % 2 != 0:
            out_h += 1

    if out_w > 16384 or out_h > 16384:
        raise ValueError(f"输出尺寸过大 ({out_w}×{out_h})，请调低比例尺或目标像素。")

    src_quad = np.array(config.src_points, dtype=np.float32)
    dst_quad = np.array(
        [
            [margin_l, margin_t],
            [margin_l + rect_w, margin_t],
            [margin_l + rect_w, margin_t + rect_h],
            [margin_l, margin_t + rect_h],
        ],
        dtype=np.float32,
    )

    H = cv2.getPerspectiveTransform(src_quad, dst_quad)

    return {
        "H": H,
        "src_quad": src_quad,
        "dst_quad": dst_quad,
        "rect_w": rect_w,
        "rect_h": rect_h,
        "out_w": out_w,
        "out_h": out_h,
        "unit_per_pixel": unit_per_pixel,
        "unit": config.physical_unit if config.size_mode == "physical" else None,
    }


def rectify_frame(
    frame_bgr: np.ndarray,
    H: np.ndarray,
    out_w: int,
    out_h: int,
    interpolation: str = "cubic",
    grayscale: bool = False,
) -> np.ndarray:
    """Apply perspective rectification to a single BGR frame."""
    _, interp_flag = INTERPOLATION_MODES.get(interpolation, INTERPOLATION_MODES["cubic"])
    if grayscale:
        src = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    else:
        src = frame_bgr
    return cv2.warpPerspective(
        src,
        H,
        (out_w, out_h),
        flags=interp_flag,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def estimate_export_sizes_gb(
    out_w: int,
    out_h: int,
    num_frames: int,
    grayscale: bool,
    export_images: bool,
    image_format: str,
    export_video: bool,
    video_codec: str,
) -> dict[str, float]:
    """Roughly estimate disk space usage in GB for user awareness."""
    channels = 1 if grayscale else 3
    raw_bytes_total = float(out_w) * float(out_h) * channels * max(1, num_frames)
    raw_gb = raw_bytes_total / (1024 ** 3)

    img_gb = 0.0
    if export_images:
        if image_format == "tiff":
            img_gb = raw_gb * 1.01
        else:
            # Lossless PNG on textured debris flow typically ~55%-75% of raw
            img_gb = raw_gb * 0.65

    vid_gb = 0.0
    if export_video:
        factors = {
            "raw_avi": 1.01,
            "ffv1_mkv": 0.55,
            "h264_lossless_mkv": 0.45,
            "mjpeg_avi": 0.18,
        }
        vid_gb = raw_gb * factors.get(video_codec, 0.5)

    return {"images_gb": img_gb, "video_gb": vid_gb, "total_gb": img_gb + vid_gb}


def _save_image_unicode_safe(path: Path, img: np.ndarray, image_format: str, png_compression: int) -> None:
    """Write image safely even when path contains Chinese/Unicode characters on Windows."""
    if image_format == "png":
        ext = ".png"
        params = [cv2.IMWRITE_PNG_COMPRESSION, int(max(0, min(9, png_compression)))]
    else:
        ext = ".tif"
        # Compression=1 means uncompressed TIFF in libtiff/OpenCV
        params = [cv2.IMWRITE_TIFF_COMPRESSION, 1]
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError(f"图像编码失败: {path}")
    path.write_bytes(buf.tobytes())


def _build_ffmpeg_cmd(
    ffmpeg_exe: str,
    output_video_path: str,
    out_w: int,
    out_h: int,
    out_fps: float,
    grayscale: bool,
    video_codec: str,
) -> list[str]:
    """Construct FFmpeg command reading raw BGR24 or Gray8 frames from stdin."""
    in_pix_fmt = "gray" if grayscale else "bgr24"
    cmd = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        in_pix_fmt,
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{out_fps:.6f}",
        "-i",
        "-",
        "-an",
    ]

    if video_codec == "raw_avi":
        # Uncompressed AVI (BGR24 or Gray8)
        cmd += ["-c:v", "rawvideo", "-pix_fmt", in_pix_fmt]
    elif video_codec == "mjpeg_avi":
        # Ultra-high quality MJPEG AVI; MATLAB VideoReader supports this reliably
        out_pix = "yuvj420p" if not grayscale else "yuvj420p"
        cmd += ["-c:v", "mjpeg", "-q:v", "1", "-huffman", "optimal", "-pix_fmt", out_pix]
    elif video_codec == "ffv1_mkv":
        out_pix = "gray" if grayscale else "bgr0"
        cmd += ["-c:v", "ffv1", "-level", "3", "-slicecrc", "1", "-pix_fmt", out_pix]
    elif video_codec == "h264_lossless_mkv":
        if grayscale:
            cmd += ["-c:v", "libx264", "-crf", "0", "-preset", "fast", "-pix_fmt", "gray"]
        else:
            cmd += ["-c:v", "libx264rgb", "-crf", "0", "-preset", "fast", "-pix_fmt", "bgr24"]
    else:
        raise ValueError(f"不支持的视频编码器: {video_codec}")

    cmd.append(output_video_path)
    return cmd


def export_rectified(
    video_path: str,
    output_dir: str,
    config: RectificationConfig,
    progress_callback: Optional[Callable[[int, int, float, float], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> dict:
    """
    Stream source video frames, apply perspective rectification, and export
    lossless image sequence and/or lossless video file plus PIVlab calibration metadata.
    """
    if not config.export_images and not config.export_video:
        raise ValueError("请至少勾选一种输出方式（图片序列或视频文件）。")

    info = probe_video(video_path)
    geom = compute_output_geometry(config, ensure_even_for_video=config.export_video)
    H = geom["H"]
    out_w = geom["out_w"]
    out_h = geom["out_h"]

    start_f = max(0, min(int(config.start_frame), info.frame_count - 1))
    end_f = max(start_f, min(int(config.end_frame), info.frame_count - 1))
    step = max(1, int(config.frame_step))
    total_target_frames = (end_f - start_f) // step + 1
    out_fps = info.fps / step

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    stem = Path(video_path).stem

    img_dir: Optional[Path] = None
    if config.export_images:
        img_dir = out_root / f"{stem}_frames_{config.image_format}"
        img_dir.mkdir(parents=True, exist_ok=True)

    video_out_path: Optional[Path] = None
    ffmpeg_proc: Optional[subprocess.Popen] = None
    stderr_chunks: list[bytes] = []
    stderr_thread: Optional[threading.Thread] = None

    if config.export_video:
        ffmpeg_exe = find_ffmpeg_executable()
        if not ffmpeg_exe:
            raise RuntimeError("未找到 FFmpeg，请安装 FFmpeg 或 imageio-ffmpeg。")
        _, ext, _ = VIDEO_CODECS[config.video_codec]
        video_out_path = out_root / f"{stem}_rectified_{config.video_codec}{ext}"
        cmd = _build_ffmpeg_cmd(
            ffmpeg_exe=ffmpeg_exe,
            output_video_path=str(video_out_path),
            out_w=out_w,
            out_h=out_h,
            out_fps=out_fps,
            grayscale=config.grayscale,
            video_codec=config.video_codec,
        )
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        ffmpeg_proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=creationflags,
        )

        def _drain_stderr(pipe):
            try:
                while True:
                    chunk = pipe.read(4096)
                    if not chunk:
                        break
                    stderr_chunks.append(chunk)
            except Exception:
                pass

        stderr_thread = threading.Thread(
            target=_drain_stderr, args=(ffmpeg_proc.stderr,), daemon=True
        )
        stderr_thread.start()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        if ffmpeg_proc:
            ffmpeg_proc.kill()
        raise RuntimeError(f"无法打开视频文件: {video_path}")

    written = 0
    cancelled = False
    t0 = time.perf_counter()

    try:
        if start_f > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

        current_f = start_f
        _, img_ext = IMAGE_FORMATS[config.image_format]

        while current_f <= end_f:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break

            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if (current_f - start_f) % step == 0:
                rect = rectify_frame(
                    frame,
                    H=H,
                    out_w=out_w,
                    out_h=out_h,
                    interpolation=config.interpolation,
                    grayscale=config.grayscale,
                )

                written += 1

                if config.export_images and img_dir is not None:
                    img_path = img_dir / f"frame_{written:06d}{img_ext}"
                    _save_image_unicode_safe(
                        img_path, rect, config.image_format, config.png_compression
                    )

                if config.export_video and ffmpeg_proc is not None and ffmpeg_proc.stdin is not None:
                    try:
                        ffmpeg_proc.stdin.write(rect.tobytes())
                    except BrokenPipeError as exc:
                        raise RuntimeError("FFmpeg 写入管道中断，请检查磁盘空间或编码器设置。") from exc

                if progress_callback is not None:
                    elapsed = max(1e-6, time.perf_counter() - t0)
                    proc_fps = written / elapsed
                    remaining = max(0, total_target_frames - written)
                    eta = remaining / proc_fps if proc_fps > 0 else 0.0
                    progress_callback(written, total_target_frames, proc_fps, eta)

            current_f += 1
    finally:
        cap.release()
        if ffmpeg_proc is not None:
            if ffmpeg_proc.stdin is not None:
                try:
                    ffmpeg_proc.stdin.close()
                except Exception:
                    pass
            ret = ffmpeg_proc.wait()
            if stderr_thread is not None:
                stderr_thread.join(timeout=2.0)
            if not cancelled and ret != 0:
                err_text = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"FFmpeg 导出失败 (exit {ret}): {err_text}")

    # Write scientific calibration metadata JSON for PIVlab
    meta_path = out_root / f"{stem}_pivlab_calibration.json"
    dt_ms = 1000.0 / out_fps if out_fps > 0 else 0.0
    metadata = {
        "source_video": video_path,
        "source_resolution": [info.width, info.height],
        "source_fps": info.fps,
        "exported_frames": written,
        "frame_range": {"start": start_f, "end": end_f, "step": step},
        "output_fps": out_fps,
        "output_resolution": [out_w, out_h],
        "rect_inner_size_px": [round(geom["rect_w"], 3), round(geom["rect_h"], 3)],
        "grayscale": config.grayscale,
        "interpolation": config.interpolation,
        "src_points_tl_tr_br_bl": config.src_points,
        "dst_points_tl_tr_br_bl": geom["dst_quad"].tolist(),
        "homography_matrix": H.tolist(),
        "pivlab_hints": {
            "time_step_dt_ms": round(dt_ms, 6),
            "physical_unit": geom["unit"],
            "unit_per_pixel": geom["unit_per_pixel"],
            "pixels_per_unit": config.pixels_per_unit if config.size_mode == "physical" else None,
            "note": "在 PIVlab -> Calibration 中填入 time_step_dt_ms 及对应空间标尺即可直接换算真实流速。",
        },
        "outputs": {
            "image_sequence_dir": str(img_dir) if img_dir else None,
            "video_file": str(video_out_path) if video_out_path else None,
        },
        "cancelled": cancelled,
    }
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "cancelled": cancelled,
        "written_frames": written,
        "output_dir": str(out_root),
        "image_dir": str(img_dir) if img_dir else None,
        "video_path": str(video_out_path) if video_out_path else None,
        "metadata_path": str(meta_path),
        "elapsed_sec": time.perf_counter() - t0,
        "out_w": out_w,
        "out_h": out_h,
    }
