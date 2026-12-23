"""Core perspective rectification and lossless export engine for single & multi-plane chute PIV videos."""

from __future__ import annotations

import concurrent.futures
import csv
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

import cv2
import numpy as np

# Prevent non-headless opencv-python on Linux from hijacking Qt6's platform plugin path with Qt5 plugins.
if "cv2" in os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH", ""):
    os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)


IMAGE_FILE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
VIDEO_FILE_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".mts", ".mpg", ".mpeg", ".wmv"}

FRAME_NUMBERING_MODES = {
    "sequential": "顺序编号 (frame_000001 ...)",
    "source": "原视频帧号 (frame_001250 ...)",
}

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

STITCH_DIRECTIONS = {
    "horizontal": "水平拼接 (左 → 右，如斜槽接右侧平板)",
    "vertical": "垂直拼接 (上 → 下)",
}

STITCH_ALIGNMENTS = {
    "auto_seam": "自动按坡度转折线对齐 (推荐)",
    "center": "居中对齐",
    "start": "顶对齐 / 左对齐",
    "end": "底对齐 / 右对齐",
}

BG_SUB_MODES = {
    "single_frame": "选定静止帧 (单帧)",
    "median_first_n": "视频前 N 帧中值 (第 0 帧起)",
    "median_start_n": "导出段前 N 帧中值 (起始帧起)",
}

BG_SUB_METHODS = {
    "absdiff": "绝对差 |I - B| (亮/暗目标通用，推荐)",
    "bright": "亮目标扣除 max(I - B, 0) (暗底亮颗粒)",
    "dark": "暗目标扣除 max(B - I, 0) (亮底暗颗粒)",
    "signed": "有符号差 I - B + 128 (保留明暗极性)",
}

REGION_PALETTE = [
    "#00ff88",  # Region 1: emerald green
    "#ff9800",  # Region 2: orange
    "#e040fb",  # Region 3: magenta
    "#00d4ff",  # Region 4: cyan
    "#ffee58",  # Region 5: yellow
    "#ff5252",  # Region 6: coral red
]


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
class PlaneRegionConfig:
    """Geometry and anchor points for a single planar surface (e.g. chute or deposition table)."""

    name: str = "区域1_斜槽"
    enabled: bool = True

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

    # Export region (independent of the calibration quad).
    #   "calib":  export area = calibration rectangle (+ optional non-negative margins above)
    #   "custom": export area = export_rect, a rectangle in the *rectified plane*, expressed in
    #             units of the calibration rectangle: [u0, v0, u1, v1] where the calibration
    #             rectangle is [0, 0, 1, 1]. Values <0 or >1 reach outside the calibration
    #             rectangle (e.g. the whole floor around an A4 sheet); values inside crop it.
    export_mode: str = "calib"
    export_rect: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0])

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PlaneRegionConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


@dataclass
class RectificationConfig:
    """Single-region config (kept for full backward compatibility)."""

    src_points: list[list[float]] = field(default_factory=list)
    size_mode: str = "physical"
    physical_width: float = 200.0
    physical_height: float = 800.0
    physical_unit: str = "mm"
    pixels_per_unit: float = 2.0
    ratio_w: float = 1.0
    ratio_h: float = 4.0
    ratio_ref_axis: str = "width"
    ratio_ref_pixels: int = 800
    pixel_width: int = 800
    pixel_height: int = 1600
    margin_top_pct: float = 0.0
    margin_bottom_pct: float = 0.0
    margin_left_pct: float = 0.0
    margin_right_pct: float = 0.0
    interpolation: str = "cubic"
    grayscale: bool = False
    start_frame: int = 0
    end_frame: int = 0
    frame_step: int = 1
    export_images: bool = True
    image_format: str = "tiff"
    png_compression: int = 1
    export_video: bool = True
    video_codec: str = "raw_avi"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RectificationConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def to_multi_plane(self) -> "MultiPlaneConfig":
        region = PlaneRegionConfig(
            name="区域1_斜槽",
            enabled=True,
            src_points=[[float(p[0]), float(p[1])] for p in self.src_points],
            size_mode=self.size_mode,
            physical_width=self.physical_width,
            physical_height=self.physical_height,
            physical_unit=self.physical_unit,
            pixels_per_unit=self.pixels_per_unit,
            ratio_w=self.ratio_w,
            ratio_h=self.ratio_h,
            ratio_ref_axis=self.ratio_ref_axis,
            ratio_ref_pixels=self.ratio_ref_pixels,
            pixel_width=self.pixel_width,
            pixel_height=self.pixel_height,
            margin_top_pct=self.margin_top_pct,
            margin_bottom_pct=self.margin_bottom_pct,
            margin_left_pct=self.margin_left_pct,
            margin_right_pct=self.margin_right_pct,
        )
        return MultiPlaneConfig(
            regions=[region],
            interpolation=self.interpolation,
            grayscale=self.grayscale,
            start_frame=self.start_frame,
            end_frame=self.end_frame,
            frame_step=self.frame_step,
            export_images=self.export_images,
            image_format=self.image_format,
            png_compression=self.png_compression,
            export_video=self.export_video,
            video_codec=self.video_codec,
            export_separate_regions=True,
            export_stitched=False,
        )


@dataclass
class MultiPlaneConfig:
    """Full configuration supporting 1..N planar regions + optional unfolding stitch."""

    regions: list[PlaneRegionConfig] = field(default_factory=lambda: [PlaneRegionConfig()])

    # Processing options
    interpolation: str = "cubic"
    grayscale: bool = False
    start_frame: int = 0
    end_frame: int = 0
    frame_step: int = 1

    # Export formats
    export_images: bool = True
    image_format: str = "tiff"
    png_compression: int = 1
    export_video: bool = True
    video_codec: str = "raw_avi"

    # Multi-plane modes
    export_separate_regions: bool = True
    export_stitched: bool = False
    stitch_direction: str = "horizontal"  # "horizontal" | "vertical"
    stitch_align: str = "auto_seam"  # "auto_seam" | "center" | "start" | "end"

    # Extended options
    frame_numbering: str = "sequential"  # "sequential" | "source"
    export_valid_mask: bool = True
    calibration_reference_path: str = ""
    calibration_reference_frame: int = 0

    # Camera shake stabilization options
    stabilize_enabled: bool = False
    stabilize_motion: str = "rigid"  # "rigid" | "translation" | "homography"
    stabilize_ref_mode: str = "calib_or_start"  # "calib_or_start" | "start_frame" | "first_frame"
    stabilize_roi_mode: str = "auto_outside"  # "auto_outside" | "custom_rois"
    stabilize_rois: list[list[float]] = field(default_factory=list)
    stabilize_max_shift_px: float = 120.0

    # Export preprocessing / enhancement options (applied after rectification: BG sub -> CLAHE)
    bg_sub_enabled: bool = False
    bg_sub_mode: str = "median_first_n"  # "single_frame" | "median_first_n" | "median_start_n"
    bg_sub_frame: int = 0
    bg_sub_median_n: int = 30
    bg_sub_method: str = "absdiff"  # "absdiff" | "bright" | "dark" | "signed"
    clahe_enabled: bool = False
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: int = 8

    def to_dict(self) -> dict:
        d = asdict(self)
        d["config_version"] = 2
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "MultiPlaneConfig":
        # Backward compatible with v1 single-region JSON files
        if "regions" not in data:
            return RectificationConfig.from_dict(data).to_multi_plane()
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields and k != "regions"}
        raw_regions = data.get("regions") or []
        regions = [PlaneRegionConfig.from_dict(r) for r in raw_regions]
        if not regions:
            regions = [PlaneRegionConfig()]
        return cls(regions=regions, **filtered)


def sanitize_filename(name: str, fallback: str = "region") -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name.strip())
    return cleaned or fallback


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


def read_image_unicode_safe(path: str) -> np.ndarray:
    """Read a BGR image safely even when path contains Chinese/Unicode characters on Windows."""
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError as exc:
        raise RuntimeError(f"无法读取图像文件: {path} ({exc})") from exc
    if buf.size == 0:
        raise RuntimeError(f"图像文件为空或无法读取: {path}")
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"无法解码图像文件: {path}")
    return img


class VideoReader:
    """Persistent VideoCapture wrapper with sequential fast-path and bounded seek fallback."""

    def __init__(self, video_path: str):
        self.path = video_path
        self.info = probe_video(video_path)
        self._cap = cv2.VideoCapture(video_path)
        if not self._cap.isOpened():
            raise RuntimeError(f"无法打开视频文件: {video_path}")
        self._last_idx: Optional[int] = None

    def read(self, frame_index: int) -> np.ndarray:
        if self._cap is None or not self._cap.isOpened():
            raise RuntimeError(f"视频读取器已关闭: {self.path}")
        idx = max(0, min(int(frame_index), self.info.frame_count - 1))
        if self._last_idx is not None and idx == self._last_idx + 1:
            ok, frame = self._cap.read()
            if ok and frame is not None:
                self._last_idx = idx
                return frame
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self._cap.read()
        if ok and frame is not None:
            self._last_idx = idx
            return frame
        if idx <= 300:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            for _ in range(idx + 1):
                ok, frame = self._cap.read()
                if not ok:
                    break
            if ok and frame is not None:
                self._last_idx = idx
                return frame
        self._last_idx = None
        raise RuntimeError(f"无法跳转到第 {idx} 帧")

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self._last_idx = None

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, *_args) -> None:
        self.close()


def read_video_frame(video_path: str, frame_index: int) -> np.ndarray:
    """Read a specific BGR frame from video_path."""
    with VideoReader(video_path) as reader:
        return reader.read(frame_index)


def make_red_cyan_overlay(ref_bgr: np.ndarray, cur_bgr: np.ndarray) -> np.ndarray:
    """Build a red/cyan difference overlay: static pixels appear gray, shifted edges appear red/cyan."""
    if ref_bgr.shape[:2] != cur_bgr.shape[:2]:
        raise ValueError("标定参考与实验视频分辨率不一致，无法叠图对比。")
    ref_g = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY) if ref_bgr.ndim == 3 else ref_bgr
    cur_g = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY) if cur_bgr.ndim == 3 else cur_bgr
    return np.stack([cur_g, cur_g, ref_g], axis=2)


def estimate_frame_shift_px(ref_bgr: np.ndarray, cur_bgr: np.ndarray) -> Optional[tuple[float, float]]:
    """Estimate global translation shift (dx, dy) in pixels from ref_bgr to cur_bgr via phase correlation."""
    try:
        if ref_bgr.shape[:2] != cur_bgr.shape[:2]:
            return None
        h, w = ref_bgr.shape[:2]
        if h < 16 or w < 16:
            return None
        ref_g = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY) if ref_bgr.ndim == 3 else ref_bgr
        cur_g = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY) if cur_bgr.ndim == 3 else cur_bgr
        max_side = max(h, w)
        scale = min(1.0, 640.0 / float(max_side))
        if scale < 1.0:
            nw = max(16, int(round(w * scale)))
            nh = max(16, int(round(h * scale)))
            ref_s = cv2.resize(ref_g, (nw, nh), interpolation=cv2.INTER_AREA)
            cur_s = cv2.resize(cur_g, (nw, nh), interpolation=cv2.INTER_AREA)
            eff_scale = nw / float(w)
        else:
            ref_s = ref_g
            cur_s = cur_g
            eff_scale = 1.0
        win = cv2.createHanningWindow((ref_s.shape[1], ref_s.shape[0]), cv2.CV_32F)
        (dx, dy), _ = cv2.phaseCorrelate(ref_s.astype(np.float32) * win, cur_s.astype(np.float32) * win)
        return round(float(dx) / eff_scale, 2), round(float(dy) / eff_scale, 2)
    except Exception:
        return None


def rotate_quad_clockwise(points: Sequence[Sequence[float]]) -> list[list[float]]:
    """Rotate 4 points [TL, TR, BR, BL] -> [BL, TL, TR, BR] so rectified output rotates 90° clockwise."""
    if len(points) != 4:
        raise ValueError("需要恰好 4 个锚点。")
    return [
        [float(points[3][0]), float(points[3][1])],
        [float(points[0][0]), float(points[0][1])],
        [float(points[1][0]), float(points[1][1])],
        [float(points[2][0]), float(points[2][1])],
    ]


def order_points_clockwise(points: Sequence[Sequence[float]]) -> list[list[float]]:
    """Sort 4 points into [Top-Left, Top-Right, Bottom-Right, Bottom-Left]."""
    if len(points) != 4:
        raise ValueError("需要恰好 4 个锚点。")
    pts = np.array(points, dtype=np.float64)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]
    tl_idx = int(np.argmin(ordered[:, 0] + ordered[:, 1]))
    ordered = np.roll(ordered, -tl_idx, axis=0)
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
        return False, "4 个锚点构成凹四边形或交叉顺序，请点击“自动顺时针排序”或重新调整。"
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


def resolve_export_rect_uv(config: RectificationConfig | PlaneRegionConfig) -> list[float]:
    """Return the export rectangle [u0, v0, u1, v1] in calibration-rectangle units (calib rect = 0..1)."""
    if getattr(config, "export_mode", "calib") == "custom":
        rect = getattr(config, "export_rect", None) or [0.0, 0.0, 1.0, 1.0]
        if len(rect) != 4:
            raise ValueError("导出区域参数无效。")
        u0, v0, u1, v1 = (float(x) for x in rect)
        if not all(math.isfinite(x) for x in (u0, v0, u1, v1)):
            raise ValueError("导出区域参数无效。")
        if u1 - u0 <= 1e-6 or v1 - v0 <= 1e-6:
            raise ValueError("导出区域的宽、高必须大于 0（请检查 左<右、上<下）。")
        return [u0, v0, u1, v1]
    return [
        -max(0.0, float(config.margin_left_pct)) / 100.0,
        -max(0.0, float(config.margin_top_pct)) / 100.0,
        1.0 + max(0.0, float(config.margin_right_pct)) / 100.0,
        1.0 + max(0.0, float(config.margin_bottom_pct)) / 100.0,
    ]


def _resolve_rect_size(config: RectificationConfig | PlaneRegionConfig) -> Tuple[float, float, Optional[float]]:
    """Pixel size (w, h) of the calibration rectangle in the rectified image, plus unit-per-pixel."""
    if config.size_mode == "physical":
        if config.physical_width <= 0 or config.physical_height <= 0 or config.pixels_per_unit <= 0:
            raise ValueError("物理尺寸和比例尺必须大于 0。")
        rect_w = float(config.physical_width) * float(config.pixels_per_unit)
        rect_h = float(config.physical_height) * float(config.pixels_per_unit)
        return rect_w, rect_h, 1.0 / float(config.pixels_per_unit)
    if config.size_mode == "ratio":
        if config.ratio_w <= 0 or config.ratio_h <= 0 or config.ratio_ref_pixels <= 0:
            raise ValueError("自定义比例与基准像素必须大于 0。")
        if config.ratio_ref_axis == "width":
            rect_w = float(config.ratio_ref_pixels)
            rect_h = rect_w * (float(config.ratio_h) / float(config.ratio_w))
        else:
            rect_h = float(config.ratio_ref_pixels)
            rect_w = rect_h * (float(config.ratio_w) / float(config.ratio_h))
        return rect_w, rect_h, None
    if config.size_mode == "pixels":
        if config.pixel_width <= 0 or config.pixel_height <= 0:
            raise ValueError("目标像素宽高必须大于 0。")
        return float(config.pixel_width), float(config.pixel_height), None
    raise ValueError(f"未知的尺寸模式: {config.size_mode}")


def _project_with_validity(
    Hm: np.ndarray, pts: np.ndarray, ref_pt: Sequence[float]
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply homography to Nx2 points; flag points on the far side of the vanishing line."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    ones = np.ones((pts.shape[0], 1))
    hom = np.hstack([pts, ones]) @ Hm.T
    w = hom[:, 2]
    w_ref = float(Hm[2, 0] * ref_pt[0] + Hm[2, 1] * ref_pt[1] + Hm[2, 2])
    valid = (w * w_ref > 1e-12) & (np.abs(w) > 1e-9)
    safe_w = np.where(valid, w, 1.0)
    xy = hom[:, :2] / safe_w[:, None]
    return xy, valid


def _calib_homographies(src_points: Sequence[Sequence[float]]) -> Tuple[np.ndarray, np.ndarray]:
    """Return (src->uv, uv->src) homographies where the calibration quad maps to the unit square."""
    quad = np.array(src_points, dtype=np.float32)
    unit_sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    g_uv2src = cv2.getPerspectiveTransform(unit_sq, quad)
    g_src2uv = cv2.getPerspectiveTransform(quad, unit_sq)
    return g_src2uv.astype(np.float64), g_uv2src.astype(np.float64)


def source_to_uv(
    src_points: Sequence[Sequence[float]], x: float, y: float
) -> Optional[Tuple[float, float]]:
    """Map a source-image pixel to calibration-rectangle units (None if beyond the vanishing line)."""
    g_src2uv, _ = _calib_homographies(src_points)
    centroid = np.mean(np.array(src_points, dtype=np.float64), axis=0)
    xy, ok = _project_with_validity(g_src2uv, np.array([[x, y]]), centroid)
    if not ok[0]:
        return None
    return float(xy[0, 0]), float(xy[0, 1])


def export_rect_corners_in_source(
    src_points: Sequence[Sequence[float]], rect_uv: Sequence[float]
) -> Optional[list[list[float]]]:
    """Corners (TL, TR, BR, BL) of the export rectangle expressed in source-image pixels."""
    if len(src_points) != 4:
        return None
    ok_quad, _ = validate_quad(src_points)
    if not ok_quad:
        return None
    _, g_uv2src = _calib_homographies(src_points)
    u0, v0, u1, v1 = (float(x) for x in rect_uv)
    uv = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], dtype=np.float64)
    xy, ok = _project_with_validity(g_uv2src, uv, [0.5, 0.5])
    if not bool(np.all(ok)):
        return None
    return [[float(p[0]), float(p[1])] for p in xy]


def compute_cover_rect_uv(
    config: RectificationConfig | PlaneRegionConfig,
    frame_w: int,
    frame_h: int,
    max_side_px: int = 12000,
) -> list[float]:
    """Smallest export rectangle (calib units) that contains the whole visible frame on the plane."""
    ok_quad, msg = validate_quad(config.src_points)
    if not ok_quad:
        raise ValueError(msg)
    rect_w, rect_h, _ = _resolve_rect_size(config)
    g_src2uv, _ = _calib_homographies(config.src_points)
    centroid = np.mean(np.array(config.src_points, dtype=np.float64), axis=0)

    xs = np.linspace(0.0, float(frame_w - 1), 49)
    ys = np.linspace(0.0, float(frame_h - 1), 49)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    uv, ok = _project_with_validity(g_src2uv, pts, centroid)
    ok &= (np.abs(uv[:, 0]) <= 80.0) & (np.abs(uv[:, 1]) <= 80.0)
    if not bool(np.any(ok)):
        raise ValueError("无法把整个画面映射到矫正平面，请检查锚点。")
    uv = uv[ok]
    u_lo, u_hi = float(uv[:, 0].min()), float(uv[:, 0].max())
    v_lo, v_hi = float(uv[:, 1].min()), float(uv[:, 1].max())
    # Never smaller than the calibration rectangle itself.
    u_lo, v_lo = min(u_lo, 0.0), min(v_lo, 0.0)
    u_hi, v_hi = max(u_hi, 1.0), max(v_hi, 1.0)

    span_u = max(1.0, max_side_px / rect_w)
    span_v = max(1.0, max_side_px / rect_h)
    u_lo, u_hi = max(u_lo, 0.5 - span_u / 2.0), min(u_hi, 0.5 + span_u / 2.0)
    v_lo, v_hi = max(v_lo, 0.5 - span_v / 2.0), min(v_hi, 0.5 + span_v / 2.0)
    return [round(u_lo, 4), round(v_lo, 4), round(u_hi, 4), round(v_hi, 4)]


def compute_output_geometry(
    config: RectificationConfig | PlaneRegionConfig,
    ensure_even_for_video: bool = False,
) -> dict:
    """Compute target rectangle size, margins, total output size, and homography matrix."""
    valid, msg = validate_quad(config.src_points)
    if not valid:
        raise ValueError(msg)

    rect_w, rect_h, unit_per_pixel = _resolve_rect_size(config)

    # Export rectangle in calibration-rectangle units (calib rect = 0..1); may extend beyond or crop it.
    u0, v0, u1, v1 = resolve_export_rect_uv(config)
    margin_l = -u0 * rect_w
    margin_t = -v0 * rect_h
    total_w = (u1 - u0) * rect_w
    total_h = (v1 - v0) * rect_h
    if total_w > 40000 or total_h > 40000:
        raise ValueError(f"输出尺寸过大 ({int(total_w)}×{int(total_h)})，请缩小导出区域或调低像素密度。")

    out_w = max(2, int(round(total_w)))
    out_h = max(2, int(round(total_h)))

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
        "export_rect_uv": [u0, v0, u1, v1],
        "out_w": out_w,
        "out_h": out_h,
        "unit_per_pixel": unit_per_pixel,
        "unit": config.physical_unit if config.size_mode == "physical" else None,
        "pixels_per_unit": config.pixels_per_unit if config.size_mode == "physical" else None,
    }


def compute_stitched_layout(
    regions: Sequence[PlaneRegionConfig],
    direction: str = "horizontal",
    align: str = "auto_seam",
    ensure_even_for_video: bool = False,
) -> dict:
    """
    Compute seamless unfolding layout for >=2 enabled planar regions.

    In 'auto_seam' mode, projects adjacent regions' shared hinge/crease boundary
    points via homography so narrower/wider planes align at exact physical position.
    """
    enabled = [r for r in regions if r.enabled]
    if len(enabled) < 2:
        raise ValueError("展开拼接模式至少需要 2 个已启用且完成标定的区域。")

    geoms = []
    for r in enabled:
        try:
            g = compute_output_geometry(r, ensure_even_for_video=False)
        except Exception as exc:
            raise ValueError(f"[{r.name}] {exc}") from exc
        g["name"] = r.name
        g["region"] = r
        geoms.append(g)

    n = len(geoms)
    warnings: list[str] = []

    # Check physical scale consistency across planes
    scales = [(g["unit"], g["pixels_per_unit"]) for g in geoms if g["pixels_per_unit"] is not None]
    if len(scales) == n:
        units = {u for u, _ in scales}
        vals = [v for _, v in scales]
        if len(units) > 1 or (max(vals) - min(vals)) / max(1e-6, max(vals)) > 0.01:
            warnings.append("提示：各区域像素密度(px/单位)不一致，建议点击「同步像素密度」后再拼接。")

    if direction == "horizontal":
        for i, g in enumerate(geoms):
            u0, _v0, u1, _v1 = g["export_rect_uv"]
            if (i < n - 1 and u1 > 1.001) or (i > 0 and u0 < -0.001):
                warnings.append("提示：存在区域向转折线外侧延伸，拼接缝处可能出现局部重叠画面。")
                break
        x_offsets = [0]
        for i in range(1, n):
            x_offsets.append(x_offsets[-1] + geoms[i - 1]["out_w"])

        max_h = max(g["out_h"] for g in geoms)
        raw_y = [0.0] * n

        if align == "center":
            raw_y = [(max_h - g["out_h"]) / 2.0 for g in geoms]
        elif align == "start":
            raw_y = [0.0] * n
        elif align == "end":
            raw_y = [float(max_h - g["out_h"]) for g in geoms]
        elif align == "auto_seam":
            raw_y[0] = 0.0
            for i in range(1, n):
                prev_g = geoms[i - 1]
                curr_g = geoms[i]
                # Prev region's right edge (TR=1, BR=2) lies on the shared crease line
                seam_src = np.array([prev_g["src_quad"][1], prev_g["src_quad"][2]], dtype=np.float32).reshape(-1, 1, 2)
                proj_in_curr = cv2.perspectiveTransform(seam_src, curr_g["H"]).reshape(-1, 2)
                y_prev = np.array([prev_g["dst_quad"][1, 1], prev_g["dst_quad"][2, 1]], dtype=np.float64)
                y_curr = proj_in_curr[:, 1].astype(np.float64)
                delta = float(np.mean(y_prev - y_curr))
                # Sanity guard if the two regions do not actually share a nearby seam
                if not math.isfinite(delta) or abs(delta) > 2.5 * max(prev_g["out_h"], curr_g["out_h"]):
                    delta = (prev_g["out_h"] - curr_g["out_h"]) / 2.0
                    warnings.append(f"[{prev_g['name']}→{curr_g['name']}] 未检测到重合转折线，已回退为居中对齐。")
                raw_y[i] = raw_y[i - 1] + delta
        else:
            raise ValueError(f"未知对齐方式: {align}")

        min_y = min(raw_y)
        y_offsets = [int(round(y - min_y)) for y in raw_y]
        out_w = sum(g["out_w"] for g in geoms)
        out_h = max(y_offsets[i] + geoms[i]["out_h"] for i in range(n))
        seam_coords = x_offsets[1:]
    elif direction == "vertical":
        for i, g in enumerate(geoms):
            _u0, v0, _u1, v1 = g["export_rect_uv"]
            if (i < n - 1 and v1 > 1.001) or (i > 0 and v0 < -0.001):
                warnings.append("提示：存在区域向转折线外侧延伸，拼接缝处可能出现局部重叠画面。")
                break
        y_offsets = [0]
        for i in range(1, n):
            y_offsets.append(y_offsets[-1] + geoms[i - 1]["out_h"])

        max_w = max(g["out_w"] for g in geoms)
        raw_x = [0.0] * n

        if align == "center":
            raw_x = [(max_w - g["out_w"]) / 2.0 for g in geoms]
        elif align == "start":
            raw_x = [0.0] * n
        elif align == "end":
            raw_x = [float(max_w - g["out_w"]) for g in geoms]
        elif align == "auto_seam":
            raw_x[0] = 0.0
            for i in range(1, n):
                prev_g = geoms[i - 1]
                curr_g = geoms[i]
                # Prev region's bottom edge (BL=3, BR=2) lies on shared crease line
                seam_src = np.array([prev_g["src_quad"][3], prev_g["src_quad"][2]], dtype=np.float32).reshape(-1, 1, 2)
                proj_in_curr = cv2.perspectiveTransform(seam_src, curr_g["H"]).reshape(-1, 2)
                x_prev = np.array([prev_g["dst_quad"][3, 0], prev_g["dst_quad"][2, 0]], dtype=np.float64)
                x_curr = proj_in_curr[:, 0].astype(np.float64)
                delta = float(np.mean(x_prev - x_curr))
                if not math.isfinite(delta) or abs(delta) > 2.5 * max(prev_g["out_w"], curr_g["out_w"]):
                    delta = (prev_g["out_w"] - curr_g["out_w"]) / 2.0
                    warnings.append(f"[{prev_g['name']}→{curr_g['name']}] 未检测到重合转折线，已回退为居中对齐。")
                raw_x[i] = raw_x[i - 1] + delta
        else:
            raise ValueError(f"未知对齐方式: {align}")

        min_x = min(raw_x)
        x_offsets = [int(round(x - min_x)) for x in raw_x]
        out_w = max(x_offsets[i] + geoms[i]["out_w"] for i in range(n))
        out_h = sum(g["out_h"] for g in geoms)
        seam_coords = y_offsets[1:]
    else:
        raise ValueError(f"未知拼接方向: {direction}")

    if ensure_even_for_video:
        if out_w % 2 != 0:
            out_w += 1
        if out_h % 2 != 0:
            out_h += 1

    if out_w > 16384 or out_h > 16384:
        raise ValueError(f"拼接后总尺寸过大 ({out_w}×{out_h})，请适当调低像素密度。")

    placements = []
    for i, g in enumerate(geoms):
        placements.append(
            {
                "name": g["name"],
                "geom": g,
                "x": x_offsets[i],
                "y": y_offsets[i],
                "w": g["out_w"],
                "h": g["out_h"],
            }
        )

    # Check if all regions share a single unified physical scale
    unified_unit = None
    unified_upp = None
    if len(scales) == n and len({u for u, _ in scales}) == 1:
        vals = [v for _, v in scales]
        if (max(vals) - min(vals)) / max(1e-6, max(vals)) <= 0.01:
            unified_unit = scales[0][0]
            unified_upp = 1.0 / float(np.mean(vals))

    return {
        "out_w": out_w,
        "out_h": out_h,
        "direction": direction,
        "align": align,
        "placements": placements,
        "seam_coords": seam_coords,
        "warnings": warnings,
        "unified_unit": unified_unit,
        "unified_unit_per_pixel": unified_upp,
    }


@dataclass
class RectifyPlan:
    """Precomputed remap tables and valid-pixel mask for a fixed homography."""

    H: np.ndarray
    out_w: int
    out_h: int
    src_w: int
    src_h: int
    map1: Optional[np.ndarray]
    map2: Optional[np.ndarray]
    valid_mask: np.ndarray


def build_rectify_plan(
    H: np.ndarray,
    dst_quad: np.ndarray,
    src_w: int,
    src_h: int,
    out_w: int,
    out_h: int,
    max_remap_pixels: int = 25_000_000,
) -> RectifyPlan:
    """Precompute CV_16SC2 remap tables and out-of-frame valid mask for repeated frame rectification."""
    if out_w * out_h <= max_remap_pixels:
        H_inv = np.linalg.inv(H.astype(np.float64))
        dst_center = np.mean(np.asarray(dst_quad, dtype=np.float64), axis=0)
        w_ref = float(H_inv[2, 0] * dst_center[0] + H_inv[2, 1] * dst_center[1] + H_inv[2, 2])
        xd = np.arange(out_w, dtype=np.float64)[None, :]
        yd = np.arange(out_h, dtype=np.float64)[:, None]
        hom_w = H_inv[2, 0] * xd + H_inv[2, 1] * yd + H_inv[2, 2]
        depth_ok = (hom_w * w_ref > 1e-12) & (np.abs(hom_w) > 1e-9)
        safe_w = np.where(depth_ok, hom_w, 1.0)
        src_x = (H_inv[0, 0] * xd + H_inv[0, 1] * yd + H_inv[0, 2]) / safe_w
        src_y = (H_inv[1, 0] * xd + H_inv[1, 1] * yd + H_inv[1, 2]) / safe_w
        in_frame = depth_ok & (src_x >= 0.0) & (src_x <= src_w - 1.0) & (src_y >= 0.0) & (src_y <= src_h - 1.0)
        valid_mask = np.where(in_frame, np.uint8(255), np.uint8(0))
        # Guard against int16 overflow in CV_16SC2 for pixels projecting far outside source image
        near = depth_ok & (src_x >= -4.0) & (src_x <= src_w + 3.0) & (src_y >= -4.0) & (src_y <= src_h + 3.0)
        mx = np.where(near, src_x, -10.0).astype(np.float32)
        my = np.where(near, src_y, -10.0).astype(np.float32)
        map1, map2 = cv2.convertMaps(mx, my, cv2.CV_16SC2)
    else:
        map1 = map2 = None
        valid_mask = cv2.warpPerspective(
            np.full((src_h, src_w), 255, dtype=np.uint8),
            H,
            (out_w, out_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    return RectifyPlan(
        H=H,
        out_w=out_w,
        out_h=out_h,
        src_w=src_w,
        src_h=src_h,
        map1=map1,
        map2=map2,
        valid_mask=valid_mask,
    )


def rectify_frame_with_plan(
    frame_bgr: np.ndarray,
    plan: RectifyPlan,
    interpolation: str = "cubic",
    grayscale: bool = False,
) -> np.ndarray:
    """Apply perspective rectification using a precomputed RectifyPlan."""
    _, interp_flag = INTERPOLATION_MODES.get(interpolation, INTERPOLATION_MODES["cubic"])
    src = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if (grayscale and frame_bgr.ndim == 3) else frame_bgr
    if plan.map1 is not None and plan.map2 is not None:
        return cv2.remap(
            src,
            plan.map1,
            plan.map2,
            interpolation=interp_flag,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    return cv2.warpPerspective(
        src,
        plan.H,
        (plan.out_w, plan.out_h),
        flags=interp_flag,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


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
    src = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if (grayscale and frame_bgr.ndim == 3) else frame_bgr
    return cv2.warpPerspective(
        src,
        H,
        (out_w, out_h),
        flags=interp_flag,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


@dataclass
class StaticBackgroundModel:
    """Source-resolution static background frame aligned to the stabilization reference frame."""

    frame: np.ndarray
    M_to_ref: Optional[np.ndarray]
    mode: str
    grayscale: bool
    frame_indices: list[int]


def _compute_median_inplace_uint8(stack: np.ndarray) -> np.ndarray:
    """Compute exact uint8 pixel-wise median along axis=0 using in-place partition (no float64 blowup)."""
    n = int(stack.shape[0])
    if n <= 0:
        raise ValueError("中值计算需要至少 1 帧。")
    if n == 1:
        return stack[0].copy()
    mid = n // 2
    if n % 2 == 1:
        stack.partition(mid, axis=0)
        return stack[mid].copy()
    stack.partition((mid - 1, mid), axis=0)
    return ((stack[mid - 1].astype(np.uint16) + stack[mid].astype(np.uint16) + 1) >> 1).astype(np.uint8)


def build_static_background(
    video_path: str,
    config: MultiPlaneConfig,
    info: Optional[VideoInfo] = None,
    start_f: Optional[int] = None,
    stabilizer=None,
    stab_ref_idx: Optional[int] = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[Optional[StaticBackgroundModel], list[str]]:
    """Build source-resolution static background from a single frame or median of first N frames."""
    if info is None:
        info = probe_video(video_path)
    resolved_start = max(0, min(int(config.start_frame if start_f is None else start_f), info.frame_count - 1))
    mode = config.bg_sub_mode if config.bg_sub_mode in BG_SUB_MODES else "median_first_n"
    warnings: list[str] = []

    if mode == "single_frame":
        idx = max(0, min(int(config.bg_sub_frame), info.frame_count - 1))
        if idx != int(config.bg_sub_frame):
            warnings.append(f"静态背景指定帧号越界，已自动钳位至第 {idx} 帧。")
        if cancel_event is not None and cancel_event.is_set():
            return None, warnings
        raw_bgr = read_video_frame(video_path, idx)
        m_to_ref: Optional[np.ndarray] = None
        if stabilizer is not None:
            if stab_ref_idx is None or idx != stab_ref_idx:
                sr = stabilizer.estimate(raw_bgr, use_temporal_hint=False)
                m_to_ref = sr.M
                if sr.fallback:
                    warnings.append("静态背景静止帧的稳像特征不足，已回退对齐。")
                stabilizer.reset_temporal_hint()
        frame = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY) if config.grayscale else raw_bgr
        return (
            StaticBackgroundModel(
                frame=frame,
                M_to_ref=m_to_ref,
                mode=mode,
                grayscale=config.grayscale,
                frame_indices=[idx],
            ),
            warnings,
        )

    n_req = max(1, int(config.bg_sub_median_n))
    base_idx = 0 if mode == "median_first_n" else resolved_start
    end_bg = min(info.frame_count - 1, base_idx + n_req - 1)
    avail = end_bg - base_idx + 1
    if avail < n_req:
        warnings.append(f"视频可用帧不足 {n_req} 帧，中值背景实际使用 {avail} 帧 ({base_idx}..{end_bg})。")

    ch = 1 if config.grayscale else 3
    frame_bytes = max(1, int(info.width) * int(info.height) * ch)
    max_n = max(3, int((1024 ** 3) // frame_bytes))
    if avail > max_n:
        sample_indices = sorted({int(round(x)) for x in np.linspace(base_idx, end_bg, max_n)})
        warnings.append(
            f"中值帧数 ({avail}) 超过 1 GB 内存上限，已均匀抽样 {len(sample_indices)} 帧计算静态背景。"
        )
    else:
        sample_indices = list(range(base_idx, end_bg + 1))

    stack_shape = (
        (len(sample_indices), info.height, info.width)
        if config.grayscale
        else (len(sample_indices), info.height, info.width, 3)
    )
    stack = np.empty(stack_shape, dtype=np.uint8)
    used_indices: list[int] = []
    stab_fallbacks = 0

    if stabilizer is not None:
        stabilizer.reset_temporal_hint()

    with VideoReader(video_path) as reader:
        for k, f_idx in enumerate(sample_indices):
            if cancel_event is not None and cancel_event.is_set():
                if stabilizer is not None:
                    stabilizer.reset_temporal_hint()
                return None, warnings
            raw_bgr = reader.read(f_idx)
            if stabilizer is not None and (stab_ref_idx is None or f_idx != stab_ref_idx):
                sr = stabilizer.estimate(raw_bgr, use_temporal_hint=True)
                if sr.fallback:
                    stab_fallbacks += 1
                work_bgr = cv2.warpPerspective(
                    raw_bgr,
                    sr.M,
                    (info.width, info.height),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE,
                )
            else:
                work_bgr = raw_bgr
            if config.grayscale:
                stack[len(used_indices)] = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
            else:
                stack[len(used_indices)] = work_bgr
            used_indices.append(f_idx)

    if stabilizer is not None:
        stabilizer.reset_temporal_hint()
    if stab_fallbacks > 0:
        warnings.append(f"计算中值背景时有 {stab_fallbacks} 帧稳像回退。")
    if not used_indices:
        raise RuntimeError("无法读取用于静态背景中值计算的帧。")

    bg_img = _compute_median_inplace_uint8(stack[: len(used_indices)])
    return (
        StaticBackgroundModel(
            frame=bg_img,
            M_to_ref=None,
            mode=mode,
            grayscale=config.grayscale,
            frame_indices=used_indices,
        ),
        warnings,
    )


def subtract_static_background(img: np.ndarray, bg: np.ndarray, method: str = "absdiff") -> np.ndarray:
    """Subtract pre-rectified static background image from rectified frame."""
    if img.shape[:2] != bg.shape[:2]:
        raise ValueError(f"背景尺寸 ({bg.shape[1]}×{bg.shape[0]}) 与目标帧 ({img.shape[1]}×{img.shape[0]}) 不一致。")
    bg_use = bg
    if img.ndim == 2 and bg_use.ndim == 3:
        bg_use = cv2.cvtColor(bg_use, cv2.COLOR_BGR2GRAY)
    elif img.ndim == 3 and bg_use.ndim == 2:
        bg_use = cv2.cvtColor(bg_use, cv2.COLOR_GRAY2BGR)

    if method == "bright":
        return cv2.subtract(img, bg_use)
    if method == "dark":
        return cv2.subtract(bg_use, img)
    if method == "signed":
        return cv2.addWeighted(img, 1.0, bg_use, -1.0, 128.0)
    return cv2.absdiff(img, bg_use)


def create_clahe(clip_limit: float = 2.0, tile_grid: int = 8):
    """Create a clamped OpenCV CLAHE instance."""
    clip = max(0.1, min(float(clip_limit), 100.0))
    grid = max(2, min(int(tile_grid), 64))
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))


def apply_clahe(
    img: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: int = 8,
    clahe_obj=None,
) -> np.ndarray:
    """Apply CLAHE local contrast enhancement (directly on gray, or on Lab L-channel for BGR)."""
    clahe = clahe_obj if clahe_obj is not None else create_clahe(clip_limit, tile_grid)
    if img.ndim == 2:
        return clahe.apply(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def postprocess_rectified_frame(
    rect: np.ndarray,
    config: MultiPlaneConfig,
    bg_rect: Optional[np.ndarray] = None,
    clahe_obj=None,
    valid_mask: Optional[np.ndarray] = None,
    has_invalid_pixels: Optional[bool] = None,
) -> np.ndarray:
    """Apply static background subtraction followed by CLAHE, preserving pure-black out-of-frame borders."""
    out = rect
    did_modify = False
    if config.bg_sub_enabled and bg_rect is not None:
        out = subtract_static_background(out, bg_rect, config.bg_sub_method)
        did_modify = True
    if config.clahe_enabled:
        out = apply_clahe(out, config.clahe_clip_limit, config.clahe_tile_grid, clahe_obj=clahe_obj)
        did_modify = True
    if did_modify and valid_mask is not None:
        if has_invalid_pixels is None:
            has_invalid_pixels = bool(np.any(valid_mask == 0))
        if has_invalid_pixels:
            if out is rect:
                out = out.copy()
            out[valid_mask == 0] = 0
    return out


def compose_stitched_frame(
    rectified_list: Sequence[np.ndarray],
    layout: dict,
    grayscale: bool = False,
) -> np.ndarray:
    """Place pre-rectified region frames onto the unified unfolded canvas."""
    out_w = layout["out_w"]
    out_h = layout["out_h"]
    if grayscale:
        canvas = np.zeros((out_h, out_w), dtype=np.uint8)
    else:
        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)

    for rect_img, pl in zip(rectified_list, layout["placements"]):
        x, y, w, h = pl["x"], pl["y"], pl["w"], pl["h"]
        rh, rw = rect_img.shape[:2]
        use_w = min(w, rw)
        use_h = min(h, rh)
        canvas[y : y + use_h, x : x + use_w] = rect_img[:use_h, :use_w]
    return canvas


def build_stitched_mask(
    layout: dict,
    region_valid_masks: Optional[Sequence[np.ndarray]] = None,
) -> np.ndarray:
    """Build binary mask (255 = valid rectified area, 0 = padded/out-of-frame area) for PIVlab."""
    mask = np.zeros((layout["out_h"], layout["out_w"]), dtype=np.uint8)
    for idx, pl in enumerate(layout["placements"]):
        x, y, w, h = pl["x"], pl["y"], pl["w"], pl["h"]
        if region_valid_masks is not None and idx < len(region_valid_masks):
            vm = region_valid_masks[idx]
            uh = min(h, vm.shape[0])
            uw = min(w, vm.shape[1])
            mask[y : y + uh, x : x + uw] = vm[:uh, :uw]
        else:
            mask[y : y + h, x : x + w] = 255
    return mask


def check_free_disk_gb(out_dir: str) -> Optional[float]:
    """Return available disk space in GB for out_dir (or its nearest existing ancestor)."""
    try:
        p = Path(out_dir).resolve()
        while not p.exists():
            parent = p.parent
            if parent == p:
                break
            p = parent
        usage = shutil.disk_usage(p)
        return float(usage.free) / (1024 ** 3)
    except Exception:
        return None


def find_existing_frame_files(out_dir: str) -> list[Path]:
    """Find existing exported frame_*.tif/png files under out_dir/*_frames_* subdirectories."""
    root = Path(out_dir)
    if not root.is_dir():
        return []
    found: list[Path] = []
    for sub in root.iterdir():
        if sub.is_dir() and "_frames_" in sub.name:
            for item in sub.iterdir():
                if item.is_file() and item.name.startswith("frame_") and item.suffix.lower() in (".tif", ".tiff", ".png"):
                    found.append(item)
    return found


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
    """Roughly estimate disk space usage in GB for one output stream."""
    channels = 1 if grayscale else 3
    raw_bytes_total = float(out_w) * float(out_h) * channels * max(1, num_frames)
    raw_gb = raw_bytes_total / (1024 ** 3)

    img_gb = 0.0
    if export_images:
        img_gb = raw_gb * (1.01 if image_format == "tiff" else 0.65)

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
        cmd += ["-c:v", "rawvideo", "-pix_fmt", in_pix_fmt]
    elif video_codec == "mjpeg_avi":
        cmd += ["-c:v", "mjpeg", "-q:v", "1", "-huffman", "optimal", "-pix_fmt", "yuvj420p"]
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


class _OutputStreamWriter:
    """Manages one image-sequence dir (async bounded writer) and/or one FFmpeg lossless video pipe."""

    def __init__(
        self,
        out_root: Path,
        prefix: str,
        out_w: int,
        out_h: int,
        out_fps: float,
        grayscale: bool,
        export_images: bool,
        image_format: str,
        png_compression: int,
        export_video: bool,
        video_codec: str,
        ffmpeg_exe: Optional[str],
    ):
        self.export_images = export_images
        self.image_format = image_format
        self.png_compression = png_compression
        self.export_video = export_video
        self.img_ext = IMAGE_FORMATS[image_format][1]
        self.img_dir: Optional[Path] = None
        self.video_path: Optional[Path] = None
        self.ffmpeg_proc: Optional[subprocess.Popen] = None
        self._stderr_chunks: list[bytes] = []
        self._stderr_thread: Optional[threading.Thread] = None
        self._img_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._img_sem: Optional[threading.Semaphore] = None
        self._err_lock = threading.Lock()
        self._write_error: Optional[BaseException] = None

        if export_images:
            self.img_dir = out_root / f"{prefix}_frames_{image_format}"
            self.img_dir.mkdir(parents=True, exist_ok=True)
            workers = min(4, os.cpu_count() or 2)
            self._img_pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
            self._img_sem = threading.Semaphore(16)

        if export_video:
            try:
                if not ffmpeg_exe:
                    raise RuntimeError("未找到 FFmpeg，请安装 FFmpeg 或 imageio-ffmpeg。")
                _, ext, _ = VIDEO_CODECS[video_codec]
                self.video_path = out_root / f"{prefix}_rectified_{video_codec}{ext}"
                cmd = _build_ffmpeg_cmd(
                    ffmpeg_exe=ffmpeg_exe,
                    output_video_path=str(self.video_path),
                    out_w=out_w,
                    out_h=out_h,
                    out_fps=out_fps,
                    grayscale=grayscale,
                    video_codec=video_codec,
                )
                creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                self.ffmpeg_proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    creationflags=creationflags,
                )
            except Exception:
                if self._img_pool is not None:
                    self._img_pool.shutdown(wait=False)
                    self._img_pool = None
                raise

            def _drain(pipe):
                try:
                    while True:
                        chunk = pipe.read(4096)
                        if not chunk:
                            break
                        self._stderr_chunks.append(chunk)
                except Exception:
                    pass

            self._stderr_thread = threading.Thread(
                target=_drain, args=(self.ffmpeg_proc.stderr,), daemon=True
            )
            self._stderr_thread.start()

    def _raise_if_write_error(self) -> None:
        with self._err_lock:
            err = self._write_error
        if err is not None:
            raise RuntimeError(f"图像异步写入失败: {err}") from err

    def _write_image_task(self, img_path: Path, img_buf: np.ndarray) -> None:
        try:
            _save_image_unicode_safe(img_path, img_buf, self.image_format, self.png_compression)
        except BaseException as exc:
            with self._err_lock:
                if self._write_error is None:
                    self._write_error = exc
        finally:
            if self._img_sem is not None:
                self._img_sem.release()

    def write_frame(self, frame_num: int, img: np.ndarray) -> None:
        self._raise_if_write_error()
        if self.export_images and self.img_dir is not None and self._img_pool is not None and self._img_sem is not None:
            img_path = self.img_dir / f"frame_{frame_num:06d}{self.img_ext}"
            self._img_sem.acquire()
            try:
                self._raise_if_write_error()
                img_copy = np.ascontiguousarray(img)
                if img_copy is img:
                    img_copy = img.copy()
                self._img_pool.submit(self._write_image_task, img_path, img_copy)
            except BaseException:
                self._img_sem.release()
                raise

        if self.export_video and self.ffmpeg_proc is not None and self.ffmpeg_proc.stdin is not None:
            try:
                self.ffmpeg_proc.stdin.write(img.tobytes())
            except BrokenPipeError as exc:
                raise RuntimeError("FFmpeg 写入管道中断，请检查磁盘空间或编码器设置。") from exc

    def close(self, cancelled: bool = False) -> None:
        if self._img_pool is not None:
            self._img_pool.shutdown(wait=True)
            self._img_pool = None
        if self.ffmpeg_proc is not None:
            if self.ffmpeg_proc.stdin is not None:
                try:
                    self.ffmpeg_proc.stdin.close()
                except Exception:
                    pass
            ret = self.ffmpeg_proc.wait()
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=2.0)
            if not cancelled and ret != 0:
                err_text = b"".join(self._stderr_chunks).decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"FFmpeg 导出失败 (exit {ret}): {err_text}")
        if not cancelled:
            self._raise_if_write_error()


def export_multi_plane(
    video_path: str,
    output_dir: str,
    config: MultiPlaneConfig,
    progress_callback: Optional[Callable[[int, int, float, float], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> dict:
    """
    Single-pass streaming export supporting 1..N planar regions:
    - Independent per-region outputs (recommended for quantitative PIVlab per plane)
    - Optional seamless unfolded stitched output (with exact seam coordinates & PIVlab mask)
    """
    if not config.export_images and not config.export_video:
        raise ValueError("请至少勾选一种输出格式（图片序列或视频文件）。")

    enabled_regions = [r for r in config.regions if r.enabled]
    if not enabled_regions:
        raise ValueError("至少需要启用 1 个区域。")

    is_multi = len(enabled_regions) >= 2
    do_separate = config.export_separate_regions or not is_multi
    do_stitched = config.export_stitched and is_multi
    if not do_separate and not do_stitched:
        raise ValueError("请至少勾选“分别导出各独立区域”或“导出展开拼接全景”。")

    info = probe_video(video_path)
    start_f = max(0, min(int(config.start_frame), info.frame_count - 1))
    end_f = max(start_f, min(int(config.end_frame), info.frame_count - 1))
    step = max(1, int(config.frame_step))
    total_target_frames = (end_f - start_f) // step + 1
    out_fps = info.fps / step

    # Precompute geometries and remap plans
    sep_geoms: list[dict] = []
    sep_plans: list[RectifyPlan] = []
    sep_prefixes: list[str] = []
    if do_separate:
        used_names: dict[str, int] = {}
        for idx, r in enumerate(enabled_regions):
            g = compute_output_geometry(r, ensure_even_for_video=config.export_video)
            g["region"] = r
            sep_geoms.append(g)
            sep_plans.append(
                build_rectify_plan(
                    g["H"], g["dst_quad"], info.width, info.height, g["out_w"], g["out_h"]
                )
            )
            if not is_multi:
                prefix = Path(video_path).stem
            else:
                safe = sanitize_filename(r.name, f"region{idx + 1}")
                count = used_names.get(safe, 0) + 1
                used_names[safe] = count
                tag = safe if count == 1 else f"{safe}_{count}"
                prefix = f"{Path(video_path).stem}_{tag}"
            sep_prefixes.append(prefix)

    stitch_layout: Optional[dict] = None
    stitch_plans: list[RectifyPlan] = []
    if do_stitched:
        stitch_layout = compute_stitched_layout(
            enabled_regions,
            direction=config.stitch_direction,
            align=config.stitch_align,
            ensure_even_for_video=config.export_video,
        )
        for pl in stitch_layout["placements"]:
            g = pl["geom"]
            stitch_plans.append(
                build_rectify_plan(
                    g["H"], g["dst_quad"], info.width, info.height, g["out_w"], g["out_h"]
                )
            )

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    stem = Path(video_path).stem
    ffmpeg_exe = find_ffmpeg_executable() if config.export_video else None

    stabilizer = None
    stab_ref_idx: Optional[int] = None
    stab_warnings: list[str] = []
    stab_trace_rows: list[tuple] = []
    if config.stabilize_enabled:
        from stabilizer import FrameStabilizer, make_identity_result

        ref_frame_bgr: Optional[np.ndarray] = None
        if (
            config.stabilize_ref_mode == "calib_or_start"
            and config.calibration_reference_path
            and Path(config.calibration_reference_path).is_file()
        ):
            cal_p = Path(config.calibration_reference_path)
            try:
                if cal_p.suffix.lower() in IMAGE_FILE_EXTS:
                    cand = read_image_unicode_safe(str(cal_p))
                else:
                    cand = read_video_frame(str(cal_p), config.calibration_reference_frame)
                if cand.shape[:2] == (info.height, info.width):
                    ref_frame_bgr = cand
                    stab_ref_idx = -1
                else:
                    stab_warnings.append("标定参考与实验视频分辨率不一致，稳像已回退使用导出起始帧作为锁定基准。")
            except Exception as exc:
                stab_warnings.append(f"读取标定参考用于稳像失败 ({exc})，已回退使用导出起始帧。")

        if ref_frame_bgr is None:
            stab_ref_idx = 0 if config.stabilize_ref_mode == "first_frame" else start_f
            ref_frame_bgr = read_video_frame(video_path, stab_ref_idx)

        stabilizer = FrameStabilizer(
            ref_frame_bgr,
            motion=config.stabilize_motion,
            roi_mode=config.stabilize_roi_mode,
            exclude_polygons=[r.src_points for r in enabled_regions],
            custom_rois=config.stabilize_rois,
            max_shift_px=config.stabilize_max_shift_px,
        )
        stab_warnings.extend(stabilizer.warnings)

    t0 = time.perf_counter()
    written = 0
    cancelled = False

    bg_model: Optional[StaticBackgroundModel] = None
    bg_warnings: list[str] = []
    sep_bg_rects: list[np.ndarray] = []
    stitch_bg_rects: list[np.ndarray] = []
    if config.bg_sub_enabled:
        bg_model, bg_warnings = build_static_background(
            video_path=video_path,
            config=config,
            info=info,
            start_f=start_f,
            stabilizer=stabilizer,
            stab_ref_idx=stab_ref_idx,
            cancel_event=cancel_event,
        )
        if bg_model is None:
            cancelled = True
        else:
            if do_separate:
                for g, plan in zip(sep_geoms, sep_plans):
                    if bg_model.M_to_ref is not None:
                        bg_r = rectify_frame(
                            bg_model.frame,
                            H=g["H"].astype(np.float64) @ bg_model.M_to_ref,
                            out_w=g["out_w"],
                            out_h=g["out_h"],
                            interpolation=config.interpolation,
                            grayscale=config.grayscale,
                        )
                    else:
                        bg_r = rectify_frame_with_plan(
                            bg_model.frame,
                            plan=plan,
                            interpolation=config.interpolation,
                            grayscale=config.grayscale,
                        )
                    sep_bg_rects.append(bg_r)
            if do_stitched and stitch_layout is not None:
                for pl, s_plan in zip(stitch_layout["placements"], stitch_plans):
                    g = pl["geom"]
                    if bg_model.M_to_ref is not None:
                        bg_r = rectify_frame(
                            bg_model.frame,
                            H=g["H"].astype(np.float64) @ bg_model.M_to_ref,
                            out_w=g["out_w"],
                            out_h=g["out_h"],
                            interpolation=config.interpolation,
                            grayscale=config.grayscale,
                        )
                    else:
                        bg_r = rectify_frame_with_plan(
                            bg_model.frame,
                            plan=s_plan,
                            interpolation=config.interpolation,
                            grayscale=config.grayscale,
                        )
                    stitch_bg_rects.append(bg_r)

    clahe_obj = create_clahe(config.clahe_clip_limit, config.clahe_tile_grid) if config.clahe_enabled else None
    need_post = bool(config.bg_sub_enabled or config.clahe_enabled)
    sep_has_invalid = [bool(np.any(p.valid_mask == 0)) for p in sep_plans]
    stitch_has_invalid = [bool(np.any(p.valid_mask == 0)) for p in stitch_plans]
    src_valid_255 = (
        np.full((info.height, info.width), 255, dtype=np.uint8)
        if (need_post and stabilizer is not None)
        else None
    )

    def _apply_post(
        rect_img: np.ndarray,
        bg_rect_img: Optional[np.ndarray],
        h_mat: np.ndarray,
        out_w: int,
        out_h: int,
        static_vm: np.ndarray,
        static_has_inv: bool,
        is_stabilized: bool,
    ) -> np.ndarray:
        if not need_post:
            return rect_img
        if is_stabilized and src_valid_255 is not None:
            vm = cv2.warpPerspective(
                src_valid_255,
                h_mat,
                (out_w, out_h),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            has_inv = None
        else:
            vm = static_vm
            has_inv = static_has_inv
        return postprocess_rectified_frame(
            rect_img,
            config,
            bg_rect=bg_rect_img,
            clahe_obj=clahe_obj,
            valid_mask=vm,
            has_invalid_pixels=has_inv,
        )

    sep_writers: list[_OutputStreamWriter] = []
    stitch_writer: Optional[_OutputStreamWriter] = None

    if not cancelled:
        try:
            if do_separate:
                for g, prefix in zip(sep_geoms, sep_prefixes):
                    writer = _OutputStreamWriter(
                        out_root=out_root,
                        prefix=prefix,
                        out_w=g["out_w"],
                        out_h=g["out_h"],
                        out_fps=out_fps,
                        grayscale=config.grayscale,
                        export_images=config.export_images,
                        image_format=config.image_format,
                        png_compression=config.png_compression,
                        export_video=config.export_video,
                        video_codec=config.video_codec,
                        ffmpeg_exe=ffmpeg_exe,
                    )
                    sep_writers.append(writer)

            if do_stitched and stitch_layout is not None:
                stitch_writer = _OutputStreamWriter(
                    out_root=out_root,
                    prefix=f"{stem}_stitched",
                    out_w=stitch_layout["out_w"],
                    out_h=stitch_layout["out_h"],
                    out_fps=out_fps,
                    grayscale=config.grayscale,
                    export_images=config.export_images,
                    image_format=config.image_format,
                    png_compression=config.png_compression,
                    export_video=config.export_video,
                    video_codec=config.video_codec,
                    ffmpeg_exe=ffmpeg_exe,
                )
        except Exception:
            for w in sep_writers:
                try:
                    w.close(cancelled=True)
                except Exception:
                    pass
            if stitch_writer is not None:
                try:
                    stitch_writer.close(cancelled=True)
                except Exception:
                    pass
            raise

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            for w in sep_writers:
                w.close(cancelled=True)
            if stitch_writer is not None:
                stitch_writer.close(cancelled=True)
            raise RuntimeError(f"无法打开视频文件: {video_path}")

        try:
            if start_f > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

            current_f = start_f
            while current_f <= end_f:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break

                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                if (current_f - start_f) % step == 0:
                    written += 1
                    out_frame_num = current_f if config.frame_numbering == "source" else written

                    stab_res = None
                    if stabilizer is not None:
                        if stab_ref_idx is not None and current_f == stab_ref_idx:
                            stab_res = make_identity_result()
                        else:
                            stab_res = stabilizer.estimate(frame, use_temporal_hint=True)
                        stab_trace_rows.append(
                            (
                                current_f,
                                round(stab_res.dx_px, 4),
                                round(stab_res.dy_px, 4),
                                round(stab_res.rot_deg, 5),
                                round(stab_res.scale, 6),
                                stab_res.inliers,
                                round(stab_res.reproj_rmse_px, 4),
                                stab_res.method,
                                int(stab_res.fallback),
                            )
                        )

                    # Rectify & write separate regions
                    sep_frames: list[np.ndarray] = []
                    if do_separate:
                        for idx, (g, plan, writer) in enumerate(zip(sep_geoms, sep_plans, sep_writers)):
                            if stab_res is not None:
                                h_t = g["H"].astype(np.float64) @ stab_res.M
                                rect = rectify_frame(
                                    frame,
                                    H=h_t,
                                    out_w=g["out_w"],
                                    out_h=g["out_h"],
                                    interpolation=config.interpolation,
                                    grayscale=config.grayscale,
                                )
                            else:
                                h_t = g["H"]
                                rect = rectify_frame_with_plan(
                                    frame,
                                    plan=plan,
                                    interpolation=config.interpolation,
                                    grayscale=config.grayscale,
                                )
                            bg_r = sep_bg_rects[idx] if idx < len(sep_bg_rects) else None
                            rect = _apply_post(
                                rect,
                                bg_r,
                                h_t,
                                g["out_w"],
                                g["out_h"],
                                plan.valid_mask,
                                sep_has_invalid[idx],
                                stab_res is not None,
                            )
                            writer.write_frame(out_frame_num, rect)
                            sep_frames.append(rect)

                    # Rectify & write stitched canvas
                    if do_stitched and stitch_layout is not None and stitch_writer is not None:
                        stitch_parts = []
                        for idx, (pl, s_plan) in enumerate(zip(stitch_layout["placements"], stitch_plans)):
                            g = pl["geom"]
                            # Reuse rectified frame if separate export covers >= stitched size (handles even-padding!)
                            if (
                                do_separate
                                and idx < len(sep_frames)
                                and sep_frames[idx].shape[1] >= g["out_w"]
                                and sep_frames[idx].shape[0] >= g["out_h"]
                            ):
                                part = sep_frames[idx][: g["out_h"], : g["out_w"]]
                            else:
                                if stab_res is not None:
                                    h_t = g["H"].astype(np.float64) @ stab_res.M
                                    part = rectify_frame(
                                        frame,
                                        H=h_t,
                                        out_w=g["out_w"],
                                        out_h=g["out_h"],
                                        interpolation=config.interpolation,
                                        grayscale=config.grayscale,
                                    )
                                else:
                                    h_t = g["H"]
                                    part = rectify_frame_with_plan(
                                        frame,
                                        plan=s_plan,
                                        interpolation=config.interpolation,
                                        grayscale=config.grayscale,
                                    )
                                bg_r = stitch_bg_rects[idx] if idx < len(stitch_bg_rects) else None
                                part = _apply_post(
                                    part,
                                    bg_r,
                                    h_t,
                                    g["out_w"],
                                    g["out_h"],
                                    s_plan.valid_mask,
                                    stitch_has_invalid[idx],
                                    stab_res is not None,
                                )
                            stitch_parts.append(part)
                        stitched_img = compose_stitched_frame(
                            stitch_parts, stitch_layout, grayscale=config.grayscale
                        )
                        stitch_writer.write_frame(out_frame_num, stitched_img)

                    if progress_callback is not None:
                        elapsed = max(1e-6, time.perf_counter() - t0)
                        proc_fps = written / elapsed
                        remaining = max(0, total_target_frames - written)
                        eta = remaining / proc_fps if proc_fps > 0 else 0.0
                        progress_callback(written, total_target_frames, proc_fps, eta)

                current_f += 1
        finally:
            cap.release()
            first_err = None
            for w in sep_writers:
                try:
                    w.close(cancelled=cancelled)
                except Exception as exc:
                    if first_err is None:
                        first_err = exc
            if stitch_writer is not None:
                try:
                    stitch_writer.close(cancelled=cancelled)
                except Exception as exc:
                    if first_err is None:
                        first_err = exc
            if first_err is not None:
                raise first_err

    # Save PIVlab calibration metadata + optional valid-pixel / stitched masks
    dt_ms = 1000.0 / out_fps if out_fps > 0 else 0.0
    region_results = []
    for g, plan, prefix, writer in zip(sep_geoms, sep_plans, sep_prefixes, sep_writers):
        r: PlaneRegionConfig = g["region"]
        reg_mask_path: Optional[Path] = None
        if config.export_valid_mask and bool(np.any(plan.valid_mask == 0)):
            reg_mask_path = out_root / f"{prefix}_pivlab_mask.png"
            _save_image_unicode_safe(reg_mask_path, plan.valid_mask, "png", png_compression=3)
        region_results.append(
            {
                "name": r.name,
                "output_resolution": [g["out_w"], g["out_h"]],
                "rect_inner_size_px": [round(g["rect_w"], 3), round(g["rect_h"], 3)],
                "export_mode": r.export_mode,
                "export_rect_uv_of_calibration_rect": g["export_rect_uv"],
                "src_points_tl_tr_br_bl": r.src_points,
                "dst_points_tl_tr_br_bl": g["dst_quad"].tolist(),
                "homography_matrix": g["H"].tolist(),
                "physical_unit": g["unit"],
                "unit_per_pixel": g["unit_per_pixel"],
                "pixels_per_unit": g["pixels_per_unit"],
                "pivlab_mask_file": str(reg_mask_path) if reg_mask_path else None,
                "image_sequence_dir": str(writer.img_dir) if writer.img_dir else None,
                "video_file": str(writer.video_path) if writer.video_path else None,
            }
        )

    stitched_result = None
    if do_stitched and stitch_layout is not None and stitch_writer is not None:
        mask_path = out_root / f"{stem}_stitched_pivlab_mask.png"
        valid_masks = [p.valid_mask for p in stitch_plans] if config.export_valid_mask else None
        mask_img = build_stitched_mask(stitch_layout, region_valid_masks=valid_masks)
        _save_image_unicode_safe(mask_path, mask_img, "png", png_compression=3)
        stitched_result = {
            "output_resolution": [stitch_layout["out_w"], stitch_layout["out_h"]],
            "direction": stitch_layout["direction"],
            "align": stitch_layout["align"],
            "seam_coords_px": stitch_layout["seam_coords"],
            "unified_unit": stitch_layout["unified_unit"],
            "unified_unit_per_pixel": stitch_layout["unified_unit_per_pixel"],
            "placements": [
                {
                    "name": pl["name"],
                    "bbox_xywh": [pl["x"], pl["y"], pl["w"], pl["h"]],
                    "physical_unit": pl["geom"]["unit"],
                    "unit_per_pixel": pl["geom"]["unit_per_pixel"],
                }
                for pl in stitch_layout["placements"]
            ],
            "pivlab_mask_file": str(mask_path),
            "image_sequence_dir": str(stitch_writer.img_dir) if stitch_writer.img_dir else None,
            "video_file": str(stitch_writer.video_path) if stitch_writer.video_path else None,
            "warnings": stitch_layout["warnings"],
        }

    stab_summary = None
    if stabilizer is not None:
        trace_path = out_root / f"{stem}_stabilization_trace.csv"
        with trace_path.open("w", newline="", encoding="utf-8") as fh:
            writer_csv = csv.writer(fh)
            writer_csv.writerow(
                ["frame_idx", "dx_px", "dy_px", "rot_deg", "scale", "inliers", "reproj_rmse_px", "method", "fallback"]
            )
            writer_csv.writerows(stab_trace_rows)
        if stab_trace_rows:
            shifts = [math.hypot(r[1], r[2]) for r in stab_trace_rows]
            rots = [abs(r[3]) for r in stab_trace_rows]
            fallbacks = sum(r[8] for r in stab_trace_rows)
            max_shift_obs = round(max(shifts), 3)
            rms_shift_obs = round(math.sqrt(sum(s * s for s in shifts) / len(shifts)), 3)
            max_rot_obs = round(max(rots), 4)
        else:
            fallbacks = 0
            max_shift_obs = rms_shift_obs = max_rot_obs = 0.0
        stab_summary = {
            "enabled": True,
            "motion": config.stabilize_motion,
            "ref_mode": config.stabilize_ref_mode,
            "roi_mode": config.stabilize_roi_mode,
            "trace_csv": str(trace_path),
            "max_shift_px": max_shift_obs,
            "rms_shift_px": rms_shift_obs,
            "max_rot_deg": max_rot_obs,
            "fallback_frames": fallbacks,
            "warnings": stab_warnings,
        }

    preprocess_summary = None
    if need_post:
        preprocess_summary = {
            "static_background_subtraction": {
                "enabled": bool(config.bg_sub_enabled),
                "mode": config.bg_sub_mode,
                "method": config.bg_sub_method,
                "requested_frame": int(config.bg_sub_frame),
                "requested_median_n": int(config.bg_sub_median_n),
                "used_frames_count": len(bg_model.frame_indices) if bg_model is not None else 0,
                "used_frame_range": (
                    [bg_model.frame_indices[0], bg_model.frame_indices[-1]]
                    if (bg_model is not None and bg_model.frame_indices)
                    else None
                ),
                "warnings": bg_warnings,
            },
            "clahe": {
                "enabled": bool(config.clahe_enabled),
                "clip_limit": round(max(0.1, min(float(config.clahe_clip_limit), 100.0)), 3),
                "tile_grid_size": [
                    max(2, min(int(config.clahe_tile_grid), 64)),
                    max(2, min(int(config.clahe_tile_grid), 64)),
                ],
            },
        }

    meta_path = out_root / f"{stem}_pivlab_calibration.json"
    calib_ref_info = None
    if config.calibration_reference_path:
        calib_ref_info = {
            "path": config.calibration_reference_path,
            "frame": int(config.calibration_reference_frame),
        }
    metadata = {
        "source_video": video_path,
        "calibration_reference": calib_ref_info,
        "source_resolution": [info.width, info.height],
        "source_fps": info.fps,
        "exported_frames": written,
        "frame_range": {"start": start_f, "end": end_f, "step": step},
        "frame_numbering": config.frame_numbering,
        "output_fps": out_fps,
        "grayscale": config.grayscale,
        "interpolation": config.interpolation,
        "stabilization": stab_summary,
        "preprocessing": preprocess_summary,
        "pivlab_hints": {
            "time_step_dt_ms": round(dt_ms, 6),
            "note": (
                "多平面场景建议优先对各独立区域分别在 PIVlab 中标定计算；"
                "若使用展开拼接图，可在 PIVlab 中将转折线附近约 1 个查询窗口区域及黑边设为 Mask。"
            ),
        },
        "regions": region_results,
        "stitched": stitched_result,
        "cancelled": cancelled,
    }
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    # Keep top-level keys compatible with v1 single-region callers
    first_reg = region_results[0] if region_results else None
    return {
        "cancelled": cancelled,
        "written_frames": written,
        "output_dir": str(out_root),
        "metadata_path": str(meta_path),
        "elapsed_sec": time.perf_counter() - t0,
        "regions": region_results,
        "stitched": stitched_result,
        "stabilization": stab_summary,
        "preprocessing": preprocess_summary,
        # Backward-compat convenience fields
        "image_dir": first_reg["image_sequence_dir"] if first_reg else (stitched_result["image_sequence_dir"] if stitched_result else None),
        "video_path": first_reg["video_file"] if first_reg else (stitched_result["video_file"] if stitched_result else None),
        "out_w": first_reg["output_resolution"][0] if first_reg else (stitched_result["output_resolution"][0] if stitched_result else 0),
        "out_h": first_reg["output_resolution"][1] if first_reg else (stitched_result["output_resolution"][1] if stitched_result else 0),
    }


def export_rectified(
    video_path: str,
    output_dir: str,
    config: RectificationConfig,
    progress_callback: Optional[Callable[[int, int, float, float], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> dict:
    """Backward-compatible wrapper for single-region RectificationConfig."""
    return export_multi_plane(
        video_path=video_path,
        output_dir=output_dir,
        config=config.to_multi_plane(),
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )
