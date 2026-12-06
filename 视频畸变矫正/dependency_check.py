"""Startup dependency check + optional auto-install (standard library only, import BEFORE PySide6/cv2/numpy).

Usage (top of app.py):
    from dependency_check import ensure_dependencies
    ensure_dependencies()

Command line:
    python app.py --check-deps        only report what is missing, install nothing
    python app.py --no-auto-install   never offer to install (just report and exit)
    python app.py --yes               install missing packages without asking
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Optional

MIN_PYTHON = (3, 9)


@dataclass(frozen=True)
class Requirement:
    module: str  # import name
    dist: str  # preferred pip distribution name
    min_version: str  # minimum acceptable version
    purpose: str
    alt_dists: tuple[str, ...] = ()
    optional_if_ffmpeg_on_path: bool = False

    @property
    def spec(self) -> str:
        return f"{self.dist}>={self.min_version}"


REQUIREMENTS = [
    Requirement("PySide6", "PySide6", "6.5", "Qt6 图形界面"),
    Requirement(
        "cv2",
        "opencv-python-headless",
        "4.5",
        "透视变换与视频/图像读写",
        alt_dists=("opencv-python", "opencv-contrib-python", "opencv-contrib-python-headless"),
    ),
    Requirement("numpy", "numpy", "1.21", "数值计算"),
    Requirement("imageio_ffmpeg", "imageio-ffmpeg", "0.4.5", "无损视频导出 (内置 FFmpeg)", (), True),
]


def _parse_version(text: str) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in text.split("."):
        digits = ""
        for ch in piece:
            if ch.isdigit():
                digits += ch
            else:
                break
        if digits == "":
            break
        parts.append(int(digits))
    return tuple(parts)


def _installed_version(dists: tuple[str, ...]) -> Optional[str]:
    from importlib import metadata

    for dist in dists:
        try:
            return metadata.version(dist)
        except Exception:
            continue
    return None


def find_problems() -> list[Requirement]:
    """Return requirements that are missing or too old."""
    problems: list[Requirement] = []
    for req in REQUIREMENTS:
        if req.optional_if_ffmpeg_on_path and shutil.which("ffmpeg"):
            continue
        if importlib.util.find_spec(req.module) is None:
            problems.append(req)
            continue
        ver = _installed_version((req.dist, *req.alt_dists))
        if ver is not None and _parse_version(ver) < _parse_version(req.min_version):
            problems.append(req)
    return problems


def _show_gui_message(title: str, text: str, ask: bool = False) -> bool:
    """Show a native dialog without tkinter (uses PySide6 if present, else Win32 / macOS / zenity)."""
    # 1. Use Qt if PySide6 is already importable
    if importlib.util.find_spec("PySide6") is not None:
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox

            app = QApplication.instance() or QApplication(sys.argv[:1])
            if ask:
                ans = QMessageBox.question(
                    None,
                    title,
                    text,
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.Yes,
                )
                return ans == QMessageBox.StandardButton.Yes
            QMessageBox.information(None, title, text)
            return True
        except Exception:
            pass

    # 2. Native Win32 MessageBoxW via standard-library ctypes (zero extra packages)
    if sys.platform == "win32":
        try:
            import ctypes

            # MB_YESNO=0x04, MB_ICONQUESTION=0x20, MB_OK=0x00, MB_ICONINFORMATION=0x40, MB_TOPMOST=0x40000
            flags = (0x04 | 0x20 | 0x40000) if ask else (0x00 | 0x40 | 0x40000)
            ret = ctypes.windll.user32.MessageBoxW(0, text, title, flags)
            return (ret == 6) if ask else True  # IDYES == 6
        except Exception:
            return False

    # 3. macOS AppleScript fallback
    if sys.platform == "darwin" and shutil.which("osascript"):
        try:
            escaped = text.replace("\\", "\\\\").replace('"', '\\"')
            escaped_t = title.replace("\\", "\\\\").replace('"', '\\"')
            if ask:
                script = f'display dialog "{escaped}" with title "{escaped_t}" buttons {{"取消", "安装"}} default button "安装"'
                proc = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
                return proc.returncode == 0
            script = f'display dialog "{escaped}" with title "{escaped_t}" buttons {{"确定"}} default button "确定"'
            subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
            return True
        except Exception:
            return False

    # 4. Linux zenity fallback
    if shutil.which("zenity"):
        try:
            mode = "--question" if ask else "--info"
            proc = subprocess.run(["zenity", mode, "--title", title, "--text", text], capture_output=True)
            return (proc.returncode == 0) if ask else True
        except Exception:
            return False

    return False


def _ask_yes_no(title: str, text: str) -> bool:
    if sys.stdin is not None and sys.stdin.isatty():
        try:
            ans = input(f"{text}\n[Y/n] ").strip().lower()
            return ans in ("", "y", "yes", "是")
        except EOFError:
            return False
    return _show_gui_message(title, text, ask=True)


def _notify(title: str, text: str) -> None:
    print(text)
    if sys.stdin is None or not sys.stdin.isatty():
        _show_gui_message(title, text, ask=False)


def _run_pip(specs: list[str]) -> tuple[bool, str]:
    cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *specs]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    except Exception as exc:
        return False, str(exc)
    out = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0 and "No module named pip" in out:
        try:
            subprocess.run([sys.executable, "-m", "ensurepip", "--upgrade"], capture_output=True, text=True)
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            out = (proc.stdout or "") + (proc.stderr or "")
        except Exception as exc:
            return False, str(exc)
    return proc.returncode == 0, out


def ensure_dependencies(argv: Optional[list[str]] = None) -> None:
    """Verify Python version & third-party packages; offer to pip-install missing ones; exit if unresolved."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if getattr(sys, "frozen", False):
        return  # packaged executable (PyInstaller): everything is bundled, never pip-install
    check_only = "--check-deps" in argv
    no_install = "--no-auto-install" in argv or os.environ.get("RECTIFIER_NO_AUTO_INSTALL") == "1"
    assume_yes = "--yes" in argv or "-y" in argv
    for flag in ("--check-deps", "--no-auto-install", "--yes", "-y"):
        while flag in sys.argv:
            sys.argv.remove(flag)

    if sys.version_info < MIN_PYTHON:
        _notify(
            "Python 版本过低",
            f"需要 Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} 或更高版本，当前为 {sys.version.split()[0]}。\n"
            "请从 https://www.python.org/downloads/ 安装新版 Python。",
        )
        sys.exit(1)

    problems = find_problems()
    if not problems:
        if check_only:
            print("依赖检查通过：所有必需的 Python 库均已安装。")
            sys.exit(0)
        return

    lines = "\n".join(f"  • {r.spec}    ({r.purpose})" for r in problems)
    report = f"检测到缺少或版本过低的 Python 库：\n{lines}"
    specs = [r.spec for r in problems]
    quoted = " ".join(f'"{s}"' for s in specs)
    manual = f"可手动安装：\n  \"{sys.executable}\" -m pip install {quoted}"

    if check_only:
        print(report + "\n" + manual)
        sys.exit(2)
    if no_install:
        _notify("缺少依赖库", report + "\n\n" + manual)
        sys.exit(1)

    if not assume_yes:
        if not _ask_yes_no("缺少依赖库", report + "\n\n是否现在自动安装？（需要联网，使用当前 Python 的 pip）"):
            _notify("已取消", manual)
            sys.exit(1)

    print("正在安装依赖，请稍候……")
    ok, out = _run_pip(specs)
    importlib.invalidate_caches()
    remaining = find_problems() if ok else problems
    if not ok or remaining:
        tail = "\n".join(out.strip().splitlines()[-12:])
        hint = ""
        if "externally-managed-environment" in out:
            hint = (
                "\n\n当前 Python 受系统保护 (PEP 668)，请先创建虚拟环境：\n"
                "  python -m venv .venv\n"
                "  .venv\\Scripts\\activate   (Linux/macOS: source .venv/bin/activate)\n"
                "  pip install -r requirements.txt"
            )
        elif "Permission" in out or "Access is denied" in out:
            hint = "\n\n可能没有写入权限，可尝试加 --user 或使用虚拟环境。"
        _notify("自动安装失败", f"自动安装未成功：\n{tail}{hint}\n\n{manual}")
        sys.exit(1)

    print("依赖安装完成。")
    if check_only:
        sys.exit(0)
