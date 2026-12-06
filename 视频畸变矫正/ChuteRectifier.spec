# -*- mode: python ; coding: utf-8 -*-
"""Slim PyInstaller spec for ChuteRectifier (Windows / Linux / macOS).

Default builds a portable directory bundle (--onedir) bundling imageio-ffmpeg
for instant startup when distributed as a .zip archive.
Set RECTIFIER_LITE=1 to omit bundled FFmpeg (~85 MB raw) for a minimal build
that uses ffmpeg from system PATH.
"""

import os
import sys
from PyInstaller.utils.hooks import collect_all

lite_mode = os.environ.get("RECTIFIER_LITE", "0") == "1"

binaries = []
datas = []
hiddenimports = [
    "dependency_check",
    "rectifier_core",
    "stabilizer",
    "main_window",
    "qt_viewport",
    "batch_dialog",
]

if not lite_mode:
    ff_datas, ff_binaries, ff_hidden = collect_all("imageio_ffmpeg")
    datas += ff_datas
    binaries += ff_binaries
    hiddenimports += ff_hidden

excludes = [
    "tkinter",
    "PIL",
    "matplotlib",
    "scipy",
    "pandas",
    "unittest",
    "pydoc",
    "doctest",
    "sqlite3",
    "xmlrpc",
    "ftplib",
    "imaplib",
    "poplib",
    "smtplib",
    "turtle",
    "lib2to3",
    # Unused PySide6 modules
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQuick3D",
    "PySide6.QtQml",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DExtras",
    "PySide6.Qt3DAnimation",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtDesigner",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtSvg",
    "PySide6.QtSvgWidgets",
    "PySide6.QtPrintSupport",
    "PySide6.QtXml",
    "PySide6.QtCharts",
    "PySide6.QtGraphs",
    "PySide6.QtBluetooth",
    "PySide6.QtSensors",
    "PySide6.QtPositioning",
    "PySide6.QtLocation",
    "PySide6.QtWebSockets",
    "PySide6.QtWebChannel",
    "PySide6.QtHttpServer",
    "PySide6.QtConcurrent",
    "PySide6.QtStateMachine",
    "PySide6.QtHelp",
    "PySide6.QtNfc",
    "PySide6.QtSerialPort",
    "PySide6.QtSerialBus",
    "PySide6.QtDataVisualization",
    "PySide6.QtRemoteObjects",
    "PySide6.QtScxml",
    "PySide6.QtTextToSpeech",
    "PySide6.QtSpatialAudio",
    "PySide6.QtVirtualKeyboard",
]

if sys.platform == "win32":
    excludes += [
        "PySide6.QtNetwork",
        "PySide6.QtOpenGL",
        "PySide6.QtOpenGLWidgets",
        "PySide6.QtDBus",
    ]
if lite_mode:
    excludes += ["imageio_ffmpeg"]

a = Analysis(
    ["app.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=1,
)

# Unused Qt6 plugin directories (keep platforms, styles, xcbglintegrations, platformthemes, platforminputcontexts, wayland-*)
DROP_QT_PLUGIN_DIRS = (
    "/plugins/imageformats/",
    "/plugins/iconengines/",
    "/plugins/tls/",
    "/plugins/networkinformation/",
    "/plugins/sqldrivers/",
    "/plugins/multimedia/",
    "/plugins/qmltooling/",
    "/plugins/geoservices/",
    "/plugins/position/",
    "/plugins/sensors/",
    "/plugins/texttospeech/",
    "/plugins/webview/",
    "/plugins/assetimporters/",
    "/plugins/canbus/",
    "/plugins/designer/",
    "/plugins/geometryloaders/",
    "/plugins/renderers/",
    "/plugins/renderplugins/",
    "/plugins/sceneparsers/",
    "/plugins/scxmldatamodel/",
    "/plugins/vectorimageformats/",
    "/plugins/generic/",
)

# Unused Qt6 shared libraries & PySide6-bundled FFmpeg/QtMultimedia codecs
DROP_QT_LIB_FRAGMENTS = (
    "qt6pdf",
    "qt6qml",
    "qt6quick",
    "qt63d",
    "qt6multimedia",
    "qt6webengine",
    "qt6designer",
    "qt6sql",
    "qt6charts",
    "qt6graphs",
    "qt6svg",
    "qt6virtualkeyboard",
    "qt6location",
    "qt6bluetooth",
    "qt6datavisualization",
    "qt6help",
    "qt6httpserver",
    "qt6lottie",
    "qt6nfc",
    "qt6positioning",
    "qt6printsupport",
    "qt6remoteobjects",
    "qt6scxml",
    "qt6sensors",
    "qt6serialbus",
    "qt6serialport",
    "qt6spatialaudio",
    "qt6statemachine",
    "qt6test",
    "qt6texttospeech",
    "qt6webchannel",
    "qt6websockets",
    "qt6shadertools",
    "qt6labs",
    "qtpdf.framework",
    "qtqml.framework",
    "qtquick.framework",
    "qt3d.framework",
    "qtmultimedia.framework",
    "qtwebengine.framework",
    "qtdesigner.framework",
    "qtsql.framework",
    "qtcharts.framework",
    "qtgraphs.framework",
    "qtsvg.framework",
    "avcodec",
    "avformat",
    "avutil",
    "swscale",
    "swresample",
)

WIN_ONLY_DROP_NAMES = {
    "opengl32sw.dll",
    "d3dcompiler_47.dll",
    "qdirect2d.dll",
    "qminimal.dll",
    "qt6network.dll",
    "qt6opengl.dll",
    "qt6openglwidgets.dll",
    "qt6dbus.dll",
}


def _keep_binary(entry) -> bool:
    dest = entry[0].replace("\\", "/").lower()
    base = dest.rsplit("/", 1)[-1]
    if "pyside6" in dest:
        if any(p in dest for p in DROP_QT_PLUGIN_DIRS):
            return False
        if any(frag in dest for frag in DROP_QT_LIB_FRAGMENTS):
            return False
        if sys.platform == "win32" and base in WIN_ONLY_DROP_NAMES:
            return False
    return True


def _keep_data(entry) -> bool:
    dest = entry[0].replace("\\", "/").lower()
    base = dest.rsplit("/", 1)[-1]
    if "cv2/data/haarcascade_" in dest:
        return False
    if dest.endswith((".pyi", ".lib", ".h", ".cpp")):
        return False
    if "pyside6" in dest:
        if any(p in dest for p in ("/typesystems/", "/include/", "/qml/")):
            return False
        if "/translations/" in dest and base not in ("qtbase_zh_cn.qm", "qt_zh_cn.qm"):
            return False
    return True


a.binaries = [b for b in a.binaries if _keep_binary(b)]
a.datas = [d for d in a.datas if _keep_data(d)]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ChuteRectifier",
    debug=False,
    bootloader_ignore_signals=False,
    strip=sys.platform.startswith("linux"),
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=sys.platform.startswith("linux"),
    upx=False,
    upx_exclude=[],
    name="ChuteRectifier",
)
