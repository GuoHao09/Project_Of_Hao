# 斜槽视频透视畸变矫正工具

GoPro Linear 模式斜槽 / 多平面视频的 4 点透视矫正与 PIVlab 无损导出工具（基于 **Qt6 / PySide6** 桌面界面）。
支持：独立标定板照片/视频选点 + 正式实验视频预览导出、机位抖动矫正稳像（单次重采样无损锁定）、红青叠图机位偏移检查、静态背景扣除（选定静止帧 / 前 N 帧中值）、CLAHE 局部对比度增强、预览物理测量尺、矫正区域与导出区域分离、多平面展开拼接、同机位多视频批量队列与无头 CLI 批处理。

详细用法见 [视频畸变矫正/使用说明.md](视频畸变矫正/使用说明.md)。

## 安装与运行

需要 Python 3.9+（Windows / macOS / Linux，无需 Tkinter）。

```bash
cd 视频畸变矫正
python app.py
```

首次运行会**自动检查依赖**：若缺少 `PySide6`、`opencv-python-headless`、`numpy`、`imageio-ffmpeg`，会弹出原生提示框并在确认后用当前 Python 的 `pip` 自动安装。Windows 也可直接双击 `启动矫正工具.bat`。

推荐使用虚拟环境并手动安装：

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r 视频畸变矫正/requirements.txt
python 视频畸变矫正/app.py
```

### 命令行选项

| 选项 | 作用 |
| --- | --- |
| `--config <json> --input <v1> [v2 ...] --output <dir>` | 无界面批量命令行导出（可搭配 `--start` / `--end` / `--step` 覆盖帧范围；支持 `--bg-sub` / `--bg-frame` / `--bg-median-n` / `--bg-method` 与 `--clahe` / `--clahe-clip` / `--clahe-tile`） |
| `--check-deps` | 仅检查依赖并报告，不安装、不启动界面 |
| `--yes` / `-y` | 缺库时不询问，直接安装 |
| `--no-auto-install` | 缺库时只提示，不安装（也可设环境变量 `RECTIFIER_NO_AUTO_INSTALL=1`） |
| `--selftest` | 无界面自检（测试 Qt6 窗口渲染 + 双素材 + 批量队列 + 稳像 + 静态背景扣除 + CLAHE + 生成小视频并完整导出一遍），CI 用 |

## 下载可执行文件 (无需安装 Python，绿色目录版)

在仓库的 **Actions → Build** 页面下载对应系统的构建产物，或在 **Releases** 下载 `ChuteRectifier-windows.zip` / `-linux.zip` / `-macos.zip`。
软件采用 **目录版 (`--onedir`) + `.zip` 便携压缩包** 分发（秒开无单文件解压延迟）：

1. 将 `.zip` 完整解压（压缩包内自带 `ChuteRectifier/` 文件夹）；
2. 打开 `ChuteRectifier` 文件夹，双击运行 `ChuteRectifier.exe`（Linux/macOS 为 `./ChuteRectifier`）；
3. **请勿单独移出主程序 `.exe`**，需与同目录下的 `_internal` 文件夹保持在一起。

## GitHub Actions 构建

工作流见 [.github/workflows/build.yml](.github/workflows/build.yml)：

- 每次 push / Pull Request：在 Windows、Linux、macOS 上安装依赖 → 依赖与语法检查 → 源码 Qt6 + 导出自检 → PyInstaller 打包 → 对打包后的程序再跑自检 → 上传构建产物 (Artifacts)。
- 推送形如 `v1.0.0` 的标签时，自动把三个平台的 zip 发布到 GitHub Release：

```bash
git tag v1.0.0
git push origin v1.0.0
```

- 也可在 Actions 页面点击 **Run workflow** 手动触发。
