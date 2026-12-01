# Desktop Pet v0.1 使用文档

## 安装

需要 Windows x64 和 Python 3.11。默认 CUDA 路径使用 CUDA 12.8 版 PyTorch，需要兼容的 NVIDIA 驱动。首次安装依赖和模型权重需要联网。

如果手上是仓库，在仓库根目录同步已锁定的依赖并打开 Python 控制台。

```powershell
uv sync --locked
uv run --no-sync python
```

如果手上只有 wheel，在目录中创建虚拟环境并安装。下面的 PyTorch 命令用于 NVIDIA CUDA，随后安装项目 wheel 及其余依赖。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0+cu128 torchvision==0.25.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install .\desktop_pet-0.1.0-py3-none-any.whl
.\.venv\Scripts\python.exe
```

## 用 .env 配置

在启动 CLI 或 Python 控制台的工作目录放置 `.env`。从仓库运行时，可在根目录用 `Copy-Item .env.example .env` 创建配置文件。修改后，新创建的 `VisionSettings()`、`WatchSettings()` 和后续启动的 CLI 会读取新值。显式 Python 参数或 CLI 选项优先，其次是系统环境变量、`.env`、代码默认值。

| 配置项 | 默认值 | 用途 |
| --- | --- | --- |
| `DESKTOP_PET_MODEL_HOME` | `%LOCALAPPDATA%\DesktopPet\models` | 模型缓存目录 |
| `DESKTOP_PET_DEVICE` | `cuda` | `cuda` 或 `cpu` |
| `DESKTOP_PET_DTYPE` | `bf16` | CUDA 推理精度，`bf16` 或 `fp16` |
| `DESKTOP_PET_FOCUS` | `screen` | `screen` 描述界面，`image` 描述画面中的主要图片 |
| `DESKTOP_PET_LONG_EDGE_PX` | `512` | 送入模型的图像长边像素数 |
| `DESKTOP_PET_MAX_NEW_TOKENS` | `40` | 生成 token 上限 |
| `DESKTOP_PET_MAX_INFERENCES_FPS` | `2.0` | 视觉推理频率上限，可设为 0.1 到 60 |
| `DESKTOP_PET_CHANGE_THRESHOLD` | `1.0` | 缩略图差分阈值 |
| `DESKTOP_PET_MAX_FRAME_AGE_S` | `2.0` | 结果可发布前允许的最大帧年龄，单位为秒 |
| `DESKTOP_PET_DETECT_CHANGES` | `true` | 是否跳过变化不足的画面，接受 `true` 或 `false` |
| `DESKTOP_PET_OCR_ENABLED` | `false` | 是否启用独立的 CPU 文字识别 |
| `DESKTOP_PET_OCR_MAX_FPS` | `0.5` | OCR 扫描频率上限，每秒扫描次数 |
| `DESKTOP_PET_OCR_MAX_FRAME_AGE_S` | `10.0` | OCR 结果可发布前允许的最大帧年龄，单位为秒 |

例如，调试时可用以下设置增加输入分辨率并放宽帧有效期。

```dotenv
DESKTOP_PET_LONG_EDGE_PX=768
DESKTOP_PET_MAX_FRAME_AGE_S=30
```

使用 `WindowObserver(model=model)` 时，观察器会自动构造 `WatchSettings()`。调用 `read(timeout_s=30)` 可等待最多 30 秒，等待时长与帧有效期分别设置。

图片优先模式用 `DESKTOP_PET_FOCUS=image` 或 CLI 参数 `--focus image` 开启。当前画面在内存中传给模型，不经过 JPEG 压缩。模型仍按配置调整输入尺寸和分块。图片只占原始截图的一小块时，可以用 `model.infer(screenshot.crop((left, top, right, bottom)))` 直接识别原截图中的图片区域。裁剪保留该区域的原始像素，模型会按照 `DESKTOP_PET_LONG_EDGE_PX` 处理裁剪后的图片。

## 在 Python 控制台观察现有窗口

首次运行调用一次 `install_model()`。模型权重默认保存在 `%LOCALAPPDATA%\DesktopPet\models`，可通过 `DESKTOP_PET_MODEL_HOME` 设置其他目录。后续可以直接调用 `installed_model()` 检查本地记录，或者构建 `VisionModel` 从本地加载。

```python
from desktop_pet import (
    VisionModel, VisionSettings, WindowObserver, get_window, install_model, list_windows, WatchSettings
)

install_model()
for window in list_windows():
    print(hex(window.hwnd), window.pid, window.title)
```

在列表里选你已经打开的应用窗口。将下面的句柄换成实际 HWND，在控制台一次输入整个 `with` 块，并以空行结束代码块。

```python
target = get_window(0x123456)
if target is None:
    raise ValueError("窗口已经关闭，请重新选择")

model = VisionModel(VisionSettings())
with WindowObserver(target, model) as observer:
    result = observer.read(timeout_s=10)
    if result is not None:
        print(result.observation.scene)
        print(result.observation.description)
        print(result.as_dict())
    else:
        print("等待期间没有新的有效期内观测")

```

也可以用 `observer = WindowObserver(target, model).start()` 在多条控制台命令间保持会话，随后调用 `observer.read(timeout_s=10)`、`observer.pause()`、`observer.resume()`，用完后调用 `observer.close()`。如果目标窗口已经关闭，读取会抛出 `WindowClosedError`。如果画面长时间没有变化，可以操作原窗口触发更新。首次推理较慢时，可以用 `WatchSettings(max_frame_age_s=10)` 放宽帧有效期。

## 观察整个主显示器

省略 `target` 或传入 `target=None` 时，会观察 Windows 主显示器上可见的完整画面。多显示器下只观察 Windows 设置为主显示器的那一块。全屏结果的 `result.window` 为 `None`。如果你通过 `get_window(hwnd)` 选择窗口，请先确认查询结果有效。

```python
from desktop_pet import VisionModel, VisionSettings, WatchSettings, WindowObserver

model = VisionModel(VisionSettings())
with WindowObserver(model=model, settings=WatchSettings(max_frame_age_s=30)) as observer:
    result = observer.read(timeout_s=30)
    if result is not None:
        print(result.as_dict())
```

CLI 中运行 `python -m desktop_pet vision watch`，省略 `--hwnd` 即可观察主显示器。

## 异步 OCR

启用 OCR 后，观察器把选中的同一帧分别送到视觉线程和 OCR 线程。两路都完成后，`read()` 返回一条包含图片描述和文字的结果。组对频率和最大帧年龄分别取视觉与 OCR 配置中较小的上限。默认最多每 2 秒启动一组推理。

OCR 使用随依赖安装的 RapidOCR 模型，支持本地中英文识别。它从原始截图取像素，长边超过 2048 px 时会缩放，以限制 CPU 和内存开销。

```python
from desktop_pet import VisionModel, VisionSettings, WatchSettings, WindowObserver

model = VisionModel(VisionSettings())
settings = WatchSettings(ocr_enabled=True, max_frame_age_s=30, ocr_max_frame_age_s=30)
with WindowObserver(model=model, settings=settings) as observer:
    result = observer.read(timeout_s=30)
    if result is not None:
        print(result.observation.description)
        print(result.ocr.text)
```

`result` 与 `result.ocr` 的 `session_id`、`frame_id` 和 `captured_at` 一致。OCR 完成但未识别到文字时，`text` 是空字符串。没有在超时前取得一组有效结果时，`read()` 返回 `None`。`read_ocr()` 也可以先读取已经完成的 OCR，组对结果仍可从 `read()` 取得。

```powershell
python -m desktop_pet vision watch --ocr
```

CLI 将 OCR 结果放在同一条 JSONL 的 `ocr` 字段里。也可以在 `.env` 设置 `DESKTOP_PET_OCR_ENABLED=true`。

## 单图推理

```python
from PIL import Image
from desktop_pet import VisionModel, VisionSettings

model = VisionModel(VisionSettings())
with Image.open(r"D:\images\sample.png") as image:
    result = model.infer(image.convert("RGB"))

print(result.observation)
```

`VisionSettings(device="cpu")` 可用于 CPU 调试。正常输出为一句英文画面描述。模型输出重复乱码或被截断时，观测会标记 `status="partial"`，并在 `uncertainty` 字段说明原因。

## CLI 和包内文档

同一环境下可用 `python -m desktop_pet doctor` 查看依赖和缓存状态。安装 wheel 后也可以用 `desktop-pet --help` 查看命令。

```python
from importlib.resources import files

docs = files("desktop_pet.vision").joinpath("docs")
print(docs.joinpath("USAGE.md").read_text(encoding="utf-8"))
print(docs.joinpath("DEVELOPMENT.md").read_text(encoding="utf-8"))
```
