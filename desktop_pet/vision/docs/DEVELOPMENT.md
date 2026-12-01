# Desktop Pet v0.1 开发文档

## 公开 Python API

以下接口可直接从 `desktop_pet` 导入。

| 接口 | 返回值与用途 |
| --- | --- |
| `install_model() -> Path` | 联网安装固定版本的权重，返回本地快照路径。校验成功后更新安装记录 |
| `installed_model() -> tuple[Path, str]` | 检查本地快照，返回路径和权重 SHA。缓存不可用时抛出 `RuntimeError` |
| `list_windows() -> list[Window]` | 枚举当前可见的、有标题的顶层窗口 |
| `get_window(hwnd: int) -> Window \| None` | 按 Windows HWND 查询顶层窗口。窗口失效时返回 `None` |
| `VisionModel(VisionSettings(...))` | 实例化本地模型。默认 CUDA、BF16、图像长边 512 px、最大输出 40 token |
| `VisionModel.infer(image: PIL.Image.Image) -> InferenceResult` | 同步处理一张 RGB 图片。结果包含 `observation`、预处理和推理耗时、生成 token 数与图像切片数 |
| `WindowObserver(target=None, model=..., settings=None)` | 用已构建的模型观察指定 `Window` 或主显示器。可用 `WatchSettings` 调整采样上限、变化检测和帧有效期 |
| `WindowObserver.start() -> WindowObserver` | 开始观察，也可用 `with` 自动调用 |
| `WindowObserver.read(timeout_s=0.0) -> WindowObservation \| None` | 读取一个有效期内的最新结果，启用 OCR 时附上同一帧的 `ocr`。默认立即检查，超时或已暂停时返回 `None`，目标关闭时抛出 `WindowClosedError` |
| `WindowObserver.read_ocr(timeout_s=0.0) -> OcrObservation \| None` | OCR 完成后可先取得文字，`read()` 仍可取得组对结果。OCR 工作线程出错时两种读取方式都抛出 `OcrError` |
| `WindowObserver.pause()` / `resume()` | 停止采集并清理待处理结果，或恢复原目标的新会话 |
| `WindowObserver.stats() -> dict` | 返回计数、采集及语义 FPS、延迟分布。退出后也可以读取 |
| `WindowObserver.close()` | 停止采集并等待正在运行的推理完成。可重复调用。关闭后的对象需要重新创建 |

`Window` 包含整数 `hwnd`、进程 ID、线程 ID 和标题。`WindowObservation` 包含帧编号、会话编号、采集时间、窗口信息和延迟，以及内部的 `VisionObservation`。主显示器模式的 `window` 为 `None`，序列化后为 `null`。调用 `as_dict()` 可获得与 CLI 同结构的结果。模型输出为空时，单图的 `InferenceResult.observation` 为 `None`。持续观察会继续等待下一条可用结果。

模型生成一句英文画面描述，由 Python 组装观测字段，并从描述中判断场景。聊天界面归为 `other`，描述不足以识别场景时为 `unknown`。`observations` 字段目前为空。重复乱码或达到 token 上限时仍未完成一句话，会返回 `partial` 和空描述。

从同一个调用线程使用 `WindowObserver` 的控制接口。由调用方持有 `VisionModel`，同一模型实例在任何时刻只用于一个观察器或一次单图推理。关闭观察器后，可以把模型传给下一个观察器。`WatchSettings.duration_s` 用于 CLI，Python API 的等待时长由调用方通过 `read(timeout_s=...)` 和会话生命周期控制。

## 代码结构

| 模块 | 职责 |
| --- | --- |
| `capture.py` | 枚举窗口、验证目标身份、管理采集子进程和读取帧 |
| `capture_worker.py` | 在独立进程中运行 Windows Graphics Capture，通过管道发送内存帧 |
| `models.py` | 固定权重清单、本地缓存与安装记录 |
| `vision.py` | Transformers 单图推理、字段校验与部分结果降级 |
| `ocr.py` | RapidOCR / ONNX Runtime CPU 识别和 OCR 结果格式 |
| `pipeline.py` | 观察器生命周期、分发采集帧、视觉与 OCR 的线程和单槽、CLI 观察循环 |
| `metrics.py` | 延迟分布和进程、GPU 资源采样 |
| `cli.py` | CLI 参数解析、状态输出和单图基准入口 |

每次打开观察都会创建一个采集子进程，隔离 Windows Graphics Capture 的原生资源。关闭时通知子进程退出，等它结束后释放管道。采集进程意外退出会转成 Python 异常。WGC 回调复制采集帧并保留一张最新帧，限频后通过管道传输原始像素。视觉线程通过限频和变化检测选择一帧，启用 OCR 时把同一帧送给 OCR 线程，两路结果合并后才发布。两路耗时独立记录，任一结果过期时丢弃该组。暂停、恢复和窗口最小化都会通过会话编号隔离旧帧。截图只保存在内存中，Python 接口返回结构化数据。

## 本地开发和打包

```powershell
uv sync --locked
uv run --no-sync python -m unittest discover -s tests -v
uv build
```

构建产物写到 `dist/`。wheel 包含运行代码和两份文档，源码分发包也包含测试和锁文件。模型权重由 `install_model()` 单独下载。已有测试使用模拟帧和替身推理验证结果过期、会话切换和安装回退，可以在没有模型权重的环境运行。
