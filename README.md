# Desktop Pet Agent

v0.1 是 Windows 视觉原型，支持观察主显示器或指定窗口。它用本地 SmolVLM2 识别画面，并在终端输出结构化观测。设计见 [v0.1 技术设计](documents/Desktop-Pet-Agent-v0.1-SDD.md)。

[使用文档](desktop_pet/vision/docs/USAGE.md)包含安装 wheel 和 Python 控制台示例。[开发文档](desktop_pet/vision/docs/DEVELOPMENT.md)说明公开 API、内部组件和构建方式。两份文档随发行包一起安装。

## 初始化

需要 Windows x64、Python 3.11、uv 和支持 CUDA 12.8 的 NVIDIA 驱动。首次安装依赖和模型需要联网。

```powershell
uv sync
uv run --no-sync python -m desktop_pet doctor
uv run --no-sync python -m desktop_pet models install
```

权重默认保存在 `%LOCALAPPDATA%\DesktopPet\models`，可用环境变量 `DESKTOP_PET_MODEL_HOME` 指定位置。下载失败时重新执行安装命令。

将 [`.env.example`](.env.example) 复制为项目根目录的 `.env`，即可配置缓存路径、推理设备、输入分辨率和观察参数。覆盖顺序依次为显式 Python 参数或 CLI 选项、系统环境变量、`.env`、代码默认值。参见 [配置说明](desktop_pet/vision/docs/USAGE.md#用-env-配置)。

## 观察屏幕或窗口

```powershell
uv run --no-sync python -m desktop_pet vision watch
uv run --no-sync python -m desktop_pet windows list
uv run --no-sync python -m desktop_pet vision watch --hwnd 0x123456
```

省略 `--hwnd` 时观察 Windows 主显示器，结果的 `window` 字段为 `null`。指定窗口时，用列表里实际的 HWND 替换 `0x123456`。在交互终端按 `P` 暂停或恢复，按 `Ctrl+C` 退出。指定窗口最小化时暂停采集，恢复时重新建立原窗口的会话。启动后从本地缓存加载权重，截图只保存在内存中。

每条视觉观测作为一行 JSON 写到标准输出。状态消息和结束时的统计写到标准错误。可以用 `--duration` 限制运行秒数，用 `--no-change-detection` 对比关闭静态检测后的流程，用 `--device cpu` 调试本地推理。

加上 `--ocr` 可同时识别屏幕文字。OCR 与模型并行处理同一帧，图片描述和文字在同一条结果中输出。Python 用法见 [异步 OCR](desktop_pet/vision/docs/USAGE.md#异步-ocr)。

## 单图调试

```powershell
uv run --no-sync python -m desktop_pet vision bench --image .\sample.png
```

替换为一张本地图片。命令先预热，再统计预处理、生成、有效输出和资源占用。模型使用英文描述。`--long-edge`、`--max-new-tokens` 和 `--dtype` 可用于试不同推理参数。
