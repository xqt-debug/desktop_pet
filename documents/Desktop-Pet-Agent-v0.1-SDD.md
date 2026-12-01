# Desktop Pet Agent v0.1 技术设计

状态：待实现。依据：[产品 PRD 第 8 节](Desktop-Pet-Agent-PRD.md#8-版本规划)。

## 1. 交付范围

v0.1 交付 Windows x64 上的 Python 命令行视觉原型。用户安装一次固定版本的权重，启动观察后可以在终端持续看到场景类别、画面描述和不确定性，已安装权重时支持断网重启。性能报告记录采集与语义识别帧率、结果新鲜度、内存、显存和 GPU 负载。

每次主动启动观察时，若指定 HWND，则采集该窗口，否则采集 Windows 主显示器。运行中支持暂停、恢复和退出。专用 OCR、事件聚合、记忆、Qwen 路由、云端 LLM 和桌宠界面沿用 PRD 的后续版本安排。

## 2. CLI 和组件

计划使用 Python 3.11 x64、PyTorch CUDA、Transformers、`huggingface_hub` 和一个基于 Windows Graphics Capture 的 Python 适配器。PyTorch、Transformers 和采集库的具体版本在目标 Windows 设备完成安装和功能验证后固定。优先试装 PyPI 上有 Windows x64 wheel 的 `windows-capture 2.0.1`，实测该发布版是否支持 `window_hwnd`、游标开关、关闭通知和安全停止。若发布版无法满足要求，先检查其他可固定的兼容版本，再考虑在相同适配边界内封装原生 WGC。 [PyTorch 安装文档](https://pytorch.org/get-started/locally/) · [PyPI 发布文件](https://pypi.org/project/windows-capture/#files) · [采集库源码](https://github.com/NiiightmareXD/windows-capture/blob/main/windows-capture-python/windows_capture/__init__.py)

| 命令草案 | 用途 |
| --- | --- |
| `python -m desktop_pet doctor` | 检查 Windows、Python、CUDA 可用性、设备信息和本地权重状态 |
| `python -m desktop_pet models install` | 显式联网下载固定快照，显示进度，校验后登记为可用版本 |
| `python -m desktop_pet windows list` | 罗列可选择的窗口及其 HWND、标题和 PID |
| `python -m desktop_pet vision watch` | 观察 Windows 主显示器，结果的 `window` 字段为 `null` |
| `python -m desktop_pet vision watch --hwnd 0x123456` | 从本地权重启动，观察指定窗口，向 stdout 输出 JSONL |
| `python -m desktop_pet vision bench --image fixtures/sample.png` | 本地单图预热与循环计时，用于建立基线 |
| `python -m desktop_pet vision watch --hwnd 0x123456 --duration 60` | 跑固定时长的端到端测试，向 stderr 输出性能汇总 |

预计按职责划分 `cli.py`、`models.py`、`capture.py`、`vision.py`、`pipeline.py` 和 `metrics.py`。`capture.py` 提供窗口枚举、采集及生命周期通知，`vision.py` 接收 RGB 单图并返回模型输出，`pipeline.py` 管理取帧、限频、会话和终端输出，`metrics.py` 记录耗时与资源采样。各模块可以用本地图片、虚拟帧源或替身推理函数独立验证。

## 3. 权重安装与推理

1. 模型清单记录 `repo_id`、完整 commit SHA、必要文件及后端。首轮验证使用 `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` 的 `4cde9d208e19519c36917aa170fffc7e381aa0ad`。清单只列 `model.safetensors` 和所需的模型配置、processor、chat template、tokenizer 文件，逐项核对。官方文件页列出的 PyTorch 权重约 2.03 GB，仓库也包含 ONNX 文件。模型卡标注 Apache 2.0，并将模型语言标为英语。 [模型卡](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) · [文件列表](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/tree/main) · [固定提交](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/commit/4cde9d208e19519c36917aa170fffc7e381aa0ad)
2. `models install` 使用 `snapshot_download` 的 `revision` 和 `allow_patterns` 复用本地缓存。下载与校验完成后原子更新本地已安装版本记录，失败时保留此前成功安装的版本并提示重试。首次安装流程验证缺文件、下载中断后重试和完整冷启动。 [Hugging Face 下载 API](https://huggingface.co/docs/huggingface_hub/package_reference/file_download)
3. 运行时通过本地记录定位完整快照，从快照目录以 `local_files_only=True` 加载 processor 和模型，运行入口启用 Hub 离线模式，并关闭 Hub 遥测。缺文件时提示安装或重试，CUDA 不可用时提供明确错误。CPU 仅作为显式开启的调试路径，其结果单列。
4. 单图送入官方 processor，模型在 CUDA 上单实例常驻。基线用 `eval()`、`torch.inference_mode()`、贪心解码和 PyTorch 自带的 SDPA，显式对比 BF16 与 FP16；首先确认设备支持及实测可用性。测试长边 384、512、768 像素及 `max_new_tokens` 48、64、96，记录 processor 实际图像切片数与生成 token 数，再基于质量和速度固定默认参数。固定使用简短英文提示，输出描述优先用英语，画面含中文时单独标注质量测试结果。截图通过内存交给 processor。 [官方单图推理示例](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct#simple-inference)

## 4. 采集与线程模型

```mermaid
flowchart LR
    A[指定窗口或主显示器] --> B[WGC 回调线程]
    B --> C[一个待处理帧槽]
    C --> D[单个推理线程]
    D --> R[一个待发布结果槽]
    R --> E[主线程校验会话并输出 JSONL]
    E --> F[终端性能汇总]
```

1. 枚举可见顶层窗口，确认选中项的 HWND 与 PID 后建立 WGC 会话。窗口标题用于选择和可读输出，期间改名仍观察原窗口。窗口关闭时清空缓存并停止会话，重开需要重新选择。调整窗口大小后验证采集能恢复，窗口最小化或持续没有新帧时显示状态并停发观测，恢复后从新帧继续。遮挡、跨屏和边框行为在目标系统实测。保留系统可用的采集指示，关闭鼠标游标捕获及额外窗口捕获。 [WGC 文档](https://learn.microsoft.com/en-us/windows/apps/develop/media-authoring-processing/screen-capture) · [按 HWND 采集接口](https://learn.microsoft.com/en-us/windows/win32/api/windows.graphics.capture.interop/nf-windows-graphics-capture-interop-igraphicscaptureiteminterop-createforwindow)
2. WGC 回调从系统缓冲区复制当前帧，记录本地单调时钟、UTC 时间及递增 `frame_id`，将自有缓冲覆盖写入单槽。回调退出前完成所有权转移，锁只保护槽与计数器。缩放、格式转换、推理和终端输出发生在回调外。最多保留一帧等待和一帧推理，另保留一张变更检测用的小缩略图。记录被覆盖帧的数量，过载时优先处理更新画面。
3. 推理线程按可调上限取最新帧，初始上限试设 2 次/秒，为验证 1 FPS 留余量。用缩小灰度图的像素差判断变化，与上次生成有效结果的参考缩略图比较，以捕获逐步积累的变化。静态时跳过模型，短超时后在 stderr 报告状态。只有新帧才可重新推理。首帧一定处理，阈值用浏览器内容切换、终端改动和静止场景调优。性能测试保留旁路变化检测的配置，便于区分采样漏检和推理瓶颈。
4. 推理串行执行，并通过单个结果槽交给主线程。主线程来不及读取时覆盖旧结果并计数。若有更新的采集帧，当前推理仍可在有效期内发布。进入推理前和发布前均检查会话版本及帧年龄，初始丢弃门槛设为端到端 2 秒。分别统计排队超时、推理后超时和未发布的结果，防止连续更新的画面使输出一直等待。
5. 主线程控制终端按键和结果发表。`P` 暂停或恢复，`Ctrl+C` 退出。暂停先令会话失效、清空待处理帧及结果，再停采集。恢复时确认目标身份并创建新会话，清空差分基线。推理已在 GPU 上运行时允许自然完成，旧会话的结果在发表前丢弃。正常退出停止捕获、释放模型及线程资源；若实测原生调用挂死导致无法退出，再将推理移至可终止的独立进程。

## 5. 数据契约

`CapturedFrame` 负责传递 `session_id`、`frame_id`、窗口引用、时间及原始内存帧；`VisionObservation` 只含经过校验的视觉结果及诊断元信息。建议用 dataclass 存储内部帧，用明确的字段规则验证对外观测。

模型生成一句英文描述，默认最多 40 token。程序校验描述并组装 `scene`、`description`、`observations` 和 `uncertainty`。场景根据描述中的线索判定，候选包括 `coding`、`terminal`、`web`、`video`、`game`、`other` 和 `unknown`。聊天界面归为 `other`，`observations` 暂为空。画面中的文字作为图像内容处理。模型输出重复乱码或达到 token 上限时仍未完成一句话，记为 `status: partial`、`scene: unknown`，描述留空。空输出或推理异常计为失败。降级与失败结果不计入有效语义 FPS。

```json
{
  "schema_version": 1,
  "session_id": "s1",
  "frame_id": 148,
  "captured_at": "2026-12-01T04:00:00.123Z",
  "window": {"hwnd": "0x123456", "pid": 6124, "title": "Demo IDE"},
  "status": "ok",
  "scene": "coding",
  "description": "A Python file is open beside a terminal.",
  "observations": ["The terminal shows an error message."],
  "uncertainty": "The error text is too small to read.",
  "latency_ms": {"queue": 35, "preprocess": 24, "inference": 610, "end_to_end": 675}
}
```

stdout 专供观测 JSONL，stderr 提供状态与指标。会话、帧编号和时间来自程序。截图只保存在进程内存中，诊断信息排除截图和原始模型文本。基准报告只保留匿名汇总及测试案例标签；终端观测包含窗口标题和画面描述，用户可自行决定是否重定向保存。

## 6. 测量和验收

| 项目 | 测试口径 | 目标 |
| --- | --- | --- |
| 固定版本与离线 | 在干净环境安装，再物理断网并启动新进程，验证快照、运行设备和持续观测 | 固定 SHA 正确，连续出结果，断网可重启 |
| 采集 FPS | 丰富变化的测试窗口，按收到的 WGC 有效帧除以实际测量秒数 | ≥10 FPS，PRD 工程目标 |
| 有效语义 FPS | 模型预热后，动态窗口跑 3 轮各 60 秒，逐轮统计按时发表且字段有效的结果数除以全段秒数 | 每轮 ≥1 FPS，v0.1 发布条件 |
| 结果新鲜度 | 从帧进入 WGC Python 回调到结果可发表，计入推理完成但因过期被丢弃的样本，单列过期率和失败率 | P95 ≤2 秒，PRD 工程目标 |
| 语义质量 | 初测至少 24 个已标注画面，覆盖 IDE、普通与报错终端、网页、视频、游戏和低清晰度画面。人工核对场景、易见事实、错误断言，记录中文和细字表现 | 首轮建议至少 80% 场景正确且能描述一项预先标注的可见事实。另列误判样例 |
| 内存、显存和 GPU | 记录进程工作集/私有内存、PyTorch CUDA 已分配及预留峰值、适配器显存及 GPU 负载。分别测空载、办公和游戏，应用启停做配对对照 | 按 PRD 对照额外内存与显存各 ≤2 GB，报告峰值、采样来源及游戏帧率变化 |
| 窗口生命周期 | 切前台、遮挡、改标题、改尺寸、最小化/恢复、关闭、推理中暂停与退出 | 只观察指定窗口，无旧会话输出，异常可解释，正常退出释放资源 |
| 持续运行 | 办公与窗口化或无边框游戏各运行 30 分钟，分时段比较资源占用、计数和退出状态 | 队列有界，内存无持续增长，结束后采集与模型资源释放 |

基准报告固定设备、驱动、PyTorch/CUDA/Transformers 版本、权重 SHA、桌面与窗口尺寸、推理参数及测量场景。动态场景使用持续更新的可复现画面并包含几次明显的内容变更。游戏使用同一场景和画质做启停对照，记录独占全屏、受保护内容或特定应用的实测限制。原型报告以现场所得数据判定，模型卡数据用于了解模型。

## 7. 实施顺序与决策点

| 步骤 | 实施 | 完成标志 |
| --- | --- | --- |
| 1. 单图模型基线 | 建立最小 Python 环境、固定权重下载与离线本地加载。用一组非敏感固定图片测试 CUDA、延迟、输出和峰值资源 | 离线单图可复现，能解释图像预处理和生成各自的开销 |
| 2. 单窗口采集 | 独立完成窗口枚举、按 HWND 采集、帧统计及停止控制。验证尺寸变化、切前台、遮挡、关闭 | 动态窗口采集达标，目标身份和会话边界可验证 |
| 3. 持续语义输出 | 接上单槽、差分、推理线程、字段校验、JSONL 和诊断计数器 | 真实窗口能持续输出；模拟慢模型时旧帧被覆盖，暂停后不会发表旧结果 |
| 4. 目标机验收 | 断网冷启动、三轮动态基准、语义质量抽样、办公及游戏长跑，记录实测边界与复现命令 | 达到 v0.1 离线与 ≥1 FPS 条件，交付基准报告和使用说明 |

性能未达标时，先用分段指标定位。采集拖慢时检查回调复制与像素格式转换；推理拖慢时先缩减图像切片、生成长度并实测 BF16/FP16；格式失败多时简化模型输出；变化检测漏掉实际内容时对比旁路结果并调整阈值。若 PyTorch 路径仍达不到目标，在同一批样本上比较 ONNX Runtime 的速度、精度与资源开销，再决定是否替换后端。离线运行及语义 FPS 都以整条实际链路复验。
