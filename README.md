# 🧠 YOLO Android NPU 推理与模型转换

这是一个面向联发科天玑 9500 的 Android 目标检测项目。Android 端使用 **Java 17** 编写，调用 LiteRT 的 MediaTek Neuron NPU 运行时完成 YOLOv5、YOLOv8 和 YOLO26 推理；仓库同时提供一个 Python 模型转换工具，把 PT/ONNX 模型转换成适合手机端部署的 TFLite FP32、FP16 或 INT8 文件。

Author:漫逢烟雨秋
QQ：2542

觉得项目不错的兄弟点点star

## 🚀 v0.8.0 架构、性能与真机实测结果（vivo V2548A / 天玑 9500）

在 v0.7.0 共享输入基础上，v0.8.0 针对 GPU Compute Shader、NPU 相机流水线、ARM64 NEON 原生解码、Java 解码与预处理以及模型 INT8 量化完成了全栈优化，并于 2026-12-27 在 **vivo V2548A（天玑 9500 / MT6993 / Mali-G1-Ultra MC12 / Android 17）** 完成真机全量验证：

- **单 Pass 融合 `samplerExternalOES` Compute Shader 与双缓冲共享输入**（`CameraInput.cpp` / `NativeCameraSession.java`）：在无 `barrier()` 128-bit `uvec4` Compute Shader（FP32 每线程 4 像素写 3 个 `uvec4`，INT8/UINT8 每线程 16 像素写 3 个 `uvec4`，0-ULP `lookup[256]` 逐字节对齐）基础上，新增 `GL_OES_EGL_image_external_essl3` 单 Pass 融合着色器，直接从相机/屏幕 `HardwareBuffer` 采样并一次性完成 Letterbox、旋转与 SSBO 打包（彻底省去中间 `320×320` RGBA FBO 渲染 Pass 并跳过约 44% 灰边纹理采样）；缓存 EGL 同步函数指针并移除热路径同步 `glGetError()`；支持 2 槽双缓冲 `AHardwareBuffer`/SSBO 环使 GPU 预处理与 Neuron NPU 并行重叠。12 个 320×320 模型全部通过真机 `input_exact_match=true`、`NPU_output_exact_match=true`、`double_buffer_slots_exact_match=true; slots=2`。
- **L1/L2 缓存流式拷贝 + ARM64 NEON 原生解码**（`NativeYoloDecoder.h` / `CameraInput.cpp`）：发现直接读取未缓存 NPU DMA-BUF 映射指针会导致解码受互联延迟拖累（约 `1.86–2.74 ms`），改为单次流式 `memcpy` 至复用 L1/L2 缓存区后执行 ARM64 NEON 解码与类内 NMS，跳过跨 JNI 数组拷贝，仅回传保留框。真机实时相机解码耗时由 **`2.74 ms → 0.06–0.14 ms`（25× 提速）**；12 个模型逐框 `native_decode_exact_match=true`，同场 3 路交替实测中相对同版共享 Java 解码稳定降低 **3.8%–24.5%**（通道布局 INT8 模型全部降至 **3.50–4.60 ms**，较 v0.7.0 降低 **10.2%–27.5%**；详表见 [CAMERA.md](CAMERA.md) 与 [benchmarks/2026-12-27-v0.8.0-camera-shared-input.json](benchmarks/2026-12-27-v0.8.0-camera-shared-input.json)）。
- **真 240/120 FPS Camera2 采集、离屏无 VSync 推理管线与全屏预览**（`Camera2Source.java` / `CameraGlView.java` / `CameraGeometry.java` / `CameraDetectionActivity.java`）：
  - 优先选用设备公开的固定 **240 FPS** 高速会话（不支持 240 FPS 的机型自动回退固定 120 FPS）；通过 `SessionConfiguration.setSessionParameters` 解锁联发科 SMVR HAL 真 240 FPS 传感器模式（V2548A 实测传感器回调 **`239.934 FPS`**，`dur=4.17 ms`）。
  - 通过零拷贝 `ImageReader (PRIVATE, USAGE_VIDEO_ENCODE | USAGE_GPU_SAMPLED_IMAGE)` + `SyncFence` 同步 + 4 纹理独立环形槽绕过 `SurfaceTexture` 预览轨抽帧限制，并将 GPU Letterbox 与 NPU 提交拆至独立离屏 EGL 3.1 线程（彻底脱离 120 Hz 屏幕 VSync 限制）；预览层改为沉浸式全屏 `Center-Crop` 渲染，检测框按几何反算亚像素对齐全屏画面。
- **当前手机画面实时检测与全局悬浮检测框**（`ScreenDetectionService.java` / `MainActivity.java` / `DetectionOverlay.java`）：新增基于 `MediaProjection` + `VirtualDisplay` 的前台屏幕检测服务，经零拷贝 `HardwareBuffer` → 单 Pass 融合 OES Compute Shader → 双缓冲 Neuron NPU → ARM64 NEON 解码，通过 `TYPE_APPLICATION_OVERLAY` 全屏穿透层在任意 App 上层实时绘制检测框，右上角提供状态与一键停止浮标。
- **Java 解码、整行 `RgbaInput` 与绘制/内存修复**（`YoloDecoder.java` / `RgbaInput.java` / `NpuDetector.java` / `DetectionOverlay.java` / `MainActivity.java`）：量化直扫 + NMS 面积预计算与不相交早退使主机 `YOLOv8/YOLO26 INT8` 解码提速 **3.16–3.39×**；`RgbaInput` 整行批量读取使真机对照路径 `legacy_input` 由 **3.83–6.55 ms 骤降至 0.49–1.08 ms**（整条对照路径缩短 25%–52%）；`DetectionOverlay` 消除每帧 `String.format` 分配；修复 `MainActivity` 重复检测图片时的 Bitmap 泄漏。
- **YOLOv8s INT8 Neuron 置信度异常彻底修复与实机 NPU 精度提升**（`fix_neuron_int8.py` / `convert_model.py` / `quantize_yolo.py`）：
  - `fix_neuron_int8.py` 扩展支持 `STRIDED_SLICE` 合并 box/class 拓扑；`convert_model.py` 在 ONNX 层解耦 YOLOv8 合并头并重写归一化框解码；`quantize_yolo.py` 仅在 INT8 拼接前裁剪归一化框至 `[0,1]`，使输出张量统一收敛至最优 `scale = 0.003922 / zp = -128`（默认保持 Neuron 9.0.11 兼容的 `per-tensor` 权重粒度，另提供 `--weight-granularity per-channel`）。
  - **天玑 9500 Neuron NPU 真机 32 张独立 COCO128 验证图实测（对比 v0.6.6 同图基线，零 NPU 偏差告警）**：
    - `yolov8s` INT8：**`Recall@0.25` 由 `28.24% → 48.61%`（+20.37 pp，TP 61 → 105，异常彻底消除）**，**`mAP50-95` 由 `48.17% → 50.86%`（+2.69 pp）**，`AP50` `68.79% → 70.16%`。
    - `yolov8n` INT8：**`mAP50-95` 由 `42.36% → 46.13%`（+3.77 pp）**，与主机 TFLite 仅差 `+0.23 pp`。
    - `yolo26n` INT8：**`mAP50-95` 由 `43.44% → 44.89%`（+1.45 pp）**，`P/R@0.25` 达 `94.62% / 40.74%`。
    - 完整真机指标见 [ACCURACY_BENCHMARK.md](ACCURACY_BENCHMARK.md) 与 [benchmarks/2026-12-27-v0.8.0-accuracy-320.json](benchmarks/2026-12-27-v0.8.0-accuracy-320.json)。

## 📋 当前状态

- 支持 YOLOv5、YOLOv8、YOLO26 的检测输出。
- 支持 224x224 和 320x320 等 32 的倍数输入尺寸。
- 支持 FP32、FP16 权重 + FLOAT32 I/O、INT8 TFLite 模型。
- 图片检测、后置摄像头全屏实时检测与当前手机画面全局悬浮检测均使用 MediaTek Neuron NPU；视频/屏幕帧通过零拷贝 `HardwareBuffer` + GPU 共享输入送入模型。
- Camera2 优先使用设备公开的固定 **240 FPS** constrained high-speed 模式（无 240 FPS 时自动回退固定 120 FPS）；当前测试设备 V2548A 实测传感器回调 **239.93 FPS**。
- 界面显示每次推理耗时，支持全屏摄像头预览画框及任意 App 上层全局悬浮画框。
- NPU 模型加载时检查 MediaTek Neuron 编译插件，不静默切换到 CPU。


### 📱 Android 推理端

- **Java 17**：应用界面、Camera2 采集、图片 NPU 调用和 YOLO 后处理；没有 Kotlin 业务源码。
- **C++17 / JNI**：相机 AHardwareBuffer 共享输入、Compute Shader 与 LiteRT C API NPU 调用。
- Android SDK API 36，最低 API 31，目标 API 36。
- LiteRT 2.3.0 与 `litert-npu-runtime-mediatek:2.3.0`。
- MediaTek Neuron/LiteRT NPU runtime。
- Camera2、OpenGL ES 3.1、Gradle Kotlin DSL。
- 仅构建 `arm64-v8a`，适用于带 MediaTek Neuron 驱动的设备。

### 🐍 模型转换端

- **Python**：模型转换、ONNX/TFLite 检查、校准集处理和主机精度验证脚本。
- Ultralytics、ONNX Runtime、onnx2tf、TensorFlow Lite 等转换依赖由 `model-exporter/requirements-*.txt` 管理。

Java 是 Android 应用主体，C++ 是相机共享输入桥，Python 是独立的模型转换和验证工具。第三方头文件标记为 vendored，不用于放大 GitHub 语言统计。

## 📂 Java 模块

Android Java 源码位于 `app/src/main/java/`：

| 文件 | 职责 |
| --- | --- |
| `NpuDetector.java` | 检查模型元数据、编译 Neuron 模型、预处理输入、执行 NPU、读回输出 |
| `PreparedNpuCall.java` | 复用 LiteRT prepared call，减少重复分配和编译开销 |
| `NpuOnlyModel.java` | NPU-only 模型封装，明确禁止 CPU 回退 |
| `YoloDecoder.java` | YOLOv5/v8/26 输出读取、候选筛选、排序和 NMS |
| `RgbaInput.java` | 摄像头 RGBA 帧到模型输入张量的打包 |
| `Camera2Source.java` | Camera2 high-speed 会话、240/120 FPS 帧采集、零拷贝 `ImageReader` 与 `SyncFence` 同步 |
| `CameraGlView.java` | 全屏 `Center-Crop` OpenGL ES 预览渲染 + 离屏无 VSync EGL 3.1 推理线程 |
| `ScreenDetectionService.java` | `MediaProjection` 屏幕捕获、离屏 GPU/NPU 推理与全局悬浮检测框服务 |
| `NativeCameraSession.java` / `CameraInput.cpp` / `NativeYoloDecoder.h` | 单 Pass 融合 OES Compute Shader、双缓冲 AHardwareBuffer 共享输入、Neuron 执行与 ARM64 NEON 零拷贝直读解码 |
| `DetectionOverlay.java` | 支持全屏 `Center-Crop` 与屏幕 `Letterbox` 映射的检测框绘制视图 |
| `MainActivity.java` | 模型选择、图片检测、全屏摄像头检测与全局屏幕悬浮检测入口 |
| `ModelImportOptions.java` | 从输出张量识别布局，并解析发布模型的系列和坐标约定 |
| `CameraDetectionActivity.java` | 全屏摄像头检测工作流和推理耗时显示 |

单元测试和设备测试分别位于 `app/src/test/java/` 与 `app/src/androidTest/java/`，覆盖解码器、后处理一致性、模型调用和真机 NPU 延迟。

## 📁 目录结构

```text
app/src/main/java/       Android Java 推理、Camera2 和画框代码
app/src/main/cpp/        相机共享输入 JNI、Compute Shader、第三方许可证
app/src/test/java/       主机单元测试
app/src/androidTest/java/ 设备测试与真机测速
model-exporter/          独立 Python 模型转换工具
tools/                   转换、校验和延迟测试脚本
SPEED_BENCHMARK.md       完整测速原始记录
MODEL_EXPORTER.md        模型转换流程说明
CAMERA.md                Camera2 采集说明
```

## 🔨 构建 Android 应用

环境要求：Android SDK、JDK 17、Gradle 8.13、NDK 28.2.13676358（r28c）、CMake 3.22.1。项目默认使用本地 Gradle wrapper 和离线缓存；没有本地依赖缓存时，先按 `app/build.gradle.kts` 配置的版本准备依赖。原生桥直接链接 Maven LiteRT 2.3.0 AAR 中的 `libLiteRt.so`，无需自行构建 LiteRT。

```powershell
$env:JAVA_HOME="C:\Path\to\jdk-17"
.\gradlew.bat testDebugUnitTest assembleDebug lintDebug
```

APK 输出路径：`app/build/outputs/apk/debug/app-debug.apk`。

设备需要 Android 12（API 31）或更高版本、`arm64-v8a` ABI，以及可用的 MediaTek Neuron/LiteRT 驱动。安装后从图片检测入口选择 TFLite 模型，或进入摄像头检测页面查看实时画框和单次推理耗时。

### 📦 安装与模型导入

在 [Releases](https://github.com/manfengyanyuqiu/yolo26_android_LiteRT/releases/latest) 下载 APK，或下载包含 APK 与 12 个 320×320 模型的完整 ZIP。模型覆盖 YOLOv5n/s、YOLOv8n/s、YOLO26n/s，每种各有 FP16 权重 / FLOAT32 I/O 和 INT8 两版。

1. 安装 APK，点击“选择 TFLite 模型”，选择解压后的 `.tflite` 文件。
2. 应用从文件名识别 YOLO 系列，从实际输出张量识别 `[1,N,C]` 或 `[1,C,N]` 布局；输入尺寸自动读取，无需手填。包内模型类别数均为 **80**。
3. 包内模型使用归一化坐标，导入后自动勾选。文件名中的 `_norm_` 表示该约定，旧发布包的 12 个简化文件名也支持自动识别。自定义模型需要按实际导出设置核对系列、类别数和归一化坐标；张量形状本身无法说明坐标是否归一化。
4. 点击“编译到联发科 NPU”。模型就绪后，选择图片并点击“检测当前图片”，或进入摄像头检测。
5. 测速时使用同一张图片，点击“测速：5 次预热 + 50 次推理”，比较平均耗时（ms）。首次编译耗时不属于推理耗时。

模型参数校验错误与 NPU 编译或首次执行错误分别显示。若输出为 `[1,1,84,2100]`，它对应 v8/26 密集检测的 `[1,C,N]` 布局，不应选择 v5 的 `[1,N,C]` 布局。界面默认参数也不能代替模型的实际导出约定。

APK 0.6.5 的导入检查已在 vivo V2548A / MT6993 / Android 17 上验证全部 12 个模型：通过文件内容 URI 导入，检查自动参数，然后点击编译和图片检测按钮。新旧两套文件名共 24 项通过，详见 [导入与编译验证结果](benchmarks/model-import-0.6.5.json)。该记录对应导入检查时的模型 SHA256，不替代当前修正模型的数值验证；原生文件选择器对话框本身未自动化操作。当前三个 INT8 模型的重新导入、编译、画框和测速记录见下方真机验证报告。

## 🔄 模型转换

模型转换工具位于 [`model-exporter/`](model-exporter/)。它支持 YOLOv5、YOLOv8、YOLO26 的 PT 或 ONNX 输入，并输出 FP32、FP16 权重和 INT8 全整数 TFLite。输出尺寸必须是 32 的倍数，默认使用 320x320；输出模型不应包含内置 NMS。

先复制运行时配置并填写本机 Python 环境：

```powershell
Copy-Item model-exporter/exporter-runtime.example.json model-exporter/exporter-runtime.json
.\model-exporter\launch_exporter.cmd
```

转换工具会自动将匹配拓扑的 v8/26 INT8 分类 Sigmoid 移到各 NHWC 检测头，保持量化参数和输入输出契约；不匹配时会在报告中注明，支持路径出现冲突时直接报错。

INT8 导出至少需要 32 张具有代表性的 JPG/PNG 校准图片。转换流程会生成阶段日志、张量报告、主机精度对照和 SHA256 清单。主机转换通过后，仍需在手机上单独执行 Neuron 编译和真机验证。

更多参数和 ONNX 布局说明见 [`model-exporter/README.md`](model-exporter/README.md) 与 [`MODEL_EXPORTER.md`](MODEL_EXPORTER.md)。

## ⚡ 天玑 9500 真机测速

测试日期：2026-10-30。设备：vivo V2548A / MT6993 / Android 17。后端：LiteRT 2.3.0 MediaTek Neuron，NPU-only。全部模型统一使用 **320×320** 输入，同一张 640×480 图片，每项指标分别预热 5 次、采样 50 次，表中为算术平均耗时。

YOLOv8n、YOLO26n/s 的 INT8 行使用本次 `_headsigmoid_int8` 修正模型实测结果，其余 9 行来自同日较早场次。各行对应实际模型 SHA256；本次三个结果取自界面，保留到 0.01 ms。

| 模型 | 精度 | 输入尺寸（px） | NPU 执行及读回平均耗时（ms） | 图片处理平均耗时（ms） |
| --- | --- | --- | ---: | ---: |
| YOLOv5n | FP16 权重 / FLOAT32 I/O | 320×320 | 4.94 | 6.00 |
| YOLOv5n | INT8 | 320×320 | 1.97 | 3.57 |
| YOLOv5s | FP16 权重 / FLOAT32 I/O | 320×320 | 6.19 | 7.33 |
| YOLOv5s | INT8 | 320×320 | 3.09 | 4.72 |
| YOLOv8n | FP16 权重 / FLOAT32 I/O | 320×320 | 3.07 | 5.64 |
| YOLOv8n | INT8 | 320×320 | 1.28 | 3.00 |
| YOLOv8s | FP16 权重 / FLOAT32 I/O | 320×320 | 6.15 | 8.18 |
| YOLOv8s | INT8 | 320×320 | 2.34 | 6.53 |
| YOLO26n | FP16 权重 / FLOAT32 I/O | 320×320 | 4.19 | 6.69 |
| YOLO26n | INT8 | 320×320 | 1.49 | 3.93 |
| YOLO26s | FP16 权重 / FLOAT32 I/O | 320×320 | 5.93 | 8.38 |
| YOLO26s | INT8 | 320×320 | 1.63 | 4.01 |

NPU 执行及读回：从提交已准备的 NPU 调用开始，到同步读取输出完成。图片处理：从已解码的 Bitmap 开始，包含 letterbox、RGB/量化输入打包、NPU 执行、同步读回和 YOLO 解码/NMS。两项均不包含模型编译、JPEG 解码、摄像头采集或屏幕显示。

12 个模型均完成 NPU 编译和执行。FP16 指权重存储为 FP16、输入输出为 FLOAT32，硬件算术精度由 Neuron 驱动决定。当前 YOLOv8n、YOLO26n/s INT8 模型将分类 Sigmoid 放在各 NHWC 检测头中，避免 Neuron 对合并后分类张量执行时产生密集误框。三个模型各通过 32 张图片的主机逐位一致性检查、8 张图片的 NPU 对照，本次测试图分别检出 5、4、4 个目标。主机与 NPU 仍有数值差异，这些检查不等于完整 mAP 精度评估；部署前需用实际数据集验证。各模型依次测试，保留设备正常调频；温度、后台负载、驱动和图片内容均会影响耗时。详见 [INT8 模型验证与本次真机结果](benchmarks/2026-10-30-int8-headfix.json)。

[机器可读结果、模型/图片 SHA256 与 P50/P95](benchmarks/2026-10-30-320.json)。高通设备需要自行接入 QNN Delegate，以上数据仅适用于本次 MediaTek 设备测试。

```powershell
python tools/benchmark_latency.py --model path/to/model.tflite `
  --family YOLO26 --layout CHANNELS --output .deps/latency-result --device-only
```

## 📷 相机共享输入与 v0.8.0 真机全链路测速（2026-12-27）

测试设备：**vivo V2548A（天玑 9500 / MT6993 / Mali-G1-Ultra MC12 / Android 17）**，12 个 `320×320` 模型，10 次预热 + 60 次三路交替实测（含 GPU 预处理、Neuron NPU 同步推理与解码/NMS；12/12 全部通过 `input_exact_match`、`NPU_output_exact_match`、`native_decode_exact_match`、`double_buffer_slots_exact_match`）：

| 模型（320×320） | 精度 | Legacy 均值 (ms) | Shared Java 均值 (ms) | **Shared NEON 均值 (ms)** | Shared NEON P50 / P95 (ms) | 理论吞吐 (FPS) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | INT8 | 3.93 | 4.63 | **3.50** | 3.50 / 4.43 | ~286 |
| YOLO26n | INT8 | 4.18 | 4.60 | **3.59** | 3.52 / 4.50 | ~279 |
| YOLOv5n | INT8 | 4.33 | 4.70 | **4.18** | 4.44 / 5.35 | ~239 |
| YOLO26s | INT8 | 5.15 | 5.45 | **4.20** | 4.27 / 4.68 | ~238 |
| YOLOv5s | INT8 | 4.44 | 4.91 | **4.54** | 4.54 / 5.90 | ~220 |
| YOLOv8s | INT8 | 5.20 | 5.85 | **4.60** | 4.55 / 5.87 | ~217 |
| YOLO26n | FP16 | 5.43 | 6.16 | **5.17** | 5.31 / 6.46 | ~193 |
| YOLOv8n | FP16 | 6.05 | 6.62 | **5.63** | 5.73 / 7.49 | ~178 |
| YOLOv5n | FP16 | 6.35 | 7.56 | **7.27** | 7.14 / 10.25 | ~138 |
| YOLOv5s | FP16 | 7.89 | 8.96 | **7.89** | 8.19 / 10.51 | ~127 |
| YOLOv8s | FP16 | 8.43 | 9.48 | **7.98** | 8.03 / 10.44 | ~125 |
| YOLO26s | FP16 | 8.47 | 9.62 | **8.21** | 8.02 / 10.24 | ~122 |

> 注：以上为 2-Pass FBO + 128-bit `uvec4` Compute Shader + ARM64 NEON 原生解码实测；单 Pass 融合 `samplerExternalOES` Compute Shader 已合入 `CameraInput.cpp` 与 `CameraGlView` / `ScreenDetectionService`。完整数据与同步说明见 [CAMERA.md](CAMERA.md) 与 [benchmarks/2026-12-27-v0.8.0-camera-shared-input.json](benchmarks/2026-12-27-v0.8.0-camera-shared-input.json)。

## 🎯 与 ONNX Runtime 的精度对照（v0.8.0 真机更新，2026-12-27）

测试设备：**vivo V2548A / MT6993 / Android 17**，后端：LiteRT 2.3.0 MediaTek Neuron NPU。数据为 COCO128 中与 96 张 INT8 校准集严格不重叠的 **32 张独立评估图、216 个标注框**（统一 OpenCV letterbox 预处理与类别内 NMS IoU 0.45，P/R 为 `conf=0.25 / IoU=0.50` micro 统计，**零 NPU 偏差告警**）：

| 模型（320×320） | 原始 ONNX mAP50–95 | Neuron FP16 mAP50–95 | v0.6.6 INT8 mAP50–95 | **v0.8.0 INT8 mAP50–95** | **v0.8.0 INT8 AP50** | **v0.8.0 P / R @0.25** | **vs v0.6.6 mAP 变化** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv5n | 37.39% | 38.04% | 30.76% | 30.76% *(沿用)* | — | — | — |
| YOLOv5s | 49.83% | 49.60% | 44.20% | **43.91%** | 65.86% | 79.43% / 51.85% | -0.29 pp |
| YOLOv8n | 48.53% | 48.48% | 42.36% | **46.13%** | 65.72% | 81.48% / 40.74% | **+3.77 pp** |
| YOLOv8s | 55.25% | 54.81% | 48.17% | **50.86%** | 70.16% | 77.21% / **48.61%** | **+2.69 pp** |
| YOLO26n | 49.36% | 49.47% | 43.44% | **44.89%** | 65.34% | 94.62% / 40.74% | **+1.45 pp** |
| YOLO26s | 57.62% | 57.64% | 46.26% | **46.25%** | 66.96% | 81.03% / 43.52% | -0.01 pp |

- **YOLOv8s INT8 置信度异常已彻底修复**：在 `conf=0.25 / IoU=0.50` 下，真机 Neuron NPU micro Recall 从 v0.6.6 的 `28.24%`（TP 61）提升至 **`48.61%`（TP 105，+20.37 pp）**，与主机 TFLite CPU 仅差 `-0.16 pp` mAP。
- **32 张图的小样本结果不是完整 COCO val2017 成绩**；COCO128 来自训练子集，可能与源权重训练数据重叠。v5 原始 ONNX 基线为 FLOAT16，v8/26 为 FLOAT32；Neuron FP16 指 FP16 权重、FLOAT32 I/O。

[完整精度报告：主机中间对照、AP50、Precision/Recall 与限制](ACCURACY_BENCHMARK.md) · [v0.8.0 真机精度原始 JSON](benchmarks/2026-12-27-v0.8.0-accuracy-320.json) · [v0.6.6 历史基线 JSON](benchmarks/2026-10-30-accuracy-320.json)

## ⚠️ 平台边界

当前 Android 推理路径绑定 MediaTek Neuron/LiteRT NPU runtime，模型加载会验证 MediaTek 编译插件，并且不会静默切换 CPU。高通平台需要自行接入对应版本的 **QNN Delegate**，适配输入输出张量、量化参数、图编译和 YOLO 后处理验证；本项目的 Neuron 测速数据不适用于高通设备。

## 📄 许可证

相机共享输入参考项目及 LiteRT C 头文件使用 Apache-2.0，许可证、固定版本与修改说明保存在 `app/src/main/cpp/third_party/`。

YOLOv5、Ultralytics/YOLO26 相关代码和模型遵循各自上游许可证，见 `model-exporter/LICENSE-*.txt`。发布转换后的模型时，请保留源模型许可证、来源和训练数据说明。
