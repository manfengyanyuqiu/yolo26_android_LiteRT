# Camera2 实时检测

应用使用手机后置 Camera2 摄像头采集画面，通过 OpenGL ES 3.1 完成预览、方向变换和 letterbox，再用 Compute Shader 将 RGB 模型输入写入共享 AHardwareBuffer，交给 MediaTek Neuron NPU 推理并叠加检测框。

共享输入复用 [Little-Star888/yolo-tflite-android](https://github.com/Little-Star888/yolo-tflite-android) 的 BLOB AHardwareBuffer＋SSBO 做法，参考版本为 `4340236fa088b406215f14bcbf5926a4cb899025`。本项目按 LiteRT 2.3.0 C API 接入 Neuron，并加入 INT8/UINT8 查表量化、每会话资源管理及输入/输出一致性验证；上游 Apache-2.0 许可证和改动说明位于 `app/src/main/cpp/third_party/yolo-tflite-android/`。

## 采集模式

应用优先选择设备公开的 constrained high-speed 固定 120 FPS 模式，并使用该模式允许的最小采集分辨率。设备没有公开固定 120 FPS 模式、会话配置失败或采集失败时，界面直接显示错误和设备公开的帧率范围，不静默改成其他帧率。

摄像头采集分辨率与模型输入尺寸相互独立。相机通常输出 1280x720 或设备公开的其他尺寸，预处理会按模型输入尺寸执行 letterbox、颜色转换和量化；当前发布模型主要使用 320x320 输入。

## 处理链路

```text
Camera2 (120 FPS 低延迟请求参数 + URGENT_DISPLAY 回调线程)
  -> SurfaceTexture (独立高优先级帧通知线程，不经过主线程)
  -> OpenGL ES 3.1 VBO + 几何缓存：方向变换与 letterbox
  -> 模型尺寸 RGBA8 纹理
  -> 无 barrier 128-bit uvec4 Compute Shader：FP32 4像素写3 uvec4 / INT8 16像素写3 uvec4
  -> 2 槽双缓冲 BLOB AHardwareBuffer / SSBO 共享输入
  -> GPU native fence 完成同步（缓存 EGL 函数指针）
  -> LiteRT MediaTek Neuron NPU（GPU/NPU 流水线重叠）
  -> 单次流式 memcpy 至 L1/L2 缓存区 + C++17 / ARM64 NEON 原生解码与类内 NMS
  -> 预览叠加检测框（DetectionOverlay 零 String.format 分配）
```

生产相机路径不再调用 `glReadPixels`，也不再由 CPU 逐像素打包并上传输入。FLOAT32 输入使用无 `barrier()` 的 128-bit `uvec4` Compute Shader（每线程处理 4 个水平像素写入 3 个 `uvec4`，保持 `lookup[256]` 0-ULP 对齐）；INT8/UINT8（宽度为 16 的倍数，覆盖所有 32 倍数 YOLO 尺寸）每线程处理 16 个水平像素并打包写入 3 个对齐小端 `uvec4`，每像素仅 `texelFetch` 一次且与 CPU 查表参考逐字节一致。FP16 权重模型仍使用 FLOAT32 输入。

GL 线程向空闲槽位提交 Compute Shader 与 native sync fence；推理工作线程在单线程串行执行完成后，先单次流式 `memcpy` 将未缓存的 NPU DMA-BUF 输出拷入复用的 L1/L2 缓存区，再执行 C++17 / ARM64 NEON 解码与类内 NMS（避免直接读未缓存 DMA-BUF 带来的 2 ms+ 互联停顿，同时免去跨 JNI 大数组拷贝，仅回传保留检测框）。2 槽双缓冲最多允许 1 帧在 NPU 执行、1 帧在 GPU 准备，推理忙时预览持续更新且不堆积旧帧队列。相机退出时先通过 `releaseGlSync()` 在 GL 线程同步释放 GL 资源，再由推理线程销毁原生 NPU 会话，避免跨线程释放竞态。

这是**输入共享 + 输出直读原生解码**；驱动是否在内部另做张量布局转换仍由 Neuron 实现决定，不宣称整条链路完全零拷贝。`CameraInputDeviceCheck` 同时保留逐字节输入对比、Java 输出数组逐元素对比、原生零拷贝解码逐框对比及双缓冲 2 槽验证。

界面分别显示 GPU 输入提交＋等待、NPU 执行＋输出读回和帧处理耗时。帧处理从模型纹理绘制前计时，到解码完成为止，包含工作线程调度；不包含相机曝光/ISP 和最终屏幕显示。请求固定 120 FPS 代表采集配置，实际回调、纹理消费和检测 FPS 分别统计，检测帧率不保证达到 120。

## 使用条件

首次进入摄像头页面需要授予相机权限。设备需要 Android 12（API 31）或更高版本、`arm64-v8a` ABI、OpenGL ES 3.1、`GL_EXT_external_buffer`、Android native fence 和可用的 MediaTek Neuron/LiteRT 驱动。共享缓冲或 NPU 出错会明确终止相机检测，不静默切换 CPU 或旧读回路径。图片检测入口继续使用独立的 Java LiteRT 输入路径。高通平台需要自行适配 QNN Delegate/NPU 运行时和共享缓冲支持。

## 设备验证

`CameraInputDeviceCheck` 在真实 GPU 上检查全部 256 个颜色值、上下方向、三次共享 GL 缓冲重建，以及同一测试图片的 Neuron 输出是否与原 Java 路径逐元素一致。`CameraLiveDeviceCheck` 检查真实相机采集、推理、退出及再次进入。

安装 debug APK 和 androidTest APK 后可执行纹理对照：

```powershell
python tools/benchmark_camera_input.py --adb adb --models C:/Path/to/models --image C:/Path/to/test.jpg --output camera-input.json
```

旧 `glReadPixels` 路径只在设备对照测试中使用。每个模型先预热 10 对，再交替执行两种路径各 60 次。该测试包含从已准备纹理到检测结果的输入处理、NPU 执行、同步输出读回、Java 解码/NMS，不含 Camera2 采集、OES 渲染和 UI 显示；它与 README 中的图片检测/NPU 单独测速口径不同。

## 相机共享输入的纹理对照数据

2026-10-30，vivo V2548A / 天玑 9500（MT6993）/ Mali-G1-Ultra MC12。每个模型预热 10 对，交替执行两种路径各 60 次，表内均为算术平均值；应用保持前台。12 个模型的 GPU 输入与 CPU 打包参考逐字节一致，同一测试图片的 NPU 输出逐元素一致。

| 模型（320×320） | 精度 | 原输入均值（ms） | 共享输入均值（ms） | 原纹理到结果均值（ms） | 共享纹理到结果均值（ms） |
| --- | --- | ---: | ---: | ---: | ---: |
| yolov5n | FP16 | 3.83 | 1.13 | 8.42 | 5.11 |
| yolov5n | INT8 | 4.65 | 1.41 | 7.05 | 3.44 |
| yolov5s | FP16 | 4.39 | 1.47 | 10.95 | 6.94 |
| yolov5s | INT8 | 5.83 | 1.52 | 9.04 | 4.47 |
| yolov8n | FP16 | 5.68 | 1.25 | 9.66 | 4.66 |
| yolov8n | INT8 | 4.03 | 1.12 | 7.68 | 4.75 |
| yolov8s | FP16 | 6.55 | 1.20 | 12.04 | 6.47 |
| yolov8s | INT8 | 4.18 | 0.95 | 8.26 | 5.12 |
| yolo26n | FP16 | 4.21 | 1.52 | 7.59 | 4.72 |
| yolo26n | INT8 | 3.92 | 1.23 | 7.71 | 4.95 |
| yolo26s | FP16 | 5.18 | 1.15 | 10.69 | 6.01 |
| yolo26s | INT8 | 4.44 | 0.94 | 8.64 | 5.34 |

输入阶段包含旧路径的 `glReadPixels`＋Java 打包＋输入上传，或共享路径的 Compute Shader 提交＋GPU 完成等待。纹理到结果还包含 NPU 执行、同步输出读回及 Java 解码/NMS；两种路径分别使用 Java prepared call 和原生 C API 会话，测得收益同时反映输入方式与调用封装差异。**这些数据不是相机曝光到屏幕显示的总延迟，也不是实际相机 FPS。** 单张测试图只用于路径一致性验证，不代表模型的总体精度。原始记录、模型与测试图片 SHA-256 见 [benchmarks/2026-10-30-camera-shared-input.json](benchmarks/2026-10-30-camera-shared-input.json)。

真实相机功能检查已经完成采集、检测及退出/重开；`CameraCaptureDeviceCheck` 实测单 `SurfaceTexture` 预览目标在高速会话下曝光已达 `8.23 ms`（120 Hz 档位），但 HAL 回调与纹理消费仍按约 `7.53 FPS` 下发（`duration=33.33 ms`，高速预览降采样），尚未证明单预览流实际采集达到 120 FPS。共享输入纹理测试的提速不应当作 120 FPS 相机采集已达标。

## v0.8.0 真机三路纹理对照数据（2026-12-27）

同机 vivo V2548A / 天玑 9500（MT6993）/ Mali-G1-Ultra MC12 / Android 17，使用与上表完全相同的 12 个 320×320 模型与同一测试图片（预热 10 轮，三路交替各 60 次）。12 个模型全部通过 `input_exact_match=true`、`NPU_output_exact_match=true`、`native_decode_exact_match=true`、`double_buffer_slots_exact_match=true; slots=2`。原始记录见 [benchmarks/2026-12-27-v0.8.0-camera-shared-input.json](benchmarks/2026-12-27-v0.8.0-camera-shared-input.json)。

| 模型（320×320） | 精度 | v0.8 原路径（整行 RgbaInput）均值（ms） | v0.8 共享输入 + Java 解码均值（ms） | v0.8 共享输入 + ARM64 NEON 解码均值（ms） | NEON P50 / P95（ms） | NEON 相对共享 Java |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| yolov5n | FP16 | 6.35 | 7.56 | 7.27 | 7.14 / 10.25 | -3.8% |
| yolov5n | INT8 | 4.33 | 4.70 | 4.18 | 4.44 / 5.35 | -11.0% |
| yolov5s | FP16 | 7.89 | 8.96 | 7.89 | 8.19 / 10.51 | -11.9% |
| yolov5s | INT8 | 4.44 | 4.91 | 4.54 | 4.54 / 5.90 | -7.5% |
| yolov8n | FP16 | 6.05 | 6.62 | 5.63 | 5.73 / 7.49 | -14.9% |
| yolov8n | INT8 | 3.93 | 4.63 | **3.50** | 3.50 / 4.43 | **-24.5%** |
| yolov8s | FP16 | 8.43 | 9.48 | 7.98 | 8.03 / 10.44 | -15.9% |
| yolov8s | INT8 | 5.20 | 5.85 | **4.60** | 4.55 / 5.87 | **-21.3%** |
| yolo26n | FP16 | 5.43 | 6.16 | 5.17 | 5.31 / 6.46 | -16.0% |
| yolo26n | INT8 | 4.18 | 4.60 | **3.59** | 3.52 / 4.50 | **-22.1%** |
| yolo26s | FP16 | 8.47 | 9.62 | 8.21 | 8.02 / 10.24 | -14.7% |
| yolo26s | INT8 | 5.15 | 5.45 | **4.20** | 4.27 / 4.68 | **-23.0%** |

12 个模型在同场三路对照中，原生 ARM64 NEON 缓存流式解码均快于共享 Java 解码（最高 **-24.5%**）；通道布局 INT8 模型全部压至 **3.50–4.60 ms**，较 v0.7.0 共享路径（4.75–5.34 ms）降低 **10.2%–27.5%**。此外，整行批量 `RgbaInput` 与优化后 `YoloDecoder` 也使离线纹理对照路径（`legacy_pipeline`）均值由 v0.7.0 的 7.05–12.04 ms 降至 3.93–8.47 ms。
