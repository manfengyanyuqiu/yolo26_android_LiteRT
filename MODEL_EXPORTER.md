# 模型转换工具

`model-exporter/` 提供 YOLOv5、YOLOv8 和 YOLO26 的 PT/ONNX 到 TFLite 转换流程。输出模型经过主机张量检查、单图输出对照和 SHA256 清单生成，可用于 Android 端的 MediaTek Neuron 编译测试。

## 支持范围

| 系列 | 输入 | 输出布局 | 输出内容 |
| --- | --- | --- | --- |
| YOLOv5 n/s | v7 风格解码 ONNX | ROWS | 4 个框坐标、objectness、类别概率 |
| YOLOv8 n/s | PT 或密集 ONNX | CHANNELS | 4 个框坐标、类别概率 |
| YOLO26 n/s | PT 或密集 ONNX | CHANNELS | 4 个框坐标、类别概率 |

支持固定尺寸、batch=1、RGB `[0,1]` 输入和不含内置 NMS 的检测输出。分割、姿态、OBB、动态输入、内置 NMS 和 TopK 输出不在转换范围内。

## 输出精度

- FP32：FP32 权重、FLOAT32 输入输出。
- FP16：FP16 权重、FLOAT32 输入输出；实际算术精度由 Neuron 驱动决定。
- INT8：全整数输入输出，使用校准图片计算量化参数。

INT8 转换至少需要 32 张具有代表性的 JPG/PNG 校准图片。建议使用与实际场景相近的数据，转换后再在目标手机上检查输出和速度。

## 使用方式

1. 复制 `model-exporter/exporter-runtime.example.json` 为 `exporter-runtime.json`。
2. 填写导出 Python、转换 Python、校准图片目录和纯英文临时工作目录。
3. 运行 `model-exporter/launch_exporter.cmd`，或直接调用 `tools/model_exporter.py`。
4. 选择模型系列、n/s 规模、固定输入尺寸和 `fp16`/`int8`/`fp32` 输出。
5. 检查输出目录中的 `conversion-validation.json`、`final-parity.json`、`tensor-report.json` 和 `SHA256.json`。

示例：

```powershell
python tools/model_exporter.py `
  --family v8 --model n --size 320 `
  --weights path/to/yolov8n.pt `
  --formats fp16 int8 `
  --calibration-dir path/to/calibration/images `
  --output path/to/exported-model
```

主机转换通过只说明 TFLite 文件结构和主机参考输出通过；MediaTek Neuron 编译、真机兼容性和速度需要在目标设备上单独验证。高通平台需要自行接入 QNN Delegate。

## Neuron INT8 分类头与量化精度优化

图形界面和 `model_exporter.py` 流程默认启用以下面向 MediaTek Neuron INT8 的图优化与数值对齐：

1. **分类头 Sigmoid 迁移（独立头 + 合并切片头双支持）**：`fix_neuron_int8.py` 不仅支持 `yolov8n` / `yolo26n` / `yolo26s` 的独立类别头，现也支持 `yolov8s` 经 `STRIDED_SLICE` 拆分的框/类别合并头，将 rank-3 `LOGISTIC [1,C,N]` 迁回三个 4D NHWC 类别卷积输出 `[1,H,W,C]`，同时解耦框分支并消除冗余 rank-3 切片；不支持或共享分支时明确报错。
2. **ONNX 合并头解耦与归一化框解码重写**：`convert_model.py` 在 `onnx2tf` 前自动解耦 YOLOv8 框/类合并头（避免 DFL 框 logits 与分类 logits 共享粗量化 scale），并在 `--normalize-coordinates` 下将锚点与距离按 `stride/size` 预缩放，消除 stride-32 网格空间量化噪声。
3. **INT8 专属 `[0,1]` 框范围裁剪**：`quantize_yolo.py` 仅在 INT8 量化图末尾拼接前裁剪归一化框坐标至 `[0,1]`（不影响 FP32/FP16 精度与对齐检查），避免越界背景框撑大共享输出 scale，使全系列输出张量稳定在最优 `scale = 0.003922 (1/255), zero_point = -128`。
4. **权重粒度开关**：因 MediaTek Neuron 9.0.11 / LiteRT 2.3.0 不接受部分卷积的 per-channel 量化参数，`model_exporter.py` / `export_precisions.py` / GUI 默认保持 `--weight-granularity per-tensor`，并提供 `--weight-granularity per-channel` 选项用于主机对比或支持 per-channel 的后端。
5. **统一四舍五入约定**：`quantize_yolo.py`、`convert_model.py`、`validate_export.py`、`evaluate_yolo.py` 统一采用 `float32` half-up 舍入，与 Android 端 `NpuDetector.java` 的 `Math.round()` 逐值对齐。

已有全整数模型可单独处理，输出使用新文件名：

```powershell
python tools/fix_neuron_int8.py path/to/original.tflite --output path/to/headsigmoid_int8.tflite
```

底层 `convert_model.py` 可使用 `--npu-int8-head-sigmoid` 开启同一处理。主机回归测试位于 `tools/test_exporter_pipeline.py`。转换成功仍需真机 Neuron 编译、数值及画框检查。
