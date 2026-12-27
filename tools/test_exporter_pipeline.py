"""Automated regression and verification test suite for the YOLO model exporter pipeline."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

os.environ.setdefault('TF_USE_LEGACY_KERAS', '1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
STANDALONE_TOOLS_DIR = REPO_ROOT / 'model-exporter' / 'tools'
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import flatbuffers
import numpy as np
import onnx
import onnxruntime as ort
import tensorflow as tf
from onnxsim import simplify
from tensorflow.lite.python import schema_py_generated as schema

import convert_model
import fix_neuron_int8
import model_exporter
import quantize_yolo

RELEASE_MODELS_DIR = REPO_ROOT.parent / 'yolo26_android_LiteRT_v0.6.6_320' / 'models'
COCO128_IMAGES_DIR = REPO_ROOT / '.deps' / 'yolov5' / 'coco128' / 'images' / 'train2017'


def _normalized_text(path):
    return Path(path).read_text(encoding='utf-8').replace('\r\n', '\n')


def _make_qparam(scale, zp):
    q = schema.QuantizationParametersT()
    q.scale = np.array([scale], dtype=np.float32)
    q.zeroPoint = np.array([zp], dtype=np.int64)
    return q


def _build_synthetic_separate_head_tflite(classes=80, box_ch=4):
    """Build a minimal valid 3-scale separate-head INT8 TFLite with rank-3 class LOGISTIC."""
    model = schema.ModelT()
    model.version = 3
    model.description = b'synthetic_separate_head'
    model.buffers = [schema.BufferT()]  # buffer 0 = empty

    op_types = [
        schema.BuiltinOperator.CONV_2D,       # 0
        schema.BuiltinOperator.TRANSPOSE,     # 1
        schema.BuiltinOperator.RESHAPE,       # 2
        schema.BuiltinOperator.CONCATENATION, # 3
        schema.BuiltinOperator.LOGISTIC,      # 4
    ]
    model.operatorCodes = []
    for code in op_types:
        oc = schema.OperatorCodeT()
        oc.deprecatedBuiltinCode = code
        oc.builtinCode = code
        oc.version = 1
        model.operatorCodes.append(oc)

    graph = schema.SubGraphT()
    graph.name = b'main'
    graph.tensors = []
    graph.operators = []

    def add_buf(arr):
        b = schema.BufferT()
        b.data = np.frombuffer(arr.tobytes(), dtype=np.uint8).copy()
        idx = len(model.buffers)
        model.buffers.append(b)
        return idx

    def add_tensor(name, shape, ttype, q=None, buf=0):
        t = schema.TensorT()
        t.name = name.encode('utf-8')
        t.shape = np.array(shape, dtype=np.int32)
        t.type = ttype
        t.buffer = buf
        if q is not None:
            t.quantization = copy.deepcopy(q)
        idx = len(graph.tensors)
        graph.tensors.append(t)
        return idx

    q_in = _make_qparam(1.0 / 255.0, -128)
    q_logit = _make_qparam(0.25, 0)
    q_prob = _make_qparam(1.0 / 256.0, -128)
    q_w = _make_qparam(0.05, 0)
    q_b = _make_qparam(q_in.scale[0] * q_w.scale[0], 0)

    # 3 tiny scales: 4x4, 2x2, 1x1 -> total anchors = 21
    scales = [(4, 4, 16), (2, 2, 4), (1, 1, 1)]
    total_anchors = sum(hw for _, _, hw in scales)

    in_idx = add_tensor('input', [1, 4, 4, 3], schema.TensorType.INT8, q_in)
    perm_idx = add_tensor('perm', [4], schema.TensorType.INT32, None, add_buf(np.array([0, 3, 1, 2], dtype=np.int32)))

    box_flats = []
    cls_flats = []
    rng = np.random.default_rng(7)
    for si, (h, w, hw) in enumerate(scales):
        stride = 4 // h
        # Box conv -> [1, h, w, 4]
        bw = rng.integers(-20, 20, size=(box_ch, 1, 1, 3), dtype=np.int8)
        bb = np.zeros((box_ch,), dtype=np.int32)
        bw_idx = add_tensor(f'bw_{si}', list(bw.shape), schema.TensorType.INT8, q_w, add_buf(bw))
        bb_idx = add_tensor(f'bb_{si}', [box_ch], schema.TensorType.INT32, q_b, add_buf(bb))
        b_out = add_tensor(f'b_nhwc_{si}', [1, h, w, box_ch], schema.TensorType.INT8, q_prob)
        b_nchw = add_tensor(f'b_nchw_{si}', [1, box_ch, h, w], schema.TensorType.INT8, q_prob)
        b_shape = add_tensor(f'b_shape_{si}', [3], schema.TensorType.INT32, None, add_buf(np.array([1, box_ch, hw], dtype=np.int32)))
        b_flat = add_tensor(f'b_flat_{si}', [1, box_ch, hw], schema.TensorType.INT8, q_prob)

        conv_b = schema.OperatorT()
        conv_b.opcodeIndex = 0
        conv_b.inputs = np.array([in_idx, bw_idx, bb_idx], dtype=np.int32)
        conv_b.outputs = np.array([b_out], dtype=np.int32)
        conv_b.builtinOptionsType = schema.BuiltinOptions.Conv2DOptions
        conv_b.builtinOptions = schema.Conv2DOptionsT()
        conv_b.builtinOptions.padding = schema.Padding.VALID
        conv_b.builtinOptions.strideW = stride
        conv_b.builtinOptions.strideH = stride
        graph.operators.append(conv_b)

        tr_b = schema.OperatorT()
        tr_b.opcodeIndex = 1
        tr_b.inputs = np.array([b_out, perm_idx], dtype=np.int32)
        tr_b.outputs = np.array([b_nchw], dtype=np.int32)
        graph.operators.append(tr_b)

        rs_b = schema.OperatorT()
        rs_b.opcodeIndex = 2
        rs_b.inputs = np.array([b_nchw, b_shape], dtype=np.int32)
        rs_b.outputs = np.array([b_flat], dtype=np.int32)
        graph.operators.append(rs_b)
        box_flats.append(b_flat)

        # Class conv -> [1, h, w, classes]
        cw = rng.integers(-20, 20, size=(classes, 1, 1, 3), dtype=np.int8)
        cb = np.zeros((classes,), dtype=np.int32)
        cw_idx = add_tensor(f'cw_{si}', list(cw.shape), schema.TensorType.INT8, q_w, add_buf(cw))
        cb_idx = add_tensor(f'cb_{si}', [classes], schema.TensorType.INT32, q_b, add_buf(cb))
        c_out = add_tensor(f'c_nhwc_{si}', [1, h, w, classes], schema.TensorType.INT8, q_logit)
        c_nchw = add_tensor(f'c_nchw_{si}', [1, classes, h, w], schema.TensorType.INT8, q_logit)
        c_shape = add_tensor(f'c_shape_{si}', [3], schema.TensorType.INT32, None, add_buf(np.array([1, classes, hw], dtype=np.int32)))
        c_flat = add_tensor(f'c_flat_{si}', [1, classes, hw], schema.TensorType.INT8, q_logit)

        conv_c = schema.OperatorT()
        conv_c.opcodeIndex = 0
        conv_c.inputs = np.array([in_idx, cw_idx, cb_idx], dtype=np.int32)
        conv_c.outputs = np.array([c_out], dtype=np.int32)
        conv_c.builtinOptionsType = schema.BuiltinOptions.Conv2DOptions
        conv_c.builtinOptions = schema.Conv2DOptionsT()
        conv_c.builtinOptions.padding = schema.Padding.VALID
        conv_c.builtinOptions.strideW = stride
        conv_c.builtinOptions.strideH = stride
        graph.operators.append(conv_c)

        tr_c = schema.OperatorT()
        tr_c.opcodeIndex = 1
        tr_c.inputs = np.array([c_out, perm_idx], dtype=np.int32)
        tr_c.outputs = np.array([c_nchw], dtype=np.int32)
        graph.operators.append(tr_c)

        rs_c = schema.OperatorT()
        rs_c.opcodeIndex = 2
        rs_c.inputs = np.array([c_nchw, c_shape], dtype=np.int32)
        rs_c.outputs = np.array([c_flat], dtype=np.int32)
        graph.operators.append(rs_c)
        cls_flats.append(c_flat)

    box_all = add_tensor('box_all', [1, box_ch, total_anchors], schema.TensorType.INT8, q_prob)
    cat_b = schema.OperatorT()
    cat_b.opcodeIndex = 3
    cat_b.inputs = np.array(box_flats, dtype=np.int32)
    cat_b.outputs = np.array([box_all], dtype=np.int32)
    cat_b.builtinOptionsType = schema.BuiltinOptions.ConcatenationOptions
    cat_b.builtinOptions = schema.ConcatenationOptionsT()
    cat_b.builtinOptions.axis = 2
    graph.operators.append(cat_b)

    cls_all = add_tensor('cls_all', [1, classes, total_anchors], schema.TensorType.INT8, q_logit)
    cat_c = schema.OperatorT()
    cat_c.opcodeIndex = 3
    cat_c.inputs = np.array(cls_flats, dtype=np.int32)
    cat_c.outputs = np.array([cls_all], dtype=np.int32)
    cat_c.builtinOptionsType = schema.BuiltinOptions.ConcatenationOptions
    cat_c.builtinOptions = schema.ConcatenationOptionsT()
    cat_c.builtinOptions.axis = 2
    graph.operators.append(cat_c)

    cls_sig = add_tensor('cls_sig', [1, classes, total_anchors], schema.TensorType.INT8, q_prob)
    sig_op = schema.OperatorT()
    sig_op.opcodeIndex = 4
    sig_op.inputs = np.array([cls_all], dtype=np.int32)
    sig_op.outputs = np.array([cls_sig], dtype=np.int32)
    graph.operators.append(sig_op)

    out_3d = add_tensor('out_3d', [1, box_ch + classes, total_anchors], schema.TensorType.INT8, q_prob)
    cat_out = schema.OperatorT()
    cat_out.opcodeIndex = 3
    cat_out.inputs = np.array([box_all, cls_sig], dtype=np.int32)
    cat_out.outputs = np.array([out_3d], dtype=np.int32)
    cat_out.builtinOptionsType = schema.BuiltinOptions.ConcatenationOptions
    cat_out.builtinOptions = schema.ConcatenationOptionsT()
    cat_out.builtinOptions.axis = 1
    graph.operators.append(cat_out)

    out_4d_shape = add_tensor('out_4d_shape', [4], schema.TensorType.INT32, None,
                              add_buf(np.array([1, 1, box_ch + classes, total_anchors], dtype=np.int32)))
    out_4d = add_tensor('output0', [1, 1, box_ch + classes, total_anchors], schema.TensorType.INT8, q_prob)
    rs_out = schema.OperatorT()
    rs_out.opcodeIndex = 2
    rs_out.inputs = np.array([out_3d, out_4d_shape], dtype=np.int32)
    rs_out.outputs = np.array([out_4d], dtype=np.int32)
    graph.operators.append(rs_out)

    graph.inputs = np.array([in_idx], dtype=np.int32)
    graph.outputs = np.array([out_4d], dtype=np.int32)
    model.subgraphs = [graph]

    builder = flatbuffers.Builder(0)
    offset = model.Pack(builder)
    builder.Finish(offset, file_identifier=b'TFL3')
    return bytes(builder.Output())


class TestRoundingAndLetterbox(unittest.TestCase):
    def test_round_half_up_matches_java_math_round(self):
        # Java Math.round(x) == floor(x + 0.5), NOT banker's round-to-even.
        self.assertEqual(quantize_yolo.round_half_up(0.5), 1)
        self.assertEqual(quantize_yolo.round_half_up(1.5), 2)
        self.assertEqual(quantize_yolo.round_half_up(2.5), 3)
        self.assertEqual(quantize_yolo.round_half_up(3.5), 4)
        self.assertEqual(quantize_yolo.round_half_up(2.49999), 2)

    def test_quantize_input_uses_half_up_not_bankers(self):
        # Use power-of-two scale so 0.5, 2.5, 3.5 multiples are exact in float32.
        scale = 1.0 / 256.0
        zero = -128
        # 2.5 / scale == 2.5 -> half-up yields -128 + 3 = -125 (np.rint would yield -126).
        sample = np.array([0.0, 0.5 * scale, 2.5 * scale, 3.5 * scale, 1.0, 2.0], dtype=np.float32)
        actual = quantize_yolo.quantize_input(sample, scale, zero, np.int8)
        expected = np.array([-128, -127, -125, -124, 127, 127], dtype=np.int8)
        np.testing.assert_array_equal(actual, expected)
        # Also verify exact 0..255 identity under float32 1/255 scale matching NpuDetector.java.
        s255 = float(np.float32(1.0 / 255.0))
        rgb = (np.arange(256, dtype=np.float32) / np.float32(255.0))
        q255 = quantize_yolo.quantize_input(rgb, s255, -128, np.int8)
        np.testing.assert_array_equal(q255, np.arange(-128, 128, dtype=np.int8))

    def test_letterbox_half_up_and_padding(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Width=640, Height=201 -> size=320 => ratio=0.5 => rh = round_half_up(100.5) == 101!
            img = np.full((201, 640, 3), 200, dtype=np.uint8)
            img_path = Path(tmp) / 'tie.png'
            img_path.write_bytes(tf.io.encode_png(img).numpy())
            tensor, geom = quantize_yolo.letterbox(img_path, 320)
            self.assertEqual(tensor.shape, (1, 320, 320, 3))
            self.assertEqual(geom, (640, 201, 320, 101, 0, 109))
            self.assertAlmostEqual(float(tensor[0, 0, 0, 0]), 114.0 / 255.0, places=5)
            self.assertAlmostEqual(float(tensor[0, 160, 160, 0]), 200.0 / 255.0, places=5)

    def test_no_inconsistent_rounding_in_pipeline_scripts(self):
        self.assertNotIn('np.rint', _normalized_text(TOOLS_DIR / 'validate_export.py'))
        self.assertNotIn('round(source_width', _normalized_text(TOOLS_DIR / 'convert_model.py'))
        self.assertNotIn('round(source_height', _normalized_text(TOOLS_DIR / 'convert_model.py'))

    def test_dataset_split_disjoint(self):
        if not COCO128_IMAGES_DIR.is_dir():
            self.skipTest('COCO128 images directory not present')
        calib, eval_imgs = quantize_yolo.dataset_split(COCO128_IMAGES_DIR)
        self.assertEqual(len(calib), 96)
        self.assertEqual(len(eval_imgs), 32)
        self.assertEqual(len(set(calib) & set(eval_imgs)), 0)


class TestNeuronHeadSigmoid(unittest.TestCase):
    def _assert_no_rank3_logistic_and_no_floats(self, content):
        model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(content, 0))
        graph = model.subgraphs[0]
        codes = [c.builtinCode for c in model.operatorCodes]
        non4d = [
            (i, [int(d) for d in graph.tensors[op.inputs[0]].shape])
            for i, op in enumerate(graph.operators)
            if codes[op.opcodeIndex] == schema.BuiltinOperator.LOGISTIC
            and len(graph.tensors[op.inputs[0]].shape) != 4
        ]
        self.assertEqual(non4d, [], f'Found non-4D LOGISTIC ops: {non4d}')
        it = tf.lite.Interpreter(model_content=content, num_threads=1)
        it.allocate_tensors()
        floats = [t['name'] for t in it.get_tensor_details() if np.issubdtype(t['dtype'], np.floating)]
        self.assertEqual(floats, [])
        max_rank = max(len(t['shape']) for t in it.get_tensor_details())
        self.assertLessEqual(max_rank, 4)

    def test_synthetic_separate_head_transform_bit_exact(self):
        orig = _build_synthetic_separate_head_tflite(classes=80, box_ch=4)
        fixed, report = fix_neuron_int8.stabilize_head_sigmoid(orig)
        self.assertTrue(report['applied'])
        self.assertEqual(report['head_count'], 3)
        json.dumps(report)  # Must be JSON-serializable (no np.int32).
        self._assert_no_rank3_logistic_and_no_floats(fixed)

        # Bit-exact INT8 output verification.
        it_o = tf.lite.Interpreter(model_content=orig, num_threads=1); it_o.allocate_tensors()
        it_f = tf.lite.Interpreter(model_content=fixed, num_threads=1); it_f.allocate_tensors()
        rng = np.random.default_rng(123)
        sample = rng.integers(-128, 128, size=(1, 4, 4, 3), dtype=np.int8)
        it_o.set_tensor(it_o.get_input_details()[0]['index'], sample); it_o.invoke()
        it_f.set_tensor(it_f.get_input_details()[0]['index'], sample); it_f.invoke()
        np.testing.assert_array_equal(
            it_o.get_tensor(it_o.get_output_details()[0]['index']),
            it_f.get_tensor(it_f.get_output_details()[0]['index']),
        )
        # Idempotence check.
        fixed2, rep2 = fix_neuron_int8.stabilize_head_sigmoid(fixed)
        self.assertFalse(rep2['applied'])
        self.assertEqual(fixed2, fixed)

    def test_synthetic_shared_class_logits_raises_explicitly(self):
        orig = _build_synthetic_separate_head_tflite(classes=80, box_ch=4)
        model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(orig, 0))
        graph = model.subgraphs[0]
        # Add a second consumer reading the class logits tensor before LOGISTIC.
        codes = [c.builtinCode for c in model.operatorCodes]
        log_op = next(op for op in graph.operators if codes[op.opcodeIndex] == schema.BuiltinOperator.LOGISTIC)
        cls_src = int(log_op.inputs[0])
        dummy_out = copy.deepcopy(graph.tensors[cls_src])
        dummy_out.name = b'shared_consumer_out'
        dummy_idx = len(graph.tensors)
        graph.tensors.append(dummy_out)
        extra = copy.deepcopy(log_op)
        extra.opcodeIndex = next(i for i, c in enumerate(codes) if c == schema.BuiltinOperator.RESHAPE)
        shape_const = copy.deepcopy(graph.tensors[graph.operators[-1].inputs[1]])
        extra.inputs = np.array([cls_src, int(graph.operators[2].inputs[1])], dtype=np.int32)
        extra.outputs = np.array([dummy_idx], dtype=np.int32)
        graph.operators.append(extra)
        builder = flatbuffers.Builder(0)
        offset = model.Pack(builder)
        builder.Finish(offset, file_identifier=b'TFL3')
        with self.assertRaises(ValueError):
            fix_neuron_int8.stabilize_head_sigmoid(bytes(builder.Output()))

    def test_real_yolov8s_combined_head_fix_bit_exact(self):
        v8s_path = RELEASE_MODELS_DIR / 'yolov8s_320_4d_norm_channels_int8.tflite'
        if not v8s_path.is_file():
            self.skipTest(f'Release model not present: {v8s_path}')
        orig = v8s_path.read_bytes()
        fixed, report = fix_neuron_int8.stabilize_head_sigmoid(orig)
        self.assertTrue(report['applied'])
        self.assertEqual(report['topology'], 'combined_box_class_slice')
        self.assertTrue(report['box_path_decoupled'])
        self.assertEqual(report['head_count'], 3)
        self.assertEqual(report['output_shape'], [1, 84, 2100])
        json.dumps(report)
        self._assert_no_rank3_logistic_and_no_floats(fixed)

        # Check all 3 4D class LOGISTIC shapes explicitly.
        model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(fixed, 0))
        graph = model.subgraphs[0]
        codes = [c.builtinCode for c in model.operatorCodes]
        cls_shapes = sorted(
            [int(d) for d in graph.tensors[op.inputs[0]].shape]
            for op in graph.operators
            if codes[op.opcodeIndex] == schema.BuiltinOperator.LOGISTIC
            and int(graph.tensors[op.inputs[0]].shape[3]) == 80
        )
        self.assertEqual(cls_shapes, [[1, 10, 10, 80], [1, 20, 20, 80], [1, 40, 40, 80]])

        # Verify bit-exact output on real images (or synthetic if dataset missing).
        it_o = tf.lite.Interpreter(model_content=orig, num_threads=1); it_o.allocate_tensors()
        it_f = tf.lite.Interpreter(model_content=fixed, num_threads=1); it_f.allocate_tensors()
        in_o, out_o = it_o.get_input_details()[0], it_o.get_output_details()[0]
        in_f, out_f = it_f.get_input_details()[0], it_f.get_output_details()[0]
        self.assertEqual(in_o['shape'].tolist(), in_f['shape'].tolist())
        self.assertEqual(out_o['shape'].tolist(), out_f['shape'].tolist())
        self.assertEqual(in_o['quantization'], in_f['quantization'])
        self.assertEqual(out_o['quantization'], out_f['quantization'])

        test_inputs = []
        if COCO128_IMAGES_DIR.is_dir():
            _, eval_imgs = quantize_yolo.dataset_split(COCO128_IMAGES_DIR)
            for p in eval_imgs[:4]:
                x, _ = quantize_yolo.letterbox(p, 320)
                test_inputs.append(quantize_yolo.quantize_input(x, *in_o['quantization'], in_o['dtype']))
        else:
            rng = np.random.default_rng(42)
            test_inputs.append(rng.integers(-128, 128, size=(1, 320, 320, 3), dtype=np.int8))
        for inp in test_inputs:
            it_o.set_tensor(in_o['index'], inp); it_o.invoke()
            it_f.set_tensor(in_f['index'], inp); it_f.invoke()
            np.testing.assert_array_equal(it_o.get_tensor(out_o['index']), it_f.get_tensor(out_f['index']))

        # Idempotent on second call.
        fixed2, rep2 = fix_neuron_int8.stabilize_head_sigmoid(fixed)
        self.assertFalse(rep2['applied'])
        self.assertEqual(fixed2, fixed)

    def test_release_separate_head_and_v5_models_clean(self):
        if not RELEASE_MODELS_DIR.is_dir():
            self.skipTest('Release models directory not present')
        for name in (
            'yolov8n_320_4d_norm_channels_headsigmoid_int8.tflite',
            'yolo26n_320_4d_norm_channels_headsigmoid_int8.tflite',
            'yolo26s_320_4d_norm_channels_headsigmoid_int8.tflite',
            'yolov5n_320_4d_norm_rows_int8.tflite',
            'yolov5s_320_4d_norm_rows_int8.tflite',
        ):
            path = RELEASE_MODELS_DIR / name
            if not path.is_file():
                continue
            raw = path.read_bytes()
            out, rep = fix_neuron_int8.stabilize_head_sigmoid(raw)
            self.assertFalse(rep['applied'], f'Expected no-op on {name}')
            self.assertEqual(out, raw)
            self._assert_no_rank3_logistic_and_no_floats(out)


class TestOnnxAdapters(unittest.TestCase):
    def _check_onnx_parity(self, orig_path, adapted_model, size):
        sess_orig = ort.InferenceSession(str(orig_path), providers=['CPUExecutionProvider'])
        sess_new = ort.InferenceSession(adapted_model.SerializeToString(), providers=['CPUExecutionProvider'])
        rng = np.random.default_rng(9)
        sample = rng.random((1, 3, size, size), dtype=np.float32)
        y_orig = sess_orig.run(None, {sess_orig.get_inputs()[0].name: sample})[0]
        y_new = sess_new.run(None, {sess_new.get_inputs()[0].name: sample})[0]
        self.assertEqual(list(y_new.shape), [1, 1, 84, sum((size // s) ** 2 for s in (8, 16, 32))])
        y_new_3d = y_new[:, 0].copy()
        y_new_3d[:, :4, :] *= size
        box_err = float(np.max(np.abs(y_new_3d[:, :4, :] - y_orig[:, :4, :])))
        score_err = float(np.max(np.abs(y_new_3d[:, 4:, :] - y_orig[:, 4:, :])))
        self.assertLess(box_err, 1e-3, f'Box parity error too large: {box_err}')
        self.assertLess(score_err, 1e-5, f'Score parity error too large: {score_err}')

    def test_yolov8s_decouple_and_normalized_decode_parity(self):
        onnx_path = REPO_ROOT / 'models' / 'exporter-v063-v8s-320' / 'yolov8s_320.onnx'
        if not onnx_path.is_file():
            self.skipTest(f'ONNX not present: {onnx_path}')
        graph, valid = simplify(onnx.load(str(onnx_path)))
        self.assertTrue(valid)
        adapter = convert_model.yolo_v8_output_adapter(graph, 320, normalize=True, rank4=True, classes=80)
        self.assertTrue(adapter['decoupled_combined_head'])
        self.assertTrue(adapter['normalized_algebra'])
        self.assertIsNone(convert_model.yolo_v8_layout_replacements(Path(tempfile.gettempdir()), adapter))
        # Ensure combined Split_1 is removed.
        split_names = [n.name for n in graph.graph.node if n.op_type == 'Split' and '/model.22/Split' in n.name]
        self.assertEqual(split_names, [])
        self._check_onnx_parity(onnx_path, graph, 320)

    def test_yolov8n_normalized_decode_parity(self):
        onnx_path = REPO_ROOT / 'models' / 'exporter-v063-v8n-320' / 'yolov8n_320.onnx'
        if not onnx_path.is_file():
            self.skipTest(f'ONNX not present: {onnx_path}')
        graph, valid = simplify(onnx.load(str(onnx_path)))
        self.assertTrue(valid)
        adapter = convert_model.yolo_v8_output_adapter(graph, 320, normalize=True, rank4=True, classes=80)
        self.assertFalse(adapter['decoupled_combined_head'])
        self.assertTrue(adapter['normalized_algebra'])
        self._check_onnx_parity(onnx_path, graph, 320)

    def test_yolo26s_normalized_decode_parity(self):
        onnx_path = REPO_ROOT / 'models' / 'exporter-v063-26s-320' / 'yolo26s_320.onnx'
        if not onnx_path.is_file():
            self.skipTest(f'ONNX not present: {onnx_path}')
        graph, valid = simplify(onnx.load(str(onnx_path)))
        self.assertTrue(valid)
        adapter = convert_model.yolo26_output_adapter(graph, 320, normalize=True, rank4=True, classes=80)
        self.assertTrue(adapter['normalized_algebra'])
        self.assertIsNone(convert_model.yolo26_layout_replacements(Path(tempfile.gettempdir()), True, adapter))
        self._check_onnx_parity(onnx_path, graph, 320)

    def test_yolo26n_normalized_decode_parity(self):
        onnx_path = REPO_ROOT / 'models' / 'yolo26n-320-mediatek' / 'yolo26n_320.onnx'
        if not onnx_path.is_file():
            self.skipTest(f'ONNX not present: {onnx_path}')
        graph, valid = simplify(onnx.load(str(onnx_path)))
        self.assertTrue(valid)
        adapter = convert_model.yolo26_output_adapter(graph, 320, normalize=True, rank4=True, classes=80)
        self.assertTrue(adapter['normalized_algebra'])
        self.assertIsNone(convert_model.yolo26_layout_replacements(Path(tempfile.gettempdir()), True, adapter))
        self._check_onnx_parity(onnx_path, graph, 320)


class TestExporterContractsAndSync(unittest.TestCase):
    def test_model_exporter_default_granularity_is_per_tensor(self):
        args = model_exporter.parser().parse_args(['--output', 'out'])
        self.assertEqual(args.weight_granularity, 'per-tensor')
        args_pc = model_exporter.parser().parse_args(['--output', 'out', '--weight-granularity', 'per-channel'])
        self.assertEqual(args_pc.weight_granularity, 'per-channel')

    def test_gui_smoke_test_both_copies(self):
        for script in (TOOLS_DIR / 'model_exporter_gui.py', STANDALONE_TOOLS_DIR / 'model_exporter_gui.py'):
            if not script.is_file():
                continue
            proc = subprocess.run(
                [sys.executable, str(script), '--smoke-test'],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(proc.returncode, 0, f'GUI smoke test failed for {script}: {proc.stderr}')
            self.assertIn('GUI_SMOKE_TEST_PASS', proc.stdout)

    def test_tools_and_standalone_model_exporter_in_sync(self):
        if not STANDALONE_TOOLS_DIR.is_dir():
            self.skipTest('Standalone model-exporter/tools directory not present')
        exact_sync_files = (
            'fix_neuron_int8.py',
            'quantize_yolo.py',
            'convert_model.py',
            'export_precisions.py',
            'validate_export.py',
            'evaluate_yolo.py',
        )
        for name in exact_sync_files:
            self.assertEqual(
                _normalized_text(TOOLS_DIR / name),
                _normalized_text(STANDALONE_TOOLS_DIR / name),
                f'{name} is out of sync between tools/ and model-exporter/tools/',
            )
        # model_exporter.py & model_exporter_gui.py preserve intentional standalone title/docstring prefix only.
        me_a = _normalized_text(TOOLS_DIR / 'model_exporter.py').replace('"""FYDNN YOLOv5', '"""YOLOv5', 1)
        me_b = _normalized_text(STANDALONE_TOOLS_DIR / 'model_exporter.py')
        self.assertEqual(me_a, me_b, 'model_exporter.py has unexpected drift beyond standalone docstring')

        gui_a = _normalized_text(TOOLS_DIR / 'model_exporter_gui.py').replace("self.title('FYDNN ", "self.title('", 1)
        gui_b = _normalized_text(STANDALONE_TOOLS_DIR / 'model_exporter_gui.py')
        self.assertEqual(gui_a, gui_b, 'model_exporter_gui.py has unexpected drift beyond standalone title')


if __name__ == '__main__':
    unittest.main(verbosity=2)
