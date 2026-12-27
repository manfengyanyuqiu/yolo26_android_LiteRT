"""Full-integer PTQ with real RGB images and the app's letterbox convention."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import tensorflow as tf


def round_half_up(value):
    """Match Java Math.round(x) == floor(x + 0.5) used by NpuDetector.java."""
    return int(math.floor(float(value) + 0.5))


def quantize_input(sample, scale, zero_point, dtype):
    """Quantize float [0, 1] RGB input using float32 half-up rounding matching Android."""
    limits = np.iinfo(dtype)
    scaled = np.asarray(sample, dtype=np.float32) / np.float32(scale)
    quantized = np.floor(scaled + np.float32(0.5)) + np.int32(zero_point)
    return np.clip(quantized, limits.min, limits.max).astype(dtype)


def letterbox(path, size):
    image = tf.io.decode_image(Path(path).read_bytes(), channels=3, expand_animations=False)
    h, w = int(image.shape[0]), int(image.shape[1])
    ratio = min(size / w, size / h)
    rw, rh = max(1, round_half_up(w * ratio)), max(1, round_half_up(h * ratio))
    px, py = (size - rw) // 2, (size - rh) // 2
    resized = tf.image.resize(tf.cast(image, tf.float32) / 255.0, [rh, rw])[None]
    return tf.pad(resized, [[0, 0], [py, size - rh - py], [px, size - rw - px], [0, 0]],
                  constant_values=114 / 255.0).numpy(), (w, h, rw, rh, px, py)


def dataset_split(directory):
    images = sorted(p for p in Path(directory).glob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    if len(images) < 32:
        raise ValueError('At least 32 real calibration/evaluation images required')
    # Deterministic disjoint split: 96 calibration / 32 evaluation for COCO128.
    evaluation = images[::4]
    calibration = [p for p in images if p not in set(evaluation)]
    return calibration, evaluation


def _build_box_clipped_converter(saved_model, probe_sample, clip_min=0.0, clip_max=1.0):
    """Clip normalized box coordinates to [0, 1] before final Concat for INT8 only.

    Keeping box clipping inside INT8 PTQ preserves exact FP32/FP16 parity while
    preventing out-of-frame background box predictions (> 1.0 or < 0.0) from
    inflating the shared INT8 output quantization scale. Uses tf.clip_by_value
    (MINIMUM then RELU) so TFLite propagates the [0, 1] range into box decode.
    """
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

    loaded = tf.saved_model.load(str(saved_model))
    if 'serving_default' not in loaded.signatures:
        return (tf.lite.TFLiteConverter.from_saved_model(str(saved_model)),
                {'applied': False, 'reason': 'SavedModel lacks serving_default signature'})
    frozen = convert_variables_to_constants_v2(loaded.signatures['serving_default'])
    # Verify coordinates look normalized on a real calibration image before clipping.
    probe_out = frozen(tf.constant(probe_sample, dtype=tf.float32))[0].numpy()
    squeezed = np.squeeze(probe_out, axis=1 if probe_out.ndim == 4 and probe_out.shape[1] == 1 else
                          3 if probe_out.ndim == 4 and probe_out.shape[3] == 1 else None)
    if squeezed.ndim != 3:
        return (tf.lite.TFLiteConverter.from_saved_model(str(saved_model)),
                {'applied': False, 'reason': f'Unexpected decoded output shape {probe_out.shape}'})
    sample_boxes = squeezed[:, :4, :] if squeezed.shape[1] < squeezed.shape[2] else squeezed[:, :, :4]
    if float(np.max(np.abs(sample_boxes))) > 4.0:
        return (tf.lite.TFLiteConverter.from_saved_model(str(saved_model)),
                {'applied': False, 'reason': 'Box coordinates appear unnormalized; skipping [0, 1] clip'})

    cur = frozen.outputs[0]
    while cur.op.type in ('Identity', 'Reshape', 'ExpandDims'):
        cur = cur.op.inputs[0]

    target_inputs = []
    layout = None
    if cur.op.type == 'ConcatV2' and len(cur.op.inputs) == 3:
        box_t, score_t = cur.op.inputs[0], cur.op.inputs[1]
        if (box_t.shape.rank == 3 and box_t.shape[1] == 4
                and score_t.shape.rank == 3 and score_t.shape[1] is not None and score_t.shape[1] > 0):
            target_inputs.append((cur.op.name, 0, box_t.name, box_t.shape.as_list()))
            layout = 'CHANNELS'
    elif cur.op.type == 'ConcatV2' and len(cur.op.inputs) == 4:
        matched_scales = []
        for scale_t in cur.op.inputs[:3]:
            st = scale_t
            while st.op.type in ('Identity', 'Reshape', 'Transpose'):
                st = st.op.inputs[0]
            if (st.op.type == 'ConcatV2' and len(st.op.inputs) == 4
                    and st.op.inputs[0].shape[-1] == 2 and st.op.inputs[1].shape[-1] == 2):
                matched_scales.append((st.op.name, 0, st.op.inputs[0].name, st.op.inputs[0].shape.as_list()))
                matched_scales.append((st.op.name, 1, st.op.inputs[1].name, st.op.inputs[1].shape.as_list()))
        if len(matched_scales) == 6:
            target_inputs = matched_scales
            layout = 'ROWS'

    if not target_inputs:
        return (tf.lite.TFLiteConverter.from_saved_model(str(saved_model)),
                {'applied': False, 'reason': 'No normalized box concatenation matched'})

    graph_def = frozen.graph.as_graph_def(add_shapes=True)
    by_node = {}
    for cname, idx, tname, shape in target_inputs:
        by_node.setdefault(cname, []).append((idx, tname, shape))
    new_nodes = []
    for node in graph_def.node:
        if node.name in by_node:
            for idx, tname, shape in by_node[node.name]:
                sub = tf.Graph()
                with sub.as_default():
                    ph = tf.compat.v1.placeholder(tf.float32, shape, name='in_box')
                    with tf.name_scope(f'fydnn_int8_box_clip_{len(new_nodes)}_{idx}'):
                        clipped = tf.clip_by_value(ph, clip_min, clip_max, name='clipped')
                for added in sub.as_graph_def(add_shapes=True).node:
                    if added.op == 'Placeholder':
                        continue
                    for i, val in enumerate(added.input):
                        if val == 'in_box':
                            added.input[i] = tname
                    new_nodes.append(added)
                node.input[idx] = clipped.name
        new_nodes.append(node)
    del graph_def.node[:]
    graph_def.node.extend(new_nodes)

    wrapped = tf.compat.v1.wrap_function(lambda: tf.import_graph_def(graph_def, name=''), [])
    in_t = wrapped.graph.get_tensor_by_name(frozen.inputs[0].name)
    out_t = wrapped.graph.get_tensor_by_name(frozen.outputs[0].name)
    pruned = wrapped.prune(in_t, out_t)
    in_shape = frozen.inputs[0].shape.as_list()

    class ClippedModule(tf.Module):
        @tf.function(input_signature=[tf.TensorSpec(in_shape, tf.float32, name='images')])
        def serve(self, images):
            return {'output0': pruned(images)}

    module = ClippedModule()
    converter = tf.lite.TFLiteConverter.from_concrete_functions(
        [module.serve.get_concrete_function()], module)
    return converter, {
        'applied': True,
        'layout': layout,
        'bounds': [float(clip_min), float(clip_max)],
        'clipped_inputs': len(target_inputs),
    }


def quantize(saved_model, destination, directory, size, disable_per_channel=False,
             neuron_head_sigmoid=False, clip_boxes=True):
    calibration, evaluation = dataset_split(directory)
    calibration_samples = [letterbox(image, size)[0] for image in calibration]

    def representative():
        for sample in calibration_samples:
            yield [sample]

    clip_report = {'applied': False, 'reason': 'INT8 box clipping not requested'}
    if clip_boxes:
        converter, clip_report = _build_box_clipped_converter(saved_model, calibration_samples[0])
    else:
        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    # LiteRT 2.3.0 MediaTek Neuron 9.0.11 rejects per-channel convolution scales
    # (operand_map.cc: Failed to set symmetric/general per-channel quant params).
    # Keep per-tensor selectable so Neuron builds stay compatible while allowing
    # per-channel exports on supporting backends.
    converter._experimental_disable_per_channel = disable_per_channel
    converted = converter.convert()
    sigmoid_report = {'applied': False, 'reason': 'Neuron class-head transform not requested'}
    if neuron_head_sigmoid:
        from fix_neuron_int8 import stabilize_head_sigmoid
        converted, sigmoid_report = stabilize_head_sigmoid(converted)
    # Reject float islands in the actual flatbuffer (int32 shape/bias tensors are normal).
    interpreter = tf.lite.Interpreter(model_content=converted, num_threads=1)
    interpreter.allocate_tensors()
    float_tensors = [t['name'] for t in interpreter.get_tensor_details()
                     if np.issubdtype(t['dtype'], np.floating)]
    if float_tensors:
        raise ValueError(f'Full INT8 conversion left float tensors: {float_tensors}')
    destination.write_bytes(converted)
    report = {
        'file': destination.name, 'sha256': hashlib.sha256(converted).hexdigest(),
        'method': ('TFLite full integer post-training quantization; per-tensor weights'
                   if disable_per_channel else
                   'TFLite full integer post-training quantization; per-channel weights'),
        'weight_quantization_granularity': 'per_tensor' if disable_per_channel else 'per_channel',
        'int8_box_clip': clip_report,
        'neuron_class_sigmoid': sigmoid_report,
        'dataset': str(Path(directory).resolve()),
        'calibration_images': [{'file': p.name, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in calibration],
        'evaluation_images': [p.name for p in evaluation], 'float_tensor_count': len(float_tensors),
    }
    for key, tensors in [('input', interpreter.get_input_details()), ('output', interpreter.get_output_details())]:
        report[key] = [{'shape': t['shape'].tolist(), 'dtype': str(t['dtype']),
                        'scale': t['quantization'][0], 'zero_point': t['quantization'][1]} for t in tensors]
    report['int8_tensor_count'] = sum(
        t['dtype'] == np.int8 for t in interpreter.get_tensor_details())
    report['per_channel_quantized_tensor_count'] = sum(
        len(t['quantization_parameters']['scales']) > 1
        for t in interpreter.get_tensor_details())
    destination.with_suffix('.quantization.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ('calibration_images', 'evaluation_images')}), flush=True)
