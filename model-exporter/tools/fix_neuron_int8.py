"""Keep YOLO class Sigmoid in NHWC heads for MediaTek Neuron INT8 execution.

Elementwise Sigmoid commutes with reshape, transpose and concatenation. Move it
to each final class convolution, preserving all input/output quantization and
the public model contract. Supports both separate class-head graphs (YOLOv8n,
YOLO26n/s) and combined box/class STRIDED_SLICE head graphs (YOLOv8s).
Unsupported/shared graph paths fail explicitly.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import flatbuffers
import numpy as np
from tensorflow.lite.python import schema_py_generated as schema


def _same_quant(a, b):
    if a is None or b is None:
        return False
    if a.scale is None or b.scale is None or a.zeroPoint is None or b.zeroPoint is None:
        return False
    return (np.array_equal(a.scale, b.scale)
            and np.array_equal(a.zeroPoint, b.zeroPoint))


def _read_int32_const(model, tensor):
    if tensor.type != schema.TensorType.INT32:
        raise ValueError(f'Expected INT32 constant tensor, got type {tensor.type}')
    buf = model.buffers[tensor.buffer].data
    if buf is None or len(buf) == 0:
        raise ValueError('Expected populated INT32 constant buffer')
    return np.frombuffer(bytes(buf), dtype=np.int32).tolist()


def _parse_axis1_slice(model, graph, op):
    """Parse a rank-3 STRIDED_SLICE selecting [:, start:end, :] with unit stride."""
    if len(op.inputs) < 4 or op.builtinOptions is None:
        raise ValueError('Unsupported STRIDED_SLICE structure')
    opts = op.builtinOptions
    if opts.ellipsisMask or opts.newAxisMask or opts.shrinkAxisMask:
        raise ValueError('Unsupported STRIDED_SLICE axis masks')
    src = graph.tensors[int(op.inputs[0])]
    if len(src.shape) != 3:
        raise ValueError(f'Expected rank-3 STRIDED_SLICE input, got {list(src.shape)}')
    begin = _read_int32_const(model, graph.tensors[int(op.inputs[1])])
    end = _read_int32_const(model, graph.tensors[int(op.inputs[2])])
    strides = _read_int32_const(model, graph.tensors[int(op.inputs[3])])
    if len(begin) != 3 or len(end) != 3 or strides != [1, 1, 1]:
        raise ValueError(f'Unsupported STRIDED_SLICE parameters: {begin}, {end}, {strides}')
    for axis in (0, 2):
        dim = int(src.shape[axis])
        b_ok = bool(opts.beginMask & (1 << axis)) or begin[axis] == 0
        e_ok = bool(opts.endMask & (1 << axis)) or end[axis] == dim
        if not (b_ok and e_ok):
            raise ValueError(f'STRIDED_SLICE restricts non-channel axis {axis}')
    ch_dim = int(src.shape[1])
    start = 0 if (opts.beginMask & 2) else begin[1]
    stop = ch_dim if (opts.endMask & 2) else end[1]
    if start < 0:
        start += ch_dim
    if stop < 0:
        stop += ch_dim
    if not (0 <= start < stop <= ch_dim):
        raise ValueError(f'Invalid STRIDED_SLICE channel bounds [{start}, {stop}) for {ch_dim}')
    return start, stop


def _make_tensor(graph, name, shape, ttype, quantization=None, buffer_idx=0):
    tensor = schema.TensorT()
    tensor.shape = np.array(shape, dtype=np.int32)
    tensor.type = ttype
    tensor.buffer = buffer_idx
    tensor.name = name if isinstance(name, bytes) else name.encode('utf-8')
    if quantization is not None:
        tensor.quantization = copy.deepcopy(quantization)
    idx = len(graph.tensors)
    graph.tensors.append(tensor)
    return idx


def _make_int32_const(model, graph, name, values):
    arr = np.array(values, dtype=np.int32)
    buf = schema.BufferT()
    buf.data = np.frombuffer(arr.tobytes(), dtype=np.uint8).copy()
    buf_idx = len(model.buffers)
    model.buffers.append(buf)
    return _make_tensor(graph, name, [len(values)], schema.TensorType.INT32, None, buf_idx)


def _stabilize_combined_head_sigmoid(content, model, graph, codes, shape, target,
                                     source, destination, source_op, producers):
    """Move rank-3 class LOGISTIC to 4D NHWC class CONV_2D heads when box/class were merged."""
    quantization = graph.tensors[destination].quantization
    source_quantization = graph.tensors[source].quantization
    classes = int(graph.tensors[source].shape[1])
    anchors = int(graph.tensors[source].shape[2])

    merged_idx = int(source_op.inputs[0])
    merged_tensor = graph.tensors[merged_idx]
    if (len(merged_tensor.shape) != 3 or int(merged_tensor.shape[0]) != 1
            or int(merged_tensor.shape[2]) != anchors
            or not _same_quant(merged_tensor.quantization, source_quantization)):
        raise ValueError('Combined head tensor layout/quantization differs from class logits')
    total_ch = int(merged_tensor.shape[1])
    cls_start, cls_end = _parse_axis1_slice(model, graph, source_op)
    if cls_end - cls_start != classes:
        raise ValueError(f'Class slice width {cls_end - cls_start} != {classes}')

    # Verify source (sliced class logits) is consumed only by target LOGISTIC.
    consumers = {}
    for op in graph.operators:
        for idx in op.inputs:
            if int(idx) >= 0:
                consumers.setdefault(int(idx), []).append(op)
    if int(source) in [int(o) for o in graph.outputs] or consumers.get(source) != [target]:
        raise ValueError('Sliced class logits are shared with another graph branch')

    scale_concat = producers.get(merged_idx)
    if (scale_concat is None
            or codes[scale_concat.opcodeIndex] != schema.BuiltinOperator.CONCATENATION):
        raise ValueError('Expected CONCATENATION producing combined box/class tensor')
    cat_axis = scale_concat.builtinOptions.axis if scale_concat.builtinOptions is not None else -1
    if cat_axis not in (2, -1):
        raise ValueError(f'Unexpected scale concatenation axis: {cat_axis}')
    if len(scale_concat.inputs) != 3:
        raise ValueError(f'Expected three detection scales, found {len(scale_concat.inputs)}')

    branches = []
    seen_cls_leaves = set()
    for scale_pos, flat_idx in enumerate(int(i) for i in scale_concat.inputs):
        flat_tensor = graph.tensors[flat_idx]
        if (len(flat_tensor.shape) != 3 or int(flat_tensor.shape[0]) != 1
                or int(flat_tensor.shape[1]) != total_ch
                or not _same_quant(flat_tensor.quantization, source_quantization)):
            raise ValueError('Per-scale flattened tensor layout/quantization mismatch')
        reshape_op = producers.get(flat_idx)
        if reshape_op is None or codes[reshape_op.opcodeIndex] != schema.BuiltinOperator.RESHAPE:
            raise ValueError('Expected RESHAPE feeding combined scale concatenation')
        trans_out_idx = int(reshape_op.inputs[0])
        trans_op = producers.get(trans_out_idx)
        if trans_op is None or codes[trans_op.opcodeIndex] != schema.BuiltinOperator.TRANSPOSE:
            raise ValueError('Expected TRANSPOSE feeding per-scale RESHAPE')
        perm_idx = int(trans_op.inputs[1])
        perm = _read_int32_const(model, graph.tensors[perm_idx])
        if perm != [0, 3, 1, 2]:
            raise ValueError(f'Unexpected per-scale TRANSPOSE permutation: {perm}')
        head_cat_idx = int(trans_op.inputs[0])
        head_cat_tensor = graph.tensors[head_cat_idx]
        if len(head_cat_tensor.shape) != 4 or int(head_cat_tensor.shape[0]) != 1 or int(head_cat_tensor.shape[3]) != total_ch:
            raise ValueError('Expected 4D NHWC combined head tensor')
        h, w = int(head_cat_tensor.shape[1]), int(head_cat_tensor.shape[2])
        if h * w != int(flat_tensor.shape[2]):
            raise ValueError('Per-scale spatial dimensions do not match flattened anchors')
        head_cat_op = producers.get(head_cat_idx)
        if head_cat_op is None or codes[head_cat_op.opcodeIndex] != schema.BuiltinOperator.CONCATENATION:
            raise ValueError('Expected NHWC channel CONCATENATION in combined head')
        hcat_axis = head_cat_op.builtinOptions.axis if head_cat_op.builtinOptions is not None else -1
        if hcat_axis not in (3, -1):
            raise ValueError(f'Unexpected NHWC head concatenation axis: {hcat_axis}')

        # Identify class leaf (and optional single complementary box leaf) by channel offset.
        offset = 0
        cls_leaf_idx = None
        other_inputs = []
        for inp_idx in (int(i) for i in head_cat_op.inputs):
            inp_tensor = graph.tensors[inp_idx]
            if (len(inp_tensor.shape) != 4 or int(inp_tensor.shape[0]) != 1
                    or int(inp_tensor.shape[1]) != h or int(inp_tensor.shape[2]) != w):
                raise ValueError('Combined head input shape mismatch')
            ch = int(inp_tensor.shape[3])
            if offset == cls_start and offset + ch == cls_end:
                cls_leaf_idx = inp_idx
            else:
                other_inputs.append((offset, offset + ch, inp_idx))
            offset += ch
        if offset != total_ch or cls_leaf_idx is None:
            raise ValueError('Class slice bounds do not align with NHWC head concatenation inputs')
        cls_conv_op = producers.get(cls_leaf_idx)
        cls_leaf = graph.tensors[cls_leaf_idx]
        if (cls_conv_op is None
                or codes[cls_conv_op.opcodeIndex] != schema.BuiltinOperator.CONV_2D
                or not _same_quant(cls_leaf.quantization, source_quantization)):
            raise ValueError('Class head convolution layout/quantization differs from merged logits')
        if cls_leaf_idx in seen_cls_leaves:
            raise ValueError('Duplicate class head tensor across scales')
        seen_cls_leaves.add(cls_leaf_idx)
        branches.append({
            'scale_pos': scale_pos, 'h': h, 'w': w, 'hw': h * w,
            'cls_leaf_idx': cls_leaf_idx, 'cls_conv_op': cls_conv_op,
            'other_inputs': other_inputs, 'perm_idx': perm_idx,
            'head_cat_idx': head_cat_idx, 'head_cat_op': head_cat_op,
            'trans_out_idx': trans_out_idx, 'trans_op': trans_op,
            'flat_idx': flat_idx, 'reshape_op': reshape_op,
        })

    # Check if the box branch can also be cleanly decoupled (eliminating dead 144-ch merge & both STRIDED_SLICEs).
    graph_outputs_set = {int(o) for o in graph.outputs}
    merged_consumers = consumers.get(merged_idx, [])
    box_slice_op = None
    box_slice_out = None
    box_ch = None
    decouple_box = False
    if (merged_idx not in graph_outputs_set
            and len(merged_consumers) == 2
            and all(len(b['other_inputs']) == 1 for b in branches)):
        other_cons = [op for op in merged_consumers if op is not source_op]
        if (len(other_cons) == 1
                and codes[other_cons[0].opcodeIndex] == schema.BuiltinOperator.STRIDED_SLICE):
            cand_box_op = other_cons[0]
            try:
                b_start, b_end = _parse_axis1_slice(model, graph, cand_box_op)
            except ValueError:
                b_start, b_end = -1, -1
            cand_box_out = int(cand_box_op.outputs[0])
            op_positions = {id(op): pos for pos, op in enumerate(graph.operators)}
            scale_cat_pos = op_positions[id(scale_concat)]
            intermediates_exclusive = all(
                b['head_cat_idx'] not in graph_outputs_set
                and b['trans_out_idx'] not in graph_outputs_set
                and b['flat_idx'] not in graph_outputs_set
                and consumers.get(b['head_cat_idx']) == [b['trans_op']]
                and consumers.get(b['trans_out_idx']) == [b['reshape_op']]
                and consumers.get(b['flat_idx']) == [scale_concat]
                for b in branches
            )
            box_matches = all(
                b['other_inputs'][0][0] == b_start
                and b['other_inputs'][0][1] == b_end
                and _same_quant(graph.tensors[b['other_inputs'][0][2]].quantization, source_quantization)
                and producers.get(b['other_inputs'][0][2]) is not None
                and op_positions[id(producers[b['other_inputs'][0][2]])] < scale_cat_pos
                for b in branches
            )
            box_out_quant_ok = _same_quant(graph.tensors[cand_box_out].quantization, source_quantization)
            if intermediates_exclusive and box_matches and box_out_quant_ok:
                decouple_box = True
                box_slice_op = cand_box_op
                box_slice_out = cand_box_out
                box_ch = b_end - b_start

    # Build replacement per-scale ops (preserving scale_concat input order).
    cls_flat_outputs = []
    box_flat_outputs = []
    emit_after_cls = {}
    emit_after_box = {}
    for b in branches:
        h, w, hw = b['h'], b['w'], b['hw']
        cls_leaf_idx = b['cls_leaf_idx']
        cls_name = graph.tensors[cls_leaf_idx].name
        cls_sig_idx = _make_tensor(graph, cls_name + b'_neuron_head_sigmoid',
                                   [1, h, w, classes], schema.TensorType.INT8, quantization)
        cls_nchw_idx = _make_tensor(graph, cls_name + b'_neuron_head_sigmoid_nchw',
                                    [1, classes, h, w], schema.TensorType.INT8, quantization)
        cls_flat_idx = _make_tensor(graph, cls_name + b'_neuron_head_sigmoid_flat',
                                    [1, classes, hw], schema.TensorType.INT8, quantization)
        cls_shape_const = _make_int32_const(model, graph, cls_name + b'_neuron_cls_shape',
                                            [1, classes, hw])
        sig_op = copy.deepcopy(target)
        sig_op.inputs = np.array([cls_leaf_idx], dtype=np.int32)
        sig_op.outputs = np.array([cls_sig_idx], dtype=np.int32)

        cls_trans_op = copy.deepcopy(b['trans_op'])
        cls_trans_op.inputs = np.array([cls_sig_idx, b['perm_idx']], dtype=np.int32)
        cls_trans_op.outputs = np.array([cls_nchw_idx], dtype=np.int32)

        cls_reshape_op = copy.deepcopy(b['reshape_op'])
        cls_reshape_op.inputs = np.array([cls_nchw_idx, cls_shape_const], dtype=np.int32)
        cls_reshape_op.outputs = np.array([cls_flat_idx], dtype=np.int32)
        if cls_reshape_op.builtinOptions is not None and hasattr(cls_reshape_op.builtinOptions, 'newShape'):
            cls_reshape_op.builtinOptions.newShape = np.array([1, classes, hw], dtype=np.int32)

        emit_after_cls[id(b['cls_conv_op'])] = [sig_op, cls_trans_op, cls_reshape_op]
        cls_flat_outputs.append(cls_flat_idx)

        if decouple_box:
            box_leaf_idx = b['other_inputs'][0][2]
            box_prod_op = producers[box_leaf_idx]
            box_name = graph.tensors[box_leaf_idx].name
            box_nchw_idx = _make_tensor(graph, box_name + b'_neuron_box_nchw',
                                        [1, box_ch, h, w], schema.TensorType.INT8, source_quantization)
            box_flat_idx = _make_tensor(graph, box_name + b'_neuron_box_flat',
                                        [1, box_ch, hw], schema.TensorType.INT8, source_quantization)
            box_shape_const = _make_int32_const(model, graph, box_name + b'_neuron_box_shape',
                                                [1, box_ch, hw])
            box_trans_op = copy.deepcopy(b['trans_op'])
            box_trans_op.inputs = np.array([box_leaf_idx, b['perm_idx']], dtype=np.int32)
            box_trans_op.outputs = np.array([box_nchw_idx], dtype=np.int32)

            box_reshape_op = copy.deepcopy(b['reshape_op'])
            box_reshape_op.inputs = np.array([box_nchw_idx, box_shape_const], dtype=np.int32)
            box_reshape_op.outputs = np.array([box_flat_idx], dtype=np.int32)
            if box_reshape_op.builtinOptions is not None and hasattr(box_reshape_op.builtinOptions, 'newShape'):
                box_reshape_op.builtinOptions.newShape = np.array([1, box_ch, hw], dtype=np.int32)

            emit_after_box.setdefault(id(box_prod_op), []).extend([box_trans_op, box_reshape_op])
            box_flat_outputs.append(box_flat_idx)

    cls_concat_op = copy.deepcopy(scale_concat)
    cls_concat_op.inputs = np.array(cls_flat_outputs, dtype=np.int32)
    cls_concat_op.outputs = np.array([destination], dtype=np.int32)

    box_concat_op = None
    if decouple_box:
        box_concat_op = copy.deepcopy(scale_concat)
        box_concat_op.inputs = np.array(box_flat_outputs, dtype=np.int32)
        box_concat_op.outputs = np.array([box_slice_out], dtype=np.int32)

    removed_ids = {id(source_op), id(target)}
    if decouple_box:
        removed_ids.update({id(scale_concat), id(box_slice_op)})
        for b in branches:
            removed_ids.update({id(b['head_cat_op']), id(b['trans_op']), id(b['reshape_op'])})

    operators = []
    for op in graph.operators:
        op_id = id(op)
        if op is scale_concat:
            if decouple_box:
                operators.append(box_concat_op)
                operators.append(cls_concat_op)
            else:
                operators.append(op)
                operators.append(cls_concat_op)
            continue
        if op_id in removed_ids:
            continue
        operators.append(op)
        if op_id in emit_after_box:
            operators.extend(emit_after_box[op_id])
        if op_id in emit_after_cls:
            operators.extend(emit_after_cls[op_id])

    graph.operators = operators
    builder = flatbuffers.Builder(0)
    offset = model.Pack(builder)
    builder.Finish(offset, file_identifier=b'TFL3')
    fixed = bytes(builder.Output())
    return fixed, {
        'applied': True,
        'method': 'Sigmoid before combined box/class head layout and concatenation',
        'topology': 'combined_box_class_slice',
        'box_path_decoupled': decouple_box,
        'head_count': len(branches),
        'output_shape': shape,
        'source_sha256': hashlib.sha256(content).hexdigest(),
        'sha256': hashlib.sha256(fixed).hexdigest(),
    }


def stabilize_head_sigmoid(content):
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(content, 0))
    if len(model.subgraphs) != 1:
        raise ValueError('Expected one fixed YOLO subgraph')
    graph = model.subgraphs[0]
    if len(graph.outputs) != 1:
        raise ValueError('Expected one decoded YOLO output')
    shape = [int(d) for d in graph.tensors[graph.outputs[0]].shape]
    if len(shape) == 4 and shape[1] == 1:
        shape = [shape[0], shape[2], shape[3]]
    elif len(shape) == 4 and shape[3] == 1:
        shape = shape[:3]
    codes = [code.builtinCode for code in model.operatorCodes]
    targets = []
    for op in graph.operators:
        if codes[op.opcodeIndex] != schema.BuiltinOperator.LOGISTIC:
            continue
        tensor = graph.tensors[op.inputs[0]]
        dims = [int(d) for d in tensor.shape]
        if (tensor.type == schema.TensorType.INT8 and len(dims) == 3
                and len(shape) == 3 and dims[0] == shape[0] == 1
                and dims[1] + 4 == shape[1] and dims[2] == shape[2]):
            targets.append(op)
    if not targets:
        return content, {'applied': False, 'reason': 'No decoded rank-3 INT8 class Sigmoid'}
    if len(targets) != 1:
        raise ValueError('Ambiguous class Sigmoid topology')
    target = targets[0]
    source, destination = int(target.inputs[0]), int(target.outputs[0])
    quantization = graph.tensors[destination].quantization
    source_quantization = graph.tensors[source].quantization
    producers = {int(index): op for op in graph.operators for index in op.outputs}
    source_op = producers[source]
    if codes[source_op.opcodeIndex] == schema.BuiltinOperator.STRIDED_SLICE:
        return _stabilize_combined_head_sigmoid(
            content, model, graph, codes, shape, target,
            source, destination, source_op, producers)
    leaves, paths = {}, set()

    def trace(index):
        op = producers[index]
        code = codes[op.opcodeIndex]
        if code == schema.BuiltinOperator.CONV_2D:
            leaf = graph.tensors[index]
            if (len(leaf.shape) != 4 or leaf.shape[0] != 1
                    or leaf.shape[3] != graph.tensors[source].shape[1]
                    or not np.array_equal(leaf.quantization.scale, source_quantization.scale)
                    or not np.array_equal(leaf.quantization.zeroPoint, source_quantization.zeroPoint)):
                raise ValueError('Class convolution layout/quantization differs from merged logits')
            leaves[index] = op
            return
        if code not in (schema.BuiltinOperator.RESHAPE, schema.BuiltinOperator.TRANSPOSE,
                        schema.BuiltinOperator.CONCATENATION):
            raise ValueError(f'Unsupported class Sigmoid path operator: {code}')
        paths.add(index)
        inputs = op.inputs if code == schema.BuiltinOperator.CONCATENATION else op.inputs[:1]
        for input_index in inputs:
            trace(int(input_index))

    trace(source)
    if len(leaves) != 3:
        raise ValueError(f'Expected three class heads, found {len(leaves)}')
    for op in graph.operators:
        if op is target or any(int(index) in paths for index in op.outputs):
            continue
        if any(int(index) in paths or int(index) in leaves for index in op.inputs):
            raise ValueError('Class logits are shared with another graph branch')
    mapped = {}
    for index in leaves:
        tensor = copy.deepcopy(graph.tensors[index])
        tensor.name += b'_neuron_head_sigmoid'
        tensor.buffer = 0
        tensor.quantization = copy.deepcopy(quantization)
        mapped[index] = len(graph.tensors)
        graph.tensors.append(tensor)
    for index in paths:
        graph.tensors[index].quantization = copy.deepcopy(quantization)
    operators = []
    for op in graph.operators:
        if op is target:
            continue
        op.inputs = np.array([mapped.get(int(index), source if int(index) == destination else int(index))
                              for index in op.inputs], dtype=np.int32)
        operators.append(op)
        for index, producer in leaves.items():
            if op is producer:
                sigmoid = copy.deepcopy(target)
                sigmoid.inputs = np.array([index], dtype=np.int32)
                sigmoid.outputs = np.array([mapped[index]], dtype=np.int32)
                operators.append(sigmoid)
    graph.operators = operators
    builder = flatbuffers.Builder(0)
    offset = model.Pack(builder)
    builder.Finish(offset, file_identifier=b'TFL3')
    fixed = bytes(builder.Output())
    return fixed, {'applied': True, 'method': 'Sigmoid before class-head layout and concatenation',
                   'head_count': len(leaves), 'output_shape': shape,
                   'source_sha256': hashlib.sha256(content).hexdigest(),
                   'sha256': hashlib.sha256(fixed).hexdigest()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.model.resolve():
        raise ValueError('Choose a separate output file to preserve the original model')
    content, report = stabilize_head_sigmoid(args.model.read_bytes())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(content)
    args.output.with_suffix('.neuron.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report))
