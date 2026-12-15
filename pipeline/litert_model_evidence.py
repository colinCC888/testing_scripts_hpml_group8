"""Extract static LiteRT graph-node and tensor metadata without executing a model."""
import argparse
import hashlib
import importlib.util
import io
import json
import mmap
from pathlib import Path


def load_schema(path):
    if path is None:
        from ai_edge_litert import schema_py_generated
        return schema_py_generated
    spec = importlib.util.spec_from_file_location('hpml_tflite_schema', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def model_section(path):
    from litert_lm_builder.litertlm_peek import get_model_type, read_litertlm_header
    sections = read_litertlm_header(str(path), io.StringIO()).SectionMetadata()
    matches = [sections.Objects(i) for i in range(sections.ObjectsLength())
               if get_model_type(sections.Objects(i)) == 'tf_lite_prefill_decode']
    if len(matches) != 1:
        raise ValueError('Expected exactly one tf_lite_prefill_decode section')
    return matches[0].BeginOffset(), matches[0].EndOffset()


def tensor_info(graph, model, index, schema):
    tensor = graph.Tensors(index)
    raw_name = tensor.Name()
    type_id = tensor.Type()
    names = [name for name, value in vars(schema.TensorType).items()
             if not name.startswith('_') and value == type_id]
    info = {'index': index, 'name': raw_name.decode('utf-8', errors='replace') if raw_name else None,
            'shape': [tensor.Shape(i) for i in range(tensor.ShapeLength())],
            'dtype': names[0] if len(names) == 1 else f'unknown:{type_id}'}
    quant = tensor.Quantization()
    if quant and quant.ScaleLength():
        scales = quant.ScaleAsNumpy().copy()
        zeros = quant.ZeroPointAsNumpy().copy() if quant.ZeroPointLength() else None
        info['quantization'] = {'axis': quant.QuantizedDimension(),
            'scale_count': len(scales), 'scale_min': float(scales.min()), 'scale_max': float(scales.max()),
            'scale_dtype': str(scales.dtype), 'scale_bytes_sha256': hashlib.sha256(scales.tobytes()).hexdigest(),
            'zero_point_count': len(zeros) if zeros is not None else 0,
            'zero_points_unique': [int(v) for v in sorted(set(zeros.tolist()))] if zeros is not None else [],
            'scale_values_in_report': False}
    info['inline_buffer_bytes'] = model.Buffers(tensor.Buffer()).DataLength()
    return info


def extract(model_path, schema, graph_index, indices):
    start, end = model_section(model_path)
    with model_path.open('rb') as file:
        digest = hashlib.file_digest(file, 'sha256').hexdigest()
        data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            model = schema.Model.GetRootAs(data, start)
            graph = model.Subgraphs(graph_index)
            if not graph:
                raise ValueError('Graph index not found')
            entries = []
            for index in indices:
                if index < 0 or index >= graph.OperatorsLength():
                    raise ValueError(f'Operator index {index} outside graph')
                op = graph.Operators(index)
                opcode = model.OperatorCodes(op.OpcodeIndex())
                code = opcode.BuiltinCode()
                names = [name for name, value in vars(schema.BuiltinOperator).items()
                         if not name.startswith('_') and value == code]
                entries.append({'index': index, 'builtin_code': code,
                    'operator': names[0] if len(names) == 1 else f'unknown:{code}',
                    'inputs': [tensor_info(graph, model, op.Inputs(i), schema)
                               for i in range(op.InputsLength()) if op.Inputs(i) >= 0],
                    'outputs': [tensor_info(graph, model, op.Outputs(i), schema)
                                for i in range(op.OutputsLength()) if op.Outputs(i) >= 0]})
            return {'model_sha256': digest, 'section': 'tf_lite_prefill_decode',
                    'section_offsets': [start, end], 'graph_index': graph_index,
                    'graph_name': graph.Name().decode('utf-8', errors='replace') if graph.Name() else None,
                    'operators': entries, 'gpu_dispatch_link': 'not_established',
                    'scope': 'static model metadata; this does not identify the operator that executed a GPU job'}
        finally:
            data.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--schema-path', type=Path, help='optional path to ai_edge_litert/schema_py_generated.py')
    parser.add_argument('--graph', required=True, type=int)
    parser.add_argument('--ops', required=True, type=int, nargs='+')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.out.resolve() == args.model.resolve():
        parser.error('output must not overwrite the model')
    result = extract(args.model, load_schema(args.schema_path), args.graph, args.ops)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(f"Wrote static graph metadata to {args.out}; GPU dispatch link not established")


if __name__ == '__main__':
    main()
