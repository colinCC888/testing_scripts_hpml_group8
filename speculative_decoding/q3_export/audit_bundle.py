"""Record verifier signatures and FC weight types in a LiteRT-LM bundle."""
import argparse
from collections import Counter
import io
import json
import mmap
from pathlib import Path

from ai_edge_litert import schema_py_generated as schema
from litert_lm_builder import litertlm_peek as peek

TARGET = "tf_lite_prefill_decode"
EMBEDDERS = {"tf_lite_embedder": "embedder.tflite",
             "tf_lite_per_layer_embedder": "per_layer_embedder.tflite"}


def audit(path, extract):
    metadata = peek.read_litertlm_header(str(path), io.StringIO()).SectionMetadata()
    report = {"file_bytes": path.stat().st_size, "sections": {}, "target": {}}
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for index in range(metadata.ObjectsLength()):
            section = metadata.Objects(index)
            entries = [peek.kvp_to_dict(section.Items(j)) for j in range(section.ItemsLength())]
            name = next((item["value"] for item in entries if item["key"] == "model_type"), None)
            if name is None:
                continue
            start, end = section.BeginOffset(), section.EndOffset()
            report["sections"][name] = end - start
            filename = "model.tflite" if name == TARGET else EMBEDDERS.get(name)
            if filename and extract:
                with (extract / filename).open("xb") as out:
                    for offset in range(start, end, 8 * 1024 * 1024):
                        out.write(data[offset:min(offset + 8 * 1024 * 1024, end)])
            if name != TARGET:
                continue
            model = schema.Model.GetRootAsModel(data, start)
            for j in range(model.SignatureDefsLength()):
                signature = model.SignatureDefs(j)
                subgraph = model.Subgraphs(signature.SubgraphIndex())
                weights = Counter()
                for k in range(subgraph.OperatorsLength()):
                    op = subgraph.Operators(k)
                    opcode = model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
                    if opcode != schema.BuiltinOperator.FULLY_CONNECTED:
                        continue
                    tensor = subgraph.Tensors(op.Inputs(1))
                    dtype = {0: "FP32", 9: "INT8", 17: "INT4"}.get(tensor.Type(), str(tensor.Type()))
                    group = "ple" if b"per_layer" in (tensor.Name() or b"") else "other"
                    weights[f"{group}:{dtype}"] += 1
                inputs = tensor_details(subgraph, signature.Inputs, signature.InputsLength())
                outputs = tensor_details(subgraph, signature.Outputs, signature.OutputsLength())
                report["target"][signature.SignatureKey().decode()] = {
                    "inputs": inputs, "outputs": outputs, "fc_weight_types": dict(weights),
                }
    assert "verify" in report["target"]
    return report


def tensor_details(graph, ports, count):
    details = {}
    for index in range(count):
        port = ports(index)
        name = port.Name().decode()
        if name.startswith("kv_cache"):
            continue
        tensor = graph.Tensors(port.TensorIndex())
        details[name] = {
            "shape": [tensor.Shape(k) for k in range(tensor.ShapeLength())],
            "dtype": tensor.Type(),
        }
    return details


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--extract", type=Path)
    args = parser.parse_args()
    if args.extract:
        args.extract.mkdir()
    print(json.dumps(audit(args.bundle, args.extract), indent=2))
