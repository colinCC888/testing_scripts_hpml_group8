"""Append a validated drafter to a copy of the Q3 LiteRT-LM package."""
import argparse
import hashlib
import mmap
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_edge_litert import schema_py_generated as tflite
from litert_lm_builder import litertlm_builder as builder
from litert_quantizer.utils.litertlm_utils import AnySectionDataType, LiteRTLMFile, SectionObjectT


def signature_ports(model, name, direction):
    for index in range(model.SignatureDefsLength()):
        signature = model.SignatureDefs(index)
        if signature.SignatureKey().decode() != name:
            continue
        graph = model.Subgraphs(signature.SubgraphIndex())
        ports = {}
        for index in range(getattr(signature, direction + "Length")()):
            port = getattr(signature, direction)(index)
            tensor = graph.Tensors(port.TensorIndex())
            ports[port.Name().decode()] = (tuple(tensor.Shape(i) for i in range(tensor.ShapeLength())),
                                         tensor.Type())
        return ports
    raise ValueError(f"Missing TFLite signature {name!r}")


def check_interface(bundle, drafter):
    target_index = next(i for i in range(len(bundle.sections))
                        if bundle.get_model_type(i) == "tf_lite_prefill_decode")
    target = tflite.Model.GetRootAsModel(bundle.get_section_buffer(target_index), 0)
    draft = tflite.Model.GetRootAsModel(drafter, 0)
    draft_inputs = signature_ports(draft, "mtp_drafter", "Inputs")
    draft_outputs = signature_ports(draft, "mtp_drafter", "Outputs")
    cached = {name: port for name, port in draft_inputs.items() if name.startswith("kv_cache")}
    f32 = tflite.TensorType.FLOAT32
    boolean = tflite.TensorType.BOOL
    expected_caches = {}
    for layer, width in ((13, 256), (14, 512)):
        expected_caches[f"kv_cache_k_{layer}"] = ((1, 1, 1024, width), f32)
        expected_caches[f"kv_cache_v_{layer}"] = ((1, 1, width, 1024), f32)
    if cached != expected_caches:
        raise ValueError("Drafter must use the FP32, 1024-position Gemma 4 E2B shared KV layout")
    if (draft_inputs.get("activations") != ((1, 1, 3072), f32)
            or draft_inputs.get("mask") != ((1, 1, 1, 1024), boolean)
            or draft_inputs.get("input_pos") != ((1,), tflite.TensorType.INT32)
            or draft_outputs.get("projected_activations") != ((1, 1, 1536), f32)
            or draft_outputs.get("logits") != ((1, 1, 262144), f32)):
        raise ValueError("Drafter activation, position, mask or vocabulary interface does not match")
    for signature, length in (("decode", 1), ("verify", 4)):
        inputs = signature_ports(target, signature, "Inputs")
        outputs = signature_ports(target, signature, "Outputs")
        if (inputs.get("mask") != ((1, 1, length, 1024), boolean)
                or inputs.get("input_pos") != ((length,), tflite.TensorType.INT32)
                or outputs.get("activations") != ((1, length, 1536), f32)
                or outputs.get("logits") != ((1, length, 262144), f32)
                or any(inputs.get(name) != port or outputs.get(name) != port
                       for name, port in cached.items())):
            raise ValueError(f"Target {signature} is incompatible with the drafter")


def add_drafter(target, drafter, output):
    if output.exists():
        raise FileExistsError(output)
    bundle = LiteRTLMFile(target)
    count = len(bundle.sections)
    assert all(bundle.get_model_type(i) != "tf_lite_mtp_drafter" for i in range(count))
    section = SectionObjectT()
    section.beginOffset = target.stat().st_size
    section.endOffset = section.beginOffset
    section.dataType = AnySectionDataType.TFLiteModel
    section.items = [builder.Metadata(
        key="model_type", value=builder.TfLiteModelType.MTP_DRAFTER.value,
        dtype=builder.DType.STRING,
    ).to_key_value_pair()]
    bundle._metadata.sectionMetadata.objects.append(section)
    bundle._sections.append(section)

    with TemporaryDirectory(prefix="bundle-", dir=output.parent) as working:
        partial = Path(working) / output.name
        with drafter.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            check_interface(bundle, data)
            view = memoryview(data)
            try:
                bundle.serialize(partial, {count: view})
            finally:
                view.release()
        checked = LiteRTLMFile(partial)
        if checked.get_model_type(count) != "tf_lite_mtp_drafter":
            raise ValueError("Packaged drafter section is missing")
        for index in range(count):
            original = bundle.get_section_buffer(index)
            copied = checked.get_section_buffer(index)
            if hashlib.sha256(original).digest() != hashlib.sha256(copied).digest():
                raise ValueError(f"Target bundle section {index} changed")
        output.hardlink_to(partial)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("target", type=Path)
    parser.add_argument("drafter", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    add_drafter(args.target, args.drafter, args.output)
