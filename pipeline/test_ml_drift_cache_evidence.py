import struct
import unittest

import flatbuffers

from pipeline.ml_drift_cache_evidence import inspect_cache


def vector(builder, values, element_size, add):
    builder.StartVector(element_size, len(values), element_size)
    for value in reversed(values):
        add(value)
    return builder.EndVector()


def fixture():
    b = flatbuffers.Builder(1024)
    source = b.CreateString('enable f16; @compute fn main() { tanh(x); }')
    name = b.CreateString('fc -> tanh')
    platform = b.CreateString('v3d')
    b.StartObject(2)
    b.PrependUOffsetTRelativeSlot(0, source, 0)
    b.PrependUint64Slot(1, 42, 0)
    program = b.EndObject()
    programs = vector(b, [program], 4, b.PrependUOffsetTRelative)
    fingerprints = vector(b, [42], 8, b.PrependUint64)
    b.StartObject(3)
    b.PrependInt32Slot(0, 32, 0)
    b.PrependInt32Slot(1, 1, 0)
    b.PrependInt32Slot(2, 1, 0)
    group = b.EndObject()
    groups = vector(b, [group], 4, b.PrependUOffsetTRelative)
    node_inputs = vector(b, [2], 4, b.PrependInt32)
    node_outputs = vector(b, [3], 4, b.PrependInt32)
    b.StartObject(5)
    b.PrependUOffsetTRelativeSlot(1, node_inputs, 0)
    b.PrependUOffsetTRelativeSlot(2, node_outputs, 0)
    b.PrependUOffsetTRelativeSlot(3, name, 0)
    node = b.EndObject()
    nodes = vector(b, [node], 4, b.PrependUOffsetTRelative)
    input_ids = vector(b, [2], 4, b.PrependInt32)
    output_ids = vector(b, [3], 4, b.PrependInt32)
    input_refs = vector(b, [2698], 8, b.PrependInt64)
    output_refs = vector(b, [2702], 8, b.PrependInt64)
    b.StartObject(9)
    b.PrependUOffsetTRelativeSlot(0, nodes, 0)
    b.PrependUOffsetTRelativeSlot(3, input_ids, 0)
    b.PrependUOffsetTRelativeSlot(4, output_ids, 0)
    b.PrependUOffsetTRelativeSlot(5, input_refs, 0)
    b.PrependUOffsetTRelativeSlot(6, output_refs, 0)
    model = b.EndObject()
    b.StartObject(5)
    b.PrependUOffsetTRelativeSlot(0, model, 0)
    b.PrependUOffsetTRelativeSlot(1, groups, 0)
    b.PrependUOffsetTRelativeSlot(2, programs, 0)
    b.PrependUOffsetTRelativeSlot(3, fingerprints, 0)
    b.PrependUOffsetTRelativeSlot(4, platform, 0)
    context = b.EndObject()
    b.Finish(context)
    payload = bytes(b.Output())
    b = flatbuffers.Builder(256)
    b.StartObject(3)
    b.PrependUint64Slot(0, 99, 0)
    b.PrependUint64Slot(1, 512, 0)
    b.PrependUint64Slot(2, len(payload), 0)
    entry = b.EndObject()
    entries = vector(b, [entry], 4, b.PrependUOffsetTRelative)
    b.StartObject(1)
    b.PrependUOffsetTRelativeSlot(0, entries, 0)
    root = b.EndObject()
    b.Finish(root)
    metadata = bytes(b.Output())
    return metadata + bytes(512 - len(metadata)) + payload


class CacheEvidenceTest(unittest.TestCase):
    def test_links_cache_fingerprint_to_node_and_local_size(self):
        result = inspect_cache(fixture(), ['tanh('])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['node_name'], 'fc -> tanh')
        self.assertEqual(result[0]['fingerprint'], 42)
        self.assertEqual(result[0]['cached_workgroup_size'], [32, 1, 1])
        self.assertEqual(result[0]['inputs'][0]['model_refs'], [{'kind': 'input', 'ref': 2698}])
        self.assertEqual(result[0]['outputs'][0]['model_refs'], [{'kind': 'output', 'ref': 2702}])
        self.assertEqual(inspect_cache(fixture(), ['missing']), [])

    def test_rejects_out_of_bounds_entry(self):
        with self.assertRaisesRegex(ValueError, 'outside'):
            inspect_cache(fixture()[:520], ['tanh('])
