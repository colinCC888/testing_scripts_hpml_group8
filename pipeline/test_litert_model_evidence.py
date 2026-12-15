import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from pipeline.litert_model_evidence import tensor_info
from pipeline.gpu_wgsl_candidates import candidates


class StaticEvidenceTest(unittest.TestCase):
    def test_quantization_axis_and_shape_are_read_from_model(self):
        quant = Mock()
        quant.ScaleLength.return_value = 2
        quant.ScaleAsNumpy.return_value = np.array([0.25, 0.5], dtype=np.float32)
        quant.ZeroPointLength.return_value = 2
        quant.ZeroPointAsNumpy.return_value = np.array([0, 0], dtype=np.int64)
        quant.QuantizedDimension.return_value = 0
        tensor = Mock()
        tensor.Name.return_value = b'weight'
        tensor.Type.return_value = 19
        tensor.ShapeLength.return_value = 2
        tensor.Shape.side_effect = [2, 4]
        tensor.Quantization.return_value = quant
        tensor.Buffer.return_value = 0
        graph = Mock()
        graph.Tensors.return_value = tensor
        model = Mock()
        model.Buffers.return_value.DataLength.return_value = 2
        schema = SimpleNamespace(TensorType=SimpleNamespace(INT2=19))
        result = tensor_info(graph, model, 1, schema)
        self.assertEqual(result['shape'], [2, 4])
        self.assertEqual(result['dtype'], 'INT2')
        self.assertEqual(result['quantization']['scale_count'], 2)
        self.assertEqual(result['quantization']['axis'], 0)
        self.assertEqual(result['quantization']['zero_points_unique'], [0])

    def test_cache_source_matches_are_candidates_only(self):
        source = b'enable f16; @compute fn main() { tanh(x); }'
        import struct
        blob = b'prefix' + struct.pack('<I', len(source)) + source
        result = candidates(blob, [b'tanh('])
        self.assertEqual(len(result), 1)
        self.assertEqual(candidates(blob, [b'not in shader']), {})


if __name__ == '__main__':
    unittest.main()
