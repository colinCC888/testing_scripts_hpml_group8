"""Run from the repository root: python -B -m unittest discover -s pipeline -t ."""
import json
import tempfile
import unittest
from pathlib import Path

from .config import expand_trials, load_config

REPO = Path(__file__).resolve().parent.parent


def write_config(directory, **overrides):
    config = {
        'models': {'gpu-a': {
            'id': 'm', 'path': 'model.litertlm', 'backend': 'gpu', 'cpu_threads': 4,
            'max_num_tokens': 4096, 'max_output_tokens': 256,
            'engine': {'command': ['../bin/litert-lm', 'serve']}}},
        'data': {'directory': 'data', 'datasets': ['iwslt2017']},
    }
    config.update(overrides)
    path = Path(directory) / 'configs' / 'experiment.json'
    path.parent.mkdir()
    path.write_text(json.dumps(config))
    return path


class ExistingConfigsTest(unittest.TestCase):
    def test_every_pi_config_loads_unchanged(self):
        for path in sorted((REPO / 'configs' / 'pi').glob('*.json')):
            with self.subTest(config=path.name):
                config = load_config(path)
                self.assertTrue(expand_trials(config))
                self.assertEqual(config['data']['directory'], str(REPO / 'data' / 'prepared'))

    def test_quantized_comparison_keeps_cpu_and_gpu_aliases(self):
        config = load_config(REPO / 'configs' / 'pi' / 'pi-quantized-comparison.json')
        backends = {trial['settings']['backend'] for trial in expand_trials(config)}
        self.assertEqual(backends, {'cpu', 'gpu'})
        self.assertEqual(config['wandb']['base_url'], 'https://api.forge.coreweave.com')
        self.assertEqual((config['wandb']['entity'], config['wandb']['project']), ('hpml-group-8', 'Test'))


class LoadConfigTest(unittest.TestCase):
    def test_paths_resolve_relative_to_config_file(self):
        with tempfile.TemporaryDirectory() as root:
            config = load_config(write_config(root))
            base = Path(root).resolve() / 'configs'
            self.assertEqual(config['models']['gpu-a']['path'], str(base / 'model.litertlm'))
            self.assertEqual(config['models']['gpu-a']['engine']['command'][0], str(Path(root) / 'bin' / 'litert-lm'))

    def test_unknown_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, 'unknown keys'):
                load_config(write_config(root, configurations=[]))

    def test_trials_repeat_each_alias(self):
        with tempfile.TemporaryDirectory() as root:
            trials = expand_trials(load_config(write_config(root, repetitions=2)))
            self.assertEqual([t['trial_id'] for t in trials], ['gpu-a-r1', 'gpu-a-r2'])


if __name__ == '__main__':
    unittest.main()
