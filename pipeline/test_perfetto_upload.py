import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from pipeline.perfetto_upload import add_trace_links, captured_gpu_traces


class CapturedGpuTracesTest(unittest.TestCase):
    def make_raw_trace(self, root):
        trial_id = 'baseline-r1'
        trial_dir = root / 'trials' / trial_id
        trial_dir.mkdir(parents=True)
        trace = trial_dir / 'trace.perfetto-trace'
        trace.write_bytes(b'raw trace')
        (trial_dir / 'summary.json').write_text(json.dumps({
            'profiling': {'status': 'captured_unvalidated'},
        }))
        manifest = {
            'configuration': {'profiling': {'gpu_vendor': 'v3d'}},
            'trials': [{
                'alias': 'baseline',
                'trial_id': trial_id,
                'profiling_mode': 'trace',
                'settings': {'backend': 'gpu'},
                'repetition': 1,
            }],
        }
        return trace, manifest

    def test_nonempty_raw_unvalidated_v3d_trace_is_upload_eligible(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace, manifest = self.make_raw_trace(root)

            captures = captured_gpu_traces(root, manifest)

            self.assertEqual(captures['baseline'], [(1, trace, False)])

    def test_raw_trace_upload_is_labeled_unvalidated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace, manifest = self.make_raw_trace(root)

            class Artifact:
                def __init__(self, name, type, metadata):
                    self.name = name
                    self.type = type
                    self.metadata = metadata
                    self.files = []

                def add_file(self, path, name):
                    self.files.append((path, name))

            class LoggedArtifact:
                url = 'https://wandb.example/artifact'

                def wait(self):
                    return self

            class FakeWandb:
                @staticmethod
                def Artifact(name, type, metadata):
                    return Artifact(name, type, metadata)

            class FakeRun:
                id = 'run-id'

                def log_artifact(self, artifact):
                    self.artifact = artifact
                    return LoggedArtifact()

            run = FakeRun()
            rows = [{'alias': 'baseline', 'config_id': 'config-id'}]

            add_trace_links(FakeWandb, run, root, manifest, rows, offline=False)

            self.assertEqual(run.artifact.metadata['validation'], 'raw_unvalidated')
            self.assertEqual(run.artifact.files, [(str(trace), 'r1/trace.perfetto-trace')])
            self.assertEqual(rows[0]['perfetto_trace_status'], 'uploaded')
            self.assertEqual(rows[0]['perfetto_trace_validation'], 'raw_unvalidated')

    def test_only_complete_labeled_trace_and_report_are_added(self):
        for operation_status, report_present, expected in (
            ('complete', True, True), ('failed', True, False), ('complete', False, False),
        ):
            with self.subTest(status=operation_status, report_present=report_present), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                trace, manifest = self.make_raw_trace(root)
                labeled = trace.parent / 'trace.operations.perfetto-trace'
                report = trace.parent / 'gpu_shader_map.json'
                labeled.write_bytes(b'labeled')
                if report_present:
                    report.write_bytes(b'report')
                (trace.parent / 'summary.json').write_text(json.dumps({
                    'profiling': {'status': 'captured_unvalidated',
                                  'operation_trace': {'status': operation_status}}}))
                artifact = Mock()
                wandb = Mock()
                wandb.Artifact.return_value = artifact
                run = Mock(id='run-id')
                run.log_artifact.return_value.wait.return_value.url = 'https://wandb.example/artifact'
                rows = [{'alias': 'baseline', 'config_id': 'config-id'}]

                add_trace_links(wandb, run, root, manifest, rows, offline=False)

                names = [call.kwargs['name'] for call in artifact.add_file.call_args_list]
                self.assertEqual(names, ['r1/trace.perfetto-trace'] +
                                 (['r1/trace.operations.perfetto-trace', 'r1/gpu_shader_map.json'] if expected else []))
                self.assertEqual(rows[0]['perfetto_trace_status'], 'uploaded')

    def test_cpu_trials_do_not_upload_gpu_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, manifest = self.make_raw_trace(root)
            manifest['trials'][0]['settings']['backend'] = 'cpu'
            self.assertFalse(captured_gpu_traces(root, manifest))


if __name__ == '__main__':
    unittest.main()
