import json
import tempfile
import unittest
from pathlib import Path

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


if __name__ == '__main__':
    unittest.main()
