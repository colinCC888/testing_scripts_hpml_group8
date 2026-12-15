"""Attach Pi GPU captures to the sweep overview."""
from collections import defaultdict
from html import escape
import json
import logging
from urllib.parse import urlsplit


def captured_gpu_traces(root, manifest):
    traces = defaultdict(list)
    if manifest['configuration']['profiling'].get('gpu_vendor', 'v3d') != 'v3d':
        return traces
    for trial in manifest['trials']:
        mode = trial.get('profiling_mode')
        if trial['settings']['backend'] != 'gpu' or mode not in ('trace', 'full'):
            continue
        trial_dir = root / 'trials' / trial['trial_id']
        trace = trial_dir / 'trace.perfetto-trace'
        if not trace.is_file() or not trace.stat().st_size:
            continue
        summary = json.loads((trial_dir / 'summary.json').read_text(encoding='utf-8'))
        profile = summary['profiling']
        validated = profile['status'] == 'complete' and (
            mode == 'full' or profile.get('checks', {}).get('kernel_gpu_scheduler_events')
        )
        if validated or profile['status'] == 'captured_unvalidated':
            traces[trial['alias']].append((trial['repetition'], trace, validated))
    return traces


def add_trace_links(wandb, run, root, manifest, rows, *, offline):
    """Log one artifact per alias, with separate files for captured repetitions."""
    traces = captured_gpu_traces(root, manifest)
    for row in rows:
        alias = row['alias']
        captures = sorted(traces[alias], key=lambda capture: capture[0])
        row.update(perfetto_trace_url=None, perfetto_trace_count=len(captures),
                   perfetto_trace_status='not_captured', perfetto_trace_validation=None)
        if not captures:
            continue
        validation = ('sql_validated' if all(capture[2] for capture in captures)
                      else 'raw_unvalidated')
        row['perfetto_trace_validation'] = validation
        try:
            artifact = wandb.Artifact(
                f"perfetto-{run.id}-{row['config_id']}", type='perfetto-trace',
                metadata={'configuration': alias, 'validation': validation},
            )
            for repetition, path, _ in captures:
                artifact.add_file(str(path), name=f'r{repetition}/{path.name}')
                summary = json.loads((path.parent / 'summary.json').read_text(encoding='utf-8'))
                operation = summary['profiling'].get('operation_trace', {})
                if operation.get('status') == 'complete':
                    labeled = path.parent / 'trace.operations.perfetto-trace'
                    report = path.parent / 'gpu_shader_map.json'
                    if all(p.is_file() and p.stat().st_size for p in (labeled, report)):
                        for generated in (labeled, report):
                            artifact.add_file(str(generated), name=f'r{repetition}/{generated.name}')
                    else:
                        logging.getLogger(__name__).warning(
                            'Labeled GPU trace or mapping report missing for %s repetition %s',
                            alias, repetition)
            logged = run.log_artifact(artifact)
            if offline:
                row['perfetto_trace_status'] = 'queued_offline'
                continue
            url = getattr(logged.wait(), 'url', '')
            parsed = urlsplit(url)
            if parsed.scheme in ('https', 'http') and parsed.hostname:
                row.update(perfetto_trace_url=url, perfetto_trace_status='uploaded')
            else:
                row['perfetto_trace_status'] = 'link_unavailable'
        except Exception as exc:
            row['perfetto_trace_status'] = 'upload_failed'
            logging.getLogger(__name__).warning('Perfetto upload failed for %s (%s)',
                                                alias, type(exc).__name__)


def trace_link_cells(wandb, rows):
    """Use an anchor in W&B and leave the underlying CSV URLs as plain text."""
    linked_rows = []
    for row in rows:
        url = row.get('perfetto_trace_url')
        if url:
            link = wandb.Html(f'<a href="{escape(url, quote=True)}" target="_blank" '
                              'rel="noopener noreferrer">Open trace artifact</a>', inject=False)
            row = {**row, 'perfetto_trace_url': link}
        linked_rows.append(row)
    return linked_rows
