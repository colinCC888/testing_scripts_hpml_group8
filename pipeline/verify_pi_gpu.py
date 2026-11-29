"""Check real Pi GPU-only and combined trace results after running the workloads."""
import argparse
import csv
import io
import json
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processor', required=True)
    parser.add_argument('--gpu-only', required=True)
    parser.add_argument('--summary', type=Path, required=True)
    args = parser.parse_args()
    sql = """SELECT name, COUNT(*) AS count FROM ftrace_event WHERE name IN
      ('v3d_submit_csd', 'v3d_csd_irq', 'drm_sched_job', 'drm_run_job',
       'drm_sched_process_job', 'drm_sched_job_queue', 'drm_sched_job_run',
       'drm_sched_job_done') GROUP BY name"""
    result = subprocess.run([args.processor, '-Q', sql, args.gpu_only],
                            capture_output=True, text=True, check=True, timeout=120)
    counts = {row['name']: int(row['count']) for row in csv.DictReader(io.StringIO(result.stdout))}
    scheduler = sum(count for name, count in counts.items() if name.startswith('drm_'))
    loss_sql = "SELECT name, value FROM stats WHERE value > 0 AND (severity IN ('error','data_loss') OR name GLOB '*overrun*delta' OR name GLOB '*dropped*delta' OR name GLOB '*chunks_overwritten*' OR name GLOB '*chunks_discarded*')"
    loss_result = subprocess.run([args.processor, '-Q', loss_sql, args.gpu_only],
                                 capture_output=True, text=True, check=True, timeout=120)
    gpu_only_loss = list(csv.DictReader(io.StringIO(loss_result.stdout)))
    profile = json.loads(args.summary.read_text())['profiling']
    checks = profile.get('checks', {})
    report = {'gpu_only_event_counts': counts, 'gpu_only_loss_or_error_stats': gpu_only_loss, 'combined_status': profile.get('status'),
              'combined_gpu_event_counts': checks.get('gpu_event_counts'),
              'combined_gpu_attribution': checks.get('gpu_litert_attribution'),
              'combined_submitters': checks.get('v3d_submitters'),
              'combined_attributed_submitters': checks.get('gpu_attributed_submitters'),
              'cpu_samples': checks.get('native_cpu_samples'),
              'cpu_callstack_samples': checks.get('native_cpu_callstack_samples'),
              'request_spans': checks.get('request_spans'),
              'loss_or_error_stats': checks.get('loss_or_error_stats')}
    print(json.dumps(report, indent=2))
    good = (counts.get('v3d_submit_csd', 0) > 0 and counts.get('v3d_csd_irq', 0) > 0
            and scheduler > 0 and not gpu_only_loss and profile.get('status') == 'complete'
            and checks.get('gpu_events_captured') is True
            and checks.get('gpu_litert_attribution') == 'confirmed'
            and any(int(row.get('request_events') or 0) > 0
                    for row in checks.get('gpu_attributed_submitters', []))
            and checks.get('native_cpu_samples', 0) > 0
            and checks.get('native_cpu_callstack_samples', 0) > 0
            and checks.get('request_spans', 0) > 0
            and checks.get('ttft_markers', 0) > 0
            and checks.get('phase_proxy_spans', 0) > 0
            and checks.get('loss_or_error_stats') == [])
    if not good:
        raise SystemExit('Pi GPU integration validation FAILED; see counts and profile errors')
    print('Pi GPU integration validation passed')


if __name__ == '__main__':
    main()
