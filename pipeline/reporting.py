"""Persist derived summaries, then optionally publish the same evidence to W&B."""
import json
import statistics
from pathlib import Path


def write_json(path, value):
    """Replace derived metadata atomically; raw attempts/events remain append-only."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
    temporary.replace(path)


def summarize_trials(root, manifest):
    rows = []
    for trial in manifest['trials']:
        path = root/'trials'/trial['trial_id']/'summary.json'
        if not path.exists():
            continue
        for ds,summary in json.loads(path.read_text())['datasets'].items():
            rows.append(dict(trial_id=trial['trial_id'],config_id=trial['config_id'],
                             repetition=trial['repetition'],dataset=ds,status=trial['status'],
                             settings=trial['settings'],**summary))
    aggregates = []
    for cid,ds in sorted({(r['config_id'],r['dataset']) for r in rows}):
        group = [r for r in rows if (r['config_id'],r['dataset']) == (cid,ds)]
        complete = len(group)==manifest['configuration']['repetitions'] and all(
            r['complete'] and r['status']=='complete' for r in group)
        scores = [r['chrfpp'] for r in group] if complete else []
        aggregates.append({'config_id':cid,'dataset':ds,'complete':complete,
                           'chrfpp_mean':statistics.mean(scores) if scores else None,
                           'chrfpp_stdev':statistics.stdev(scores) if len(scores)>1 else (0 if scores else None)})
    write_json(root/'summary.json',{'trials':rows,'by_config_dataset':aggregates})


def publish(root, settings):
    """One W&B run per trial; called only after capture and scoring finish."""
    mode = settings.get('mode','disabled')
    if mode == 'disabled':
        return {'status':'disabled'}
    import wandb
    manifest = json.loads((root/'manifest.json').read_text())
    references = []
    for trial in manifest['trials']:
        out = root/'trials'/trial['trial_id']
        summary = json.loads((out/'summary.json').read_text())
        with wandb.init(project=settings.get('project','hpml-gemma-translation'),entity=settings.get('entity'),
                        mode=mode,group=manifest['experiment_id'],name=trial['trial_id'],
                        config={'experiment_id':manifest['experiment_id'],'trial':trial,
                                'model_sha256':manifest['model_sha256']},dir=str(out)) as run:
            rows = []
            for ds,result in summary['datasets'].items():
                run.log({f'{ds}/{k}':v for k,v in result.items() if isinstance(v,(int,float))})
                rows.append([ds,trial['settings'].get('max_num_tokens'),result['chrfpp'],result['chrfpp_partial'],result['complete'],result['succeeded']])
            run.log({'quality':wandb.Table(columns=['dataset','max_num_tokens','chrfpp','chrfpp_partial','complete','succeeded'],data=rows)})
            columns = ['request_id','dataset','id','status','max_num_tokens','max_output_tokens',
                       'ttft_client_seconds','latency_seconds','completion_tokens','finish_reason']
            requests = [json.loads(line) for line in (out/'predictions.jsonl').read_text().splitlines() if line.strip()]
            run.log({'requests':wandb.Table(columns=columns,data=[[r.get(c) for c in columns] for r in requests])})
            run.summary['measurement_status'] = trial['status']
            run.summary['profiling_status'] = summary['profiling']['status']
            for key,value in summary['telemetry'].items():
                if isinstance(value,(int,float)):
                    run.summary['telemetry/'+key] = value
            artifact = wandb.Artifact('translation-'+trial['trial_id'],type='translation-experiment')
            files = ['manifest.json','summary.json','events.jsonl','native_server_config.json','telemetry.csv','telemetry_summary.json']
            if settings.get('upload_predictions'):
                files.append('predictions.jsonl')
            if settings.get('upload_traces'):
                files += ['perf.data','trace.perfetto-trace','trace.json','perf_report.txt','perfetto.cfg','profiler.log']
            for name in files:
                if (out/name).exists():
                    artifact.add_file(str(out/name),name=name)
            run.log_artifact(artifact)
            references.append({'trial_id':trial['trial_id'],'run_id':run.id,'url':run.url,
                               'artifact_name':artifact.name})
    return {'status':'offline' if mode=='offline' else 'published','runs':references}
