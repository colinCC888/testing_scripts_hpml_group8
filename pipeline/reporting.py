"""Persist derived summaries, then optionally publish the same evidence to W&B."""
import json
import os
import statistics
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .nvidia import gpu_use_evidence


def validate_server_url(value):
    """Accept HTTP(S) endpoints without embedding credentials in saved configs."""
    if not isinstance(value,str) or not value.strip():
        raise ValueError('W&B server URL must be a nonempty HTTP(S) URL')
    parts = urlsplit(value.strip())
    if parts.scheme not in ('http','https') or not parts.hostname:
        raise ValueError('W&B URL must start with http:// or https://')
    if parts.username is not None or parts.password is not None or parts.query or parts.fragment:
        raise ValueError('W&B server URL must not contain credentials, query parameters, or fragments')
    if any(c.isspace() for c in value):
        raise ValueError('W&B URL must not contain whitespace')
    # Accessing port also validates malformed port strings before inference starts.
    parts.port
    return value.strip().rstrip('/')


def apply_wandb_url(settings, url):
    """Ingest a server endpoint or a known W&B browser project link.

    Browser and API hosts differ on the public services. Custom servers should
    supply base_url/entity/project explicitly when their UI and API differ.
    This only selects a destination; mode still controls whether upload occurs.
    """
    result = dict(settings)
    endpoint = validate_server_url(url)
    parsed = urlsplit(endpoint)
    hosts = {'wandb.ai':'https://api.wandb.ai', 'www.wandb.ai':'https://api.wandb.ai',
             'forge.coreweave.com':'https://api.forge.coreweave.com'}
    if parsed.hostname in hosts:
        if parsed.scheme != 'https' or parsed.port not in (None,443):
            raise ValueError('Public W&B project links must use HTTPS on the standard port')
        parts = [unquote(p) for p in parsed.path.strip('/').split('/') if p]
        if parsed.hostname == 'forge.coreweave.com' and parts[:1] == ['wandb']:
            parts = parts[1:]
        if parts and len(parts) != 2:
            raise ValueError('Paste a W&B project URL, not a run, workspace, or artifact URL')
        if any(not p or '/' in p or any(c.isspace() for c in p) for p in parts):
            raise ValueError('Invalid entity/project in W&B URL')
        result['base_url'] = hosts[parsed.hostname]
        if parts:
            result['entity'],result['project'] = parts
    else:
        if parsed.path.strip('/'):
            raise ValueError('For a custom server with a URL path, set wandb.base_url, entity, and project explicitly')
        result['base_url'] = endpoint
    result.pop('url',None)
    return result


def resolve_wandb(settings):
    """Resolve destination before saving/dry-run; never accept API keys in JSON."""
    allowed = {'mode','base_url','url','entity','project','upload_predictions','upload_traces'}
    unknown = settings.keys() - allowed
    if unknown:
        raise ValueError(f'Unknown wandb keys: {sorted(unknown)}. Authenticate with --login or WANDB_API_KEY; do not store keys in JSON.')
    result = apply_wandb_url(settings,settings['url']) if settings.get('url') else dict(settings)
    result.setdefault('mode','disabled')
    result.setdefault('project','hpml-gemma-translation')
    if result['mode'] not in ('disabled','offline','online'):
        raise ValueError('wandb.mode must be disabled, offline, or online')
    base_url = result.get('base_url') or os.environ.get('WANDB_BASE_URL')
    if base_url:
        result['base_url'] = validate_server_url(base_url)
        if urlsplit(result['base_url']).hostname in ('wandb.ai','www.wandb.ai','forge.coreweave.com'):
            raise ValueError('Use wandb.url for browser links, or supply the API endpoint in wandb.base_url')
    for key in ('entity','project'):
        value = result.get(key)
        if value is not None and (not isinstance(value,str) or not value.strip() or '/' in value):
            raise ValueError(f'wandb.{key} must be a name, not a URL or entity/project path')
    return result


def login_wandb(settings):
    """Explicit setup action: prompt/store credentials using W&B's own login."""
    import wandb
    if not wandb.login(host=settings.get('base_url'),verify=True):
        raise RuntimeError('W&B login did not establish credentials')
    return {'status':'authenticated','base_url':settings.get('base_url'),
            'entity':settings.get('entity'),'project':settings.get('project')}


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


def trial_metadata(manifest, trial, summary):
    """Expose comparison columns without claiming profiler-verified execution.

    The model ID selects the registered server model; model_path is the file
    hashed for provenance. Observed file use does not prove a CPU/GPU delegate;
    NVML memory evidence shows GPU placement, not which operations ran there.
    """
    model = manifest['configuration']['model']
    settings = trial['settings']
    evidence = trial.get('model_evidence', {})
    telemetry = summary.get('telemetry', {})
    gpu = telemetry.get('gpu') or {}
    return {
        'model_id': model['id'],
        'model_path': model['path'],
        'model_sha256': manifest['model_sha256'],
        'model_file_verified': bool(evidence.get('method') and evidence.get('processes')),
        'backend_requested': settings['backend'],
        'backend_verification': gpu_use_evidence(telemetry) or 'not independently verified',
        'gpu_name': gpu.get('name'),
        'cpu_threads': settings['cpu_threads'],
        'max_output_tokens': settings['max_output_tokens'],
        'max_num_tokens': settings.get('max_num_tokens'),
        'profiling_mode': trial.get('profiling_mode', manifest['configuration']['profiling']['mode']),
        'profiling_scope': summary['profiling'].get('scope', 'See profiling validation in trial summary'),
        'platform': manifest.get('platform'),
        'python': manifest.get('python'),
    }


def publish(root, settings):
    """One W&B run per trial; called only after capture and scoring finish."""
    mode = settings.get('mode','disabled')
    if mode == 'disabled':
        return {'status':'disabled'}
    import wandb
    # Explicit settings override a stale host from another machine/login. Do not
    # mutate WANDB_BASE_URL or put credentials into experiment artifacts.
    sdk_settings = wandb.Settings(**({'base_url':settings['base_url']} if settings.get('base_url') else {}))
    manifest = json.loads((root/'manifest.json').read_text())
    references = []
    for trial in manifest['trials']:
        out = root/'trials'/trial['trial_id']
        summary = json.loads((out/'summary.json').read_text())
        metadata = trial_metadata(manifest, trial, summary)
        # Human-readable identity and flat config fields support W&B filtering
        # and comparison without opening an artifact or expanding trial JSON.
        name = (f"{metadata['model_id']}-{metadata['backend_requested']}"
                f"-t{metadata['cpu_threads']}-{trial['trial_id']}")
        with wandb.init(project=settings.get('project','hpml-gemma-translation'),entity=settings.get('entity'),
                        mode=mode,group=manifest['experiment_id'],name=name,
                        tags=[f"backend:{metadata['backend_requested']}",
                              f"profiling:{metadata['profiling_mode']}"],
                        config={**metadata,'experiment_id':manifest['experiment_id'],'trial':trial,
                                'wandb_destination':settings,
                                'configuration_sources':manifest.get('configuration_sources',{})},dir=str(out),
                        settings=sdk_settings) as run:
            run.summary.update(metadata)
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
            artifact.add_file(str(root/'manifest.json'),name='experiment_manifest.json')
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
                               'artifact_name':artifact.name,'base_url':run.settings.base_url,
                               'entity':run.entity,'project':run.project})
    return {'status':'offline' if mode=='offline' else 'published','runs':references}
