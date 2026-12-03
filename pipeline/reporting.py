"""Persist derived summaries and resolve W&B destinations."""
import json
import os
import statistics
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .wandb_benchmark import publish as publish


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
    legacy_upload_flags = {'upload_predictions', 'upload_traces'}
    boolean_flags = ('include_temperature', 'include_cpu_utilization',
                     'include_gpu_utilization', 'upload_gpu_traces')
    allowed = {'mode','base_url','url','entity','project',*boolean_flags} | legacy_upload_flags
    unknown = settings.keys() - allowed
    if unknown:
        raise ValueError(f'Unknown wandb keys: {sorted(unknown)}. Authenticate with --login or WANDB_API_KEY; do not store keys in JSON.')
    result = apply_wandb_url(settings,settings['url']) if settings.get('url') else dict(settings)
    for key in legacy_upload_flags:
        result.pop(key, None)
    for key in boolean_flags:
        if type(result.get(key, False)) is not bool:
            raise ValueError(f'wandb.{key} must be a boolean')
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
