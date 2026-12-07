"""Load an experiment JSON file and expand its model aliases into trials.

Each alias under "models" is one server configuration (model file, backend,
threads, token limits). Every alias runs once per repetition. Relative paths
are resolved against the config file's own directory.
"""
import json
import os
import random
import re
import shlex
from pathlib import Path
from urllib.parse import unquote, urlsplit

DATASETS = ('iwslt2017', 'wmt24pp')
SETTING_FIELDS = ('backend', 'cpu_threads', 'max_num_tokens', 'max_output_tokens')

TOP_LEVEL_KEYS = {
    'models', 'data', 'repetitions', 'warmup_requests', 'request_timeout_seconds',
    'server_url', 'server_config', 'server_startup_timeout_seconds', 'allow_truncation',
    'telemetry_interval_seconds', 'profiling', 'wandb', 'hardware', 'trial_order_seed',
    # Accepted for compatibility with existing configs.
    'batch_size',
}
ALIAS_KEYS = {*SETTING_FIELDS, 'id', 'path', 'engine', 'verify_loaded_file', 'dtype_quantization'}
ENGINE_KEYS = {'command', 'speculative_decoding', 'build_id'}
PROFILING_KEYS = {'mode', 'gpu_vendor', 'tracebox', 'trace_processor', 'trace_marker',
                  'buffer_kb', 'cpu_sample_frequency_hz', 'startup_timeout_seconds',
                  'stop_timeout_seconds'}
WANDB_KEYS = {'mode', 'url', 'base_url', 'entity', 'project',
              # Accepted for compatibility; everything is always logged now.
              'include_temperature', 'include_cpu_utilization', 'include_gpu_utilization',
              'upload_gpu_traces'}
WANDB_HOSTS = {'wandb.ai': 'https://api.wandb.ai', 'www.wandb.ai': 'https://api.wandb.ai',
               'forge.coreweave.com': 'https://api.forge.coreweave.com'}


def _resolve(base, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Configured paths must be nonempty strings')
    path = Path(value).expanduser()
    return str((path if path.is_absolute() else base / path).resolve())


def _check_keys(name, mapping, allowed):
    if not isinstance(mapping, dict):
        raise ValueError(f'{name} must be a JSON object')
    if unknown := mapping.keys() - allowed:
        raise ValueError(f'{name}: unknown keys {sorted(unknown)}')


def resolve_wandb(settings):
    """Turn a browser project URL into API base_url/entity/project."""
    result = dict(settings)
    url = result.pop('url', None)
    if url:
        parts = urlsplit(url.strip())
        if parts.hostname not in WANDB_HOSTS or parts.scheme != 'https':
            raise ValueError('wandb.url must be an https wandb.ai or forge.coreweave.com project URL; '
                             'for other servers set base_url, entity and project')
        path = [unquote(p) for p in parts.path.strip('/').split('/') if p]
        if parts.hostname == 'forge.coreweave.com' and path[:1] == ['wandb']:
            path = path[1:]
        if len(path) != 2:
            raise ValueError('wandb.url must be a project URL: .../<entity>/<project>')
        result['base_url'] = WANDB_HOSTS[parts.hostname]
        result['entity'], result['project'] = path
    result.setdefault('mode', 'disabled')
    result.setdefault('project', 'hpml-gemma-translation')
    if result['mode'] not in ('disabled', 'offline', 'online'):
        raise ValueError('wandb.mode must be disabled, offline, or online')
    return result


def load_config(path):
    path = Path(path)
    config = json.loads(path.read_text())
    _check_keys('config', config, TOP_LEVEL_KEYS)
    base = path.resolve().parent

    config.setdefault('repetitions', 1)
    config.setdefault('warmup_requests', 1)
    config.setdefault('request_timeout_seconds', 300)
    config.setdefault('server_startup_timeout_seconds', 150)
    config.setdefault('telemetry_interval_seconds', 2)
    config.setdefault('allow_truncation', True)
    config.setdefault('server_url', 'http://127.0.0.1:9379')
    config.setdefault('hardware', {})
    if config.get('batch_size', 1) != 1:
        raise ValueError('batch_size must be 1; requests are sent one at a time')
    for key, minimum in (('repetitions', 1), ('warmup_requests', 0)):
        if type(config[key]) is not int or config[key] < minimum:
            raise ValueError(f'{key} must be an integer >= {minimum}')
    if 'server_config' in config:
        config['server_config'] = _resolve(base, config['server_config'])

    data = config.get('data')
    _check_keys('data', data, {'directory', 'prepare_if_missing', 'datasets', 'limit_per_dataset'})
    data['directory'] = _resolve(base, data['directory'])
    names = data.get('datasets')
    if not names or len(set(names)) != len(names) or any(n not in DATASETS for n in names):
        raise ValueError(f'data.datasets must be unique names from {DATASETS}')
    if type(data.get('limit_per_dataset', 0)) is not int or data.get('limit_per_dataset', 0) < 0:
        raise ValueError('data.limit_per_dataset must be an integer >= 0')

    profiling = config.setdefault('profiling', {})
    _check_keys('profiling', profiling, PROFILING_KEYS)
    if profiling.setdefault('mode', 'trace') not in ('none', 'local', 'trace', 'full'):
        raise ValueError('profiling.mode must be none, local, trace, or full')
    if profiling.get('gpu_vendor', 'v3d') != 'v3d':
        raise ValueError('Only the Raspberry Pi V3D GPU is supported (profiling.gpu_vendor "v3d")')
    for key in ('tracebox', 'trace_processor', 'trace_marker'):
        value = profiling.get(key)
        if value and ('/' in value or value.startswith('~')):
            profiling[key] = _resolve(base, value)

    _check_keys('wandb', config.setdefault('wandb', {}), WANDB_KEYS)
    config['wandb'] = resolve_wandb(config['wandb'])

    if not config.get('models'):
        raise ValueError('models must contain at least one alias')
    for alias, entry in config['models'].items():
        if not re.fullmatch(r'[A-Za-z0-9._-]+', alias):
            raise ValueError(f'Alias {alias!r} may only use letters, digits, ".", "_" and "-"')
        _check_keys(alias, entry, ALIAS_KEYS)
        if missing := {*SETTING_FIELDS, 'id', 'path', 'engine'} - entry.keys():
            raise ValueError(f'{alias}: missing fields {sorted(missing)}')
        entry['path'] = _resolve(base, entry['path'])
        entry.setdefault('verify_loaded_file', True)
        engine = entry['engine']
        _check_keys(f'{alias}.engine', engine, ENGINE_KEYS)
        command = engine.get('command')
        command = shlex.split(command) if isinstance(command, str) else command
        if not isinstance(command, list) or not command or not all(isinstance(a, str) and a for a in command):
            raise ValueError(f'{alias}: engine.command must be a nonempty command')
        if '/' in command[0]:
            # abspath keeps virtualenv entry-point symlinks intact.
            command[0] = os.path.abspath(base / Path(command[0]).expanduser())
        engine['command'] = command
        engine.setdefault('speculative_decoding', False)
        if entry['backend'] not in ('cpu', 'gpu'):
            raise ValueError(f'{alias}: backend must be cpu or gpu')
        for key in ('cpu_threads', 'max_output_tokens'):
            if type(entry[key]) is not int or entry[key] < 1:
                raise ValueError(f'{alias}: {key} must be a positive integer')
        capacity = entry['max_num_tokens']
        if capacity is not None and (type(capacity) is not int or capacity <= entry['max_output_tokens']):
            raise ValueError(f'{alias}: max_num_tokens must be null or larger than max_output_tokens')
    return config


def expand_trials(config):
    """One trial per alias per repetition; optionally shuffled within each repetition."""
    rng = random.Random(config.get('trial_order_seed', 0))
    trials = []
    for repetition in range(1, config['repetitions'] + 1):
        order = list(config['models'])
        if 'trial_order_seed' in config:
            rng.shuffle(order)
        for alias in order:
            entry = config['models'][alias]
            trials.append({
                'trial_id': f'{alias}-r{repetition}',
                'alias': alias,
                'repetition': repetition,
                'model': {'id': entry['id'], 'path': entry['path'],
                          'verify_loaded_file': entry['verify_loaded_file']},
                'engine': entry['engine'],
                'settings': {field: entry[field] for field in SETTING_FIELDS},
                'dtype_quantization': entry.get('dtype_quantization'),
            })
    return trials
