"""Load experiment settings and expand resolved configurations into trials."""
import hashlib
import json
import os
import random
import shlex
import shutil
from pathlib import Path

from .benchmark import SETTING_FIELDS
from .data import hash_file
from .reporting import apply_wandb_url, resolve_wandb


def load_config_layer(path):
    """Resolve each file's paths relative to THAT file, before merging a setup."""
    layer = json.loads(path.read_text())
    if not isinstance(layer,dict):
        raise ValueError('Configuration files must contain a JSON object')
    for key in ('model','models','data','profiling','wandb','hardware'):
        if key in layer and not isinstance(layer[key],dict):
            raise ValueError(f'{key} must be a JSON object')
    base = path.resolve().parent
    def resolve(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError('Configured paths must be nonempty strings')
        result = Path(value).expanduser()
        return str((base/result).resolve()) if not result.is_absolute() else str(result.resolve())
    for section,key in (('model','path'),('data','directory')):
        if section in layer and key in layer[section]:
            layer[section][key] = resolve(layer[section][key])
    for entry in layer.get('models', {}).values():
        if not isinstance(entry, dict):
            raise ValueError('Model aliases must be objects')
        if 'path' in entry:
            entry['path'] = resolve(entry['path'])
        engine = entry.get('engine', {})
        if not isinstance(engine, dict):
            raise ValueError('engine must be an object')
        command = engine.get('command')
        if isinstance(command, str):
            command = shlex.split(command)
            engine['command'] = command
        if isinstance(command, list) and command and isinstance(command[0], str):
            if '/' in command[0] or '\\' in command[0]:
                # Keep executable symlinks intact, including virtualenv entry points.
                command[0] = os.path.abspath(base / Path(command[0]).expanduser())
    if layer.get('server_config'):
        layer['server_config'] = resolve(layer['server_config'])
    for key in ('perf','tracebox','trace_processor','trace_marker','mesa_build','gpu_icd'):
        value = layer.get('profiling',{}).get(key)
        if value and ('/' in value or key in ('mesa_build','trace_marker','gpu_icd')):
            layer['profiling'][key] = resolve(value)
    # Resolve links per layer so a machine's explicit entity/project can override
    # a destination inherited from the experiment file.
    if layer.get('wandb',{}).get('url'):
        layer['wandb'] = apply_wandb_url(layer['wandb'],layer['wandb']['url'])
    return layer


def merge_setup(config, setup):
    """Objects merge recursively; explicit values/lists replace earlier values."""
    result = dict(config)
    for key,value in setup.items():
        if isinstance(value,dict) and isinstance(result.get(key),dict):
            result[key] = merge_setup(result[key],value)
        else:
            result[key] = value
    return result


def read_config(path, setup=None, wandb_url=None):
    """Experiment → machine setup → CLI destination, then defaults/validation."""
    config = load_config_layer(path)
    if setup is not None:
        config = merge_setup(config,load_config_layer(setup))
    if wandb_url is not None:
        config['wandb'] = apply_wandb_url(config.get('wandb',{}),wandb_url)
    known = {'model','models','trial_order_seed','data','configurations','repetitions','warmup_requests',
             'hardware','batch_size',
             'request_timeout_seconds','allow_truncation','telemetry_interval_seconds',
             'power_command','profiling','wandb','server_command','server_url','server_config',
             'server_startup_timeout_seconds','slo_latency_seconds'}
    unknown = config.keys() - known
    if unknown:
        raise ValueError(f'Unknown config keys: {sorted(unknown)}')
    config.setdefault('repetitions',1)
    config.setdefault('warmup_requests',1)
    config.setdefault('batch_size',1)
    config.setdefault('request_timeout_seconds',300)
    config.setdefault('server_startup_timeout_seconds',150)
    config.setdefault('telemetry_interval_seconds',2)
    config.setdefault('allow_truncation',True)
    config.setdefault('profiling',{'mode':'local'})
    config.setdefault('wandb',{'mode':'disabled'})
    config.setdefault('server_url','http://127.0.0.1:9379')
    if type(config['batch_size']) is not int or config['batch_size'] != 1:
        raise ValueError('batch_size must be 1; the translation pipeline sends one sequence per request')
    hardware = config.get('hardware', {})
    if unknown := hardware.keys() - {'cpu_model', 'gpu_model'}:
        raise ValueError(f'Unknown hardware keys: {sorted(unknown)}')
    for field, value in hardware.items():
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f'hardware.{field} must be a nonempty string or null')
    for key, minimum in [('repetitions',1),('warmup_requests',0)]:
        if type(config[key]) is not int or config[key] < minimum:
            raise ValueError(f'{key} must be an integer >= {minimum}')
    for key in ('request_timeout_seconds','server_startup_timeout_seconds','telemetry_interval_seconds'):
        if not isinstance(config[key],(int,float)) or config[key] <= 0:
            raise ValueError(f'{key} must be positive')
    mode = config['profiling'].get('mode','local')
    if mode not in ('none','local','trace','full'):
        raise ValueError('profiling.mode must be none, local, trace, or full')
    if config['profiling'].get('gpu_vendor','v3d') not in ('v3d','nvidia'):
        raise ValueError('profiling.gpu_vendor must be v3d (Pi) or nvidia')
    index = config['profiling'].get('nvidia_gpu_index',0)
    if type(index) is not int or index < 0:
        raise ValueError('profiling.nvidia_gpu_index must be an integer >= 0')
    config['wandb'] = resolve_wandb(config['wandb'])
    names = config['data']['datasets']
    if not names or len(set(names)) != len(names) or any(n not in ('iwslt2017','wmt24pp') for n in names):
        raise ValueError('Choose unique dataset names: iwslt2017, wmt24pp')
    limit = config['data'].get('limit_per_dataset',0)
    if type(limit) is not int or limit < 0:
        raise ValueError('limit_per_dataset must be an integer >= 0')
    if 'models' in config:
        if 'model' in config or 'configurations' in config:
            raise ValueError('Use models or the legacy model and configurations fields')
        if 'server_command' in config:
            raise ValueError('Set engine.command on each model alias')
        aliases = resolve_aliases(config)
        configs = [entry['settings'] for entry in aliases.values()]
        models = [entry['model'] for entry in aliases.values()]
    else:
        if any(config['wandb'].get(key) for key in
               ('include_cpu_utilization', 'include_gpu_utilization', 'upload_gpu_traces')):
            raise ValueError('W&B utilization and GPU trace options require a models configuration')
        config.setdefault('server_command',['litert','lm','serve','--host','127.0.0.1','--port','9379'])
        configs = config['configurations']
        models = [config['model']]
        if not configs or len({json.dumps(c, sort_keys=True) for c in configs}) != len(configs):
            raise ValueError('Require a nonempty list of unique configurations')
    if mode in ('trace', 'full') and any(not model.get('verify_loaded_file', True) for model in models):
        raise ValueError(f'{mode.capitalize()} mode requires model file verification')
    if 'trial_order_seed' in config and type(config['trial_order_seed']) is not int:
        raise ValueError('trial_order_seed must be an integer')
    for settings in configs:
        required = {'backend','cpu_threads','max_output_tokens'}
        if not required <= settings.keys() or settings.keys() - required - {'max_num_tokens'}:
            raise ValueError('Each configuration needs backend, cpu_threads, max_output_tokens; max_num_tokens is optional')
        if settings['backend'] not in ('cpu','gpu'):
            raise ValueError('backend must be cpu or gpu')
        if any(type(settings[k]) is not int or settings[k] < 1 for k in ('cpu_threads','max_output_tokens')):
            raise ValueError('Threads and output tokens must be positive integers')
        capacity = settings.get('max_num_tokens')
        if capacity is not None:
            if type(capacity) is not int or capacity < 1:
                raise ValueError('max_num_tokens must be a positive integer or null')
            if capacity <= settings['max_output_tokens']:
                raise ValueError('max_num_tokens must leave room for input as well as max_output_tokens')
    return config


def resolve_aliases(config):
    if not config['models']:
        raise ValueError('models must contain at least one configuration')
    aliases = {}
    required = {*SETTING_FIELDS, 'id', 'path', 'engine', 'verify_loaded_file'}
    engine_required = {'command', 'speculative_decoding'}
    for alias, entry in config['models'].items():
        if not alias.strip():
            raise ValueError('Model aliases must be nonempty')
        if missing := required - entry.keys():
            raise ValueError(f'{alias}: missing fields {", ".join(sorted(missing))}')
        if unknown := entry.keys() - required - {'dtype_quantization'}:
            raise ValueError(f'{alias}: unknown fields {", ".join(sorted(unknown))}')
        for field in ('id', 'path'):
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                raise ValueError(f'{alias}: {field} must be a nonempty string')
        dtype_quantization = entry.get('dtype_quantization')
        if dtype_quantization is not None and (
            not isinstance(dtype_quantization, str) or not dtype_quantization.strip()
        ):
            raise ValueError(f'{alias}: dtype_quantization must be a nonempty string or null')
        verify = entry['verify_loaded_file']
        if type(verify) is not bool:
            raise ValueError(f'{alias}: verify_loaded_file must be a boolean')
        engine = entry['engine']
        if missing := engine_required - engine.keys():
            raise ValueError(f'{alias}: missing engine fields {", ".join(sorted(missing))}')
        command = engine['command']
        if isinstance(command, str):
            command = shlex.split(command)
        if not isinstance(command, list) or not command or not all(isinstance(arg, str) and arg for arg in command):
            raise ValueError(f'{alias}: engine.command must contain a command and optional arguments')
        if unknown := engine.keys() - engine_required - {'build_id'}:
            raise ValueError(f'{alias}: unknown engine fields {", ".join(sorted(unknown))}')
        if type(engine['speculative_decoding']) is not bool:
            raise ValueError(f'{alias}: engine.speculative_decoding must be a boolean')
        build_id = engine.get('build_id')
        if build_id is not None and (not isinstance(build_id, str) or not build_id.strip()):
            raise ValueError(f'{alias}: engine.build_id must be a nonempty string or null')
        aliases[alias] = {
            'model': {'id': entry['id'], 'path': entry['path'], 'verify_loaded_file': verify},
            'engine': {**engine, 'command': command},
            'settings': {field: entry[field] for field in SETTING_FIELDS},
        }
    return aliases


def inspect_alias_files(config):
    files = {}
    for alias, entry in resolve_aliases(config).items():
        model = Path(entry['model']['path'])
        executable = shutil.which(entry['engine']['command'][0])
        if not model.is_file():
            raise ValueError(f'{alias}: missing model {model}')
        if not executable:
            raise ValueError(f"{alias}: engine executable not found: {entry['engine']['command'][0]}")
        files[alias] = (model, Path(executable).absolute())
    hashes = {path: hash_file(path) for path in dict.fromkeys(path for pair in files.values() for path in pair)}
    return {alias: {'model_sha256': hashes[model], 'engine_sha256': hashes[engine],
                    'engine_executable': str(engine)} for alias, (model, engine) in files.items()}


def expand_trials(config, model_hash=None, alias_files=None):
    """One server per configuration/repetition, always using prepared translations."""
    if 'models' in config:
        aliases = resolve_aliases(config)
        rng = random.Random(config.get('trial_order_seed', 0))
        output = []
        for repetition in range(1, config['repetitions'] + 1):
            order = list(aliases)
            if 'trial_order_seed' in config:
                rng.shuffle(order)
            for alias in order:
                identity = {'alias': alias, **aliases[alias], **(alias_files or {}).get(alias, {})}
                config_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
                output.append(dict(identity, config_id=config_id, repetition=repetition,
                                   trial_id=f'{config_id}-r{repetition}'))
        return output
    output = []
    for settings in config['configurations']:
        identity = {'model':config['model'], 'model_sha256':model_hash, 'settings':settings,
                    'temperature':0, 'thinking':False, 'speculative_decoding':False}
        cid = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:12]
        for repetition in range(1,config['repetitions']+1):
            output.append({'config_id':cid, 'repetition':repetition,
                           'trial_id':f'{cid}-r{repetition}', 'settings':settings})
    return output
