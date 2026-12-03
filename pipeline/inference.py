"""Native server lifecycle and one streamed translation; no scoring or uploads."""
import json
import math
import os
import signal
import socket
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from .metrics import percentile

def make_prompt(pair):
    src = 'Chinese' if pair['direction'] == 'zh-en' else 'English'
    dst = 'English' if pair['direction'] == 'zh-en' else 'Simplified Chinese'
    return (f'Translate the following {src} text into {dst}. '
            'Output only the translation, without explanation or quotation marks.\n\n'
            f'Text:\n{pair["source"]}')


def json_get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as res:
        return json.load(res)


def identify_model_id(base_url, requested=None):
    models = [x['id'] for x in json_get(base_url.rstrip('/') + '/v1/models')['data']]
    if requested:
        if requested not in models:
            raise RuntimeError(f'Model ID {requested!r} missing from /v1/models; available: {models}')
        return requested
    if len(models) != 1:
        raise RuntimeError(f'Multiple or no models registered: {models}; pass --model-id explicitly')
    return models[0]


def _get_delta(event):
    choices = event.get('choices', [])
    if not choices:
        return ''
    delta = choices[0].get('delta', {}) or {}
    data = delta.get('content', '')
    if isinstance(data, str):
        return data
    if isinstance(data, list):
        return ''.join(x.get('text', '') for x in data if isinstance(x, dict))
    return ''


def native_metrics(timings):
    """Read optional measurements emitted by an instrumented engine."""
    result = {}
    for phase in ('prefill', 'decode'):
        tokens = timings.get(f'{phase}_tokens')
        duration = timings.get(f'{phase}_duration_seconds')
        if (type(tokens) is int and tokens > 0 and type(duration) in (int, float)
                and math.isfinite(duration) and duration > 0):
            result.update({f'{phase}_tokens': tokens, f'{phase}_duration_seconds': duration,
                           f'{phase}_tokens_per_second': tokens / duration})
    active = timings.get('speculative_decoding_active')
    if type(active) is bool:
        result['speculative_decoding_active'] = active
    if result:
        result['native_metrics_source'] = 'SSE litert_timings'
    return result


def chat_stream(base_url, model_id, prompt, max_tokens, timeout, include_details=False, on_first_text=None):
    """Return (translation, client TTFT, total seconds, finish_reason).

    TTFT is measured to the first nonempty streamed text chunk, not engine TTFT.
    """
    payload = {'model': model_id, 'messages': [{'role': 'user', 'content': prompt}],
               'max_tokens': max_tokens, 'temperature': 0, 'stream': True,
               'stream_options': {'include_usage': True}}
    req = urllib.request.Request(base_url.rstrip('/') + '/v1/chat/completions',
              data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
              headers={'Content-Type': 'application/json', 'Accept': 'text/event-stream'}, method='POST')
    start_ns = time.monotonic_ns()
    start = start_ns / 1e9
    parts, first, finish_reason = [], None, None
    chunk_times, usage = [], None
    timings = {}
    with urllib.request.urlopen(req, timeout=timeout) as res:
        ctype = res.headers.get('Content-Type', '')
        if 'text/event-stream' not in ctype:
            # If a server ignores stream, do not pass off nonstream data as TTFT.
            raise RuntimeError(f'Server does not support SSE streaming (Content-Type={ctype!r})')
        for raw_line in res:
            line = raw_line.decode('utf-8').strip()
            if not line.startswith('data:'):
                continue
            data = line[5:].strip()
            if data == '[DONE]':
                break
            if not data:
                continue
            event = json.loads(data)
            if isinstance(event.get('litert_timings'), dict):
                timings.update(event['litert_timings'])
            if isinstance(event.get('usage'), dict):
                usage = event['usage']
            if 'error' in event:
                raise RuntimeError(f'Server streaming error: {event["error"]}')
            if event.get('choices'):
                reason = event['choices'][0].get('finish_reason')
                if reason is not None:
                    finish_reason = reason
            chunk = _get_delta(event)
            if chunk:
                if first is None:
                    first_ns = time.monotonic_ns()
                    first = first_ns / 1e9 - start
                    if on_first_text:
                        on_first_text(first_ns)
                parts.append(chunk)
                chunk_times.append(time.monotonic() - start)
    end = time.monotonic() - start
    if not parts:
        raise RuntimeError('Server streamed no translation text')
    result = (''.join(parts).strip(), first, end, finish_reason)
    if not include_details:
        return result
    gaps = [b-a for a,b in zip(chunk_times,chunk_times[1:])]
    details = {'stream_text_chunks': len(chunk_times),
               'stream_chunk_interval_seconds_p95': percentile(gaps, .95) if gaps else None,
               'stream_chunk_interval_seconds_median': statistics.median(gaps) if gaps else None,
               'usage': usage,
               'stream_chunks_are_tokens': False,
               'start_monotonic_ns': start_ns, 'first_text_monotonic_ns': first_ns,
               'end_monotonic_ns': time.monotonic_ns()}
    return (*result, {**details, **native_metrics(timings)})



def make_server_config(original, backend, threads, model_id=None, max_num_tokens=None,
                       *, speculative_decoding=False):
    """Return config for a native server. Never write global ~/.litert-lm/config.json.

    Override all pre-existing per-model configurations so they cannot silently
    override the requested backend or CPU thread count. Only known engine flags.
    """
    config = json.loads(json.dumps(original))
    if not isinstance(config, dict):
        raise ValueError('Expected object in existing LiteRT-LM config')
    overrides = {'backend': backend, 'cpu_thread_count': threads, 'speculative_decoding': speculative_decoding,
                 'temperature': 0, 'thinking': False}
    # KV/context capacity is an engine setting, not a synthetic input length or
    # the HTTP output-token limit. Sweep it on the SAME prepared translations.
    # LiteRT-LM's ModelConfig calls this field max_num_tokens. Omitting it keeps
    # the existing per-model/default/runtime capacity; None is never sent.
    if max_num_tokens is not None:
        overrides['max_num_tokens'] = max_num_tokens
    config.setdefault('default', {}).update(overrides)
    for key, val in config.get('models', {}).items():
        if isinstance(val, dict):
            val.update(overrides)
    if model_id:
        config.setdefault('models', {}).setdefault(model_id, {}).update(overrides)
    return config


def server_ready(base_url):
    data = json_get(base_url.rstrip('/') + '/v1/models')
    if not isinstance(data.get('data'), list):
        raise RuntimeError('/v1/models invalid response')


def launch_server(cmd, base_url, logfile, env=None, timeout=150, check_health=lambda: None, on_launch=lambda p: None):
    import urllib.parse
    target = urllib.parse.urlparse(base_url)
    if target.hostname not in ('localhost', '127.0.0.1', '::1'):
        raise RuntimeError('Managed native server must bind locally (127.0.0.1)')
    host, port = target.hostname, target.port or 80
    with socket.socket() as probe:
        probe.settimeout(.7)
        if probe.connect_ex((host, port)) == 0:
            raise RuntimeError(f'Port {port} already occupied; stop the other model server first')
    logfile.parent.mkdir(parents=True, exist_ok=True)
    f = logfile.open('w', encoding='utf-8')
    try:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        on_launch(p)
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            check_health()
            if p.poll() is not None:
                raise RuntimeError(f'Server exited {p.returncode}; review {logfile}')
            try:
                server_ready(base_url)
                return p, f
            except (urllib.error.URLError, TimeoutError, KeyError, RuntimeError, ValueError):
                time.sleep(1)
        raise TimeoutError(f'Server startup timed out; review {logfile}')
    except BaseException:
        if 'p' in locals():
            stop_server(p, None)
        f.close()
        raise


def stop_server(process, stream, grace_seconds=20):
    """Signal only the session we created, including native descendants and perf."""
    try:
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=grace_seconds)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
                raise RuntimeError('Server required SIGKILL; recording may be incomplete')
            finally:
                # A wrapper can exit before one of its workers. Reap that group too.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    finally:
        if stream is not None:
            stream.close()


def verify_loaded_model(pid, model):
    """Record kernel-observed model mappings/open files in the owned process tree."""
    import psutil
    expected = Path(model).resolve()
    matches = []
    root = psutil.Process(pid)
    for process in [root] + root.children(recursive=True):
        try:
            paths = {f.path for f in process.open_files()}
            if hasattr(process, 'memory_maps'):
                try:
                    paths.update(m.path for m in process.memory_maps(grouped=True))
                except (psutil.AccessDenied, NotImplementedError):
                    pass
            if any(Path(p).resolve() == expected for p in paths if p.startswith('/')):
                matches.append({'pid': process.pid, 'name': process.name(), 'exe': process.exe()})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if not matches:
        raise RuntimeError(f'Cannot verify loaded model {expected} in server process tree')
    return {'method': 'process mappings/open files after selected-model request', 'processes': matches,
            'note': 'Observed file use; does not independently verify the requested delegate.'}


def predict_one(pair, settings, base_url, model_id, request_id, emit_first_text):
    """Return raw text plus measured timings, preserving errors and truncated output."""
    started = time.monotonic_ns()
    record = {**pair, 'request_id': request_id, 'prediction': '', 'status': 'error',
              'start_monotonic_ns': started, 'first_text_monotonic_ns': None,
              'ttft_client_seconds': None, 'completion_tokens': None, 'finish_reason': None,
              'max_num_tokens': settings.get('max_num_tokens'),
              'max_output_tokens': settings['max_output_tokens']}
    try:
        text, ttft, latency, reason, details = chat_stream(
            base_url, model_id, make_prompt(pair), settings['max_output_tokens'],
            settings['request_timeout_seconds'], include_details=True, on_first_text=emit_first_text)
        usage = details.get('usage') or {}
        tokens = usage.get('completion_tokens')
        tokens = tokens if type(tokens) is int and tokens >= 0 else None
        record.update(details, prediction=text, ttft_client_seconds=round(ttft, 5),
                      latency_seconds=round(latency, 5), finish_reason=reason,
                      completion_tokens=tokens, prompt_tokens=usage.get('prompt_tokens'),
                      approximate_tpot_seconds=round((latency-ttft)/(tokens-1), 6)
                      if tokens is not None and tokens > 1 else None,
                      true_token_level_itl_available=False, real_token_level_itl_seconds=None)
        if not text:
            raise RuntimeError('Empty translation')
        if reason == 'length' and not settings['allow_truncation']:
            raise RuntimeError('Translation truncated at max_output_tokens')
        # Never shorten the source to make a capacity comparison fit. When the
        # server reports counts, reject a violation of the requested token budget.
        # Missing usage remains unknown; character counts are not token counts.
        capacity = settings.get('max_num_tokens')
        prompt_tokens = usage.get('prompt_tokens')
        if capacity is not None and type(prompt_tokens) is int:
            if prompt_tokens > capacity or (tokens is not None and prompt_tokens+tokens > capacity):
                raise RuntimeError('Reported input/output tokens exceed requested max_num_tokens')
        record['status'] = 'ok'
    except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
        record['error'] = str(exc)
    except KeyboardInterrupt:
        record['error'] = 'Interrupted during request'
        record['interrupted'] = True
    finally:
        record['end_monotonic_ns'] = time.monotonic_ns()
        record.setdefault('latency_seconds', (record['end_monotonic_ns']-started)/1e9)
    return record
