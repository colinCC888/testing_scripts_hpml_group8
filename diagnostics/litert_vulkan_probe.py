"""Run a short isolated LiteRT-LM 0.20 GPU workload with an optional Vulkan layer.

This is a diagnostic, not the benchmark pipeline. The optional HPML Vulkan
layer waits for submissions; its timestamps are not calibrated to Perfetto.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--prefill', type=int, default=32)
    parser.add_argument('--decode', type=int, default=1)
    args = parser.parse_args()
    if args.prefill < 1 or args.decode < 1:
        parser.error('prefill and decode must be positive')

    from litert_lm._ffi import _get_lib, call_checked, create_checked
    from litert_lm.session import Session

    trace = None
    if os.environ.get('HPML_EXTERNAL_TRACE'):
        trace = ctypes.CDLL(os.environ['HPML_EXTERNAL_TRACE'])
        trace.hpml_trace_phase.argtypes = [ctypes.c_char_p]

    def phase(name, action):
        if trace:
            trace.hpml_trace_phase(name.encode())
        started = time.monotonic_ns()
        try:
            action()
        finally:
            if trace:
                trace.hpml_trace_phase(b'off')
        print(json.dumps({'phase': name, 'start_monotonic_ns': started,
                          'end_monotonic_ns': time.monotonic_ns()}), flush=True)

    lib = _get_lib()
    settings = create_checked(lib, 'litert_lm_engine_settings_create', str(args.model), 'gpu', None, None)
    try:
        call_checked(lib, 'litert_lm_engine_settings_enable_benchmark', settings)
        call_checked(lib, 'litert_lm_engine_settings_set_max_num_tokens', settings, 4096)
        call_checked(lib, 'litert_lm_engine_settings_set_num_prefill_tokens', settings, args.prefill)
        call_checked(lib, 'litert_lm_engine_settings_set_num_decode_tokens', settings, args.decode)
        call_checked(lib, 'litert_lm_engine_settings_set_enable_speculative_decoding', settings, False)
        call_checked(lib, 'litert_lm_engine_settings_set_gpu_wait_for_weight_uploads', settings, True)
        engine = create_checked(lib, 'litert_lm_engine_create', settings)
    finally:
        lib.litert_lm_engine_settings_delete(settings)
    try:
        for repetition in ('warmup', 'measured'):
            ptr = create_checked(lib, 'litert_lm_engine_create_session', engine, None)
            session = Session(lib, ptr)
            try:
                phase(repetition + '_prefill', lambda: session.run_prefill(['How are you']))
                phase(repetition + '_decode', session.run_decode)
                info = session.get_benchmark_info()
                if info.last_prefill_token_count != args.prefill or info.last_decode_token_count != args.decode:
                    raise RuntimeError('Runtime token counts differ from requested diagnostic workload')
            finally:
                session.close()
    finally:
        lib.litert_lm_engine_delete(engine)


if __name__ == '__main__':
    main()
