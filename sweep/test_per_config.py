import io
import json
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare_datasets as prep
import evaluate_translations as ev
import sweep


def test_iwslt_row_mapping():
    row = {'translation': {'zh': '你好世界', 'en': 'Hello world'}}
    pair = prep.iwslt_pair(row, 0, 'test')
    assert pair['source'] == '你好世界'
    assert pair['reference'] == 'Hello world'
    assert pair['direction'] == 'zh-en'
    assert pair['id'] == 'iwslt2017-test-000000'


def test_wmt_schema_and_reference():
    row = {'lp': 'en-zh_CN', 'segment_id': 14, 'document_id': 'abc', 'domain': 'news',
           'source': 'I like tea.', 'original_target': '我喜欢茶', 'target': '我喜歡喝茶。'}
    p = prep.wmt_pair(row)
    assert p['reference'] == row['target']
    assert p['direction'] == 'en-zh'
    assert p['document_id'] == 'abc'


def test_iwslt_test_parquet_shard_patterns():
    files = ['iwslt2017-zh-en/train/0000.parquet',
             'iwslt2017-zh-en/iwslt2017-test.parquet',
             'iwslt2017-zh-en/test/0000.parquet']
    selected = prep.choose_iwslt_files(files, 'test')
    assert len(selected) == 1
    assert '/test/' in selected[0]
    assert all('test' in s for s in selected)


def test_prompt_direction():
    a = ev.make_prompt({'direction': 'zh-en', 'source': '你好'})
    b = ev.make_prompt({'direction': 'en-zh', 'source': 'Hello'})
    assert 'into English' in a and '你好' in a
    assert 'into Simplified Chinese' in b


def test_aggregate_complete_and_incomplete():
    pairs = [{'id': '1', 'domain': 'news'}, {'id': '2', 'domain': 'news'}]
    row = lambda i: {'id': i, 'domain': 'news', 'status': 'ok', 'prediction': 'apple',
                     'reference': 'apple', 'latency_seconds': 2, 'ttft_client_seconds': .5}
    with patch.object(ev, 'chrf_score', return_value=99.0):
        partial = ev.aggregate(pairs, {'1': row('1')})
        assert partial['chrfpp'] is None and partial['chrfpp_partial'] == 99.0
        complete = ev.aggregate(pairs, {'1': row('1'), '2': row('2')})
        assert complete['chrfpp'] == 99.0 and complete['complete']


def test_sweep_zero_not_a_valid_measurement(tmp_path):
    c = {'id': 'cpu_p128_d64_t4', 'backend': 'cpu', 'prefill_tokens': 128,
         'decode_tokens': 64, 'cpu_thread_count': 4, 'swept': 'baseline'}
    from types import SimpleNamespace
    args = SimpleNamespace(model='/tmp/model.litertlm', runs=1, timeout=1,
                           cooldown_temp=0, cooldown_timeout=0)
    failed = {'returncode': 0, 'output': 'Prefill speed: 0.00 tokens/s\nDecode speed: 0.00 tokens/s\nInit time: 0.7 s\nTime to first token: 1.0 s'}
    with patch.object(sweep, 'command', return_value=failed):
        s = sweep.run_config(c, args, tmp_path / 'config', None)
    assert s['status'] == 'failed'
    assert s['successful_runs'] == 0


def test_stream_parsing_mocked():
    class Response:
        headers = {'Content-Type': 'text/event-stream'}
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def __iter__(self):
            return iter([b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n',
                         b'data: {"choices":[{"delta":{"content":"\xe4\xbd\xa0"}}]}\n',
                         b'data: {"choices":[{"delta":{"content":"\xe5\xa5\xbd"}}]}\n',
                         b'data: [DONE]\n'])
    with patch.object(ev.urllib.request, 'urlopen', return_value=Response()):
        text, ttft, duration, reason = ev.chat_stream('http://127.0.0.1:9379', 'fake', 'hi', 5, 5)
    assert text == '你好' and 0 <= ttft <= duration and reason is None


def test_resume_settings_guard(tmp_path):
    inp = tmp_path / 'pairs.jsonl'
    prep.write_jsonl(inp, [{'id':'1','source':'你好','reference':'Hello',
                           'dataset':'iwslt2017','direction':'zh-en'}])
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'settings.json').write_text('{}')
    with patch.object(ev, 'chat_stream', return_value=('Hello', .1, 1.0)):
        try:
            ev.evaluate(inp, out, 'http://127.0.0.1:9379', 'fake')
            assert False, 'expected mismatch'
        except RuntimeError as exc:
            assert 'Conflicting' in str(exc)


def test_mocked_evaluation_and_resume(tmp_path):
    prepared = tmp_path / 'prepared.jsonl'
    prep.write_jsonl(prepared, [
        {'id': 'a', 'dataset': 'iwslt2017', 'direction': 'zh-en',
         'domain': 'ted', 'source': '你好', 'reference': 'Hello'},
        {'id': 'b', 'dataset': 'iwslt2017', 'direction': 'zh-en',
         'domain': 'ted', 'source': '再见', 'reference': 'Goodbye'}])
    out = tmp_path / 'eval'
    with patch.object(ev, 'chat_stream', side_effect=[('Hello', .1, 1.1, 'stop'),
                                                     ('Goodbye', .2, 1.2, 'stop')]) as fake, patch.object(ev, 'chrf_score', return_value=100.0):
        summary = ev.evaluate(prepared, out, 'http://127.0.0.1:9379', 'gemma', log_every=1)
        assert summary['complete'] and summary['chrfpp'] == 100.0
        assert fake.call_count == 2
    with patch.object(ev, 'chat_stream') as fake, patch.object(ev, 'chrf_score', return_value=100.0):
        ev.evaluate(prepared, out, 'http://127.0.0.1:9379', 'gemma')
        fake.assert_not_called()
    assert len((out / 'predictions.jsonl').read_text(encoding='utf-8').splitlines()) == 2


def test_eval_key_ignores_synthetic_prefill():
    import run_all
    from types import SimpleNamespace
    args = SimpleNamespace(base_prefill=128, base_decode=64, base_threads=4, mode='grid', backend='cpu',
                           prefill_tokens='32,64,128,256,512,1024', decode_tokens='32,64,128,256',
                           cpu_thread_count='1,2,3,4')
    configs, _, _ = sweep.build_configs(args)
    assert len(configs) == 96
    assert len({run_all.eval_key(c) for c in configs}) == 16
