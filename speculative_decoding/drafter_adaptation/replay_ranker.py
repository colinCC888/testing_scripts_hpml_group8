"""Record reached draft positions and teacher ranks using the Q3 LiteRT graphs."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

from ai_edge_litert.interpreter import Interpreter
from jinja2 import Environment, StrictUndefined
from litert_lm_builder.runtime.proto import llm_metadata_pb2
import numpy as np
from tokenizers import Tokenizer

from pipeline.inference import make_prompt


class Replay:
    def __init__(self, graphs, draft, metadata, prefill=True):
        target = Interpreter(model_path=str(graphs / 'model.tflite'), num_threads=4)
        self.decode = target.get_signature_runner('decode')
        self.verify = target.get_signature_runner('verify')
        self.prefill = {n: target.get_signature_runner(f'prefill_{n}')
                        for n in (128, 256, 512)} if prefill else {}
        self.embedders = {}
        for key, kind in (('embeddings', 'embedder'), ('per_layer_embeddings', 'per_layer_embedder')):
            model = Interpreter(model_path=str(graphs / f'{kind}.tflite'), num_threads=4)
            runners = {1: model.get_signature_runner(f'decode_{kind}')}
            runners.update({n: model.get_signature_runner(f'prefill_{kind}_{n}') for n in self.prefill})
            self.embedders[key] = runners
        self.draft = Interpreter(model_path=str(draft), num_threads=4).get_signature_runner('mtp_drafter')
        self.draft_keys = [k for k in self.draft.get_input_details() if k.startswith('kv_cache')]
        self.initial = {k: np.zeros(info['shape'], dtype=info['dtype'])
                        for k, info in self.decode.get_input_details().items() if k.startswith('kv_cache')}
        self.slots = np.arange(self.decode.get_input_details()['mask']['shape'][-1])
        self.tokenizer = Tokenizer.from_file(str(metadata / 'tokenizer.json'))
        env = Environment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
        env.filters['tojson'] = lambda value, **kw: json.dumps(value, ensure_ascii=False, **kw)
        self.template = env.from_string((metadata / 'chat_template.jinja').read_text())
        self.config = json.loads((metadata / 'tokenizer_config.json').read_text())
        llm = llm_metadata_pb2.LlmMetadata.FromString((metadata / 'llm_metadata.pb').read_bytes())
        self.stops = [
            list(item.token_ids.ids) if item.HasField('token_ids') else self.tokenize(item.token_str.replace(r'\n', '\n'))
            for item in llm.stop_tokens
        ]
        self.stops = [tokens for tokens in self.stops if tokens]
        for token in ('<eos>', '<turn|>'):
            token_id = self.tokenizer.token_to_id(token)
            if token_id is not None and [token_id] not in self.stops:
                self.stops.append([token_id])
        self.pad = self.tokenizer.token_to_id(self.config['pad_token'])

    def tokenize(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def prompt(self, row):
        text = self.template.render(
            messages=[{'role': 'user', 'content': make_prompt(row)}],
            bos_token=self.config['bos_token'], eos_token=self.config['eos_token'],
            add_generation_prompt=True, enable_thinking=False, tools=None,
        )
        return self.tokenize(text)

    @lru_cache(maxsize=512)
    def embed(self, key, token):
        return self.embed_batch(key, [token])

    def embed_batch(self, key, tokens):
        runner = self.embedders[key][len(tokens)]
        dtype = runner.get_input_details()['token_ids']['dtype']
        return runner(token_ids=np.asarray([tokens], dtype=dtype))['embeddings']

    def target_step(self, runner, tokens, pos, cache, batch=False):
        positions = np.arange(pos, pos + len(tokens), dtype=np.int32)
        args = {key: self.embed_batch(key, tokens) if batch else
                np.concatenate([self.embed(key, token) for token in tokens], axis=1)
                for key in self.embedders}
        return runner(**args, input_pos=positions,
                      mask=(self.slots <= positions[:, None])[None, None, :, :], **cache)

    def cache(self, output):
        return {key: output[key] for key in self.initial}

    def prime(self, ids, fast):
        cache = self.initial
        size = next((n for n in self.prefill if n >= len(ids)-1), None) if fast else None
        if size and len(ids) > 1:
            given = ids[:-1] + [self.pad] * (size - len(ids) + 1)
            cache = self.cache(self.target_step(self.prefill[size], given, 0, cache, batch=True))
            start = len(ids)-1
        else:
            start = 0
        for pos in range(start, len(ids)):
            result = self.target_step(self.decode, [ids[pos]], pos, cache)
            cache = self.cache(result)
        return int(result['logits'].argmax()), result['activations'], cache

    def finished(self, tokens):
        return any(len(s) <= len(tokens) and tokens[-len(s):] == s for s in self.stops)

    def sequential(self, seed, position, cache, cap):
        tokens = [seed]
        while len(tokens) < cap and not self.finished(tokens):
            output = self.target_step(self.decode, [tokens[-1]], position, cache)
            cache = self.cache(output)
            tokens.append(int(output['logits'].argmax()))
            position += 1
        return tokens

    def check(self, row, cap, reference=False, save_examples=False):
        ids = self.prompt(row)
        if not ids or len(ids) + cap + 3 > len(self.slots):
            return {'status': 'context_limit', 'prompt_tokens': len(ids)}
        seed, state, cache = self.prime(ids, fast=True)
        expected = None
        if reference:
            slow_seed, _, slow_cache = self.prime(ids, fast=False)
            expected = self.sequential(slow_seed, len(ids), slow_cache, cap)
        tokens, position, rounds = [seed], len(ids), []
        examples = []
        while len(tokens) < cap and not self.finished(tokens):
            proposals, logits = [tokens[-1]], []
            step_features, step_candidates = [], []
            for _ in range(3):
                values = self.draft(
                    activations=np.concatenate((self.embed('embeddings', proposals[-1]), state), axis=-1),
                    input_pos=np.array([position - 1], dtype=np.int32),
                    mask=(self.slots < position).reshape(1, 1, 1, -1),
                    **{key: cache[key] for key in self.draft_keys},
                )
                scores = values['logits'][0, 0]
                proposals.append(int(scores.argmax()))
                logits.append(scores)
                if save_examples:
                    step_features.append(values['features'][0, 0])
                    step_candidates.append(values['candidates'][0, 0])
                state = values['projected_activations']
            output = self.target_step(self.verify, proposals, position, cache)
            cache = self.cache(output)
            verified = [int(x) for x in output['logits'].argmax(-1)[0]]
            accepted = 0
            decisions = []
            block_examples = []
            for i, (guess, correct, scores) in enumerate(zip(proposals[1:], verified, logits), 1):
                threshold = scores.min()
                count = int(np.count_nonzero(scores > threshold))
                assert count == 4096, f'Unexpected candidate count {count}'
                match = guess == correct
                rank = int(np.count_nonzero(scores > scores[correct])) + 1 if scores[correct] > threshold else None
                decisions.append({'step': i, 'draft_id': guess, 'q3_id': correct,
                                  'candidate_rank': rank, 'accepted': match})
                if save_examples and rank is not None:
                    candidates = step_candidates[i-1]
                    assert scores[candidates].min() > threshold
                    negatives = candidates[candidates != correct]
                    top = negatives[np.argpartition(scores[negatives], -63)[-63:]]
                    selected = np.concatenate(([correct], top)).astype(np.int32)
                    block_examples.append((step_features[i-1], selected, scores[selected]))
                if not match:
                    break
                accepted += 1
            rounds.append({'position': position, 'accepted': accepted, 'decisions': decisions})
            examples.append(block_examples)
            state = output['activations'][:, accepted:accepted + 1]
            position += accepted + 1
            for token in verified[:accepted+1]:
                tokens.append(token)
                if len(tokens) == cap or self.finished(tokens):
                    break
        if rounds:
            rounds[-1]['terminal'] = True
        if expected is not None and tokens != expected:
            first = next((i for i, (x, y) in enumerate(zip(tokens, expected)) if x != y),
                         min(len(tokens), len(expected)))
            raise AssertionError(f'{row["id"]}: greedy streams differ at token {first}')
        return {'status': 'ok', 'prompt_tokens': len(ids), 'generated_ids': tokens,
                'text': self.tokenizer.decode(tokens, skip_special_tokens=True),
                'stop': 'eos' if self.finished(tokens) else 'cap',
                'sequential_checked': reference, 'rounds': rounds,
                'examples': [item for block in examples[:-1] for item in block]}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('inputs', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--cap', type=int, default=256)
    p.add_argument('--no-prefill', action='store_true')
    p.add_argument('--drafter', type=Path, default=Path('q3-mtp/gemma4-e2b-drafter.tflite'))
    p.add_argument('--training', type=Path, help='Write reached in-candidate training examples')
    args = p.parse_args()
    replay = Replay(Path('q3-verify-quantized/extracted'), args.drafter,
                    Path('q3-verify-legacy'), prefill=not args.no_prefill)
    checked = set()
    examples, groups = [], []
    with args.output.open('x') as stream:
        for line in args.inputs.read_text().splitlines():
            row = json.loads(line)
            result = replay.check(row, args.cap, reference=row['direction'] not in checked,
                                  save_examples=bool(args.training))
            found = result.pop('examples', [])
            examples.extend(found)
            groups.extend([row.get('split', '')] * len(found))
            record = {'id': row['id'], 'direction': row['direction'], **result}
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            stream.flush()
            if result.get('sequential_checked'):
                checked.add(row['direction'])
            print(row['direction'], row['id'], result['status'], len(result.get('rounds', [])), flush=True)
    if args.training:
        features, candidates, scores = map(np.stack, zip(*examples))
        np.savez_compressed(args.training, features=features, candidates=candidates, scores=scores,
                            split=groups)
