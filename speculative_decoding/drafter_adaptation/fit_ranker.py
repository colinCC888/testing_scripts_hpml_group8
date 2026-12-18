"""Fit a rank-8 correction to the existing candidate scores."""
import json
from pathlib import Path

from huggingface_hub import snapshot_download
import numpy as np
import torch
import torch.nn.functional as F
from transformers import Gemma4AssistantForCausalLM

from .export_ranker import REVISION

DIR = Path('drafter-distill')
torch.manual_seed(20261130)
torch.set_num_threads(4)
data = np.load(DIR / 'examples.npz')
features = torch.from_numpy(data['features']).float()
candidates = torch.from_numpy(data['candidates']).long()
scores = torch.from_numpy(data['scores']).float()
train = torch.from_numpy(np.flatnonzero(data['split'] == 'train'))
valid = torch.from_numpy(np.flatnonzero(data['split'] == 'valid'))
assert len(train) and len(valid)
path = snapshot_download('google/gemma-4-E2B-it-assistant', revision=REVISION,
                         allow_patterns=['config.json', 'model.safetensors'])
assistant = Gemma4AssistantForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
weight = assistant.lm_head.weight.detach()
left = torch.nn.Parameter(torch.randn(256, 8) * 0.02)
right = torch.nn.Parameter(torch.zeros(8, 256))
optimizer = torch.optim.AdamW([left, right], lr=0.001, weight_decay=0.01)


def predict(batch):
    correction = (features[batch] @ left) @ right
    selected_weight = weight[candidates[batch]]
    return scores[batch] + (selected_weight * correction.unsqueeze(1)).sum(-1)


@torch.no_grad()
def score(indices):
    correct, loss = 0, 0.0
    for batch in indices.split(32):
        predicted = predict(batch)
        correct += int((predicted.argmax(-1) == 0).sum())
        loss += F.cross_entropy(predicted, torch.zeros(len(batch), dtype=torch.long), reduction='sum').item()
    return correct / len(indices), loss / len(indices)


history = []
best = None
for epoch in range(7):
    if epoch:
        for batch in train[torch.randperm(len(train))].split(32):
            predicted = predict(batch)
            labels = torch.zeros(len(batch), dtype=torch.long)
            penalty = (predicted - scores[batch]).square().mean()
            loss = F.cross_entropy(predicted, labels) + 0.08 * penalty
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    accuracy, loss = score(valid)
    history.append({'epoch': epoch, 'candidate_top1': accuracy, 'nll': loss})
    print(history[-1], flush=True)
    if epoch and (best is None or (accuracy, -loss) > best):
        best = (accuracy, -loss)
        selected_epoch = epoch
        with torch.no_grad():
            np.save(DIR / 'adapter.npy', (torch.eye(256) + left @ right).numpy())
(DIR / 'training.json').write_text(json.dumps({
    'train_reached_in_candidate_positions': len(train), 'validation_reached_in_candidate_positions': len(valid),
    'rank': 8, 'selected_epoch': selected_epoch, 'validation': history,
    'note': 'Validation is in-candidate top-1 on original drafter trajectory with 63 hard negatives',
}, indent=2) + '\n')
