"""Export the Google Gemma 4 E2B assistant against Q3's shared KV cache."""
import argparse
from pathlib import Path

import numpy as np
import torch
import litert_torch
from ai_edge_litert.interpreter import Interpreter
from huggingface_hub import snapshot_download
from transformers import Gemma4AssistantForCausalLM
from transformers.models.gemma4 import modeling_gemma4

REVISION = "2d874ef7d29f9a30599a1e4b3c1cbc9595f005df"
EAGER_ATTENTION = modeling_gemma4.eager_attention_forward


def shared_attention(module, query, key, value, attention_mask, scaling, **kwargs):
    heads, head_dim = query.shape[1], query.shape[-1]
    scores = torch.mm(query.reshape(heads, head_dim), key.reshape(-1, head_dim).T) * scaling
    weights = torch.softmax(scores + attention_mask.reshape(1, -1), dim=-1)
    attended = torch.mm(weights, value.reshape(-1, head_dim)).reshape(1, 1, heads, head_dim)
    return attended, weights.reshape(1, heads, 1, -1)


class Drafter(torch.nn.Module):
    def __init__(self, assistant, window, diagnostic=False):
        super().__init__()
        self.assistant = assistant
        self.register_buffer("slots", torch.arange(1024, dtype=torch.int32))
        self.window = window
        self.diagnostic = diagnostic

    def forward(self, activations, input_pos, kv_cache_k_13, kv_cache_v_13,
                kv_cache_k_14, kv_cache_v_14, mask):
        # Runtime passes position of the last committed target token.
        recent = self.slots > input_pos[0] - self.window
        shared = {
            "sliding_attention": (kv_cache_k_13, kv_cache_v_13.transpose(-1, -2)),
            "full_attention": (kv_cache_k_14, kv_cache_v_14.transpose(-1, -2)),
        }
        assistant = self.assistant
        embedded = assistant.pre_projection(activations)
        hidden = assistant.model(
            inputs_embeds=embedded,
            position_ids=input_pos.reshape(1, 1),
            attention_mask={
                "full_attention": torch.where(mask, 0.0, -1e30),
                "sliding_attention": torch.where(mask & recent, 0.0, -1e30),
            },
            shared_kv_states=shared, use_cache=False,
        ).last_hidden_state

        # Keep the upstream ordered-embedding head, with tensor-only fill.
        head = assistant.masked_embedding
        clusters = torch.topk(head.centroids(hidden), head.centroid_intermediate_top_k, dim=-1).indices
        ordering = head.token_ordering.reshape(head.num_centroids, head.vocab_size_per_centroid)
        selected = ordering.index_select(0, clusters.flatten()).reshape(1, 1, -1)
        weights = assistant.lm_head.weight.index_select(0, selected.flatten())
        scores = (hidden @ weights.transpose(0, 1))
        logits = (torch.zeros((1, 1, head.vocab_size), dtype=hidden.dtype, device=hidden.device)
                  + scores.min() - 1.0)
        out = {"logits": logits.scatter(-1, selected, scores),
               "projected_activations": assistant.post_projection(hidden)}
        if self.diagnostic:
            out.update(features=hidden, candidates=selected.to(torch.int32))
        return out


def main(path, diagnostic=False, adapter_path=None):
    snapshot = snapshot_download("google/gemma-4-E2B-it-assistant", revision=REVISION,
                                 allow_patterns=["config.json", "model.safetensors"])
    assistant = Gemma4AssistantForCausalLM.from_pretrained(
        snapshot, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    if adapter_path:
        matrix = torch.from_numpy(np.load(adapter_path))
        assert matrix.shape == (256, 256) and matrix.dtype == torch.float32
        with torch.no_grad():
            # h @ matrix @ W.T == h @ (W @ matrix.T).T.
            assistant.lm_head.weight.copy_(assistant.lm_head.weight @ matrix.T)
    window = assistant.config.text_config.sliding_window
    drafter = Drafter(assistant, window, diagnostic).eval()
    generator = torch.Generator().manual_seed(19)
    inputs = {"activations": torch.randn((1, 1, 3072), generator=generator),
              "input_pos": torch.tensor([31], dtype=torch.int32)}
    for layer, dim in ((13, 256), (14, 512)):
        inputs[f"kv_cache_k_{layer}"] = torch.randn((1, 1, 1024, dim), generator=generator)
        inputs[f"kv_cache_v_{layer}"] = torch.randn((1, 1, dim, 1024), generator=generator)
    inputs["mask"] = (torch.arange(1024) <= 31).reshape(1, 1, 1, 1024)
    cases = []
    with torch.no_grad():
        # The public assistant receives the valid KV prefix, as in HF generation.
        for position in (31, 700):
            inputs["input_pos"][0] = position
            inputs["mask"] = (torch.arange(1024) <= position).reshape(1, 1, 1, 1024)
            shared = {}
            for kind, layer, start in (("sliding_attention", 13, max(0, position-window+1)),
                                       ("full_attention", 14, 0)):
                shared[kind] = (inputs[f"kv_cache_k_{layer}"][:, :, start:position+1],
                                inputs[f"kv_cache_v_{layer}"][..., start:position+1].transpose(-1, -2))
            modeling_gemma4.eager_attention_forward = EAGER_ATTENTION
            reference = assistant(inputs_embeds=inputs["activations"],
                                  position_ids=inputs["input_pos"].reshape(1, 1),
                                  shared_kv_states=shared)
            modeling_gemma4.eager_attention_forward = shared_attention
            actual = drafter(**inputs)
            torch.testing.assert_close(actual["logits"], reference.logits, rtol=1e-4, atol=4e-3)
            assert actual["logits"].argmax() == reference.logits.argmax()
            torch.testing.assert_close(actual["projected_activations"], reference.last_hidden_state,
                                       rtol=1e-4, atol=4e-3)
            cases.append((position, {k: v.clone() for k, v in inputs.items()}, actual))
            print(f"Matched public assistant at position {position}", flush=True)
        converter = litert_torch.signature("mtp_drafter", drafter, sample_kwargs=inputs)
        converter.convert(strict_export=False).export(str(path))
        runner = Interpreter(model_path=str(path), num_threads=1).get_signature_runner("mtp_drafter")
        for position, case, expected in cases:
            converted = runner(**{key: value.numpy() for key, value in case.items()})
            assert expected["logits"].argmax().item() == converted["logits"].argmax()
            for key, value in expected.items():
                if key == "candidates":
                    assert set(converted[key].flatten()) == set(value.numpy().flatten())
                    continue
                gap = float(np.max(np.abs(converted[key] - value.numpy())))
                print(f"position={position}, {key}, max_abs_error={gap}", flush=True)
                assert gap < 0.01


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    main(args.output, args.diagnostic, args.adapter)
