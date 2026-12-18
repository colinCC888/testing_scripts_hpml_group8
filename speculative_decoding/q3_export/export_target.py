"""Export the Gemma 4 E2B target with a four-position verifier."""
import argparse
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from litert_torch.generative.export_hf import export
from litert_torch.generative.export_hf.model_ext.gemma4 import exportable_module

decode = exportable_module.LiteRTExportableModuleForDecoderOnlyLMGenerateExternalEmbedder
prefill = exportable_module.LiteRTExportableModuleForDecoderOnlyLMPrefillExternalEmbedder
TARGET_REPO = "google/gemma-4-E2B-it"
TARGET_REVISION = "4adf15748de9e1a0097b6274cee9c15836c41c37"


def run_transformer(self, embeddings, per_layer_embeddings, input_pos, kv_cache, mask,
                    *, prefill_logits, **kwargs):
    kwargs.update(self.composite_flags())
    # Keep the runtime's boolean signature and feed additive masks to attention.
    additive_mask = torch.where(mask, 0.0, -1e4)
    inputs = self.adapt_inputs(
        None, embeddings, per_layer_embeddings, input_pos, kv_cache, additive_mask,
        use_bool_mask=False, **kwargs,
    )
    text_config = self.model.config.text_config
    inputs["past_key_values"] = inputs["past_key_values"].insert_dummy_cache_layers(text_config)
    inputs.update(self.attention_kwargs())
    inputs["prefill_logits"] = prefill_logits
    output = self.model.model.language_model(**inputs)
    return output.past_key_values.remove_dummy_cache_layers(text_config), output.last_hidden_state


def decode_forward(self, embeddings, per_layer_embeddings, input_pos, kv_cache, mask, **kwargs):
    cache, activations = run_transformer(
        self, embeddings, per_layer_embeddings, input_pos, kv_cache, mask,
        prefill_logits=True, **kwargs,
    )
    return {
        "kv_cache": cache,
        "logits": self.model.lm_head(activations),
        "activations": activations,
    }


def prefill_forward(self, embeddings, per_layer_embeddings, input_pos, kv_cache, mask, **kwargs):
    cache, _ = run_transformer(
        self, embeddings, per_layer_embeddings, input_pos, kv_cache, mask,
        prefill_logits=False, **kwargs,
    )
    return {"kv_cache": cache}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    decode.forward = decode_forward
    prefill.forward = prefill_forward
    model = snapshot_download(
        TARGET_REPO,
        revision=TARGET_REVISION,
        allow_patterns=["*.json", "*.jinja", "*.safetensors"],
    )
    torch.manual_seed(42)
    export.export(
        model=model, output_dir=str(args.output), task="text_generation",
        export_audio_encoder=False, export_vision_encoder=False,
        externalize_embedder=True, bundle_litert_lm=True,
        jinja_chat_template_override="litert-community/gemma-4-E2B-it-litert-lm",
        quantization_recipe="none", cache_length=1024, prefill_lengths=[128, 256, 512],
        assistant_model="google/gemma-4-E2B-it-assistant",
        # The original converter preserves the PLE names used by mixed recipes.
        mtp_verifier_step=4, use_v2=False, delete_in_memory_params=False,
        keep_temporary_files=True, use_bool_mask=True,
    )


if __name__ == "__main__":
    main()
