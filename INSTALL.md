python3 -m venv .venv
source .venv/bin/activate

litert-lm run     --from-huggingface-repo=litert-community/gemma-4-E4B-it-litert-lm    gemma-4-E4B-it.litertlm    --backend=gpu  --prompt="What is the capital of France?"

^ INSTALL AND PROMPT GEMMA 