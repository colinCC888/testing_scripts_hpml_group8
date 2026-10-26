python3 -m venv .venv
source .venv/bin/activate

litert-lm run     --from-huggingface-repo=litert-community/gemma-4-E4B-it-litert-lm    gemma-4-E4B-it.litertlm    --backend=gpu  --prompt="What is the capital of France?"


litert-lm run     --from-huggingface-repo=litert-community/gemma-4-E2B-it-litert-lm    gemma-4-E2B-it.litertlm    --backend=cpu  --prompt="What is the capital
 of France?"
 
^ INSTALL AND PROMPT GEMMA 




how to import model into sourceL 

export MODEL_PATH="$PWD/models/gemma-4-E2B-it.litertlm"

/home/team8/.litert-lm/cache/huggingface/litert-community/gemma-4-E2B-it-litert-lm/gemma-4-E2B-it.litertlm
/home/team8/.litert-lm/cache/huggingface/litert-community/gemma-4-E4B-it-litert-lm/gemma-4-E4B-it.litertlm

bazel-bin/runtime/engine/litert_lm_main   --backend=cpu   --model_path="$MODEL_PATH"   --input_prompt="Hello, how are you?"