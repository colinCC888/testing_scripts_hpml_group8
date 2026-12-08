"""Write the dev2010 validation prompts (the ones train.py validates on) to dev.jsonl here."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from data import validation_samples  # noqa: E402

with open(HERE / "dev.jsonl", "w") as f:
    for conversation, reference in validation_samples("full-20k"):
        prompt = conversation[0]["content"]
        direction = "zh-en" if prompt.startswith("Translate the following Chinese") else "en-zh"
        f.write(json.dumps({"prompt": prompt, "reference": reference, "direction": direction}, ensure_ascii=False) + "\n")
print("wrote", sum(1 for _ in open(HERE / "dev.jsonl")))
