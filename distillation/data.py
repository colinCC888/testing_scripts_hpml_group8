"""IWSLT 2017, News-Commentary, and WMT24++ loaders, the translation prompt, and shared settings."""

import gzip
import html
import json
import os
import platform
import re
import subprocess
import urllib.request
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download


def _load_dotenv(path=Path(__file__).with_name(".env")):
    """Load KEY=VALUE lines from the project's .env without overriding the shell's values.

    W&B reads WANDB_API_KEY and huggingface_hub reads HF_TOKEN from the environment.
    """
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("\"'")
        if key and not key.startswith("#") and value:
            os.environ.setdefault(key, value)


_load_dotenv()

LANGUAGES = {"en": "English", "zh": "Chinese"}
# Target names in the prompt; the team's evaluation pipeline asks for Simplified Chinese.
TARGET_LANGUAGES = {"en": "English", "zh": "Simplified Chinese"}
# IWSLT dev2010 pairs used for validation per profile, each in both directions.
VALIDATION_PAIRS = {"smoke": 10, "full": 200, "full-20k": 200}
# The group's Weights & Biases instance on CoreWeave Forge, unless .env says otherwise.
WANDB_BASE_URL = os.environ.get("WANDB_BASE_URL", "https://api.forge.coreweave.com")
WANDB_ENTITY = os.environ.get("WANDB_ENTITY", "hpml-group-8")
WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "gemma4-e2b-distillation")
# Trained students are pushed to this Hugging Face account.
HF_NAMESPACE = os.environ.get("HF_NAMESPACE", "supmine")
# Hub commits pinned on 2026-12-03 so that reruns read the same weights and data.
REVISIONS = {
    "google/gemma-4-12B-it": "43c9d014b231474fa7212dbb48a762566c2b255d",
    "unsloth/gemma-4-E2B-it": "d36bdd3855c82a6a1a23f7c459b749f5724ae75d",
    "IWSLT/iwslt2017": "c18a4f81a47ae6fa079fe9d32db288ddde38451d",
    "google/wmt24pp": "fd7405c06494bc66a57b25f55d217a72f96e60dc",
}
IWSLT_ARCHIVE = "data/2017-01-trnted/texts/en/zh/en-zh.zip"
NEWS_COMMENTARY_URL = (
    "https://data.statmt.org/news-commentary/v18.1/training/news-commentary-v18.en-zh.tsv.gz"
)
# Matches the test split of the Hub's IWSLT/iwslt2017 loading script.
IWSLT_EVAL_FILES = {
    "validation": ["dev2010"],
    "test": [f"tst{year}" for year in range(2010, 2016)],
}
SEGMENT = re.compile(r"<seg[^>]*>(.*?)</seg>")
TALK_ID = re.compile(r"<talkid>(\d+)</talkid>")


def add_wandb_arguments(parser):
    parser.add_argument("--wandb-entity", default=WANDB_ENTITY)
    parser.add_argument("--wandb-project", default=WANDB_PROJECT)


def configure_wandb(args):
    """Point every W&B run and API call at the group's Forge instance, entity, and project."""
    os.environ.setdefault("WANDB_BASE_URL", WANDB_BASE_URL)
    os.environ["WANDB_ENTITY"] = args.wandb_entity
    os.environ["WANDB_PROJECT"] = args.wandb_project


def write_run_info(path, run, **extra):
    """Record which W&B run produced the files next to `path`."""
    info = {"wandb_run_id": run.id, "wandb_url": run.url, **extra}
    Path(path).write_text(json.dumps(info, indent=2) + "\n")


def validation_samples(profile):
    """Return (conversation, human reference) for the profile's dev2010 validation prompts."""
    return [
        ([{"role": "user", "content": translation_prompt(pair[source_code], source_code, target_code)}],
         pair[target_code])
        for pair in load_iwslt("validation")[: VALIDATION_PAIRS[profile]]
        for source_code, target_code in (("zh", "en"), ("en", "zh"))
    ]


def hardware_info():
    """Describe the host for a run's W&B config: CPU, RAM, GPU, driver, and library versions."""
    import torch

    cpu = platform.processor()
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as lines:
            cpu = next((line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")), cpu)
    try:
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout.split("\n")[0].strip()
    except (OSError, subprocess.SubprocessError):
        driver = ""
    return {
        "cpu": cpu,
        "cpu_threads": os.cpu_count(),
        "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1),
        "gpu": torch.cuda.get_device_name(),
        "gpu_count": torch.cuda.device_count(),
        "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
        "gpu_driver": driver,
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "machine_type": _gcp_metadata("instance/machine-type").rsplit("/", 1)[-1],
        "spot_or_preemptible": _gcp_metadata("instance/scheduling/preemptible"),
    }


def _gcp_metadata(path):
    """Read a Google Compute Engine metadata value; empty off GCP."""
    request = urllib.request.Request(
        f"http://metadata.google.internal/computeMetadata/v1/{path}", headers={"Metadata-Flavor": "Google"}
    )
    try:
        with urllib.request.urlopen(request, timeout=1) as response:
            return response.read().decode()
    except OSError:
        return ""


def translation_prompt(source, source_code, target_code):
    # Matches make_prompt in the team's evaluation pipeline, character for character.
    source_language, target_language = LANGUAGES[source_code], TARGET_LANGUAGES[target_code]
    return (
        f"Translate the following {source_language} text into {target_language}. "
        "Output only the translation, without explanation or quotation marks.\n\n"
        f"Text:\n{source}"
    )


def load_iwslt(split):
    """Return aligned {"en": ..., "zh": ...} pairs from the IWSLT 2017 TED en-zh release."""
    path = hf_hub_download(
        "IWSLT/iwslt2017", IWSLT_ARCHIVE, repo_type="dataset", revision=REVISIONS["IWSLT/iwslt2017"]
    )
    with zipfile.ZipFile(path) as archive:
        read = lambda name: archive.read(f"en-zh/{name}").decode("utf-8")
        if split == "train":
            return _align_train(read("train.tags.en-zh.en"), read("train.tags.en-zh.zh"))
        pairs = []
        for name in IWSLT_EVAL_FILES[split]:
            en = SEGMENT.findall(read(f"IWSLT17.TED.{name}.en-zh.en.xml"))
            zh = SEGMENT.findall(read(f"IWSLT17.TED.{name}.en-zh.zh.xml"))
            if len(en) != len(zh):
                raise RuntimeError(f"IWSLT {name} has {len(en)} English and {len(zh)} Chinese segments.")
            pairs += [{"en": _clean(a), "zh": _clean(b)} for a, b in zip(en, zh)]
        return pairs


def _align_train(en_text, zh_text):
    # The training files interleave XML-like talk metadata with transcripts. Pair lines within
    # each talk and skip any talk whose two sides have different line counts.
    en_talks, zh_talks = _talks(en_text), _talks(zh_text)
    pairs = []
    for talk_id, en_lines in en_talks.items():
        zh_lines = zh_talks.get(talk_id)
        if zh_lines is not None and len(zh_lines) == len(en_lines):
            pairs += [{"en": a, "zh": b} for a, b in zip(en_lines, zh_lines)]
    return pairs


def _talks(text):
    talks, lines = {}, None
    for line in text.splitlines():
        line = line.strip()
        if match := TALK_ID.fullmatch(line):
            lines = talks.setdefault(match.group(1), [])
        elif line and not line.startswith("<") and lines is not None:
            lines.append(_clean(line))
    return talks


def load_news_commentary():
    """Return {"en": ..., "zh": ...} pairs from WMT's News-Commentary v18.1."""
    path = Path.home() / ".cache" / "news-commentary" / Path(NEWS_COMMENTARY_URL).name
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        urllib.request.urlretrieve(NEWS_COMMENTARY_URL, partial)
        partial.rename(path)
    pairs = []
    with gzip.open(path, "rt", encoding="utf-8") as rows:
        for row in rows:
            en, zh = (text.strip() for text in row.rstrip("\n").split("\t"))
            # Empty sides mark article boundaries and unaligned sentences.
            if en and zh:
                pairs.append({"en": en, "zh": zh})
    return pairs


def load_wmt24pp():
    """Return English -> Simplified Chinese WMT24++ segments with post-edited references."""
    path = hf_hub_download(
        "google/wmt24pp", "en-zh_CN.jsonl", repo_type="dataset", revision=REVISIONS["google/wmt24pp"]
    )
    with open(path, encoding="utf-8") as rows:
        rows = [json.loads(line) for line in rows]
    return [
        {"en": row["source"], "zh": row["target"], "domain": row["domain"]}
        for row in rows
        if not row["is_bad_source"]
    ]


def _clean(text):
    # Some IWSLT training lines are escaped twice, as in "R&amp;amp;D".
    while (unescaped := html.unescape(text)) != text:
        text = unescaped
    return text.strip()
