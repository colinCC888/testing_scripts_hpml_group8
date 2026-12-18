"""Recover the frozen input sets without redistributing corpus text."""
import csv
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

RESULTS = Path(__file__).resolve().parents[1] / "results"
ARCHIVE_SHA = "32849811afa74a69eeb70b4baa17e7b7c6a6626227c874d3f15630811f8b0104"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def manifest(name):
    with (RESULTS / f"{name}_ids.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def ted_pool(path, name):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA:
            raise ValueError("Expected the pinned IWSLT2017 zh-en.zip")
    docs = {}
    with ZipFile(path) as z:
        for lang in ("zh", "en"):
            key = next(k for k in z.namelist() if k.endswith("train.tags.zh-en." + lang))
            parts = re.split(r'<doc\b[^>]*docid="([^"]+)"[^>]*>', z.read(key).decode())
            docs[lang] = {
                doc: [s.strip() for s in body.splitlines() if s.strip() and not s.strip().startswith("<")]
                for doc, body in zip(parts[1::2], parts[2::2])
            }
    for row in manifest(name):
        doc, idx = row["id"].rsplit("-", 2)[-2:]
        src, dst = row["direction"].split("-")
        yield dict(id=row["id"], direction=row["direction"],
                   source=docs[src][doc][int(idx)], reference=docs[dst][doc][int(idx)])


def load_samples(study, path):
    if study == "q3":
        pool = (json.loads(line) for file in sorted(path.glob("*.jsonl"))
                for line in file.read_text().splitlines() if line.strip())
    else:
        pool = ted_pool(path, "warm" if study == "warm" else "ted")
    by_hash = {(r["direction"], digest(r["source"]), digest(r["reference"])): r for r in pool}
    rows = []
    for r in manifest(study if study in ("warm", "q3") else "ted"):
        item = by_hash[r["direction"], r["source_sha256"], r["reference_sha256"]]
        rows.append(dict(id=r["id"], direction=r["direction"],
                         source=item["source"], reference=item["reference"]))
    return rows
