"""Audit the four paired stock runtime trace summaries for report §4.6.3."""
import json
from pathlib import Path

data = json.loads(Path(__file__).with_name("compatibility.json").read_text())
off, on = data["false"], data["true"]
if len(off) != 4 or {r["id"] for r in off} != {r["id"] for r in on} or len(on) != 4:
    raise ValueError("Expected four paired inputs")
for label, rows in [("off", off), ("on", on)]:
    print("YNNPACK", label, {k: sum(r[k] for r in rows)
                             for k in ["rounds", "expansion", "down"]})
if not all(r["int2_four_row"] > 0 for r in off) or any(r["int2_four_row"] for r in on):
    raise ValueError("Unexpected XNNPACK path")
