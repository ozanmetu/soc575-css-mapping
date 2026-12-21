import csv
import json
import re
from pathlib import Path

src_path = Path("data/top15authors/authors_bios.json")
out_json = Path("data/top15authors/authors_bios_clean.json")
out_csv = Path("data/top15authors/authors_bios.csv")

raw = src_path.read_text(encoding="utf-8")

# Strip Markdown link wrappers like [https://x.org](https://x.org) -> https://x.org
raw_clean = re.sub(r"\[(https?://[^\]]+)\]\(\1\)", r"\1", raw)

# Split concatenated top-level JSON objects
parts = re.split(r"\}\s*\r?\n\s*\{", raw_clean.strip())
records = []
for i, part in enumerate(parts):
    if i > 0:
        part = "{" + part
    if i < len(parts) - 1:
        part = part + "}"
    records.append(json.loads(part))

# 1. Write a single valid JSON array
out_json.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

# 2. Flatten each record's csv_row into a CSV for quick tables/charts
rows = [rec["csv_row"] for rec in records if "csv_row" in rec]
if rows:
    fieldnames = list(rows[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

print(f"Normalized {len(records)} authors -> {out_json} and {out_csv}")