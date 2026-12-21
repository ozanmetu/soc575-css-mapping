from pathlib import Path
import pandas as pd

# 1. Point to your existing raw folder (do not edit files inside it)
raw_dir = Path("docs/raw")
out_dir = Path("data/processed")
out_dir.mkdir(parents=True, exist_ok=True)

# 2. Map each exact filename to a clean journal label
file_to_journal = {
    "big_data_society_openalex_articles_2026-12-19.csv": "Big Data & Society",
    "epj_data_science_openalex_articles_2026-12-19.csv": "EPJ Data Science",
    "journal_computational_social_science_openalex_articles_2026-12-19.csv": "Journal of Computational Social Science",
    "journal_social_computing_openalex_articles_2026-12-19.csv": "Journal of Social Computing",
}

frames = []
for filename, journal_name in file_to_journal.items():
    path = raw_dir / filename
    df = pd.read_csv(path)
    df["journal"] = journal_name
    df["source_file"] = filename
    frames.append(df)
    print(f"Loaded {len(df)} rows from {filename}")

# 3. Stack all 4 journals into one table
merged = pd.concat(frames, ignore_index=True)
print(f"Total rows before deduplication: {len(merged)}")

# 4. Check for duplicate Work IDs (keep first copy if any)
if "Work ID" in merged.columns:
    dups = merged.duplicated(subset=["Work ID"]).sum()
    print(f"Duplicate Work IDs found: {dups}")
    merged = merged.drop_duplicates(subset=["Work ID"], keep="first")

# 5. Save merged master CSV
out_path = out_dir / "css_4journals_merged.csv"
merged.to_csv(out_path, index=False, encoding="utf-8-sig")
print(f"Saved {len(merged)} rows to {out_path}")