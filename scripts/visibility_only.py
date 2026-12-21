from pathlib import Path
import numpy as np
import pandas as pd

merged_path = Path("data/processed/css_4journals_merged.csv")
exp_dir = Path("data/processed/exploded")
out_dir = Path("outputs/citations")
out_dir.mkdir(parents=True, exist_ok=True)

# Master citation lookup (one row per Work ID)
df = pd.read_csv(merged_path)
df["Citation count"] = pd.to_numeric(df["Citation count"], errors="coerce").fillna(0)
paper_meta = df[["Work ID", "Citation count"]].drop_duplicates("Work ID")

# ---------------------------------------------------------
# 4A. Top 25 Authors Visibility (Full vs. Fractional Credit)
# ---------------------------------------------------------
auth = pd.read_csv(exp_dir / "authors_exploded.csv")
if "Citation count" in auth.columns:
    auth = auth.drop(columns=["Citation count"])

n_auth = auth.groupby("Work ID")["author"].transform("count").replace(0, np.nan)
auth = auth.merge(paper_meta, on="Work ID", how="left")
auth["Citation count"] = auth["Citation count"].fillna(0)
auth["fractional_cites"] = auth["Citation count"] / n_auth

author_vis = (
    auth.groupby("author")
    .agg(
        papers=("Work ID", "nunique"),
        full_credit_cites=("Citation count", "sum"),
        fractional_cites=("fractional_cites", "sum"),
    )
    .sort_values("fractional_cites", ascending=False)
    .head(25)
    .reset_index()
)
author_vis.to_csv(out_dir / "top25_authors_visibility.csv", index=False, encoding="utf-8-sig")

print("=== 4A. TOP 10 AUTHORS (FRACTIONAL CITATION CREDIT) ===")
print(author_vis.head(10).to_string(index=False))

# ---------------------------------------------------------
# 4B. Top 20 Countries Visibility (Full vs. Fractional Credit)
# ---------------------------------------------------------
ctry = pd.read_csv(exp_dir / "countries_exploded.csv")
if "Citation count" in ctry.columns:
    ctry = ctry.drop(columns=["Citation count"])

n_ctry = ctry.groupby("Work ID")["country"].transform("count").replace(0, np.nan)
ctry = ctry.merge(paper_meta, on="Work ID", how="left")
ctry["Citation count"] = ctry["Citation count"].fillna(0)
ctry["fractional_cites"] = ctry["Citation count"] / n_ctry

country_vis = (
    ctry.groupby("country")
    .agg(
        papers=("Work ID", "nunique"),
        full_credit_cites=("Citation count", "sum"),
        fractional_cites=("fractional_cites", "sum"),
    )
    .sort_values("fractional_cites", ascending=False)
    .head(20)
    .reset_index()
)
country_vis.to_csv(out_dir / "top20_countries_visibility.csv", index=False, encoding="utf-8-sig")

print("\n=== 4B. TOP 10 COUNTRIES (FRACTIONAL CITATION CREDIT) ===")
print(country_vis.head(10).to_string(index=False))

print(f"\nDone. Saved to {out_dir}")