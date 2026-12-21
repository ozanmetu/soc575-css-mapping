from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 0. Paths & load data
# ---------------------------------------------------------
merged_path = Path("data/processed/css_4journals_merged.csv")
exp_dir = Path("data/processed/exploded")
out_dir = Path("outputs/citations")
out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(merged_path)
df["Citation count"] = pd.to_numeric(df["Citation count"], errors="coerce").fillna(0)
df["Year"] = pd.to_numeric(df["Year"], errors="coerce")

# ---------------------------------------------------------
# 1. Paradigmatic / "star" papers & concentration
# ---------------------------------------------------------
top_overall = df.sort_values("Citation count", ascending=False).head(20)[
    ["Work ID", "journal", "Year", "Title", "Author", "Citation count", "DOI"]
]
top_overall.to_csv(out_dir / "top20_papers_overall.csv", index=False, encoding="utf-8-sig")

top_per_journal = (
    df.sort_values("Citation count", ascending=False)
    .groupby("journal", as_index=False)
    .head(10)[["journal", "Year", "Title", "Author", "Citation count", "DOI"]]
)
top_per_journal.to_csv(out_dir / "top10_papers_per_journal.csv", index=False, encoding="utf-8-sig")

# Concentration: share of total citations held by top 1%, 5%, 10%, 20% of papers
sorted_cites = np.sort(df["Citation count"].values)[::-1]
total_cites = sorted_cites.sum()
n_papers = len(sorted_cites)

conc_rows = []
for frac in [0.01, 0.05, 0.10, 0.20]:
    k = max(1, int(np.ceil(n_papers * frac)))
    share = (sorted_cites[:k].sum() / total_cites * 100) if total_cites > 0 else 0.0
    conc_rows.append({"top_pct": int(frac * 100), "n_papers": k, "citation_share_pct": round(share, 2)})

conc_df = pd.DataFrame(conc_rows)
conc_df.to_csv(out_dir / "citation_concentration.csv", index=False, encoding="utf-8-sig")

print("=== 1. CITATION CONCENTRATION ===")
print(conc_df.to_string(index=False))

# Lorenz-style cumulative share curve
cum_share = np.cumsum(sorted_cites) / total_cites * 100
pop_share = np.arange(1, n_papers + 1) / n_papers * 100

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.plot(pop_share, cum_share, color="#2b5c8f", linewidth=2, label="Observed corpus")
ax.plot([0, 100], [0, 100], linestyle="--", color="gray", label="Equality baseline")
ax.set_title("Citation Concentration Across 4 CSS Journals")
ax.set_xlabel("Share of Papers (%)")
ax.set_ylabel("Cumulative Share of Citations (%)")
ax.legend()
plt.tight_layout()
plt.savefig(out_dir / "fig_citation_concentration.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# 2. Venue & epistemic differences (medians, IQRs, zeros)
# ---------------------------------------------------------
def q25(x): return np.percentile(x, 25)
def q75(x): return np.percentile(x, 75)

venue_stats = (
    df.groupby("journal")["Citation count"]
    .agg(
        n_papers="count",
        total_citations="sum",
        mean="mean",
        median="median",
        q25=q25,
        q75=q75,
        max="max",
        pct_zero=lambda s: (s == 0).mean() * 100,
    )
    .reset_index()
)
venue_stats["iqr"] = venue_stats["q75"] - venue_stats["q25"]
venue_stats = venue_stats.round(2)
venue_stats.to_csv(out_dir / "venue_citation_summary.csv", index=False, encoding="utf-8-sig")

print("\n=== 2. VENUE CITATION DISTRIBUTIONS ===")
print(venue_stats.to_string(index=False))

# Boxplot on log1p scale to handle heavy skew
fig, ax = plt.subplots(figsize=(8.5, 4.8))
groups = [g["Citation count"].values for _, g in df.groupby("journal")]
labels = [name for name, _ in df.groupby("journal")]
ax.boxplot([np.log1p(v) for v in groups], tick_labels=labels, vert=False)
ax.set_title("Citation Distribution by Journal (log(1 + citations))")
ax.set_xlabel("log(1 + Citation count)")
plt.tight_layout()
plt.savefig(out_dir / "fig_venue_citations_boxplot.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# 3. Age-adjusted impact (by publication year)
# ---------------------------------------------------------
# Reference year = max year in dataset (or 2026)
ref_year = int(df["Year"].max())
df["age_years"] = (ref_year - df["Year"]).clip(lower=0)
df["cites_per_year"] = df["Citation count"] / (df["age_years"] + 1)

# Within-cohort normalized citation score (paper citations / yearly median)
year_medians = df.groupby("Year")["Citation count"].transform("median")
df["norm_cites_vs_year_median"] = np.where(
    year_medians > 0, df["Citation count"] / year_medians, np.nan
)

year_summary = (
    df.groupby("Year")
    .agg(
        n_papers=("Work ID", "count"),
        median_cites=("Citation count", "median"),
        iqr_cites=("Citation count", lambda s: np.percentile(s, 75) - np.percentile(s, 25)),
        median_cites_per_year=("cites_per_year", "median"),
    )
    .reset_index()
)
year_summary.to_csv(out_dir / "yearly_age_adjusted_citations.csv", index=False, encoding="utf-8-sig")

top_norm = df.sort_values("norm_cites_vs_year_median", ascending=False).head(20)[
    ["Work ID", "journal", "Year", "Title", "Citation count", "cites_per_year", "norm_cites_vs_year_median"]
]
top_norm.to_csv(out_dir / "top20_age_normalized_papers.csv", index=False, encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(8.5, 4.5))
ax.plot(year_summary["Year"], year_summary["median_cites_per_year"], marker="o", color="#4a8f7a")
ax.set_title("Age-Adjusted Impact: Median Citations per Year by Cohort")
ax.set_xlabel("Publication Year")
ax.set_ylabel("Median Citations / (Age + 1)")
plt.tight_layout()
plt.savefig(out_dir / "fig_age_adjusted_by_year.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# 4. Who gets visibility (full vs. fractional credit)
# ---------------------------------------------------------
paper_meta = df[["Work ID", "Citation count"]].drop_duplicates("Work ID")

# Authors
authors_path = exp_dir / "authors_exploded.csv"
if authors_path.exists():
	auth = pd.read_csv(authors_path)
    if "Citation count" in auth.columns:
        auth = auth.drop(columns=["Citation count"])
    n_auth = auth.groupby("Work ID")["author"].transform("count").replace(0, np.nan)
    auth = auth.merge(paper_meta, on="Work ID", how="left")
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
    print("\n=== 4A. TOP 10 AUTHORS (FRACTIONAL CITATION CREDIT) ===")
    print(author_vis.head(10).to_string(index=False))

# Countries
countries_path = exp_dir / "countries_exploded.csv"
if countries_path.exists():
    ctry = pd.read_csv(countries_path)
    if "Citation count" in ctry.columns:
        ctry = ctry.drop(columns=["Citation count"])
    n_ctry = ctry.groupby("Work ID")["country"].transform("count").replace(0, np.nan)
    ctry = ctry.merge(paper_meta, on="Work ID", how="left")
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

print(f"\nDone. All outputs saved in: {out_dir}")