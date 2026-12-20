from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 0. Paths & load inputs
# ---------------------------------------------------------
merged_path = Path("data/processed/css_4journals_merged.csv")
exp_dir = Path("data/processed/exploded")
kw_path = Path("outputs/what_text/keywords_exploded.csv")
topics_path = Path("outputs/what_tfidf_topics/abstracts_nmf_assignments.csv")

out_dir = Path("outputs/cross_cutting")
out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(merged_path)
df["Citation count"] = pd.to_numeric(df["Citation count"], errors="coerce").fillna(0)

topics = pd.read_csv(topics_path)[["Work ID", "nmf_topic"]].drop_duplicates("Work ID")
countries = pd.read_csv(exp_dir / "countries_exploded.csv")[["Work ID", "country"]].drop_duplicates()
insts = pd.read_csv(exp_dir / "institutions_exploded.csv")[["Work ID", "institution"]].drop_duplicates()

# ---------------------------------------------------------
# 1. Topic / Keyword x Journal matrices
# ---------------------------------------------------------
# 1A. NMF Topic x Journal (counts + % within journal)
t_j = df[["Work ID", "journal"]].drop_duplicates("Work ID").merge(topics, on="Work ID", how="inner")
topic_journal_counts = pd.crosstab(t_j["journal"], t_j["nmf_topic"])
topic_journal_pct = (topic_journal_counts.div(topic_journal_counts.sum(axis=1), axis=0) * 100).round(2)

topic_journal_counts.to_csv(out_dir / "topic_x_journal_counts.csv", encoding="utf-8-sig")
topic_journal_pct.to_csv(out_dir / "topic_x_journal_pct.csv", encoding="utf-8-sig")

# 1B. Top 20 Keywords x Journal (% of papers in journal mentioning keyword)
if kw_path.exists():
    kw = pd.read_csv(kw_path)[["Work ID", "journal", "keyword"]].drop_duplicates()
    top20_kw = kw["keyword"].value_counts().head(20).index
    kw_sub = kw[kw["keyword"].isin(top20_kw)]
    kw_j_counts = pd.crosstab(kw_sub["keyword"], kw_sub["journal"])
    journal_totals = df.groupby("journal")["Work ID"].nunique()
    kw_j_pct = kw_j_counts.apply(lambda col: (col / journal_totals.get(col.name, np.nan)) * 100).round(2)

    kw_j_counts.to_csv(out_dir / "top20_keywords_x_journal_counts.csv", encoding="utf-8-sig")
    kw_j_pct.to_csv(out_dir / "top20_keywords_x_journal_pct.csv", encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(9.5, 7))
    im = ax.imshow(kw_j_pct.values, aspect="auto", cmap="YlGnBu")
    ax.set_xticks(range(kw_j_pct.shape[1]))
    ax.set_xticklabels(kw_j_pct.columns, rotation=20, ha="right")
    ax.set_yticks(range(kw_j_pct.shape[0]))
    ax.set_yticklabels(kw_j_pct.index)
    ax.set_title("Top 20 Keywords × Journal (% of Journal Corpus)")
    fig.colorbar(im, ax=ax, label="% of Papers")
    plt.tight_layout()
    plt.savefig(out_dir / "fig1_keywords_x_journal_heatmap.png", dpi=300)
    plt.close()

# ---------------------------------------------------------
# 2. Geography x Topic (Countries & Institutions)
# ---------------------------------------------------------
ct_topic = countries.merge(topics, on="Work ID", how="inner")
top12_countries = ct_topic["country"].value_counts().head(12).index
ct_sub = ct_topic[ct_topic["country"].isin(top12_countries)]

country_topic_counts = pd.crosstab(ct_sub["country"], ct_sub["nmf_topic"])
country_topic_pct = (country_topic_counts.div(country_topic_counts.sum(axis=1), axis=0) * 100).round(2)

country_topic_counts.to_csv(out_dir / "top12_countries_x_topic_counts.csv", encoding="utf-8-sig")
country_topic_pct.to_csv(out_dir / "top12_countries_x_topic_pct.csv", encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(9.5, 5.5))
im = ax.imshow(country_topic_pct.values, aspect="auto", cmap="Blues")
ax.set_xticks(range(country_topic_pct.shape[1]))
ax.set_xticklabels([f"T{c}" for c in country_topic_pct.columns])
ax.set_yticks(range(country_topic_pct.shape[0]))
ax.set_yticklabels(country_topic_pct.index)
ax.set_title("Top 12 Countries × NMF Topic Share (% Within Country)")
for i in range(country_topic_pct.shape[0]):
    for j in range(country_topic_pct.shape[1]):
        ax.text(j, i, f"{country_topic_pct.values[i, j]:.0f}%", ha="center", va="center", fontsize=7.5)
fig.colorbar(im, ax=ax, label="% of Country-Topic Mentions")
plt.tight_layout()
plt.savefig(out_dir / "fig2_country_x_topic_heatmap.png", dpi=300)
plt.close()

# Institutions x Topic (top 15 institutions)
inst_topic = insts.merge(topics, on="Work ID", how="inner")
top15_inst = inst_topic["institution"].value_counts().head(15).index
inst_sub = inst_topic[inst_topic["institution"].isin(top15_inst)]
inst_topic_counts = pd.crosstab(inst_sub["institution"], inst_sub["nmf_topic"])
inst_topic_counts.to_csv(out_dir / "top15_institutions_x_topic_counts.csv", encoding="utf-8-sig")

# ---------------------------------------------------------
# 3. Topic x Citations (WHO x WHAT x Citations bridge)
# ---------------------------------------------------------
t_cite = topics.merge(df[["Work ID", "journal", "Citation count"]].drop_duplicates("Work ID"), on="Work ID", how="left")
topic_cites = (
    t_cite.groupby("nmf_topic")["Citation count"]
    .agg(
        n_papers="count",
        total_citations="sum",
        median_citations="median",
        q25=lambda s: np.percentile(s, 25),
        q75=lambda s: np.percentile(s, 75),
    )
    .reset_index()
)
topic_cites["iqr"] = topic_cites["q75"] - topic_cites["q25"]
topic_cites = topic_cites.round(2)
topic_cites.to_csv(out_dir / "topic_x_citations_summary.csv", index=False, encoding="utf-8-sig")

# Fractional citation credit by (country, nmf_topic) for top countries
n_ctry_topic = ct_topic.groupby("Work ID")["country"].transform("count").replace(0, np.nan)
ct_topic_cites = ct_topic.merge(
    df[["Work ID", "Citation count"]].drop_duplicates("Work ID"), on="Work ID", how="left"
)
ct_topic_cites["fractional_cites"] = ct_topic_cites["Citation count"] / n_ctry_topic
country_topic_frac_cites = (
    ct_topic_cites[ct_topic_cites["country"].isin(top12_countries)]
    .groupby(["country", "nmf_topic"])["fractional_cites"]
    .sum()
    .unstack(fill_value=0)
    .round(1)
)
country_topic_frac_cites.to_csv(out_dir / "top12_countries_x_topic_fractional_citations.csv", encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(8.5, 4.5))
topic_cites_sorted = topic_cites.sort_values("median_citations")
ax.barh([f"T{int(t)}" for t in topic_cites_sorted["nmf_topic"]], topic_cites_sorted["median_citations"], color="#4a8f7a")
ax.set_xlabel("Median Citations per Paper")
ax.set_title("Citation Impact by NMF Topic ID (Abstracts Corpus)")
plt.tight_layout()
plt.savefig(out_dir / "fig3_topic_median_citations.png", dpi=300)
plt.close()

print("Part D finished. CSVs and PNGs saved to:", out_dir)