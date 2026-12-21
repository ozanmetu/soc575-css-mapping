from pathlib import Path
from collections import Counter
from itertools import combinations
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 0. Paths & load data
# ---------------------------------------------------------
merged_path = Path("data/processed/css_4journals_merged.csv")
out_dir = Path("outputs/what_text")
out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(merged_path)
df["Year"] = pd.to_numeric(df["Year"], errors="coerce")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "into", "is", "it", "its", "of", "on", "or", "that", "the", "their",
    "this", "to", "using", "via", "was", "were", "with", "within", "between",
    "across", "during", "study", "analysis", "based", "data", "social", "new",
    "towards", "toward", "evidence", "case", "paper", "approach", "role"
}

def tokenize_title(text):
    if pd.isna(text):
        return []
    tokens = re.findall(r"[a-z]{3,}", str(text).lower())
    return [t for t in tokens if t not in STOPWORDS]

# ---------------------------------------------------------
# 1. Title unigrams & bigrams + figures
# ---------------------------------------------------------
unigram_counts = Counter()
bigram_counts = Counter()

for title in df["Title"]:
    toks = tokenize_title(title)
    unigram_counts.update(toks)
    bigrams = [f"{a} {b}" for a, b in zip(toks, toks[1:])]
    bigram_counts.update(bigrams)

uni_df = pd.DataFrame(unigram_counts.most_common(40), columns=["term", "count"])
bi_df = pd.DataFrame(bigram_counts.most_common(40), columns=["bigram", "count"])
uni_df.to_csv(out_dir / "title_top40_unigrams.csv", index=False, encoding="utf-8-sig")
bi_df.to_csv(out_dir / "title_top40_bigrams.csv", index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
top_u = uni_df.head(15).iloc[::-1]
axes[0].barh(top_u["term"], top_u["count"], color="#2b5c8f")
axes[0].set_title("Top 15 Title Unigrams (Stopwords Removed)")
axes[0].set_xlabel("Frequency")

top_b = bi_df.head(15).iloc[::-1]
axes[1].barh(top_b["bigram"], top_b["count"], color="#4a8f7a")
axes[1].set_title("Top 15 Title Bigrams (Stopwords Removed)")
axes[1].set_xlabel("Frequency")

plt.tight_layout()
plt.savefig(out_dir / "fig1_title_unigrams_bigrams.png", dpi=300)
plt.close()

# Optional word cloud (only if wordcloud package is installed)
try:
    from wordcloud import WordCloud
    freq_dict = dict(unigram_counts.most_common(120))
    if freq_dict:
        wc = WordCloud(width=1100, height=550, background_color="white", colormap="viridis")
        wc.generate_from_frequencies(freq_dict)
        wc.to_file(str(out_dir / "fig2_title_wordcloud.png"))
except ImportError:
    print("Note: wordcloud not installed; skipped fig2_title_wordcloud.png (pip install wordcloud to enable).")

# ---------------------------------------------------------
# 2. Keyword frequencies, co-occurrence & temporal shifts
# ---------------------------------------------------------
kw_rows = []
for _, row in df.iterrows():
    raw_kw = row.get("Keyword", "")
    if pd.isna(raw_kw) or str(raw_kw).strip() == "":
        continue
    kws = sorted({k.strip().lower() for k in str(raw_kw).split("|") if k.strip()})
    for k in kws:
        kw_rows.append({
            "Work ID": row["Work ID"],
            "journal": row["journal"],
            "Year": row["Year"],
            "keyword": k,
        })

kw_df = pd.DataFrame(kw_rows)
kw_df.to_csv(out_dir / "keywords_exploded.csv", index=False, encoding="utf-8-sig")

kw_top = (
    kw_df.groupby("keyword")["Work ID"]
    .nunique()
    .sort_values(ascending=False)
    .reset_index(name="n_papers")
)
kw_top.to_csv(out_dir / "keywords_top50.csv", index=False, encoding="utf-8-sig")

# Co-occurrence pairs
pair_counts = Counter()
for _, grp in kw_df.groupby("Work ID"):
    terms = sorted(grp["keyword"].unique())
    if len(terms) > 1:
        for a, b in combinations(terms, 2):
            pair_counts[(a, b)] += 1

cooc_df = pd.DataFrame(
    [(a, b, w) for (a, b), w in pair_counts.most_common(200)],
    columns=["keyword_1", "keyword_2", "cooccurrence_papers"],
)
cooc_df.to_csv(out_dir / "keyword_cooccurrence_top200.csv", index=False, encoding="utf-8-sig")

# Temporal shifts: pre-2020 vs. 2021+
kw_df["period"] = np.where(kw_df["Year"] <= 2020, "pre_2020", "2021_plus")
period_totals = kw_df.groupby("period")["Work ID"].nunique().to_dict()
n_pre = max(1, period_totals.get("pre_2020", 1))
n_post = max(1, period_totals.get("2021_plus", 1))

piv = (
    kw_df.groupby(["keyword", "period"])["Work ID"]
    .nunique()
    .unstack(fill_value=0)
    .reset_index()
)
piv["pre_2020"] = piv.get("pre_2020", 0)
piv["2021_plus"] = piv.get("2021_plus", 0)
piv["total"] = piv["pre_2020"] + piv["2021_plus"]

# Filter to terms appearing in at least 8 papers so rare noise doesn't dominate
piv = piv[piv["total"] >= 8].copy()
piv["pre_share"] = piv["pre_2020"] / n_pre
piv["post_share"] = piv["2021_plus"] / n_post
# Smoothed log-odds ratio (positive = rising in 2021+, negative = fading/earlier)
alpha = 0.5
piv["log_odds_shift"] = np.log(
    ((piv["2021_plus"] + alpha) / (n_post - piv["2021_plus"] + alpha))
    / ((piv["pre_2020"] + alpha) / (n_pre - piv["pre_2020"] + alpha))
)
piv = piv.sort_values("log_odds_shift", ascending=False)
piv.to_csv(out_dir / "keyword_temporal_shifts_pre2020_vs_2021plus.csv", index=False, encoding="utf-8-sig")

# Figure 3: Rising vs. fading keywords
rising = piv.head(10)
fading = piv.tail(10)
shift_plot = pd.concat([fading, rising]).sort_values("log_odds_shift")

colors = ["#c47d5e" if v < 0 else "#2b5c8f" for v in shift_plot["log_odds_shift"]]
fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(shift_plot["keyword"], shift_plot["log_odds_shift"], color=colors)
ax.axvline(0, color="black", linewidth=0.9)
ax.set_title("Keyword Shifts: Fading (≤2020) vs. Rising (2021+)")
ax.set_xlabel("Smoothed Log-Odds Shift (min 8 papers)")
plt.tight_layout()
plt.savefig(out_dir / "fig3_keyword_temporal_shifts.png", dpi=300)
plt.close()

# Figure 4: Top 20 keyword co-occurrence pairs
if not cooc_df.empty:
    top_pairs = cooc_df.head(20).iloc[::-1]
    labels = [f"{r.keyword_1} + {r.keyword_2}" for r in top_pairs.itertuples()]
    fig, ax = plt.subplots(figsize=(9.5, 6))
    ax.barh(labels, top_pairs["cooccurrence_papers"], color="#4a8f7a")
    ax.set_title("Top 20 Keyword Co-Occurrence Pairs")
    ax.set_xlabel("Shared Papers")
    plt.tight_layout()
    plt.savefig(out_dir / "fig4_keyword_cooccurrence_top20.png", dpi=300)
    plt.close()

print("Part 3A finished. Outputs saved in:", out_dir)