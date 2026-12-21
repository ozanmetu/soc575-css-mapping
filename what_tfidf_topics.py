from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import NMF, LatentDirichletAllocation

# ---------------------------------------------------------
# 0. Paths & load data
# ---------------------------------------------------------
merged_path = Path("data/processed/css_4journals_merged.csv")
out_dir = Path("outputs/what_tfidf_topics")
out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(merged_path)
df["Title_clean"] = df["Title"].fillna("").astype(str).str.strip()
df["Abstract_clean"] = df["Abstract"].fillna("").astype(str).str.strip()
df["doc_text"] = (df["Title_clean"] + " " + df["Abstract_clean"]).str.strip()

# ---------------------------------------------------------
# 1. Log abstract missingness before modeling
# ---------------------------------------------------------
abs_audit = (
    df.groupby("journal")
    .agg(
        total_papers=("Work ID", "count"),
        with_abstract=("Abstract_clean", lambda s: (s.str.len() > 0).sum()),
    )
    .reset_index()
)
abs_audit["missing_abstract"] = abs_audit["total_papers"] - abs_audit["with_abstract"]
abs_audit["missing_pct"] = (abs_audit["missing_abstract"] / abs_audit["total_papers"] * 100).round(2)
abs_audit.to_csv(out_dir / "abstract_coverage_audit.csv", index=False, encoding="utf-8-sig")

print("=== ABSTRACT COVERAGE (LOGGED FOR PHASE 3 BRIDGE) ===")
print(abs_audit.to_string(index=False))

# ---------------------------------------------------------
# 2. TF-IDF distinctive terms by journal
# ---------------------------------------------------------
# Combine Title + Abstract so JCSS papers without abstracts still contribute titles
journal_docs = (
    df.groupby("journal")["doc_text"]
    .apply(lambda s: " \n ".join(s))
    .reset_index()
)

vec = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2,
    max_features=5000,
)
X_j = vec.fit_transform(journal_docs["doc_text"])
terms = np.array(vec.get_feature_names_out())

tfidf_rows = []
for i, j_name in enumerate(journal_docs["journal"]):
    row_vec = X_j[i].toarray().ravel()
    top_idx = row_vec.argsort()[::-1][:20]
    for rank, idx in enumerate(top_idx, start=1):
        tfidf_rows.append({
            "journal": j_name,
            "rank": rank,
            "term": terms[idx],
            "tfidf_score": round(float(row_vec[idx]), 4),
        })

tfidf_df = pd.DataFrame(tfidf_rows)
tfidf_df.to_csv(out_dir / "tfidf_top20_by_journal.csv", index=False, encoding="utf-8-sig")

# Focused contrast: Big Data & Society vs. EPJ Data Science (log-odds / TF-IDF diff)
j_a = "Big Data & Society"
j_b = "EPJ Data Science"
if j_a in set(journal_docs["journal"]) and j_b in set(journal_docs["journal"]):
    idx_a = journal_docs.index[journal_docs["journal"] == j_a][0]
    idx_b = journal_docs.index[journal_docs["journal"] == j_b][0]
    diff = X_j[idx_a].toarray().ravel() - X_j[idx_b].toarray().ravel()

    top_a_idx = diff.argsort()[::-1][:15]
    top_b_idx = diff.argsort()[:15]

    contrast_df = pd.concat([
        pd.DataFrame({
            "side": j_a,
            "term": terms[top_a_idx],
            "tfidf_diff": np.round(diff[top_a_idx], 4),
        }),
        pd.DataFrame({
            "side": j_b,
            "term": terms[top_b_idx],
            "tfidf_diff": np.round(diff[top_b_idx], 4),
        }),
    ], ignore_index=True)
    contrast_df.to_csv(out_dir / "tfidf_contrast_bds_vs_epj.csv", index=False, encoding="utf-8-sig")

    plot_df = pd.concat([
        contrast_df[contrast_df["side"] == j_b].sort_values("tfidf_diff"),
        contrast_df[contrast_df["side"] == j_a].sort_values("tfidf_diff"),
    ])
    colors = ["#4a8f7a" if v < 0 else "#2b5c8f" for v in plot_df["tfidf_diff"]]
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    ax.barh(plot_df["term"], plot_df["tfidf_diff"], color=colors)
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_title("Distinctive TF-IDF Terms: EPJ Data Science (-) vs. Big Data & Society (+)")
    ax.set_xlabel("TF-IDF Score Difference (Title + Abstract)")
    plt.tight_layout()
    plt.savefig(out_dir / "fig1_tfidf_bds_vs_epj.png", dpi=300)
    plt.close()

# ---------------------------------------------------------
# 3. Topic modeling on non-missing abstracts (NMF + LDA)
# ---------------------------------------------------------
abs_df = df[df["Abstract_clean"].str.len() >= 30].copy().reset_index(drop=True)
n_topics = 8

# 3A. NMF on TF-IDF abstracts (often crisper, more interpretable than raw LDA)
tfidf_abs = TfidfVectorizer(
    stop_words="english",
    max_df=0.85,
    min_df=3,
    max_features=3000,
)
A_tfidf = tfidf_abs.fit_transform(abs_df["Abstract_clean"])
abs_terms = np.array(tfidf_abs.get_feature_names_out())

nmf = NMF(n_components=n_topics, random_state=42, max_iter=400)
W_nmf = nmf.fit_transform(A_tfidf)
H_nmf = nmf.components_

nmf_topics = []
for t in range(n_topics):
    top_words = abs_terms[H_nmf[t].argsort()[::-1][:10]]
    nmf_topics.append({
        "topic_id": t,
        "top_terms": ", ".join(top_words),
        "doc_weight_sum": round(float(W_nmf[:, t].sum()), 2),
    })
nmf_topics_df = pd.DataFrame(nmf_topics)
nmf_topics_df.to_csv(out_dir / "nmf_topics_summary.csv", index=False, encoding="utf-8-sig")

abs_df["nmf_topic"] = W_nmf.argmax(axis=1)
abs_df[["Work ID", "journal", "Year", "Title", "nmf_topic"]].to_csv(
    out_dir / "abstracts_nmf_assignments.csv", index=False, encoding="utf-8-sig"
)

# Journal x NMF Topic share (%)
jt_nmf = pd.crosstab(abs_df["journal"], abs_df["nmf_topic"], normalize="index") * 100
jt_nmf.round(2).to_csv(out_dir / "journal_x_nmf_topic_pct.csv", encoding="utf-8-sig")

# 3B. LDA on CountVectorizer abstracts (for comparison with IC2S2/CSS norms)
cv_abs = CountVectorizer(
    stop_words="english",
    max_df=0.85,
    min_df=3,
    max_features=3000,
)
A_cv = cv_abs.fit_transform(abs_df["Abstract_clean"])
cv_terms = np.array(cv_abs.get_feature_names_out())

lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=25)
W_lda = lda.fit_transform(A_cv)
H_lda = lda.components_

lda_topics = []
for t in range(n_topics):
    top_words = cv_terms[H_lda[t].argsort()[::-1][:10]]
    lda_topics.append({
        "topic_id": t,
        "top_terms": ", ".join(top_words),
        "doc_weight_sum": round(float(W_lda[:, t].sum()), 2),
    })
pd.DataFrame(lda_topics).to_csv(out_dir / "lda_topics_summary.csv", index=False, encoding="utf-8-sig")

# Figure 2: Journal x NMF Topic heatmap
fig, ax = plt.subplots(figsize=(9, 4.5))
im = ax.imshow(jt_nmf.values, aspect="auto", cmap="Blues")
ax.set_xticks(range(jt_nmf.shape[1]))
ax.set_xticklabels([f"T{c}" for c in jt_nmf.columns])
ax.set_yticks(range(jt_nmf.shape[0]))
ax.set_yticklabels(jt_nmf.index)
ax.set_title("Journal × NMF Topic Share (% of Abstracts with Text)")
for i in range(jt_nmf.shape[0]):
    for j in range(jt_nmf.shape[1]):
        ax.text(j, i, f"{jt_nmf.values[i, j]:.1f}%", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax, label="% of Journal Abstracts")
plt.tight_layout()
plt.savefig(out_dir / "fig2_journal_nmf_topic_heatmap.png", dpi=300)
plt.close()

# Figure 3: Topic prevalence across years (NMF)
yr_topic = (
    abs_df.groupby(["Year", "nmf_topic"])["Work ID"]
    .count()
    .unstack(fill_value=0)
)
yr_topic_share = yr_topic.div(yr_topic.sum(axis=1), axis=0) * 100
fig, ax = plt.subplots(figsize=(9.5, 4.8))
for col in yr_topic_share.columns:
    ax.plot(yr_topic_share.index, yr_topic_share[col], marker="o", markersize=3, label=f"T{col}")
ax.set_title("NMF Topic Share Over Time (Abstracts Only)")
ax.set_xlabel("Publication Year")
ax.set_ylabel("Share of Abstracts (%)")
ax.legend(ncol=4, fontsize=8, loc="upper left")
plt.tight_layout()
plt.savefig(out_dir / "fig3_nmf_topics_over_time.png", dpi=300)
plt.close()

print(f"\nPart 3B finished on {len(abs_df)} abstracts. Outputs saved in: {out_dir}")