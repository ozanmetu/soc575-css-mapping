from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

MERGED_CSV = Path("data/processed/what_calibration_sample_n30_with_text.csv")
JSONL_PATH = Path("data/processed/pdf_30_texts.jsonl")
OUT_DIR = Path("outputs/phase3_n30_baselines")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DOMAIN_STOPWORDS = {
    "et", "al", "fig", "figure", "table", "page", "pages", "using", "used",
    "use", "based", "paper", "results", "data", "study", "model", "models",
    "analysis", "approach", "method", "methods", "also", "may", "can", "one",
    "two", "within", "between", "however", "show", "shown", "different"
}

def load_corpus() -> pd.DataFrame:
    if MERGED_CSV.exists():
        df = pd.read_csv(MERGED_CSV)
    else:
        rows = [json.loads(line) for line in open(JSONL_PATH, encoding="utf-8")]
        df = pd.DataFrame(rows)

    df["text_body"] = df["text_body"].fillna("").astype(str)
    if "journal" not in df.columns:
        df["journal"] = "unknown"
    else:
        df["journal"] = df["journal"].fillna("unknown").astype(str)

    if "Year" in df.columns:
        yr = pd.to_numeric(df["Year"], errors="coerce")
        df["period_2way"] = np.where(yr < 2020, "pre-2020", np.where(yr.notna(), "2020+", "unknown"))
    else:
        df["period_2way"] = "unknown"

    id_col = "Work ID" if "Work ID" in df.columns else "doc_key"
    df["paper_id"] = df[id_col].astype(str)
    return df

def top_ngrams_df(texts: pd.Series, ngram_range=(1, 1), top_k=25) -> pd.DataFrame:
    vec = CountVectorizer(
        stop_words="english",
        ngram_range=ngram_range,
        token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
        min_df=2,
    )
    X = vec.fit_transform(texts)
    if X.shape[1] == 0:
        return pd.DataFrame(columns=["term", "count", "doc_freq"])
    counts = np.asarray(X.sum(axis=0)).ravel()
    df_freq = np.asarray((X > 0).sum(axis=0)).ravel()
    terms = np.array(vec.get_feature_names_out())

    rows = []
    for t, c, d in zip(terms, counts, df_freq):
        parts = set(t.split())
        if parts & DOMAIN_STOPWORDS:
            continue
        rows.append({"term": t, "count": int(c), "doc_freq": int(d)})
    out = pd.DataFrame(rows).sort_values(["count", "doc_freq"], ascending=False).head(top_k)
    return out.reset_index(drop=True)

def distinctive_tfidf(df: pd.DataFrame, group_col: str, top_k=12) -> pd.DataFrame:
    grouped = df.groupby(group_col)["text_body"].apply(lambda s: " \n ".join(s)).reset_index()
    grouped = grouped[grouped[group_col] != "unknown"]
    if len(grouped) < 2:
        return pd.DataFrame(columns=[group_col, "rank", "term", "tfidf"])

    vec = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
        min_df=2,
        max_features=3000,
    )
    X = vec.fit_transform(grouped["text_body"])
    terms = np.array(vec.get_feature_names_out())

    rows = []
    for i, g in enumerate(grouped[group_col]):
        vec_i = X[i].toarray().ravel()
        top_idx = vec_i.argsort()[::-1][:top_k]
        for r, idx in enumerate(top_idx, start=1):
            rows.append({
                group_col: g,
                "rank": r,
                "term": terms[idx],
                "tfidf": round(float(vec_i[idx]), 4),
            })
    return pd.DataFrame(rows)

def main() -> None:
    df = load_corpus()

    # 1. Length & page/section-marker summaries
    df["page_marker_count"] = df["text_body"].str.count(r"--- PAGE \d+ ---")
    df["body_words"] = df["text_body"].str.split().str.len()
    df["body_chars"] = df["text_body"].str.len()

    length_summary = (
        df.groupby("journal", dropna=False)
        .agg(
            n_papers=("paper_id", "count"),
            mean_pages=("n_pages", "mean") if "n_pages" in df.columns else ("page_marker_count", "mean"),
            median_words=("body_words", "median"),
            mean_words=("body_words", "mean"),
            min_words=("body_words", "min"),
            max_words=("body_words", "max"),
            ref_trimmed_n=("ref_trimmed", "sum") if "ref_trimmed" in df.columns else ("body_words", "count"),
        )
        .reset_index()
    )
    for col in ["mean_pages", "median_words", "mean_words"]:
        if col in length_summary.columns:
            length_summary[col] = length_summary[col].round(1)
    length_summary.to_csv(OUT_DIR / "length_summary_by_journal.csv", index=False, encoding="utf-8-sig")

    # 2. Top unigrams & bigrams
    unigrams = top_ngrams_df(df["text_body"], ngram_range=(1, 1), top_k=25)
    bigrams = top_ngrams_df(df["text_body"], ngram_range=(2, 2), top_k=25)
    unigrams.to_csv(OUT_DIR / "top25_unigrams_n30.csv", index=False, encoding="utf-8-sig")
    bigrams.to_csv(OUT_DIR / "top25_bigrams_n30.csv", index=False, encoding="utf-8-sig")

    # 3. Distinctive TF-IDF by journal and 2-way period
    tfidf_journal = distinctive_tfidf(df, "journal", top_k=12)
    tfidf_period = distinctive_tfidf(df, "period_2way", top_k=12)
    tfidf_journal.to_csv(OUT_DIR / "tfidf_top12_by_journal.csv", index=False, encoding="utf-8-sig")
    tfidf_period.to_csv(OUT_DIR / "tfidf_top12_by_period2way.csv", index=False, encoding="utf-8-sig")

    # Figure 1: Top 15 bigrams
    if not bigrams.empty:
        plot_bg = bigrams.head(15).sort_values("count")
        fig, ax = plt.subplots(figsize=(8.5, 5))
        ax.barh(plot_bg["term"], plot_bg["count"], color="#2b5c8f")
        ax.set_xlabel("Total Occurrences (n=30 PDFs)")
        ax.set_title("Top 15 Bigrams in Calibration Corpus")
        plt.tight_layout()
        plt.savefig(OUT_DIR / "fig1_top15_bigrams.png", dpi=300)
        plt.close()

    # Figure 2: Word-count distribution by journal
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    journals = sorted(df["journal"].unique())
    data_by_j = [df.loc[df["journal"] == j, "body_words"].values for j in journals]
    ax.boxplot(data_by_j, tick_labels=journals, vert=False)
    ax.set_xlabel("Extracted Body Word Count")
    ax.set_title("Extracted Text Length by Journal (n=30)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig2_word_count_by_journal.png", dpi=300)
    plt.close()

    print("=== LENGTH SUMMARY BY JOURNAL ===")
    print(length_summary.to_string(index=False))
    print("\n=== TOP 10 BIGRAMS ===")
    print(bigrams.head(10).to_string(index=False))
    print(f"\nSaved baselines to: {OUT_DIR}")

if __name__ == "__main__":
    main()