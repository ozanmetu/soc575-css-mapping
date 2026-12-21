from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics.pairwise import cosine_similarity

MERGED_CSV = Path("data/processed/what_calibration_sample_n30_with_text.csv")
JSONL_PATH = Path("data/processed/pdf_30_texts.jsonl")
OUT_DIR = Path("outputs/phase3_n30_embeddings")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_WORDS = 2500  # Keeps long PDFs from swamping similarity; adjust as needed
N_CLUSTERS = 4    # Coarse calibration groupings for n=30


def load_corpus() -> pd.DataFrame:
    if MERGED_CSV.exists():
        df = pd.read_csv(MERGED_CSV)
    else:
        rows = [json.loads(line) for line in open(JSONL_PATH, encoding="utf-8")]
        df = pd.DataFrame(rows)

    df["text_body"] = df["text_body"].fillna("").astype(str)
    id_col = "Work ID" if "Work ID" in df.columns else "doc_key"
    df["paper_id"] = df[id_col].astype(str).str.split("/").str[-1]
    df["journal"] = df["journal"].fillna("unknown").astype(str) if "journal" in df.columns else "unknown"
    df["year_str"] = df["Year"].fillna("").astype(str) if "Year" in df.columns else ""
    title_col = "Title" if "Title" in df.columns else ("title" if "title" in df.columns else None)
    df["short_title"] = (
        df[title_col].fillna("").astype(str).str.slice(0, 36) if title_col else df["paper_id"]
    )

    def make_input(row) -> str:
        words = row["text_body"].split()[:MAX_WORDS]
        body_slice = " ".join(words)
        return f"Title: {row['short_title']}\nJournal: {row['journal']}\nYear: {row['year_str']}\n{body_slice}"

    df["embed_input"] = df.apply(make_input, axis=1)
    return df


def compute_embeddings(texts: list[str]) -> tuple[np.ndarray, str]:
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("all-MiniLM-L6-v2")
        emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(emb, dtype=np.float32), "sentence-transformers:all-MiniLM-L6-v2"
    except Exception as exc:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize

        vec = TfidfVectorizer(stop_words="english", max_features=4000)
        X = vec.fit_transform(texts)
        n_comp = min(64, max(2, X.shape[0] - 1, X.shape[1] - 1))
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        emb = normalize(svd.fit_transform(X))
        return np.asarray(emb, dtype=np.float32), f"fallback-tfidf-svd ({exc.__class__.__name__})"


def main() -> None:
    df = load_corpus()
    labels = [f"{r.paper_id} | {r.journal[:10]} | {r.year_str}" for r in df.itertuples()]

    emb, backend = compute_embeddings(df["embed_input"].tolist())
    sim = cosine_similarity(emb)
    np.clip(sim, -1.0, 1.0, out=sim)

    # Cosine distance matrix for hierarchical clustering (average linkage works well with cosine)
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")

    clusters = fcluster(Z, t=N_CLUSTERS, criterion="maxclust")
    df["cluster_id"] = clusters

    # Save similarity matrix & cluster assignments
    sim_df = pd.DataFrame(sim, index=df["paper_id"], columns=df["paper_id"])
    sim_df.to_csv(OUT_DIR / "cosine_similarity_n30.csv", encoding="utf-8-sig")

    assign_cols = [c for c in ["paper_id", "journal", "Year", "short_title", "cluster_id"] if c in df.columns]
    df[assign_cols].sort_values(["cluster_id", "journal", "paper_id"]).to_csv(
        OUT_DIR / "cluster_assignments_n30.csv", index=False, encoding="utf-8-sig"
    )

    # Figure 1: Dendrogram
    fig, ax = plt.subplots(figsize=(10, 6))
    dendrogram(Z, labels=labels, orientation="left", leaf_font_size=8, ax=ax)
    ax.set_xlabel("Cosine Distance (average linkage)")
    ax.set_title(f"Hierarchical Clustering of Calibration Papers (n={len(df)})")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig3_dendrogram_n30.png", dpi=300)
    plt.close()

    # Figure 2: Reordered Cosine-Similarity Heatmap
    order = dendrogram(Z, no_plot=True)["leaves"]
    sim_ord = sim[np.ix_(order, order)]
    labels_ord = [labels[i] for i in order]

    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(sim_ord, cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(labels_ord)))
    ax.set_yticks(range(len(labels_ord)))
    ax.set_xticklabels(labels_ord, rotation=90, fontsize=7)
    ax.set_yticklabels(labels_ord, fontsize=7)
    ax.set_title("Cosine Similarity Heatmap (Dendrogram Order)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Cosine Similarity")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig4_similarity_heatmap_n30.png", dpi=300)
    plt.close()

    print(f"Backend: {backend}")
    print(df.groupby("cluster_id")["journal"].value_counts().to_string())
    print(f"Saved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()