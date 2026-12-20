from pathlib import Path
from itertools import combinations
from collections import Counter
import time
import urllib.request
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Optional: set to True to query the public ROR API for sector types
# (runs only on unique ROR IDs; safe to keep False for a fast offline run)
RUN_ROR_API = False
MAX_ROR_QUERIES = 150  # limit for quick first test

# ---------------------------------------------------------
# 0. Paths & load data
# ---------------------------------------------------------
merged_path = Path("data/processed/css_4journals_merged.csv")
exp_dir = Path("data/processed/exploded")
out_dir = Path("outputs/collaboration")
out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(merged_path)
authors_exp = pd.read_csv(exp_dir / "authors_exploded.csv")

# ---------------------------------------------------------
# 1. Productivity & collaboration tables + figures
# ---------------------------------------------------------
# 1A. Top 25 authors by number of unique papers
top_authors = (
    authors_exp.groupby("author")["Work ID"]
    .nunique()
    .sort_values(ascending=False)
    .reset_index(name="n_papers")
)
top_authors.head(25).to_csv(out_dir / "top25_authors_productivity.csv", index=False, encoding="utf-8-sig")

# 1B. Author count per paper (from the raw Author column)
def count_authors(val):
    if pd.isna(val) or str(val).strip() == "":
        return 0
    return len([x.strip() for x in str(val).split("|") if x.strip()])

df["n_authors"] = df["Author"].apply(count_authors)
df_valid_auth = df[df["n_authors"] > 0].copy()
df_valid_auth["collab_type"] = np.where(df_valid_auth["n_authors"] == 1, "Single-author", "Multi-author")

# Overall single vs multi-author share
collab_overall = (
    df_valid_auth["collab_type"]
    .value_counts()
    .rename_axis("collab_type")
    .reset_index(name="n_papers")
)
collab_overall["share_pct"] = (collab_overall["n_papers"] / collab_overall["n_papers"].sum() * 100).round(2)
collab_overall.to_csv(out_dir / "single_vs_multi_overall.csv", index=False, encoding="utf-8-sig")

# Per-journal single vs multi-author share + mean/median authors
collab_by_journal = (
    df_valid_auth.groupby("journal")
    .agg(
        n_papers=("Work ID", "count"),
        single_author=("n_authors", lambda s: (s == 1).sum()),
        multi_author=("n_authors", lambda s: (s > 1).sum()),
        mean_authors=("n_authors", "mean"),
        median_authors=("n_authors", "median"),
        max_authors=("n_authors", "max"),
    )
    .reset_index()
)
collab_by_journal["single_pct"] = (collab_by_journal["single_author"] / collab_by_journal["n_papers"] * 100).round(2)
collab_by_journal["multi_pct"] = (collab_by_journal["multi_author"] / collab_by_journal["n_papers"] * 100).round(2)
collab_by_journal["mean_authors"] = collab_by_journal["mean_authors"].round(2)
collab_by_journal.to_csv(out_dir / "single_vs_multi_by_journal.csv", index=False, encoding="utf-8-sig")

# Author-count distribution (1, 2, 3, ..., 10+)
df_valid_auth["n_authors_capped"] = df_valid_auth["n_authors"].clip(upper=10)
author_dist = (
    df_valid_auth["n_authors_capped"]
    .value_counts()
    .sort_index()
    .rename_axis("n_authors_capped_at_10")
    .reset_index(name="n_papers")
)
author_dist["share_pct"] = (author_dist["n_papers"] / author_dist["n_papers"].sum() * 100).round(2)
author_dist.to_csv(out_dir / "author_count_distribution.csv", index=False, encoding="utf-8-sig")

print("=== 1. COLLABORATION BY JOURNAL ===")
print(collab_by_journal.to_string(index=False))

# Figure 1A: Single vs Multi-author (%) by journal
fig, ax = plt.subplots(figsize=(8.5, 4.5))
y = np.arange(len(collab_by_journal))
ax.barh(y, collab_by_journal["single_pct"], color="#c47d5e", label="Single-author (%)")
ax.barh(y, collab_by_journal["multi_pct"], left=collab_by_journal["single_pct"], color="#2b5c8f", label="Multi-author (%)")
ax.set_yticks(y)
ax.set_yticklabels(collab_by_journal["journal"])
ax.set_xlabel("Share of Papers (%)")
ax.set_title("Single- vs. Multi-Author Share by Journal")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(out_dir / "fig1_single_vs_multi_by_journal.png", dpi=300)
plt.close()

# Figure 1B: Author count distribution (capped at 10+)
fig, ax = plt.subplots(figsize=(7.5, 4.2))
labels = [str(i) if i < 10 else "10+" for i in author_dist["n_authors_capped_at_10"]]
ax.bar(labels, author_dist["n_papers"], color="#4a8f7a")
ax.set_xlabel("Number of Authors per Paper")
ax.set_ylabel("Number of Papers")
ax.set_title("Author-Count Distribution Across 4 CSS Journals")
plt.tight_layout()
plt.savefig(out_dir / "fig2_author_count_distribution.png", dpi=300)
plt.close()

# Figure 1C: Top 15 authors
top15 = top_authors.head(15).sort_values("n_papers")
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(top15["author"], top15["n_papers"], color="#2b5c8f")
ax.set_xlabel("Number of Papers")
ax.set_title("Top 15 Most Productive Authors")
plt.tight_layout()
plt.savefig(out_dir / "fig3_top15_authors.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# 2. Co-authorship network (nodes = authors, edges = shared Work ID)
# ---------------------------------------------------------
# Build edge list directly from Work ID groups
edge_counter = Counter()
for work_id, group in authors_exp.groupby("Work ID"):
    unique_auths = sorted(group["author"].dropna().astype(str).unique())
    if len(unique_auths) > 1:
        for a, b in combinations(unique_auths, 2):
            edge_counter[(a, b)] += 1

edges_df = pd.DataFrame(
    [(a, b, w) for (a, b), w in edge_counter.items()],
    columns=["source", "target", "weight"],
).sort_values("weight", ascending=False)
edges_df.to_csv(out_dir / "coauthorship_edges.csv", index=False, encoding="utf-8-sig")

# Build nodes table (with paper count & simple degree)
try:
    import networkx as nx
    G = nx.Graph()
    for _, row in top_authors.iterrows():
        G.add_node(row["author"], n_papers=int(row["n_papers"]))
    for _, row in edges_df.iterrows():
        G.add_edge(row["source"], row["target"], weight=int(row["weight"]))

    components = list(nx.connected_components(G))
    largest_cc = max(components, key=len) if components else set()
    isolates = list(nx.isolates(G))

    node_rows = []
    deg_dict = dict(G.degree())
    for n in G.nodes():
        node_rows.append({
            "author": n,
            "n_papers": G.nodes[n]["n_papers"],
            "degree": deg_dict[n],
            "in_largest_component": n in largest_cc,
            "is_isolate": n in isolates,
        })
    nodes_df = pd.DataFrame(node_rows).sort_values("degree", ascending=False)
    nodes_df.to_csv(out_dir / "coauthorship_nodes.csv", index=False, encoding="utf-8-sig")

    net_summary = pd.DataFrame([{
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "n_isolates": len(isolates),
        "n_components": len(components),
        "largest_component_size": len(largest_cc),
        "largest_component_pct": round(len(largest_cc) / G.number_of_nodes() * 100, 2) if G.number_of_nodes() else 0,
        "density": round(nx.density(G), 6),
    }])
    net_summary.to_csv(out_dir / "coauthorship_network_summary.csv", index=False, encoding="utf-8-sig")
    print("\n=== 2. CO-AUTHORSHIP NETWORK SUMMARY ===")
    print(net_summary.to_string(index=False))

    # Plot a clean, readable subgraph: authors with >= 3 papers (avoids hairball)
    core_authors = set(top_authors[top_authors["n_papers"] >= 3]["author"])
    subG = G.subgraph(core_authors).copy()
    subG.remove_nodes_from(list(nx.isolates(subG)))

    if subG.number_of_nodes() > 0:
        fig, ax = plt.subplots(figsize=(10, 8))
        pos = nx.spring_layout(subG, k=0.45, seed=42)
        sizes = [subG.nodes[n]["n_papers"] * 35 for n in subG.nodes()]
        nx.draw_networkx_edges(subG, pos, alpha=0.35, width=0.8, edge_color="#7f8c8d", ax=ax)
        nx.draw_networkx_nodes(subG, pos, node_size=sizes, node_color="#2b5c8f", alpha=0.85, ax=ax)

        # Label only the top 20 most connected nodes in this subgraph
        top_labels = sorted(subG.degree(), key=lambda x: x[1], reverse=True)[:20]
        label_dict = {n: n for n, _ in top_labels}
        nx.draw_networkx_labels(subG, pos, labels=label_dict, font_size=8, ax=ax)

        ax.set_title("Co-Authorship Network (Connected Authors with ≥ 3 Papers)")
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(out_dir / "fig4_coauthorship_network_core.png", dpi=300)
        plt.close()
    else:
        print("Note: No connected authors with >= 3 papers for fig4.")
except ImportError:
    print("networkx not installed. Run: pip install networkx")

# ---------------------------------------------------------
# 3. Sector / ROR enrichment (optional API pass)
# ---------------------------------------------------------
ror_path = exp_dir / "ror_ids_exploded.csv"
if ror_path.exists():
    ror_exp = pd.read_csv(ror_path)
    ror_counts = (
        ror_exp.groupby("ror_id")["Work ID"]
        .nunique()
        .sort_values(ascending=False)
        .reset_index(name="n_papers")
    )
    ror_counts["ror_code"] = ror_counts["ror_id"].astype(str).str.rstrip("/").str.split("/").str[-1]
    ror_counts.to_csv(out_dir / "ror_unique_counts.csv", index=False, encoding="utf-8-sig")

    if RUN_ROR_API:
        print(f"\n=== 3. QUERYING ROR API (top {MAX_ROR_QUERIES} ROR IDs) ===")
        sector_rows = []
        for _, row in ror_counts.head(MAX_ROR_QUERIES).iterrows():
            code = row["ror_code"]
            url = f"https://api.ror.org/organizations/{code}"
            try:
                with urllib.request.urlopen(url, timeout=10) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    types = data.get("types", [])
                    name = data.get("name", "")
                    sector = types[0] if types else "unknown"
            except Exception:
                name, sector = "", "error"
            sector_rows.append({
                "ror_id": row["ror_id"],
                "ror_code": code,
                "name": name,
                "sector_type": sector,
                "n_papers": row["n_papers"],
            })
            time.sleep(0.1)

        sector_df = pd.DataFrame(sector_rows)
        sector_df.to_csv(out_dir / "ror_sector_enriched.csv", index=False, encoding="utf-8-sig")

        sector_sum = sector_df.groupby("sector_type")["n_papers"].sum().sort_values()
        fig, ax = plt.subplots(figsize=(7, 4))
        sector_sum.plot(kind="barh", ax=ax, color="#4a8f7a")
        ax.set_title(f"Institutional Sector Distribution (Top {MAX_ROR_QUERIES} ROR IDs)")
        ax.set_xlabel("Paper Mentions")
        plt.tight_layout()
        plt.savefig(out_dir / "fig5_ror_sectors.png", dpi=300)
        plt.close()
    else:
        print(f"\n=== 3. ROR API SKIPPED (RUN_ROR_API=False) ===")
        print(f"Saved {len(ror_counts)} unique ROR IDs to {out_dir / 'ror_unique_counts.csv'}")

print(f"\nDone. All CSVs and PNG figures saved in: {out_dir}")