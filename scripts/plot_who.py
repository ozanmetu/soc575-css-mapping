from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

exp_dir = Path("data/processed/exploded")
out_dir = Path("outputs/figures")
out_dir.mkdir(parents=True, exist_ok=True)

countries = pd.read_csv(exp_dir / "countries_exploded.csv")
insts = pd.read_csv(exp_dir / "institutions_exploded.csv")
authors = pd.read_csv(exp_dir / "authors_exploded.csv")

# 1. En sik 10 ulke (genel)
top_c = countries["country"].value_counts().head(10).sort_values()
fig, ax = plt.subplots(figsize=(7, 4.5))
top_c.plot(kind="barh", ax=ax, color="#2b5c8f")
ax.set_title("Top 10 Countries (Exploded Affiliations)")
ax.set_xlabel("Affiliation Mentions")
ax.set_ylabel("Country (ISO)")
plt.tight_layout()
plt.savefig(out_dir / "fig1_top10_countries.png", dpi=300)
plt.close()

# 2. En sik 10 kurum (genel)
top_i = insts["institution"].value_counts().head(10).sort_values()
fig, ax = plt.subplots(figsize=(8.5, 4.5))
top_i.plot(kind="barh", ax=ax, color="#4a8f7a")
ax.set_title("Top 10 Institutions (Exploded Affiliations)")
ax.set_xlabel("Affiliation Mentions")
ax.set_ylabel("Institution")
plt.tight_layout()
plt.savefig(out_dir / "fig2_top10_institutions.png", dpi=300)
plt.close()

# 3. Dergi x En sik 8 ulke isi haritasi (yuzde payi)
top8_codes = countries["country"].value_counts().head(8).index
ct = pd.crosstab(countries["journal"], countries["country"])[top8_codes]
ct_share = ct.div(ct.sum(axis=1), axis=0) * 100

fig, ax = plt.subplots(figsize=(8.5, 4))
im = ax.imshow(ct_share.values, aspect="auto", cmap="Blues")
ax.set_xticks(range(len(top8_codes)))
ax.set_xticklabels(top8_codes)
ax.set_yticks(range(len(ct_share.index)))
ax.set_yticklabels(ct_share.index)
ax.set_title("Country Share (%) Within Each Journal")
for i in range(ct_share.shape[0]):
    for j in range(ct_share.shape[1]):
        ax.text(j, i, f"{ct_share.values[i, j]:.1f}%", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax, label="% of Journal Mentions")
plt.tight_layout()
plt.savefig(out_dir / "fig3_journal_country_heatmap.png", dpi=300)
plt.close()

# 4. Rapor icin ozet CSV tablolari
top_c.sort_values(ascending=False).to_csv(out_dir / "table_top10_countries.csv", header=["mentions"])
top_i.sort_values(ascending=False).to_csv(out_dir / "table_top10_institutions.csv", header=["mentions"])
authors["author"].value_counts().head(15).to_csv(out_dir / "table_top15_authors.csv", header=["article_mentions"])

print("Grafikler ve tablolar outputs/figures/ altina kaydedildi.")