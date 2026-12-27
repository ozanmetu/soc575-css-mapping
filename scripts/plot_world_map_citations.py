from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px

try:
    import pycountry
except ImportError:
    pycountry = None

EXP_COUNTRIES = Path("data/processed/exploded/countries_exploded.csv")
MERGED_CORPUS = Path("data/processed/css_4journals_merged.csv")
OUT_DIR = Path("outputs/maps")
OUT_DIR.mkdir(parents=True, exist_ok=True)

ISO2_TO_ISO3_FALLBACK = {
    "UK": "GBR",
    "EL": "GRC",
    "XK": "XKX",
}


def iso2_to_iso3(code: str) -> str | None:
    if not isinstance(code, str):
        return None
    c = code.strip().upper()
    if len(c) == 3:
        return c
    if c in ISO2_TO_ISO3_FALLBACK:
        return ISO2_TO_ISO3_FALLBACK[c]
    if pycountry is not None:
        rec = pycountry.countries.get(alpha_2=c)
        if rec and hasattr(rec, "alpha_3"):
            return rec.alpha_3
    return None


def find_citation_col(df: pd.DataFrame) -> str | None:
    candidates = [
        "Citation count",
        "citations",
        "cited_by_count",
        "Citations",
    ]
    for col in candidates:
        if col in df.columns:
            return col
    return None


def main() -> None:
    if not EXP_COUNTRIES.exists():
        raise FileNotFoundError(f"Missing {EXP_COUNTRIES}.")

    ctry = pd.read_csv(EXP_COUNTRIES)
    ctry["country_iso2"] = ctry["country"].astype(str).str.strip().str.upper()
    ctry = ctry[~ctry["country_iso2"].isin(["", "NAN", "NONE"])].copy()

    cite_col = find_citation_col(ctry)
    if cite_col is None and MERGED_CORPUS.exists() and "Work ID" in ctry.columns:
        merged = pd.read_csv(MERGED_CORPUS)
        merged_cite_col = find_citation_col(merged)
        if merged_cite_col and "Work ID" in merged.columns:
            # Deduplicate per Work ID before merging so citations aren't multiplied
            cite_lookup = (
                merged[["Work ID", merged_cite_col]]
                .drop_duplicates(subset=["Work ID"])
                .rename(columns={merged_cite_col: "citations"})
            )
            ctry = ctry.merge(cite_lookup, on="Work ID", how="left")
            cite_col = "citations"

    if cite_col is None:
        raise ValueError(
            "Could not find a citation column in countries_exploded.csv or css_4journals_merged.csv."
        )

    ctry["citations"] = pd.to_numeric(ctry[cite_col], errors="coerce").fillna(0.0)

    # Fractional credit per paper prevents double-counting multi-country affiliations
    if "Work ID" in ctry.columns:
        n_ctry = ctry.groupby("Work ID")["country_iso2"].transform("count").replace(0, np.nan)
        ctry["country_weight"] = (1.0 / n_ctry).fillna(1.0)
        ctry["citations_fractional"] = ctry["citations"] * ctry["country_weight"]
    else:
        ctry["citations_fractional"] = ctry["citations"]

    agg_spec = {
        "affiliation_mentions": ("country_iso2", "size"),
        "citations_mentions": ("citations", "sum"),
        "citations_fractional": ("citations_fractional", "sum"),
        "median_citations_on_rows": ("citations", "median"),
    }
    if "Work ID" in ctry.columns:
        agg_spec["unique_papers"] = ("Work ID", "nunique")

    summary = (
        ctry.groupby("country_iso2", as_index=False)
        .agg(**agg_spec)
        .sort_values("citations_fractional", ascending=False)
    )

    total_frac_cites = summary["citations_fractional"].sum()
    summary["citation_share_pct"] = (
        np.where(total_frac_cites > 0, summary["citations_fractional"] / total_frac_cites * 100, 0.0)
    ).round(3)
    summary["citations_fractional"] = summary["citations_fractional"].round(2)
    summary["iso3"] = summary["country_iso2"].apply(iso2_to_iso3)

    table_path = OUT_DIR / "all_countries_citation_counts.csv"
    summary.to_csv(table_path, index=False, encoding="utf-8-sig")

    unmapped = summary[summary["iso3"].isna()]
    if len(unmapped) > 0:
        unmapped.to_csv(OUT_DIR / "unmapped_citation_country_codes.csv", index=False, encoding="utf-8-sig")
        print(f"Warning: {len(unmapped)} unmapped country codes saved to unmapped_citation_country_codes.csv")

    mapped = summary.dropna(subset=["iso3"]).copy()
    mapped["log1p_citations_fractional"] = np.log1p(mapped["citations_fractional"])

    hover_cols = {
        "country_iso2": True,
        "citations_fractional": True,
        "citations_mentions": True,
        "citation_share_pct": True,
        "affiliation_mentions": True,
        "median_citations_on_rows": True,
        "log1p_citations_fractional": False,
        "iso3": False,
    }
    if "unique_papers" in mapped.columns:
        hover_cols["unique_papers"] = True

    fig = px.choropleth(
        mapped,
        locations="iso3",
        color="log1p_citations_fractional",
        hover_name="iso3",
        hover_data=hover_cols,
        color_continuous_scale="Viridis",
        labels={"log1p_citations_fractional": "log(1 + Fractional Citations)"},
        title="Global Distribution of CSS Citations (All Mapped Countries, Log-Scaled)",
    )
    fig.update_geos(
        showframe=False,
        showcoastlines=True,
        coastlinecolor="#888888",
        showland=True,
        landcolor="#f0f0f0",
        projection_type="natural earth",
    )
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10))

    html_path = OUT_DIR / "world_map_all_countries_citations_interactive.html"
    fig.write_html(html_path, include_plotlyjs="cdn")

    png_path = OUT_DIR / "world_map_all_countries_citations_log.png"
    try:
        fig.write_image(png_path, width=1400, height=750, scale=2)
        print(f"Saved static PNG -> {png_path}")
    except Exception as exc:
        print(f"Skipped PNG export (install kaleido for static PNG): {exc}")

    print(f"Mapped countries: {len(mapped)} / {len(summary)} rows")
    print(f"Saved table    -> {table_path}")
    print(f"Saved HTML map -> {html_path}")


if __name__ == "__main__":
    main()