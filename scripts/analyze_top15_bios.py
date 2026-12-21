from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC_JSON = Path("data/top15authors/authors_bios_clean.json")
OUT_DIR = Path("outputs/top15_bios")
FIG_DIR = OUT_DIR / "figures"
REFERENCE_YEAR = 2026


def split_semicolon(val: Any) -> list[str]:
    if val is None:
        return []
    return [x.strip() for x in str(val).split(";") if x.strip()]


def load_bios(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {path}, got {type(data).__name__}")
    return data


def extract_phd_info(education: list[dict[str, Any]]) -> tuple[str | None, int | None, str | None]:
    for edu in education:
        if edu.get("level") == "phd":
            year_raw = edu.get("year")
            try:
                year_val = int(year_raw) if year_raw is not None else None
            except (TypeError, ValueError):
                year_val = None
            return edu.get("country"), year_val, edu.get("institution")
    return None, None, None


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    records = load_bios(SRC_JSON)

    master_rows: list[dict[str, Any]] = []
    edu_rows: list[dict[str, Any]] = []
    disc_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

    for rec in records:
        name = rec.get("canonical_name") or rec.get("query_name")
        query_name = rec.get("query_name")
        ident = rec.get("identifiers") or {}
        origin_blk = rec.get("origin_and_nationality") or {}
        curr_blk = rec.get("current_position") or {}
        traj_blk = rec.get("career_trajectory") or {}
        res_blk = rec.get("research_profile") or {}
        ver_blk = rec.get("verification") or {}
        csv_row = rec.get("csv_row") or {}

        edu_list = rec.get("education") or []
        phd_country, phd_year, phd_inst = extract_phd_info(edu_list)

        origin_country = origin_blk.get("origin_country") or csv_row.get("origin_country") or "Unknown"
        nationalities = origin_blk.get("nationalities") or []
        curr_country_raw = curr_blk.get("country") or csv_row.get("current_country") or "Unknown"
        curr_countries = [c.strip() for c in str(curr_country_raw).split(";") if c.strip()]
        primary_curr_country = curr_countries[0] if curr_countries else "Unknown"

        sector = curr_blk.get("sector") or csv_row.get("current_sector") or "unknown"
        confidence = ver_blk.get("confidence") or csv_row.get("confidence") or "unknown"
        source_urls = ver_blk.get("source_urls") or []

        disciplines = res_blk.get("primary_disciplines") or split_semicolon(csv_row.get("primary_disciplines"))
        topics = res_blk.get("research_topics") or []
        methods = res_blk.get("methods") or []
        awards = res_blk.get("notable_awards_or_roles") or []
        postdocs = traj_blk.get("postdoc_institutions") or []
        sector_switches = traj_blk.get("sector_switches") or []

        has_undergrad = any(e.get("level") == "undergraduate" for e in edu_list)
        has_masters = any(e.get("level") == "masters" for e in edu_list)
        has_phd_advisor = any(bool(e.get("advisors")) for e in edu_list if e.get("level") == "phd")

        career_span_since_phd = (REFERENCE_YEAR - phd_year) if phd_year is not None else np.nan
        moved_origin_to_current = origin_country not in curr_countries
        moved_phd_to_current = (
            (phd_country is not None) and (phd_country not in curr_countries)
        )

        master_rows.append({
            "query_name": query_name,
            "canonical_name": name,
            "orcid": ident.get("orcid"),
            "origin_country": origin_country,
            "birthplace": origin_blk.get("birthplace_city_country"),
            "nationalities": "; ".join(nationalities),
            "n_nationalities": len(nationalities),
            "has_dual_nationality": len(nationalities) >= 2,
            "current_institution": curr_blk.get("institution"),
            "current_country_raw": curr_country_raw,
            "primary_current_country": primary_curr_country,
            "n_current_countries": len(curr_countries),
            "current_sector": sector,
            "current_start_year": curr_blk.get("start_year"),
            "phd_institution": phd_inst,
            "phd_country": phd_country,
            "phd_year": phd_year,
            "career_span_since_phd_2026": career_span_since_phd,
            "moved_origin_to_current": moved_origin_to_current,
            "moved_phd_to_current": moved_phd_to_current,
            "has_undergrad_record": has_undergrad,
            "has_masters_record": has_masters,
            "has_phd_advisor_verified": has_phd_advisor,
            "n_postdocs": len(postdocs),
            "n_sector_switches": len(sector_switches),
            "n_primary_disciplines": len(disciplines),
            "n_research_topics": len(topics),
            "n_methods": len(methods),
            "n_awards_roles": len(awards),
            "confidence": confidence,
            "n_source_urls": len(source_urls),
        })

        for edu in edu_list:
            edu_rows.append({
                "query_name": query_name,
                "canonical_name": name,
                "level": edu.get("level"),
                "degree_title": edu.get("degree_title"),
                "discipline_or_field": edu.get("discipline_or_field"),
                "secondary_field": edu.get("secondary_field"),
                "institution": edu.get("institution"),
                "country": edu.get("country"),
                "year": edu.get("year"),
                "n_advisors": len(edu.get("advisors") or []),
            })

        for d in disciplines:
            disc_rows.append({
                "query_name": query_name,
                "canonical_name": name,
                "primary_discipline": d,
                "current_sector": sector,
                "origin_country": origin_country,
            })

        audit_rows.append({
            "canonical_name": name,
            "missing_birthplace": origin_blk.get("birthplace_city_country") is None,
            "empty_nationalities_list": len(nationalities) == 0,
            "missing_undergrad_level": not has_undergrad,
            "missing_masters_level": not has_masters,
            "missing_phd_advisor": not has_phd_advisor,
            "multi_country_current_role": len(curr_countries) > 1,
            "confidence": confidence,
        })

    master_df = pd.DataFrame(master_rows)
    edu_df = pd.DataFrame(edu_rows)
    disc_df = pd.DataFrame(disc_rows)
    audit_df = pd.DataFrame(audit_rows)

    # Exploded mobility flows (origin_country -> each current country)
    flow_rows: list[dict[str, Any]] = []
    for rec in records:
        name = rec.get("canonical_name") or rec.get("query_name")
        origin = (rec.get("origin_and_nationality") or {}).get("origin_country") or "Unknown"
        sector = (rec.get("current_position") or {}).get("sector") or "unknown"
        curr_raw = (rec.get("current_position") or {}).get("country") or "Unknown"
        for c in [x.strip() for x in str(curr_raw).split(";") if x.strip()]:
            flow_rows.append({
                "canonical_name": name,
                "origin_country": origin,
                "current_country": c,
                "same_country": origin == c,
                "current_sector": sector,
            })
    flows_df = pd.DataFrame(flow_rows)

    # Save datasets
    master_df.to_csv(OUT_DIR / "top15_bios_normalized.csv", index=False, encoding="utf-8-sig")
    edu_df.to_csv(OUT_DIR / "top15_degree_fields.csv", index=False, encoding="utf-8-sig")
    disc_df.to_csv(OUT_DIR / "top15_primary_disciplines.csv", index=False, encoding="utf-8-sig")
    flows_df.to_csv(OUT_DIR / "top15_mobility_flows.csv", index=False, encoding="utf-8-sig")
    audit_df.to_csv(OUT_DIR / "top15_completeness_audit.csv", index=False, encoding="utf-8-sig")

    disc_counts = (
        disc_df.groupby("primary_discipline")["canonical_name"]
        .nunique()
        .sort_values(ascending=False)
        .reset_index(name="n_authors")
    )
    disc_counts.to_csv(OUT_DIR / "top15_discipline_counts.csv", index=False, encoding="utf-8-sig")

    summary = {
        "n_authors": int(len(master_df)),
        "sector_counts": master_df["current_sector"].value_counts().to_dict(),
        "confidence_counts": master_df["confidence"].value_counts().to_dict(),
        "origin_country_counts": master_df["origin_country"].value_counts().to_dict(),
        "current_country_mentions_counts": flows_df["current_country"].value_counts().to_dict(),
        "moved_origin_to_current_n": int(master_df["moved_origin_to_current"].sum()),
        "moved_origin_to_current_pct": round(float(master_df["moved_origin_to_current"].mean() * 100), 1),
        "dual_nationality_n": int(master_df["has_dual_nationality"].sum()),
        "empty_nationalities_n": int(audit_df["empty_nationalities_list"].sum()),
        "phd_year_min": int(master_df["phd_year"].min()),
        "phd_year_median": float(master_df["phd_year"].median()),
        "phd_year_max": int(master_df["phd_year"].max()),
        "authors_with_sector_switches_n": int((master_df["n_sector_switches"] > 0).sum()),
        "authors_with_postdocs_n": int((master_df["n_postdocs"] > 0).sum()),
    }
    (OUT_DIR / "top15_summary_stats.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # -----------------------------------------------------
    # Figure 1: Sector split & verification confidence
    # -----------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    sec_vc = master_df["current_sector"].value_counts()
    axes[0].bar(sec_vc.index, sec_vc.values, color=["#2b5c8f", "#4a8f7a"][: len(sec_vc)])
    axes[0].set_title("Current Sector (n=15)")
    axes[0].set_ylabel("Authors")
    axes[0].set_ylim(0, max(sec_vc.values) + 2)
    for i, v in enumerate(sec_vc.values):
        axes[0].text(i, v + 0.3, str(v), ha="center", fontweight="bold")

    conf_vc = master_df["confidence"].value_counts()
    axes[1].bar(conf_vc.index, conf_vc.values, color="#6c8ebf")
    axes[1].set_title("Verification Confidence (n=15)")
    axes[1].set_ylabel("Authors")
    axes[1].set_ylim(0, max(conf_vc.values) + 2)
    for i, v in enumerate(conf_vc.values):
        axes[1].text(i, v + 0.3, str(v), ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_sector_and_confidence.png", dpi=300)
    plt.close()

    # -----------------------------------------------------
    # Figure 2: Origin country vs. current country mentions
    # -----------------------------------------------------
    orig_vc = master_df["origin_country"].value_counts()
    curr_vc = flows_df["current_country"].value_counts()
    all_countries = sorted(
        set(orig_vc.index) | set(curr_vc.index),
        key=lambda c: (orig_vc.get(c, 0) + curr_vc.get(c, 0)),
        reverse=True,
    )
    y = np.arange(len(all_countries))
    h = 0.38
    orig_vals = [orig_vc.get(c, 0) for c in all_countries]
    curr_vals = [curr_vc.get(c, 0) for c in all_countries]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.barh(y - h / 2, orig_vals[::-1], height=h, color="#2b5c8f", label="Origin country (authors)")
    ax.barh(y + h / 2, curr_vals[::-1], height=h, color="#c47d5e", label="Current affiliation (mentions)")
    ax.set_yticks(y)
    ax.set_yticklabels(all_countries[::-1])
    ax.set_xlabel("Count")
    ax.set_title("Geographic Mobility: Origin vs. Current Affiliation Country")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_origin_vs_current_country.png", dpi=300)
    plt.close()

    # -----------------------------------------------------
    # Figure 3: PhD cohort timeline by author & sector
    # -----------------------------------------------------
    df_sorted = master_df.sort_values(["phd_year", "canonical_name"], ascending=[True, True]).reset_index(drop=True)
    y_pos = np.arange(len(df_sorted))
    colors = df_sorted["current_sector"].map({"academia": "#2b5c8f", "joint": "#4a8f7a"}).fillna("#7f8c8d")

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    ax.hlines(y_pos, xmin=df_sorted["phd_year"], xmax=REFERENCE_YEAR, color="#bdc3c7", linewidth=2)
    ax.scatter(df_sorted["phd_year"], y_pos, c=colors, s=75, zorder=3, label="PhD year")
    ax.scatter([REFERENCE_YEAR] * len(df_sorted), y_pos, c="#34495e", marker="|", s=140, zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_sorted["canonical_name"])
    ax.set_xlabel("Year (PhD Graduation to 2026)")
    ax.set_title("Cohort Timeline & Career Span Since PhD (Blue=Academia, Teal=Joint)")
    for i, r in df_sorted.iterrows():
        ax.text(r["phd_year"] - 0.8, i, str(int(r["phd_year"])), va="center", ha="right", fontsize=8)
    ax.set_xlim(1972, REFERENCE_YEAR + 2)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_phd_cohort_timeline.png", dpi=300)
    plt.close()

    # -----------------------------------------------------
    # Figure 4: Primary disciplines across the 15 authors
    # -----------------------------------------------------
    top_d = disc_counts.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(top_d["primary_discipline"], top_d["n_authors"], color="#4a8f7a")
    ax.set_xlabel("Number of Authors (out of 15)")
    ax.set_title("Primary Research Disciplines (Top 12)")
    ax.set_xlim(0, max(top_d["n_authors"]) + 2)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_primary_disciplines.png", dpi=300)
    plt.close()

    # -----------------------------------------------------
    # Figure 5: Origin x Current Country heatmap
    # -----------------------------------------------------
    ct = pd.crosstab(flows_df["origin_country"], flows_df["current_country"])
    fig, ax = plt.subplots(figsize=(9, 5.5))
    im = ax.imshow(ct.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(ct.columns)))
    ax.set_xticklabels(ct.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(ct.index)))
    ax.set_yticklabels(ct.index)
    ax.set_xlabel("Current Affiliation Country (Exploded)")
    ax.set_ylabel("Origin Country")
    ax.set_title("Origin × Current Country Flow Matrix (Author-Country Pairs)")
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.values[i, j]
            if v > 0:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=9, fontweight="bold")
    fig.colorbar(im, ax=ax, label="Count")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_mobility_heatmap.png", dpi=300)
    plt.close()

    print("=== TOP 15 BIOS ANALYSIS COMPLETE ===")
    print(json.dumps(summary, indent=2))
    print(f"Datasets & figures saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
