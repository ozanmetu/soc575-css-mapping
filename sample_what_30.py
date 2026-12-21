from pathlib import Path
import numpy as np
import pandas as pd

IN_PATH = Path("data/processed/css_4journals_merged.csv")
OUT_DIR = Path("data/samples")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_N = 30
SEED = 5752026
REQUIRE_ABSTRACT = False  # Keep False to audit missing abstracts during rubric calibration


def assign_period_2way(year: float) -> str:
    if pd.isna(year):
        return "unknown"
    return "pre-2020" if int(year) < 2020 else "2020+"


def hamilton_allocate(counts: pd.Series, total: int) -> pd.Series:
    """Allocate `total` seats proportionally using largest-remainder (Hamilton) rounding."""
    n_pop = int(counts.sum())
    if total >= n_pop:
        return counts.copy()

    exact = (counts / n_pop) * total
    base = np.floor(exact).astype(int)
    alloc = base.copy()

    shortfall = total - int(alloc.sum())
    if shortfall > 0:
        remainder = (exact - base).sort_values(ascending=False)
        for idx in remainder.index[:shortfall]:
            if alloc[idx] < counts[idx]:
                alloc[idx] += 1

    return alloc


def main() -> None:
    df = pd.read_csv(IN_PATH)
    df["year_num"] = pd.to_numeric(df["Year"], errors="coerce")
    df["period_2way"] = df["year_num"].apply(assign_period_2way)

    if REQUIRE_ABSTRACT and "Abstract" in df.columns:
        df = df[df["Abstract"].notna() & (df["Abstract"].astype(str).str.strip() != "")].copy()

    # 4 journals x 2 periods = up to 8 strata
    strata = df.groupby(["journal", "period_2way"], dropna=False).size()
    alloc = hamilton_allocate(strata, TARGET_N)

    audit = pd.DataFrame({
        "population_n": strata,
        "allocated_n": alloc,
    }).reset_index()
    audit["pop_share"] = (audit["population_n"] / audit["population_n"].sum()).round(4)
    audit["sample_share"] = (audit["allocated_n"] / audit["allocated_n"].sum()).round(4)

    sampled_parts = []
    for (journal_name, period_name), k in alloc.items():
        if k <= 0:
            continue
        sub = df[(df["journal"] == journal_name) & (df["period_2way"] == period_name)]
        take = min(int(k), len(sub))
        sampled_parts.append(sub.sample(n=take, random_state=SEED))

    sample_df = pd.concat(sampled_parts, ignore_index=True)
    sample_df = sample_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    # Blank coding columns for manual calibration
    for col in [
        "coding_status",
        "primary_topic",
        "method_family",
        "epistemic_stance",
        "abstract_vs_fulltext_notes",
        "ai_shift_flag",
    ]:
        sample_df[col] = ""

    sample_path = OUT_DIR / f"what_calibration_sample_n{len(sample_df)}_2way_seed{SEED}.csv"
    audit_path = OUT_DIR / f"what_strata_allocation_n{len(sample_df)}_2way_seed{SEED}.csv"

    sample_df.to_csv(sample_path, index=False, encoding="utf-8-sig")
    audit.to_csv(audit_path, index=False, encoding="utf-8-sig")

    print(f"Total sampled: {len(sample_df)} (target={TARGET_N})")
    print(audit.to_string(index=False))
    print("\nBy journal totals:")
    print(audit.groupby("journal", as_index=False)[["population_n", "allocated_n"]].sum().to_string(index=False))
    print(f"\nSaved sample -> {sample_path}")
    print(f"Saved audit  -> {audit_path}")


if __name__ == "__main__":
    main()