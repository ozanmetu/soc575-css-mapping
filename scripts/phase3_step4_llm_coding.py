from pathlib import Path
import json
import pandas as pd

MERGED_CSV = Path("data/processed/what_calibration_sample_n30_with_text.csv")
CLUSTER_CSV = Path("outputs/phase3_n30_embeddings/cluster_assignments_n30.csv")
OUT_DIR = Path("outputs/phase3_n30_coding")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_WORDS = 2500

def prepare_coding_inputs() -> pd.DataFrame:
    df = pd.read_csv(MERGED_CSV)
    df["text_body"] = df["text_body"].fillna("").astype(str)
    id_col = "Work ID" if "Work ID" in df.columns else "doc_key"
    df["paper_id"] = df[id_col].astype(str).str.split("/").str[-1]
    df["journal"] = df["journal"].fillna("unknown").astype(str) if "journal" in df.columns else "unknown"
    df["year_str"] = df["Year"].fillna("").astype(str) if "Year" in df.columns else ""
    title_col = "Title" if "Title" in df.columns else ("title" if "title" in df.columns else None)
    df["title_clean"] = df[title_col].fillna("").astype(str) if title_col else ""

    if CLUSTER_CSV.exists():
        cl = pd.read_csv(CLUSTER_CSV)[["paper_id", "cluster_id"]]
        df = df.merge(cl, on="paper_id", how="left")
    else:
        df["cluster_id"] = pd.NA

    batch_path = OUT_DIR / "llm_coding_inputs_n30.jsonl"
    with open(batch_path, "w", encoding="utf-8") as f:
        for r in df.itertuples():
            excerpt = " ".join(r.text_body.split()[:MAX_WORDS])
            rec = {
                "paper_id": r.paper_id,
                "journal": r.journal,
                "year": r.year_str,
                "cluster_id": None if pd.isna(r.cluster_id) else int(r.cluster_id),
                "title": r.title_clean,
                "text_excerpt": excerpt,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Prepared {len(df)} coding inputs -> {batch_path}")
    return df

def build_audit_template(df: pd.DataFrame, llm_results_jsonl: Path | None = None) -> None:
    cols = ["paper_id", "journal", "year_str", "cluster_id", "title_clean"]
    out = df[cols].rename(columns={"year_str": "year", "title_clean": "title"}).copy()

    if llm_results_jsonl and llm_results_jsonl.exists():
        rows = [json.loads(line) for line in open(llm_results_jsonl, encoding="utf-8") if line.strip()]
        llm_df = pd.DataFrame(rows)
        out = out.merge(llm_df, on="paper_id", how="left")
    else:
        for c in ["primary_topic", "method_family", "epistemic_stance", "data_type", "evidence_quote", "confidence", "brief_rationale"]:
            out[c] = ""

    # Blank columns for your manual verification pass
    for hc in ["human_primary_topic", "human_method_family", "human_epistemic_stance", "agree_stance", "notes"]:
        out[hc] = ""

    audit_path = OUT_DIR / "human_audit_sheet_n30.csv"
    out.to_csv(audit_path, index=False, encoding="utf-8-sig")
    print(f"Saved audit sheet -> {audit_path}")

def main() -> None:
    df = prepare_coding_inputs()
    # If you later save LLM outputs to outputs/phase3_n30_coding/llm_outputs_n30.jsonl,
    # re-run this script to automatically merge them into the audit sheet.
    llm_out = OUT_DIR / "llm_outputs_n30.jsonl"
    build_audit_template(df, llm_out if llm_out.exists() else None)

if __name__ == "__main__":
    main()