from pathlib import Path
import json
import re
# pip install pymupdf
import pandas as pd

PDF_DIR = Path("data/pdfs")
SAMPLE_CSV = Path("data/samples/what_calibration_sample_n30_2way_seed5752026.csv")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def clean_extracted_text(text: str) -> str:
    # Fix line-break hyphenation (e.g., "computa-\ntional" -> "computational")
    text = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", text)
    # Normalize excessive whitespace
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def strip_references_rough(text: str) -> tuple[str, bool]:
    """Conservative trailing-reference trim; verify on a few files."""
    match = re.search(r"\n\s*(References|Acknowledgements?|Bibliography)\s*\n", text, flags=re.IGNORECASE)
    if match and match.start() > len(text) * 0.5:
        return text[: match.start()].strip(), True
    return text, False

def main() -> None:
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {PDF_DIR}")
        return

    records = []
    audit_rows = []

    for pdf_path in pdf_files:
        stem = pdf_path.stem  # e.g., W2140... if renamed by Work ID
        try:
            doc = pymupdf.open(pdf_path)
            pages = []
            for i, page in enumerate(doc, start=1):
                p_text = page.get_text("text") or ""
                pages.append(f"\n--- PAGE {i} ---\n{p_text}")
            raw_text = "\n".join(pages)
            cleaned = clean_extracted_text(raw_text)
            body_text, ref_trimmed = strip_references_rough(cleaned)

            char_count = len(body_text)
            word_count = len(body_text.split())
            needs_ocr = char_count < 1500  # likely scanned or broken PDF

            records.append({
                "file_name": pdf_path.name,
                "doc_key": stem,
                "n_pages": len(doc),
                "char_count": char_count,
                "word_count": word_count,
                "ref_trimmed": ref_trimmed,
                "needs_ocr": needs_ocr,
                "text_body": body_text,
            })
            audit_rows.append({
                "file_name": pdf_path.name,
                "doc_key": stem,
                "status": "needs_ocr" if needs_ocr else "ok",
                "n_pages": len(doc),
                "word_count": word_count,
                "ref_trimmed": ref_trimmed,
            })
            doc.close()
        except Exception as exc:
            audit_rows.append({
                "file_name": pdf_path.name,
                "doc_key": stem,
                "status": f"error: {exc}",
                "n_pages": None,
                "word_count": 0,
                "ref_trimmed": False,
            })

    jsonl_path = OUT_DIR / "pdf_30_texts.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    audit_df = pd.DataFrame(audit_rows)
    audit_path = OUT_DIR / "pdf_30_audit.csv"
    audit_df.to_csv(audit_path, index=False, encoding="utf-8-sig")

    # Optional: join with sample CSV if filenames match Work ID
    if SAMPLE_CSV.exists() and records:
        sample_df = pd.read_csv(SAMPLE_CSV)
        ext_df = pd.DataFrame(records)
        if "Work ID" in sample_df.columns:
            sample_df["work_key"] = sample_df["Work ID"].astype(str).str.split("/").str[-1]
            merged = sample_df.merge(ext_df, left_on="work_key", right_on="doc_key", how="left")
            merged = merged.drop(columns=["work_key"])
            merged_out = OUT_DIR / "what_calibration_sample_n30_with_text.csv"
            merged.to_csv(merged_out, index=False, encoding="utf-8-sig")
            print(f"Matched PDFs to sample: {merged['text_body'].notna().sum()}/{len(sample_df)}")

    print(f"Saved {len(records)} texts -> {jsonl_path}")
    print(f"Saved audit -> {audit_path}")
    print(audit_df["status"].value_counts(dropna=False).to_string())

if __name__ == "__main__":
    main()