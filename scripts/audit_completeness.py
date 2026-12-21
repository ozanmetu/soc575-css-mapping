from pathlib import Path
import pandas as pd

# 1. Birleştirilmiş dosyayı oku
merged_path = Path("data/processed/css_4journals_merged.csv")
df = pd.read_csv(merged_path)

# 2. Dergi bazında toplam satır sayısı
print("=== DERGI BAZINDA TOPLAM SATIR SAYISI ===")
journal_counts = df["journal"].value_counts(dropna=False)
print(journal_counts)
print(f"Toplam satır: {len(df)}\n")

# 3. Kontrol edilecek sütunlar (dosyada varsa al)
cols_to_check = [
    c for c in [
        "Work ID", "DOI", "Title", "Year",
        "Author", "Institution", "ROR ID", "Country",
        "Citation count", "Keyword", "Abstract"
    ]
    if c in df.columns
]

# 4. Genel eksik veri özeti (sayı ve %)
missing_count = df[cols_to_check].isna().sum()
missing_pct = (df[cols_to_check].isna().mean() * 100).round(2)

summary = pd.DataFrame({
    "missing_count": missing_count,
    "missing_pct": missing_pct,
})
print("=== GENEL EKSIK VERI OZETI ===")
print(summary)

# 5. Dergi bazında eksik oranları (%)
print("\n=== DERGI BAZINDA EKSIK ORANLARI (%) ===")
by_journal_pct = (
    df.groupby("journal", dropna=False)[cols_to_check]
    .apply(lambda g: (g.isna().mean() * 100).round(2))
)
print(by_journal_pct)

# 6. Özeti CSV olarak kaydet (rapor / decision-log için)
out_csv = Path("data/processed/completeness_audit_by_journal.csv")
by_journal_pct.to_csv(out_csv, encoding="utf-8-sig")
print(f"\nOzet kaydedildi: {out_csv}")