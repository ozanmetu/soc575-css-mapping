from pathlib import Path
import pandas as pd

in_path = Path("data/processed/css_4journals_merged.csv")
out_dir = Path("data/processed/exploded")
out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(in_path)

# Ortak anahtar sütunlar (hangileri varsa al)
key_cols = [c for c in ["Work ID", "DOI", "Year", "journal", "Citation count"] if c in df.columns]

def explode_pipe_col(data: pd.DataFrame, col_name: str, value_name: str, out_filename: str) -> None:
    if col_name not in data.columns:
        print(f"Atlandi (sutun yok): {col_name}")
        return

    sub = data[key_cols + [col_name]].copy()
    sub[value_name] = (
        sub[col_name]
        .fillna("")
        .astype(str)
        .str.split("|")
    )
    sub = sub.explode(value_name)
    sub[value_name] = sub[value_name].str.strip()
    sub = sub[sub[value_name] != ""].drop(columns=[col_name])

    # Makale icinde ayni deger tekrar ediyorsa tekille
    sub = sub.drop_duplicates()

    out_file = out_dir / out_filename
    sub.to_csv(out_file, index=False, encoding="utf-8-sig")
    print(f"{out_filename}: {len(sub)} satir | benzersiz {value_name}: {sub[value_name].nunique()}")

# 1. Yazar - makale tablosu (sira bilgisini korumak istersen once liste indeksini ekleyebilirsin)
explode_pipe_col(df, "Author", "author", "authors_exploded.csv")

# 2. Kurum - makale tablosu
explode_pipe_col(df, "Institution", "institution", "institutions_exploded.csv")

# 3. ROR ID - makale tablosu
explode_pipe_col(df, "ROR ID", "ror_id", "ror_ids_exploded.csv")

# 4. Ulke - makale tablosu
explode_pipe_col(df, "Country", "country", "countries_exploded.csv")

# Hizli ilk 10 ozet (WHO tablolari icin)
print("\n=== EN SIK GECEN 10 ULKE ===")
countries = pd.read_csv(out_dir / "countries_exploded.csv")
print(countries["country"].value_counts().head(10))

print("\n=== EN SIK GECEN 10 KURUM ===")
insts = pd.read_csv(out_dir / "institutions_exploded.csv")
print(insts["institution"].value_counts().head(10))