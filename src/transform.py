# src/transform.py
# Task e: Data Transformation
 
import pandas as pd
import numpy as np
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
 
# ── Paths ──────────────────────────────────────────────────────────────────────
CLEAN_PATH       = os.path.join("data", "processed", "retail_clean.csv")
TRANSFORMED_PATH = os.path.join("data", "processed", "retail_transformed.csv")
 
# ── Country lookup — todas las variantes conocidas en el dataset ───────────────
COUNTRY_MAP = {
    "colombia": "Colombia",
    "CO":       "Colombia",
    "ecuador":  "Ecuador",
    "peru":     "Peru",
    "chile":    "Chile",
    # Formas correctas (ya en title case) — se mapean a sí mismas por seguridad
    "Colombia": "Colombia",
    "Ecuador":  "Ecuador",
    "Peru":     "Peru",
    "Chile":    "Chile",
}
 
# ── 1. Load ────────────────────────────────────────────────────────────────────
def load_data(path: str = CLEAN_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[transform] Loaded {df.shape[0]} rows × {df.shape[1]} columns")
    return df
 
# ── 2. Standardize country ────────────────────────────────────────────────────
def standardize_country(df: pd.DataFrame) -> pd.DataFrame:
    """
    BO-3 — mapea todas las variantes de country a title case usando COUNTRY_MAP.
    Valores no reconocidos quedan como NaN para visibilidad.
    """
    before_unique = df["country"].nunique()
    df["country"] = df["country"].map(COUNTRY_MAP)
    after_unique  = df["country"].nunique()
    unmapped      = df["country"].isna().sum()
    print(f"  [standardize_country]   {before_unique} variants → {after_unique} unique | "
          f"unmapped: {unmapped}")
    return df
 
# ── 3. Parse invoice_date ─────────────────────────────────────────────────────
def parse_invoice_date(df: pd.DataFrame) -> pd.DataFrame:
    """
    BO-2 — convierte invoice_date (string con formatos mixtos) a datetime.
    Maneja los tres formatos presentes en el dataset:
      · YYYY-MM-DD  (mayoría)
      · YYYY/MM/DD  (98 filas)
      · DD-MM-YYYY  (78 filas) — requiere dayfirst=True
    Estrategia: intentar parse estándar primero; las que fallen se
    re-intentan con dayfirst=True para capturar DD-MM-YYYY.
    Extrae columnas derivadas: year, month, day_of_week.
    """
    # Paso 1: parse estándar (YYYY-MM-DD y YYYY/MM/DD)
    df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce", dayfirst=False)
 
    # Paso 2: re-intentar filas que quedaron NaT con dayfirst=True (DD-MM-YYYY)
    nat_mask = df["invoice_date"].isna()
    if nat_mask.sum() > 0:
        df.loc[nat_mask, "invoice_date"] = pd.to_datetime(
            df.loc[nat_mask, "invoice_date"], errors="coerce", dayfirst=True
        )
 
    # Columnas derivadas
    df["year"]        = df["invoice_date"].dt.year
    df["month"]       = df["invoice_date"].dt.month
    df["day_of_week"] = df["invoice_date"].dt.day_name()
 
    remaining_nat = df["invoice_date"].isna().sum()
    print(f"  [parse_invoice_date]    Parsed to datetime | "
          f"NaT remaining: {remaining_nat} | "
          f"new cols: year, month, day_of_week")
    return df
 
# ── 4. Cast customer_id ───────────────────────────────────────────────────────
def cast_customer_id(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convierte customer_id de float64 a Int64 (nullable integer).
    pandas lee customer_id como float64 porque la columna tenía NaN
    (los NaN ya fueron eliminados en clean.py, pero el dtype persiste).
    Int64 (mayúscula) permite enteros con NA — más apropiado semánticamente.
    """
    df["customer_id"] = df["customer_id"].astype("Int64")
    print(f"  [cast_customer_id]      float64 → Int64 | "
          f"nulls remaining: {df['customer_id'].isna().sum()}")
    return df
 
# ── 5. Normalize product ──────────────────────────────────────────────────────
def normalize_product(df: pd.DataFrame) -> pd.DataFrame:
    """
    BO-3 — strip whitespace y title case en product.
    En este dataset product ya está limpio, pero se aplica
    preventivamente para garantizar uniformidad.
    """
    before = df["product"].nunique()
    df["product"] = df["product"].str.strip().str.title()
    after = df["product"].nunique()
    print(f"  [normalize_product]     {before} → {after} unique values after strip+title")
    return df
 
# ── 6. Feature engineering: revenue_bin ──────────────────────────────────────
def add_revenue_bin(df: pd.DataFrame) -> pd.DataFrame:
    """
    Feature engineering — categoriza total_revenue en Low / Medium / High
    usando bins basados en cuartiles (qcut): cada bin contiene ~33% de filas.
    Esto permite segmentar transacciones por valor para análisis de BO-1.
    labels=False primero para ver los cortes, luego se aplican etiquetas.
    """
    df["revenue_bin"] = pd.qcut(
        df["total_revenue"],
        q=3,
        labels=["Low", "Medium", "High"],
        duplicates="drop"
    )
    dist = df["revenue_bin"].value_counts().sort_index()
    print(f"  [add_revenue_bin]       revenue_bin distribution:")
    for label, count in dist.items():
        print(f"      {label:<8}: {count} rows ({count/len(df)*100:.1f}%)")
    return df
 
# ── 7. Run all transformations ────────────────────────────────────────────────
def transform(df: pd.DataFrame) -> pd.DataFrame:
    print("\n[transform] Applying transformations...")
    df = standardize_country(df)
    df = parse_invoice_date(df)
    df = cast_customer_id(df)
    df = normalize_product(df)
    df = add_revenue_bin(df)
    print_summary(df)
    return df
 
# ── 8. Summary ────────────────────────────────────────────────────────────────
def print_summary(df: pd.DataFrame) -> None:
    print("\n" + "="*60)
    print("  TRANSFORMATION SUMMARY")
    print("="*60)
    print(f"\n  Final shape  : {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\n  Dtypes after transformation:")
    print(df.dtypes.to_string())
    print(f"\n  Country values (standardized):")
    print(df["country"].value_counts().to_string())
    print(f"\n  invoice_date sample (parsed):")
    print(df["invoice_date"].head(5).to_string())
    print(f"\n  year / month / day_of_week sample:")
    print(df[["year", "month", "day_of_week"]].head(5).to_string())
    print(f"\n  revenue_bin counts:")
    print(df["revenue_bin"].value_counts().sort_index().to_string())
    print("="*60)
 
# ── 9. Save ───────────────────────────────────────────────────────────────────
def save(df: pd.DataFrame, path: str = TRANSFORMED_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"\n[transform] Saved → {path}")
    print(f"            Final shape: {df.shape[0]} rows × {df.shape[1]} columns")
 
# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_data()
    df = transform(df)
    save(df)
 