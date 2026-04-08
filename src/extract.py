# src/extract.py
# Task a: Load dataset + Data Profiling
 
import pandas as pd
import numpy as np
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
 
# ── Paths ──────────────────────────────────────────────────────────────────────
RAW_PATH = os.path.join("data", "raw", "retail_etl_dataset.csv")
 
# ── 1. Load ────────────────────────────────────────────────────────────────────
def load_data(path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[extract] Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    return df
 
# ── 2. Profiling ───────────────────────────────────────────────────────────────
def profile_data(df: pd.DataFrame) -> None:
 
    print("\n" + "="*60)
    print("  DATA PROFILING REPORT")
    print("="*60)
 
    # 2.1 Shape & memory
    print(f"\n[Shape]  {df.shape[0]} rows × {df.shape[1]} columns")
    mem = df.memory_usage(deep=True).sum() / 1024
    print(f"[Memory] {mem:.2f} KB")
 
    # 2.2 Dtypes
    print("\n[Dtypes]")
    print(df.dtypes.to_string())
 
    # 2.3 Missing values per column
    print("\n[Missing Values]")
    missing = pd.DataFrame({
        "null_count": df.isnull().sum(),
        "null_%":    (df.isnull().sum() / len(df) * 100).round(2)
    })
    print(missing.to_string())
 
    # 2.4 Cardinality of categorical columns
    # CORRECCIÓN: se agrega invoice_date como categórico adicional
    print("\n[Cardinality — Categorical Columns]")
    for col in ["product", "country"]:
        if col in df.columns:
            print(f"  {col}: {df[col].nunique()} unique | {sorted(df[col].dropna().unique().tolist())}")
 
    # Cardinalidad de formatos de invoice_date (requerida por el lab)
    if "invoice_date" in df.columns:
        date_col = df["invoice_date"].dropna().astype(str).str.strip()
        # Excluir null-like strings explícitamente
        null_like = {"N/A", "NULL", "", "nan", "NaN", "null"}
        date_col_clean = date_col[~date_col.isin(null_like)]
 
        fmt_yyyy_mm_dd = date_col_clean.str.match(r"^\d{4}-\d{2}-\d{2}$").sum()
        fmt_yyyy_sl_mm = date_col_clean.str.match(r"^\d{4}/\d{2}/\d{2}$").sum()
        fmt_dd_mm_yyyy = date_col_clean.str.match(r"^\d{2}-\d{2}-\d{4}$").sum()
        null_like_count = date_col[date_col.isin(null_like)].shape[0]
        other = len(date_col_clean) - fmt_yyyy_mm_dd - fmt_yyyy_sl_mm - fmt_dd_mm_yyyy
 
        print(f"\n  invoice_date — format cardinality:")
        print(f"    YYYY-MM-DD  : {fmt_yyyy_mm_dd}")
        print(f"    YYYY/MM/DD  : {fmt_yyyy_sl_mm}")
        # NOTA: DD-MM-YYYY y MM-DD-YYYY son indistinguibles con regex.
        # Se cuenta cualquier patrón \d{{2}}-\d{{2}}-\d{{4}} bajo esta etiqueta.
        print(f"    DD-MM-YYYY* : {fmt_dd_mm_yyyy}  (* puede incluir MM-DD-YYYY, indistinguible por regex)")
        print(f"    Null-like   : {null_like_count}  (strings 'N/A', 'NULL', '')")
        print(f"    NaN reales  : {df['invoice_date'].isnull().sum()}")
        print(f"    Other       : {other}")
 
    # 2.5 Descriptive statistics for numeric columns
    print("\n[Descriptive Statistics — Numeric Columns]")
    num_cols = ["quantity", "price", "total_revenue"]
    existing = [c for c in num_cols if c in df.columns]
    stats = df[existing].agg(["min", "max", "mean", "median", "std"]).round(4)
    print(stats.to_string())
 
    # 2.6 Duplicate invoice_id
    print("\n[Duplicate invoice_id]")
    if "invoice_id" in df.columns:
        dup_count = df["invoice_id"].duplicated(keep=False).sum()
        print(f"  Rows with duplicated invoice_id: {dup_count} ({dup_count/len(df)*100:.2f}%)")
 
    # 2.7 total_revenue ≠ quantity × price
    print("\n[Accuracy — total_revenue ≠ quantity × price  (tolerance ±0.01)]")
    if all(c in df.columns for c in ["quantity", "price", "total_revenue"]):
        mismatch = (
            (df["total_revenue"] - df["quantity"] * df["price"]).abs() > 0.01
        ).sum()
        print(f"  Mismatched rows: {mismatch} ({mismatch/len(df)*100:.2f}%)")
 
    # 2.8 invoice_date format distribution
    # NOTA: null-like strings ('N/A', 'NULL', '') se excluyen del conteo de formatos
    # pero se reportan por separado porque no son NaN nativos de pandas.
    print("\n[invoice_date — Format Distribution]")
    if "invoice_date" in df.columns:
        date_col = df["invoice_date"].dropna().astype(str).str.strip()
        null_like = {"N/A", "NULL", "", "nan", "NaN", "null"}
        date_col_clean = date_col[~date_col.isin(null_like)]
        total_dates = len(date_col_clean)
 
        fmt_yyyy_mm_dd = date_col_clean.str.match(r"^\d{4}-\d{2}-\d{2}$").sum()
        fmt_yyyy_sl_mm = date_col_clean.str.match(r"^\d{4}/\d{2}/\d{2}$").sum()
        fmt_dd_mm_yyyy = date_col_clean.str.match(r"^\d{2}-\d{2}-\d{4}$").sum()
        null_like_count = date_col[date_col.isin(null_like)].shape[0]
        other = total_dates - fmt_yyyy_mm_dd - fmt_yyyy_sl_mm - fmt_dd_mm_yyyy
 
        print(f"  YYYY-MM-DD  : {fmt_yyyy_mm_dd}")
        print(f"  YYYY/MM/DD  : {fmt_yyyy_sl_mm}")
        print(f"  DD-MM-YYYY* : {fmt_dd_mm_yyyy}  (* regex no distingue de MM-DD-YYYY)")
        print(f"  Null-like   : {null_like_count}  (strings 'N/A','NULL','' — no son NaN nativos)")
        print(f"  NaN reales  : {df['invoice_date'].isnull().sum()}")
        print(f"  Other       : {other}")
 
    # 2.9 Future dates
    print("\n[invoice_date — Future Dates (> 2023-12-31)]")
    if "invoice_date" in df.columns:
        parsed = pd.to_datetime(df["invoice_date"], errors="coerce", dayfirst=False)
        future = (parsed > pd.Timestamp("2023-12-31")).sum()
        print(f"  Future dates: {future}")
 
    # 2.10 Profiling summary table (one row per column)
    print("\n[Profiling Summary Table]")
    rows = []
    for col in df.columns:
        rows.append({
            "column":     col,
            "dtype":      str(df[col].dtype),
            "null_count": df[col].isnull().sum(),
            "null_%":     round(df[col].isnull().sum() / len(df) * 100, 2),
            "unique":     df[col].nunique(),
            "sample":     str(df[col].dropna().iloc[0]) if df[col].dropna().shape[0] > 0 else "N/A"
        })
    summary = pd.DataFrame(rows).set_index("column")
    print(summary.to_string())
    print("\n" + "="*60)
 
# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_data()
    profile_data(df)
 