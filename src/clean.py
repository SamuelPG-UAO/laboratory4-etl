import pandas as pd
import numpy as np
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
 
# ── Paths ──────────────────────────────────────────────────────────────────────
RAW_PATH   = os.path.join("data", "raw", "retail_etl_dataset.csv")
CLEAN_PATH = os.path.join("data", "processed", "retail_clean.csv")
 
# ── Null-like strings que pandas NO detecta como NaN ──────────────────────────
NULL_LIKE_STRINGS = {"N/A", "NULL", "", "nan", "NaN", "null"}
 
# ── 1. Load ────────────────────────────────────────────────────────────────────
def load_data(path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[clean] Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    return df
 
# ── 2. Snapshot before cleaning ───────────────────────────────────────────────
def snapshot(df: pd.DataFrame, label: str) -> dict:
    return {
        "label":      label,
        "rows":       len(df),
        "null_counts": df.isnull().sum().to_dict(),
    }
 
# ── 3. Cleaning steps ─────────────────────────────────────────────────────────
 
def drop_duplicate_invoice_id(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    P-01 / Uniqueness — Duplicate invoice_id
    Estrategia: keep='first' — conserva la primera ocurrencia.
    Justificación: los duplicados inflan revenue (BO-1); no hay forma de saber
    cuál es el registro "correcto", así que se conserva el primero y se
    descartan los restantes.
    """
    before = len(df)
    df = df.drop_duplicates(subset=["invoice_id"], keep="first")
    dropped = before - len(df)
    print(f"  [drop_duplicate_invoice_id] Removed {dropped} duplicate rows "
          f"(kept first occurrence per invoice_id)")
    return df, dropped
 
 
def drop_negative_quantity(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    P-02 / Validity — quantity < 1
    Estrategia: eliminar filas con quantity < 1.
    Justificación: unidades negativas o cero son físicamente imposibles
    en una transacción de venta. No se pueden corregir sin datos externos.
    """
    before = len(df)
    df = df[df["quantity"] >= 1].copy()
    dropped = before - len(df)
    print(f"  [drop_negative_quantity]     Removed {dropped} rows with quantity < 1")
    return df, dropped
 
 
def drop_negative_price(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    P-03 / Validity — price <= 0
    Estrategia: eliminar filas con price <= 0.
    Justificación: un precio negativo o cero hace que total_revenue sea
    inválido. No existe precio de referencia para corregirlo.
    """
    before = len(df)
    df = df[df["price"] > 0].copy()
    dropped = before - len(df)
    print(f"  [drop_negative_price]        Removed {dropped} rows with price <= 0")
    return df, dropped
 
 
def drop_null_customer_id(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    P-07 / Completeness — NULL customer_id
    Estrategia: eliminar filas sin customer_id.
    Justificación: sin customer_id no es posible vincular la transacción
    a un cliente para el análisis de BO-3. No se puede imputar un ID de
    cliente sin datos externos de referencia.
    """
    before = len(df)
    df = df[df["customer_id"].notna()].copy()
    dropped = before - len(df)
    print(f"  [drop_null_customer_id]      Removed {dropped} rows with NULL customer_id")
    return df, dropped
 
 
def drop_null_like_invoice_date(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Completeness — null-like strings en invoice_date ('N/A', 'NULL', '', etc.)
    Estrategia: eliminar filas con strings nulos disfrazados.
    Justificación: estos strings no son NaN nativos y pasan dropna(),
    pero no contienen una fecha real. Sin fecha no se puede incluir la
    transacción en análisis temporales (BO-2).
    """
    before = len(df)
    mask_nan     = df["invoice_date"].isna()
    mask_nullike = df["invoice_date"].astype(str).str.strip().isin(NULL_LIKE_STRINGS)
    df = df[~(mask_nan | mask_nullike)].copy()
    dropped = before - len(df)
    print(f"  [drop_null_like_invoice_date] Removed {dropped} rows with null/null-like invoice_date")
    return df, dropped
 
 
def drop_future_invoice_date(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    P-06 / Timeliness — fechas futuras (> 2023-12-31)
    Estrategia: eliminar filas con fecha fuera del rango 2023.
    Justificación: el dataset cubre transacciones de 2023. Fechas futuras
    son errores de entrada que distorsionan el análisis temporal (BO-2).
    Se usa errors='coerce' para que formatos mixtos no rompan el parse;
    las filas que no parsean quedan como NaT y también se eliminan.
    """
    before = len(df)
    parsed = pd.to_datetime(df["invoice_date"], errors="coerce", dayfirst=False)
    mask_valid = (parsed >= pd.Timestamp("2023-01-01")) & (parsed <= pd.Timestamp("2023-12-31"))
    df = df[mask_valid].copy()
    dropped = before - len(df)
    print(f"  [drop_future_invoice_date]   Removed {dropped} rows with invoice_date outside 2023")
    return df, dropped
 
 
def fix_inaccurate_total_revenue(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    P-04 / Accuracy — total_revenue ≠ quantity × price
    Estrategia: recalcular total_revenue = quantity × price (redondeado a 2 dec).
    Justificación: total_revenue es un campo derivado — su valor correcto
    se puede calcular directamente desde los campos fuente. Corregir en lugar
    de eliminar preserva la transacción válida (BO-1, BO-4).
    """
    mask = (df["total_revenue"] - df["quantity"] * df["price"]).abs() > 0.01
    count = mask.sum()
    df.loc[mask, "total_revenue"] = (df.loc[mask, "quantity"] * df.loc[mask, "price"]).round(2)
    print(f"  [fix_inaccurate_total_revenue] Recalculated total_revenue in {count} rows")
    return df, count
 
 
# ── 4. Run all cleaning steps ──────────────────────────────────────────────────
def clean(df: pd.DataFrame) -> pd.DataFrame:
    before = snapshot(df, "BEFORE")
    log = {}
 
    print("\n[clean] Applying cleaning steps...")
    df, log["duplicate_invoice_id"]    = drop_duplicate_invoice_id(df)
    df, log["negative_quantity"]        = drop_negative_quantity(df)
    df, log["negative_price"]           = drop_negative_price(df)
    df, log["null_customer_id"]         = drop_null_customer_id(df)
    df, log["null_like_invoice_date"]   = drop_null_like_invoice_date(df)
    df, log["future_invoice_date"]      = drop_future_invoice_date(df)
    df, log["fixed_total_revenue"]      = fix_inaccurate_total_revenue(df)
 
    after = snapshot(df, "AFTER")
    print_summary(before, after, log)
    return df
 
 
# ── 5. Before / After summary ─────────────────────────────────────────────────
def print_summary(before: dict, after: dict, log: dict) -> None:
    print("\n" + "="*60)
    print("  CLEANING SUMMARY — BEFORE / AFTER")
    print("="*60)
 
    print(f"\n  Row count")
    print(f"    Before : {before['rows']}")
    print(f"    After  : {after['rows']}")
    print(f"    Dropped: {before['rows'] - after['rows']}")
 
    print(f"\n  Rows dropped per reason:")
    drop_reasons = {k: v for k, v in log.items() if k != "fixed_total_revenue"}
    for reason, count in drop_reasons.items():
        print(f"    {reason:<30}: {count}")
    print(f"    {'fixed_total_revenue (corrected)':<30}: {log['fixed_total_revenue']}")
 
    print(f"\n  Null counts per column")
    print(f"    {'Column':<20} {'Before':>8} {'After':>8}")
    print(f"    {'-'*38}")
    all_cols = set(before["null_counts"]) | set(after["null_counts"])
    for col in sorted(all_cols):
        b = before["null_counts"].get(col, 0)
        a = after["null_counts"].get(col, 0)
        print(f"    {col:<20} {b:>8} {a:>8}")
 
    print("="*60)
 
 
# ── 6. Save ───────────────────────────────────────────────────────────────────
def save(df: pd.DataFrame, path: str = CLEAN_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"\n[clean] Saved cleaned dataset → {path}")
    print(f"        Final shape: {df.shape[0]} rows × {df.shape[1]} columns")
 
 
# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_data()
    df = clean(df)
    save(df)