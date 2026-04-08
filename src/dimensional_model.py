# src/dimensional_model.py
# Task g: Dimensional Modeling (Star Schema)

import os
import pandas as pd
import sys
sys.stdout.reconfigure(encoding='utf-8')

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_PATH = os.path.join(BASE_DIR, "data", "processed", "retail_transformed.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 1. Load ────────────────────────────────────────────────────────────────────
def load_data(path: str = INPUT_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")
    print(f"[dimensional_model] Loaded {df.shape[0]} rows x {df.shape[1]} cols")
    return df

# ── 2. dim_product ─────────────────────────────────────────────────────────────
def build_dim_product(df: pd.DataFrame) -> pd.DataFrame:
    dim = (
        df[["product"]]
        .drop_duplicates()
        .sort_values("product")
        .reset_index(drop=True)
    )
    dim.insert(0, "product_id", dim.index + 1)
    dim.rename(columns={"product": "product_name"}, inplace=True)
    print(f"  [dim_product]   {len(dim)} rows")
    return dim

# ── 3. dim_customer ────────────────────────────────────────────────────────────
def build_dim_customer(df: pd.DataFrame) -> pd.DataFrame:
    dim = (
        df[["customer_id"]]
        .drop_duplicates()
        .dropna()
        .sort_values("customer_id")
        .reset_index(drop=True)
    )
    dim["customer_id"]  = dim["customer_id"].astype(int)
    dim.insert(0, "customer_key", dim.index + 1)   # surrogate PK
    print(f"  [dim_customer]  {len(dim)} rows")
    return dim

# ── 4. dim_location ────────────────────────────────────────────────────────────
def build_dim_location(df: pd.DataFrame) -> pd.DataFrame:
    dim = (
        df[["country"]]
        .drop_duplicates()
        .sort_values("country")
        .reset_index(drop=True)
    )
    dim.insert(0, "location_id", dim.index + 1)
    print(f"  [dim_location]  {len(dim)} rows")
    return dim

# ── 5. dim_date ────────────────────────────────────────────────────────────────
def build_dim_date() -> pd.DataFrame:
    """
    Genera una fila por cada día de 2023 (365 días),
    no solo los días presentes en el dataset — como pide el PDF.
    """
    all_dates = pd.date_range(start="2023-01-01", end="2023-12-31", freq="D")
    dim = pd.DataFrame({"full_date": all_dates})
    dim["date_id"]     = dim["full_date"].dt.strftime("%Y%m%d").astype(int)
    dim["year"]        = dim["full_date"].dt.year
    dim["month"]       = dim["full_date"].dt.month
    dim["month_name"]  = dim["full_date"].dt.strftime("%B")
    dim["day_of_week"] = dim["full_date"].dt.day_name()
    print(f"  [dim_date]      {len(dim)} rows (all 2023 dates)")
    return dim

# ── 6. fact_sales ──────────────────────────────────────────────────────────────
def build_fact_sales(df: pd.DataFrame,
                     dim_product:  pd.DataFrame,
                     dim_customer: pd.DataFrame,
                     dim_location: pd.DataFrame,
                     dim_date:     pd.DataFrame) -> pd.DataFrame:

    fact = df.copy()

    # FK: product_id
    fact = fact.merge(
        dim_product[["product_id", "product_name"]].rename(columns={"product_name": "product"}),
        on="product", how="left"
    )

    # FK: customer_key → usamos customer_id como llave de join
    fact["customer_id"] = fact["customer_id"].astype("Int64")
    dim_cust_join = dim_customer.copy()
    dim_cust_join["customer_id"] = dim_cust_join["customer_id"].astype("Int64")
    fact = fact.merge(dim_cust_join[["customer_key", "customer_id"]],
                      on="customer_id", how="left")

    # FK: location_id
    fact = fact.merge(
        dim_location[["location_id", "country"]],
        on="country", how="left"
    )

    # FK: date_id
    fact["date_id"] = fact["invoice_date"].dt.strftime("%Y%m%d").astype("Int64")

    # Seleccionar columnas finales
    fact = fact[[
        "invoice_id", "product_id", "customer_key", "location_id",
        "date_id", "quantity", "price", "total_revenue", "revenue_bin"
    ]].reset_index(drop=True)

    fact.insert(0, "sale_id", fact.index + 1)

    # Renombrar customer_key → customer_id (FK en fact)
    fact.rename(columns={"customer_key": "customer_id"}, inplace=True)

    print(f"  [fact_sales]    {len(fact)} rows")
    return fact

# ── 7. Save all tables ─────────────────────────────────────────────────────────
def save_tables(tables: dict, output_dir: str) -> None:
    for name, df in tables.items():
        path = os.path.join(output_dir, f"{name}.csv")
        df.to_csv(path, index=False)
        print(f"  [save] {name}.csv → {path}")

# ── 8. Referential integrity check ────────────────────────────────────────────
def check_referential_integrity(fact: pd.DataFrame,
                                 dim_product:  pd.DataFrame,
                                 dim_customer: pd.DataFrame,
                                 dim_location: pd.DataFrame,
                                 dim_date:     pd.DataFrame) -> None:
    print("\n[referential integrity check]")

    checks = [
        ("product_id",   fact["product_id"],   dim_product["product_id"]),
        ("customer_id",  fact["customer_id"],  dim_customer["customer_key"]),
        ("location_id",  fact["location_id"],  dim_location["location_id"]),
        ("date_id",      fact["date_id"],       dim_date["date_id"]),
    ]

    all_ok = True
    for fk_name, fk_col, pk_col in checks:
        orphans = ~fk_col.isin(pk_col)
        count   = orphans.sum()
        status  = "OK" if count == 0 else f"FAIL ({count} orphans)"
        print(f"  fact_sales.{fk_name:<15} → {status}")
        if count > 0:
            all_ok = False

    if all_ok:
        print("  All foreign keys resolve correctly.")

# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df           = load_data()

    print("\n[dimensional_model] Building dimension tables...")
    dim_product  = build_dim_product(df)
    dim_customer = build_dim_customer(df)
    dim_location = build_dim_location(df)
    dim_date     = build_dim_date()

    print("\n[dimensional_model] Building fact table...")
    fact_sales   = build_fact_sales(df, dim_product, dim_customer,
                                    dim_location, dim_date)

    check_referential_integrity(fact_sales, dim_product,
                                dim_customer, dim_location, dim_date)

    print("\n[dimensional_model] Saving tables...")
    save_tables({
        "dim_product":  dim_product,
        "dim_customer": dim_customer,
        "dim_location": dim_location,
        "dim_date":     dim_date,
        "fact_sales":   fact_sales,
    }, OUTPUT_DIR)

    print("\n[dimensional_model] Done.")