# src/load_dw.py
# Task h: Load Star Schema to SQLite Data Warehouse

import os
import sqlite3
import pandas as pd
import sys
sys.stdout.reconfigure(encoding='utf-8')

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLES_DIR = os.path.join(BASE_DIR, "data", "processed")
DB_PATH    = os.path.join(BASE_DIR, "data", "processed", "data_warehouse.db")

# ── Load order (respeta integridad referencial) ────────────────────────────────
LOAD_ORDER = [
    "dim_date",
    "dim_product",
    "dim_customer",
    "dim_location",
    "fact_sales",
]

def load_tables(conn: sqlite3.Connection) -> None:
    cursor = conn.cursor()
    for table in LOAD_ORDER:
        path = os.path.join(TABLES_DIR, f"{table}.csv")
        df   = pd.read_csv(path)
        df.to_sql(table, conn, if_exists="replace", index=False)
        count = cursor.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"  [load] {table:<20}: {count:>6} rows loaded → {path}")
    conn.commit()

def check_referential_integrity(conn: sqlite3.Connection) -> None:
    print("\n[load_dw] Referential integrity check:")
    checks = [
        ("fact_sales.product_id",  "SELECT COUNT(*) FROM fact_sales f LEFT JOIN dim_product p ON f.product_id = p.product_id WHERE p.product_id IS NULL"),
        ("fact_sales.customer_id", "SELECT COUNT(*) FROM fact_sales f LEFT JOIN dim_customer c ON f.customer_id = c.customer_key WHERE c.customer_key IS NULL"),
        ("fact_sales.location_id", "SELECT COUNT(*) FROM fact_sales f LEFT JOIN dim_location l ON f.location_id = l.location_id WHERE l.location_id IS NULL"),
        ("fact_sales.date_id",     "SELECT COUNT(*) FROM fact_sales f LEFT JOIN dim_date d ON f.date_id = d.date_id WHERE d.date_id IS NULL"),
    ]
    all_ok = True
    for fk, query in checks:
        orphans = conn.execute(query).fetchone()[0]
        status  = "OK" if orphans == 0 else f"FAIL ({orphans} orphans)"
        print(f"  {fk:<30}: {status}")
        if orphans > 0:
            all_ok = False
    if all_ok:
        print("  All foreign keys resolved correctly.")

if __name__ == "__main__":
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    print(f"[load_dw] Connected to {DB_PATH}")
    load_tables(conn)
    check_referential_integrity(conn)
    conn.close()
    print("\n[load_dw] Done.")