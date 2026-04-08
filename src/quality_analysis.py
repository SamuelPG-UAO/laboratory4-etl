# src/quality_analysis.py
# Task c: Data Quality Analysis and Policy Proposal
 
import pandas as pd
import numpy as np
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
 
# ── Paths ──────────────────────────────────────────────────────────────────────
RAW_PATH = os.path.join("data", "raw", "retail_etl_dataset.csv")
 
# ── Constante: null-like strings que NO son NaN nativos de pandas ──────────────
# CORRECCIÓN 3: strings como 'N/A', 'NULL', '' sobreviven a dropna() porque
# pandas no los considera NaN. Se definen aquí para detectarlos explícitamente
# en el conteo de formatos y en la tabla de issues.
NULL_LIKE_STRINGS = {"N/A", "NULL", "", "nan", "NaN", "null"}
 
# ── 1. Load ────────────────────────────────────────────────────────────────────
def load_data(path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[quality_analysis] Loaded {df.shape[0]} rows x {df.shape[1]} cols")
    return df
 
# ── Helper: contar null-like strings en invoice_date ──────────────────────────
def _count_null_like_dates(df: pd.DataFrame) -> int:
    """
    Cuenta filas donde invoice_date contiene un string null-like
    ('N/A', 'NULL', '', etc.) que NO son NaN nativos.
    Estas filas pasan dropna() pero deben tratarse como nulos en la limpieza.
    """
    if "invoice_date" not in df.columns:
        return 0
    return int(
        df["invoice_date"]
        .dropna()
        .astype(str)
        .str.strip()
        .isin(NULL_LIKE_STRINGS)
        .sum()
    )
 
# ── Helper: contar filas con formato de fecha incorrecto (excl. null-like) ────
def _count_bad_date_format(df: pd.DataFrame) -> int:
    """
    Cuenta filas cuyo invoice_date no sigue YYYY-MM-DD,
    excluyendo NaN nativos Y null-like strings (que se reportan aparte).
    """
    if "invoice_date" not in df.columns:
        return 0
    date_col = df["invoice_date"].dropna().astype(str).str.strip()
    # Excluir null-like: no son formato incorrecto, son nulos disfrazados
    date_col = date_col[~date_col.isin(NULL_LIKE_STRINGS)]
    bad_format = date_col.str.match(r"^\d{4}-\d{2}-\d{2}$").eq(False).sum()
    return int(bad_format)
 
# ── 2. DQ Issues Table ─────────────────────────────────────────────────────────
def print_dq_issues(df: pd.DataFrame) -> None:
    print("\n" + "="*75)
    print("  c.1 DATA QUALITY ISSUES TABLE")
    print("="*75)
 
    null_like_dates = _count_null_like_dates(df)
    bad_format_dates = _count_bad_date_format(df)
 
    issues = [
        {
            "Column":           "invoice_id",
            "Issue":            "Duplicate IDs",
            "Example":          f"{df[df['invoice_id'].duplicated(keep=False)]['invoice_id'].iloc[0]} appears {df['invoice_id'].value_counts().max()}x",
            "Count":            int(df["invoice_id"].duplicated(keep=False).sum()),
            "Dimension":        "Uniqueness",
            "Business Impact":  "Revenue double/triple-counted in BO-1 KPIs",
        },
        {
            "Column":           "customer_id",
            "Issue":            "NULL values",
            "Example":          "NaN in rows (float NaN)",
            "Count":            int(df["customer_id"].isnull().sum()),
            "Dimension":        "Completeness",
            "Business Impact":  "Cannot link sales to customers for BO-3 analysis",
        },
        {
            "Column":           "quantity",
            "Issue":            "Negative values",
            "Example":          f"min = {int(df['quantity'].min())}",
            "Count":            int((df["quantity"] < 1).sum()),
            "Dimension":        "Validity",
            "Business Impact":  "Negative units corrupt total_revenue (BO-1)",
        },
        {
            "Column":           "price",
            "Issue":            "Negative / zero values",
            "Example":          f"min = {round(df['price'].min(), 2)}",
            "Count":            int((df["price"] <= 0).sum()),
            "Dimension":        "Validity",
            "Business Impact":  "Negative price makes revenue meaningless (BO-1)",
        },
        {
            "Column":           "total_revenue",
            "Issue":            "Inaccurate derived value",
            "Example":          "total_revenue != quantity x price",
            "Count":            int(((df["total_revenue"] - df["quantity"] * df["price"]).abs() > 0.01).sum()),
            "Dimension":        "Accuracy",
            "Business Impact":  "Reported revenue does not match actual sales (BO-1, BO-4)",
        },
        {
            "Column":           "country",
            "Issue":            "Inconsistent formats",
            "Example":          "Colombia / colombia / CO",
            "Count":            int((~df["country"].isin(["Colombia", "Ecuador", "Peru", "Chile"])).sum()),
            "Dimension":        "Consistency",
            "Business Impact":  "Regional reports split same country into multiple entries (BO-3)",
        },
        {
            "Column":           "invoice_date",
            "Issue":            "Mixed date formats (excl. null-like strings)",
            "Example":          "2023/05/12, 14-09-2023",
            # CORRECCIÓN 3: se excluyen null-like strings del conteo de formatos incorrectos.
            # Strings como 'N/A' o 'NULL' se reportan en el issue de Completeness de abajo.
            # El conteo aquí refleja solo filas con un formato de fecha real pero incorrecto.
            "Count":            bad_format_dates,
            "Dimension":        "Timeliness",
            "Business Impact":  "Date parsing fails causing data loss in BO-2 time series",
        },
        {
            "Column":           "invoice_date",
            "Issue":            "Null-like strings ('N/A','NULL','')",
            # CORRECCIÓN 3: estos strings NO son NaN nativos, pasan dropna() sin ser detectados.
            # Deben identificarse y eliminarse explícitamente en la etapa de limpieza.
            "Example":          "Strings 'N/A', 'NULL', '' que pandas NO trata como NaN",
            "Count":            null_like_dates,
            "Dimension":        "Completeness",
            "Business Impact":  "Filas con fecha inválida entran al pipeline si no se filtran (BO-2)",
        },
        {
            "Column":           "invoice_date",
            "Issue":            "Future dates out of range",
            "Example":          "2027-01-01 found in dataset",
            "Count":            int((pd.to_datetime(df["invoice_date"], errors="coerce") > pd.Timestamp("2023-12-31")).sum()),
            "Dimension":        "Timeliness",
            "Business Impact":  "Future transactions distort monthly trend analysis (BO-2)",
        },
    ]
 
    issues_df = pd.DataFrame(issues)
    pd.set_option("display.max_colwidth", 55)
    pd.set_option("display.width", 120)
    print(issues_df.to_string(index=False))
    print("="*75)
 
# ── 3. DQ Policy Proposal ──────────────────────────────────────────────────────
def print_dq_policies() -> None:
    print("\n" + "="*75)
    print("  c.2 DATA QUALITY POLICY PROPOSAL")
    print("="*75)
 
    policies = [
        {
            "#":         "P-01",
            "Policy Statement": "invoice_id must be unique across the entire dataset.",
            "GE Expectation":   "expect_column_values_to_be_unique('invoice_id')",
            "Severity":         "Critical",
            "Addresses (BO)":   "BO-1, BO-4",
        },
        {
            "#":         "P-02",
            "Policy Statement": "quantity must be a positive integer (>= 1).",
            "GE Expectation":   "expect_column_values_to_be_between('quantity', min_value=1)",
            "Severity":         "Critical",
            "Addresses (BO)":   "BO-1",
        },
        {
            "#":         "P-03",
            "Policy Statement": "price must be greater than zero.",
            "GE Expectation":   "expect_column_values_to_be_between('price', min_value=0.01)",
            "Severity":         "Critical",
            "Addresses (BO)":   "BO-1",
        },
        {
            "#":         "P-04",
            "Policy Statement": "total_revenue must equal quantity x price (+-0.01 tolerance).",
            "GE Expectation":   "Custom: '_revenue_ok' column in set [True]",
            "Severity":         "Critical",
            "Addresses (BO)":   "BO-1, BO-4",
        },
        {
            "#":         "P-05",
            "Policy Statement": "country must be one of: {Colombia, Ecuador, Peru, Chile} in title case.",
            "GE Expectation":   "expect_column_values_to_be_in_set('country', valid_set)",
            "Severity":         "High",
            "Addresses (BO)":   "BO-3",
        },
        {
            "#":         "P-06",
            "Policy Statement": "invoice_date must follow YYYY-MM-DD and fall within 2023-01-01 to 2023-12-31.",
            "GE Expectation":   "expect_column_values_to_match_regex + expect_column_values_to_be_between",
            "Severity":         "High",
            "Addresses (BO)":   "BO-2",
        },
        {
            "#":         "P-07",
            "Policy Statement": "customer_id must not be null — every transaction must be linked to a customer.",
            "GE Expectation":   "expect_column_values_to_not_be_null('customer_id')",
            "Severity":         "High",
            "Addresses (BO)":   "BO-3, BO-4",
        },
        {
            "#":         "P-08",
            "Policy Statement": "product must belong to the fixed catalog of 8 approved product names.",
            "GE Expectation":   "expect_column_values_to_be_in_set('product', VALID_PRODUCTS)",
            "Severity":         "Medium",
            "Addresses (BO)":   "BO-3",
        },
    ]
 
    policies_df = pd.DataFrame(policies)
    pd.set_option("display.max_colwidth", 60)
    pd.set_option("display.width", 140)
    print(policies_df.to_string(index=False))
    print("="*75)
 
# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_data()
    print_dq_issues(df)
    print_dq_policies()