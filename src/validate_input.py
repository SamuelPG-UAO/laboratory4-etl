# src/validate_input.py
# Task b: Input Data Validation with Great Expectations

import pandas as pd
import numpy as np
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
 
import great_expectations as gx
from great_expectations.data_context import FileDataContext
 
# ── Paths ──────────────────────────────────────────────────────────────────────
RAW_PATH = os.path.join("data", "raw", "retail_etl_dataset.csv")
GE_ROOT  = os.path.abspath("great_expectations")
 
# ── Catalogs ──────────────────────────────────────────────────────────────────
VALID_PRODUCTS  = ["Headphones", "Keyboard", "Laptop", "Monitor",
                   "Mouse", "Phone", "Printer", "Tablet"]
VALID_COUNTRIES = ["Colombia", "Ecuador", "Peru", "Chile"]
 
# ── 1. Load data ───────────────────────────────────────────────────────────────
def load_data(path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[validate_input] Loaded {df.shape[0]} rows x {df.shape[1]} cols")
    return df
 
# ── 2. Build GE context ────────────────────────────────────────────────────────
def build_context() -> FileDataContext:
    if not os.path.exists(os.path.join(GE_ROOT, "great_expectations.yml")):
        context = gx.data_context.FileDataContext.create(GE_ROOT)
        print(f"[GE] Context created at {GE_ROOT}")
    else:
        context = gx.data_context.FileDataContext(context_root_dir=GE_ROOT)
        print(f"[GE] Context loaded from {GE_ROOT}")
    return context
 
# ── 3. Get or create suite ────────────────────────────────────────────────────
def get_or_create_suite(context: FileDataContext, suite_name: str):
    try:
        suite = context.get_expectation_suite(expectation_suite_name=suite_name)
        print(f"[GE] Suite '{suite_name}' loaded.")
    except Exception:
        suite = context.add_expectation_suite(expectation_suite_name=suite_name)
        print(f"[GE] Suite '{suite_name}' created.")
    return suite
 
# ── 4. Prepare df with accuracy helper column ──────────────────────────────────
def add_accuracy_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    CORRECCIÓN 2: la expectativa de Accuracy (total_revenue == qty × price)
    no puede expresarse directamente en GE con una expectativa estándar entre
    dos columnas. La solución correcta es crear una columna auxiliar booleana
    '_revenue_ok' en el DataFrame ANTES de construir el validator, y luego
    aplicar expect_column_values_to_be_in_set sobre ella.
    Esta columna no se guarda en el CSV — solo existe durante la validación.
    """
    df = df.copy()
    if all(c in df.columns for c in ["quantity", "price", "total_revenue"]):
        df["_revenue_ok"] = (
            (df["total_revenue"] - df["quantity"] * df["price"]).abs() <= 0.01
        )
    return df
 
# ── 5. Add expectations ────────────────────────────────────────────────────────
def add_expectations(validator) -> None:
 
    # Completeness
    validator.expect_column_values_to_not_be_null("customer_id")
    validator.expect_column_values_to_not_be_null("invoice_date")
 
    # Uniqueness
    validator.expect_column_values_to_be_unique("invoice_id")
 
    # Validity
    validator.expect_column_values_to_be_between("quantity", min_value=1)
    validator.expect_column_values_to_be_between("price", min_value=0.01)
    validator.expect_column_values_to_be_in_set("product", value_set=VALID_PRODUCTS)
 
    # Accuracy: total_revenue == quantity x price
    # CORRECCIÓN 2: ahora sí registra una expectativa real en GE.
    # La columna '_revenue_ok' fue creada en add_accuracy_column() antes
    # de construir el validator. True = fila correcta, False = discrepancia.
    if "_revenue_ok" in validator.active_batch.data.dataframe.columns:
        validator.expect_column_values_to_be_in_set(
            "_revenue_ok",
            value_set=[True],
            meta={"dimension": "Accuracy",
                  "note": "total_revenue must equal quantity × price (±0.01 tolerance)"}
        )
 
    # Consistency
    validator.expect_column_values_to_be_in_set("country", value_set=VALID_COUNTRIES)
 
    # Timeliness: format
    validator.expect_column_values_to_match_regex(
        "invoice_date",
        regex=r"^\d{4}-\d{2}-\d{2}$"
    )
 
    # Timeliness: range within 2023
    # NOTA: GE compara strings lexicográficamente cuando la columna es object.
    # Esto funciona correctamente para el formato YYYY-MM-DD, pero puede dar
    # falsos resultados en filas con formatos mixtos (YYYY/MM/DD, DD-MM-YYYY).
    # Esta limitación se documenta aquí y en el reporte.
    validator.expect_column_values_to_be_between(
        "invoice_date",
        min_value="2023-01-01",
        max_value="2023-12-31"
    )
 
    validator.save_expectation_suite(discard_failed_expectations=False)
    print("[GE] Expectations saved to suite.")
 
# ── 6. Run validation ──────────────────────────────────────────────────────────
def run_validation(context: FileDataContext, df: pd.DataFrame, suite_name: str):
 
    # CORRECCIÓN 2: agregar columna auxiliar de accuracy antes de validar
    df_with_accuracy = add_accuracy_column(df)
 
    # Datasource
    datasource = context.sources.add_or_update_pandas(name="retail_pandas")
    asset      = datasource.add_dataframe_asset(name="raw_retail")
    batch_req  = asset.build_batch_request(dataframe=df_with_accuracy)
 
    validator  = context.get_validator(
        batch_request=batch_req,
        expectation_suite_name=suite_name,
    )
 
    add_expectations(validator)
 
    results = validator.validate()
    return results
 
# ── 7. Print failure summary ───────────────────────────────────────────────────
def print_failure_summary(results) -> None:
    print("\n" + "="*65)
    print("  INPUT VALIDATION — FAILURE RATE SUMMARY")
    print("="*65)
 
    rows = []
    for r in results.results:
        exp_type   = r.expectation_config.expectation_type
        col        = r.expectation_config.kwargs.get(
                         "column",
                         r.expectation_config.kwargs.get("column_A", "—"))
        success    = r.success
        total      = r.result.get("element_count", 0)
        unexpected = r.result.get("unexpected_count", 0)
        pct_fail   = round(unexpected / total * 100, 2) if total > 0 else 0.0
        pct_pass   = round(100 - pct_fail, 2)
 
        rows.append({"expectation": exp_type, "column": col,
                     "passed": success, "pass_%": pct_pass, "fail_%": pct_fail})
 
        status = "PASS" if success else "FAIL"
        print(f"  [{status}] {col} | {exp_type}")
        print(f"         pass: {pct_pass}%   fail: {pct_fail}%")
 
    total_exp  = len(rows)
    total_pass = sum(1 for r in rows if r["passed"])
    dq_score   = round(total_pass / total_exp * 100, 2)
 
    print(f"\n  Total expectations : {total_exp}")
    print(f"  Passed             : {total_pass}")
    print(f"  Failed             : {total_exp - total_pass}")
    print(f"  DQ Score (input)   : {dq_score}%")
    print("="*65)
 
# ── 8. Generate Data Docs ──────────────────────────────────────────────────────
def build_data_docs(context: FileDataContext) -> None:
    context.build_data_docs()
    print("[GE] Data Docs generated.")
    print(f"     Open: {GE_ROOT}/uncommitted/data_docs/local_site/index.html")
 
# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df         = load_data()
    context    = build_context()
    suite_name = "retail_input_suite"
    get_or_create_suite(context, suite_name)
    results    = run_validation(context, df, suite_name)
    print_failure_summary(results)
    build_data_docs(context)