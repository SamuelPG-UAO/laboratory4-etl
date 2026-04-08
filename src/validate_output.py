# src/validate_output.py
# Task f: Post-Transformation Validation (Great Expectations)
 
import pandas as pd
import numpy as np
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
 
import great_expectations as gx
from great_expectations.data_context import FileDataContext
 
# ── Paths ──────────────────────────────────────────────────────────────────────
TRANSFORMED_PATH = os.path.join("data", "processed", "retail_transformed.csv")
GE_ROOT          = os.path.abspath("great_expectations")
 
# ── Catalogs ──────────────────────────────────────────────────────────────────
VALID_PRODUCTS  = ["Headphones", "Keyboard", "Laptop", "Monitor",
                   "Mouse", "Phone", "Printer", "Tablet"]
VALID_COUNTRIES = ["Colombia", "Ecuador", "Peru", "Chile"]
VALID_BINS      = ["Low", "Medium", "High"]
 
# ── Resultados del Task b (input) para la tabla comparativa ───────────────────
INPUT_RESULTS = {
    "expect_column_values_to_not_be_null(customer_id)":      96.04,
    "expect_column_values_to_not_be_null(invoice_date)":     99.75,
    "expect_column_values_to_be_unique(invoice_id)":         58.22,
    "expect_column_values_to_be_between(quantity, min=1)":   97.08,
    "expect_column_values_to_be_between(price, min=0.01)":   98.02,
    "expect_column_values_to_be_in_set(product)":           100.00,
    "expect_column_values_to_be_in_set(_revenue_ok)":        97.10,
    "expect_column_values_to_be_in_set(country)":            56.65,
    "expect_column_values_to_match_regex(invoice_date)":     96.51,
    "expect_column_values_to_be_between(invoice_date)":      94.04,
}
 
# ── 1. Load ────────────────────────────────────────────────────────────────────
def load_data(path: str = TRANSFORMED_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["invoice_date"])
    df["customer_id"] = df["customer_id"].astype("Int64")
    df["revenue_bin"] = pd.Categorical(
        df["revenue_bin"], categories=["Low", "Medium", "High"], ordered=True
    )
    print(f"[validate_output] Loaded {df.shape[0]} rows x {df.shape[1]} columns")
    return df
 
# ── 2. Columnas auxiliares para validacion ────────────────────────────────────
def add_validation_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Agrega columnas auxiliares que GE necesita para validar sin errores de tipo:
    - _revenue_ok      : bool, para la expectativa de Accuracy
    - invoice_date_str : string ISO YYYY-MM-DD, para regex y between de fecha.
      GE lanza TypeError si se compara datetime64 con strings en
      expect_column_values_to_be_between, por eso se trabaja sobre la
      representacion string de la fecha.
    """
    df = df.copy()
    df["_revenue_ok"] = (
        (df["total_revenue"] - df["quantity"] * df["price"]).abs() <= 0.01
    )
    df["invoice_date_str"] = df["invoice_date"].dt.strftime("%Y-%m-%d")
    return df
 
# ── 3. Build GE context ────────────────────────────────────────────────────────
def build_context() -> FileDataContext:
    if not os.path.exists(os.path.join(GE_ROOT, "great_expectations.yml")):
        context = gx.data_context.FileDataContext.create(GE_ROOT)
        print(f"[GE] Context created at {GE_ROOT}")
    else:
        context = gx.data_context.FileDataContext(context_root_dir=GE_ROOT)
        print(f"[GE] Context loaded from {GE_ROOT}")
    return context
 
# ── 4. Recrear suite limpio siempre ───────────────────────────────────────────
def get_or_create_suite(context: FileDataContext, suite_name: str):
    """
    Siempre elimina y recrea el suite para evitar que expectativas
    serializadas con tipos incompatibles causen TypeError al recargar.
    """
    try:
        context.delete_expectation_suite(expectation_suite_name=suite_name)
        print(f"[GE] Suite '{suite_name}' deleted -- recreating fresh.")
    except Exception:
        pass
    suite = context.add_expectation_suite(expectation_suite_name=suite_name)
    print(f"[GE] Suite '{suite_name}' created.")
    return suite
 
# ── 5. Add output expectations ────────────────────────────────────────────────
def add_output_expectations(validator) -> None:
    """
    Todas las expectativas deben PASAR (contrato de calidad).
    Si alguna falla el pipeline no debe proceder al load.
    """
 
    # Completeness
    validator.expect_column_values_to_not_be_null("customer_id")
    validator.expect_column_values_to_not_be_null("invoice_date_str")
    validator.expect_column_values_to_not_be_null("invoice_id")
 
    # Uniqueness
    validator.expect_column_values_to_be_unique("invoice_id")
 
    # Validity
    validator.expect_column_values_to_be_between("quantity",      min_value=1)
    validator.expect_column_values_to_be_between("price",         min_value=0.01)
    validator.expect_column_values_to_be_between("total_revenue", min_value=0.01)
    validator.expect_column_values_to_be_in_set("product", value_set=VALID_PRODUCTS)
 
    # Accuracy
    validator.expect_column_values_to_be_in_set(
        "_revenue_ok",
        value_set=[True],
        meta={"dimension": "Accuracy",
              "note": "total_revenue must equal quantity x price (+-0.01)"}
    )
 
    # Consistency
    validator.expect_column_values_to_be_in_set("country", value_set=VALID_COUNTRIES)
 
    # Timeliness -- sobre invoice_date_str (string ISO) para evitar TypeError
    validator.expect_column_values_to_match_regex(
        "invoice_date_str",
        regex=r"^\d{4}-\d{2}-\d{2}$"
    )
    validator.expect_column_values_to_be_between(
        "invoice_date_str",
        min_value="2023-01-01",
        max_value="2023-12-31"
    )
 
    # Columnas nuevas de transformacion
    validator.expect_column_values_to_be_between("month", min_value=1, max_value=12)
    validator.expect_column_values_to_be_in_set("revenue_bin", value_set=VALID_BINS)
 
    validator.save_expectation_suite(discard_failed_expectations=False)
    print("[GE] Output expectations saved to suite.")
 
# ── 6. Run validation ──────────────────────────────────────────────────────────
def run_validation(context: FileDataContext, df: pd.DataFrame, suite_name: str):
    df_val = add_validation_columns(df)
 
    datasource = context.sources.add_or_update_pandas(name="retail_pandas_output")
    asset      = datasource.add_dataframe_asset(name="transformed_retail")
    batch_req  = asset.build_batch_request(dataframe=df_val)
 
    validator = context.get_validator(
        batch_request=batch_req,
        expectation_suite_name=suite_name,
    )
 
    add_output_expectations(validator)
    results = validator.validate()
    return results
 
# ── 7. Print output summary ───────────────────────────────────────────────────
def print_output_summary(results) -> dict:
    print("\n" + "="*65)
    print("  OUTPUT VALIDATION -- PASS RATE SUMMARY")
    print("="*65)
 
    rows = []
    for r in results.results:
        exp_type   = r.expectation_config.expectation_type
        col        = r.expectation_config.kwargs.get("column", "--")
        success    = r.success
        total      = r.result.get("element_count", 0)
        unexpected = r.result.get("unexpected_count", 0)
        pct_fail   = round(unexpected / total * 100, 2) if total > 0 else 0.0
        pct_pass   = round(100 - pct_fail, 2)
 
        rows.append({
            "expectation": exp_type,
            "column":      col,
            "passed":      success,
            "pass_%":      pct_pass,
        })
 
        status = "PASS" if success else "FAIL"
        print(f"  [{status}] {col} | {exp_type}")
        print(f"         pass: {pct_pass}%   fail: {pct_fail}%")
 
    total_exp  = len(rows)
    total_pass = sum(1 for r in rows if r["passed"])
    dq_score   = round(total_pass / total_exp * 100, 2)
 
    print(f"\n  Total expectations : {total_exp}")
    print(f"  Passed             : {total_pass}")
    print(f"  Failed             : {total_exp - total_pass}")
    print(f"  DQ Score (output)  : {dq_score}%")
    print("="*65)
 
    return {"rows": rows, "dq_score": dq_score,
            "total": total_exp, "passed": total_pass}
 
# ── 8. Comparison table ───────────────────────────────────────────────────────
def print_comparison_table(output_summary: dict) -> None:
    print("\n" + "="*90)
    print("  TASK f -- COMPARISON TABLE: RAW vs CLEAN")
    print("="*90)
 
    expectation_map = {
        "expect_column_values_to_not_be_null(customer_id)":      ("expect_column_values_to_not_be_null",  "customer_id"),
        "expect_column_values_to_not_be_null(invoice_date)":     ("expect_column_values_to_not_be_null",  "invoice_date_str"),
        "expect_column_values_to_be_unique(invoice_id)":         ("expect_column_values_to_be_unique",    "invoice_id"),
        "expect_column_values_to_be_between(quantity, min=1)":   ("expect_column_values_to_be_between",   "quantity"),
        "expect_column_values_to_be_between(price, min=0.01)":   ("expect_column_values_to_be_between",   "price"),
        "expect_column_values_to_be_in_set(product)":            ("expect_column_values_to_be_in_set",    "product"),
        "expect_column_values_to_be_in_set(_revenue_ok)":        ("expect_column_values_to_be_in_set",    "_revenue_ok"),
        "expect_column_values_to_be_in_set(country)":            ("expect_column_values_to_be_in_set",    "country"),
        "expect_column_values_to_match_regex(invoice_date)":     ("expect_column_values_to_match_regex",  "invoice_date_str"),
        "expect_column_values_to_be_between(invoice_date)":      ("expect_column_values_to_be_between",   "invoice_date_str"),
    }
 
    dimension_map = {
        "expect_column_values_to_not_be_null(customer_id)":    "Completeness",
        "expect_column_values_to_not_be_null(invoice_date)":   "Completeness",
        "expect_column_values_to_be_unique(invoice_id)":       "Uniqueness",
        "expect_column_values_to_be_between(quantity, min=1)": "Validity",
        "expect_column_values_to_be_between(price, min=0.01)": "Validity",
        "expect_column_values_to_be_in_set(product)":          "Validity",
        "expect_column_values_to_be_in_set(_revenue_ok)":      "Accuracy",
        "expect_column_values_to_be_in_set(country)":          "Consistency",
        "expect_column_values_to_match_regex(invoice_date)":   "Timeliness",
        "expect_column_values_to_be_between(invoice_date)":    "Timeliness",
    }
 
    output_lookup = {}
    for r in output_summary["rows"]:
        output_lookup[(r["expectation"], r["column"])] = r["pass_%"]
 
    header = f"  {'Expectation':<48} {'Raw':>8} {'Clean':>8}  {'Status':<12} {'Dimension'}"
    print(header)
    print("  " + "-"*86)
 
    for label, raw_pass in INPUT_RESULTS.items():
        exp_type, col = expectation_map[label]
        clean_pass = output_lookup.get((exp_type, col), None)
        clean_str  = f"{clean_pass:.2f}%" if clean_pass is not None else "N/A"
        if clean_pass is None:
            status = "N/A"
        elif clean_pass == 100.0:
            status = "RESOLVED"
        elif clean_pass > raw_pass:
            status = "IMPROVED"
        else:
            status = "CHECK"
        dim = dimension_map.get(label, "")
        print(f"  {label:<48} {raw_pass:>7.2f}% {clean_str:>8}  {status:<12} {dim}")
 
    input_dq  = round(sum(1 for v in INPUT_RESULTS.values() if v == 100.0) / len(INPUT_RESULTS) * 100, 2)
    output_dq = output_summary["dq_score"]
 
    print("\n  " + "-"*86)
    print(f"  {'DQ Score (passing expectations / total x 100)':<48} "
          f"  {input_dq:>6.2f}%   {output_dq:>6.2f}%")
    print("="*90)
 
# ── 9. Pipeline gate ──────────────────────────────────────────────────────────
def pipeline_gate(output_summary: dict) -> None:
    failed = output_summary["total"] - output_summary["passed"]
    print("\n" + "="*65)
    if failed == 0:
        print("  PIPELINE GATE: ALL EXPECTATIONS PASSED")
        print("  --> Safe to proceed to dimensional modeling and load.")
    else:
        print(f"  PIPELINE GATE: {failed} EXPECTATION(S) FAILED")
        print("  --> Pipeline must NOT proceed to load until resolved.")
    print("="*65)
 
# ── 10. Generate Data Docs ────────────────────────────────────────────────────
def build_data_docs(context: FileDataContext) -> None:
    context.build_data_docs()
    print("[GE] Data Docs generated.")
    print(f"     Open: {GE_ROOT}/uncommitted/data_docs/local_site/index.html")
 
# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df         = load_data()
    context    = build_context()
    suite_name = "retail_output_suite"
    get_or_create_suite(context, suite_name)
    results    = run_validation(context, df, suite_name)
    summary    = print_output_summary(results)
    print_comparison_table(summary)
    pipeline_gate(summary)
    build_data_docs(context)
 