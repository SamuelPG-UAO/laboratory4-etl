# src/analysis.py
# Task i: Business Analysis — KPIs + Visualizations

import os
import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import sys
sys.stdout.reconfigure(encoding='utf-8')
matplotlib.rcParams["figure.dpi"] = 120

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH     = os.path.join(BASE_DIR, "data", "processed", "data_warehouse.db")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

# DQ Scores from Task f (hardcoded from validate_output results)
DQ_SCORE_INPUT  = 20.0
DQ_SCORE_OUTPUT = 100.0

# ── Helper ─────────────────────────────────────────────────────────────────────
def save_fig(name: str) -> None:
    path = os.path.join(REPORTS_DIR, f"{name}.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {path}")

# ── Connect ────────────────────────────────────────────────────────────────────
def connect(db_path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    print(f"[analysis] Connected to {db_path}")
    return conn

# ── BO-1a: Total revenue per country (bar chart) ───────────────────────────────
def kpi_revenue_by_country(conn: sqlite3.Connection) -> None:
    df = pd.read_sql("""
        SELECT l.country, ROUND(SUM(f.total_revenue), 2) AS total_revenue
        FROM fact_sales f
        JOIN dim_location l ON f.location_id = l.location_id
        GROUP BY l.country
        ORDER BY total_revenue DESC
    """, conn)

    print(f"\n[BO-1a] Total Revenue by Country:")
    print(df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(df["country"], df["total_revenue"],
                  color=["#2196F3", "#4CAF50", "#FF9800", "#E91E63"])
    ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=9)
    ax.set_title("Total Revenue by Country (BO-1)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Country")
    ax.set_ylabel("Total Revenue (USD)")
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    plt.tight_layout()
    save_fig("bo1a_revenue_by_country")

# ── BO-1b: Average transaction value — box plot by product ────────────────────
def kpi_boxplot_revenue_by_product(conn: sqlite3.Connection) -> None:
    df = pd.read_sql("""
        SELECT p.product_name AS product, f.total_revenue
        FROM fact_sales f
        JOIN dim_product p ON f.product_id = p.product_id
    """, conn)

    products = sorted(df["product"].unique())
    data     = [df[df["product"] == p]["total_revenue"].values for p in products]

    print(f"\n[BO-1b] Avg transaction value per product:")
    print(df.groupby("product")["total_revenue"].mean().round(2).to_string())

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot(data, labels=products, patch_artist=True,
               boxprops=dict(facecolor="#90CAF9"),
               medianprops=dict(color="red", linewidth=2))
    ax.set_title("Total Revenue Distribution by Product (BO-1)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Product")
    ax.set_ylabel("Total Revenue (USD)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    save_fig("bo1b_boxplot_revenue_by_product")

# ── BO-2a: Monthly revenue trend (line chart) ─────────────────────────────────
def kpi_monthly_revenue(conn: sqlite3.Connection) -> None:
    df = pd.read_sql("""
        SELECT d.month, d.month_name,
               ROUND(SUM(f.total_revenue), 2) AS revenue
        FROM fact_sales f
        JOIN dim_date d ON f.date_id = d.date_id
        GROUP BY d.month, d.month_name
        ORDER BY d.month
    """, conn)

    print(f"\n[BO-2a] Monthly Revenue Trend:")
    print(df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(df["month"], df["revenue"], marker="o", color="#1565C0", linewidth=2)
    ax.fill_between(df["month"], df["revenue"], alpha=0.1, color="#1565C0")
    ax.set_xticks(df["month"])
    ax.set_xticklabels(df["month_name"], rotation=30, ha="right")
    ax.set_title("Monthly Revenue Trend — Jan to Dec 2023 (BO-2)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue (USD)")
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    save_fig("bo2a_monthly_revenue_trend")

# ── BO-2b: Transaction count by day of week (bar chart) ───────────────────────
def kpi_transactions_by_dow(conn: sqlite3.Connection) -> None:
    df = pd.read_sql("""
        SELECT d.day_of_week, COUNT(*) AS transactions
        FROM fact_sales f
        JOIN dim_date d ON f.date_id = d.date_id
        GROUP BY d.day_of_week
    """, conn)

    order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    df["day_of_week"] = pd.Categorical(df["day_of_week"], categories=order, ordered=True)
    df = df.sort_values("day_of_week")

    print(f"\n[BO-2b] Transactions by Day of Week:")
    print(df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(df["day_of_week"], df["transactions"], color="#42A5F5")
    ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_title("Transaction Count by Day of Week (BO-2)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Number of Transactions")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    save_fig("bo2b_transactions_by_dow")

# ── BO-3a: Top 3 products by revenue (horizontal bar) ────────────────────────
def kpi_top_products(conn: sqlite3.Connection) -> None:
    df = pd.read_sql("""
        SELECT p.product_name AS product,
               ROUND(SUM(f.total_revenue), 2) AS revenue
        FROM fact_sales f
        JOIN dim_product p ON f.product_id = p.product_id
        GROUP BY p.product_name
        ORDER BY revenue DESC
        LIMIT 3
    """, conn)

    print(f"\n[BO-3a] Top 3 Products by Revenue:")
    print(df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#1B5E20", "#388E3C", "#66BB6A"]
    bars = ax.barh(df["product"], df["revenue"], color=colors)
    ax.bar_label(bars, fmt="$%.0f", padding=3, fontsize=9)
    ax.set_title("Top 3 Products by Total Revenue (BO-3)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Total Revenue (USD)")
    ax.invert_yaxis()
    plt.tight_layout()
    save_fig("bo3a_top3_products")

# ── BO-3b: Revenue share by country (pie chart) ───────────────────────────────
def kpi_revenue_share_by_country(conn: sqlite3.Connection) -> None:
    df = pd.read_sql("""
        SELECT l.country, ROUND(SUM(f.total_revenue), 2) AS revenue
        FROM fact_sales f
        JOIN dim_location l ON f.location_id = l.location_id
        GROUP BY l.country
        ORDER BY revenue DESC
    """, conn)

    print(f"\n[BO-3b] Revenue Share by Country:")
    print(df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.pie(df["revenue"], labels=df["country"], autopct="%1.1f%%",
           colors=["#42A5F5","#66BB6A","#FFA726","#EF5350"],
           startangle=140, pctdistance=0.82)
    ax.set_title("Revenue Share by Country (BO-3)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_fig("bo3b_revenue_share_by_country")

# ── BO-4: DQ Score before vs after (side-by-side bar) ────────────────────────
def kpi_dq_score_comparison() -> None:
    labels = ["Input (Raw)", "Output (Clean)"]
    scores = [DQ_SCORE_INPUT, DQ_SCORE_OUTPUT]
    colors = ["#EF5350", "#66BB6A"]

    print(f"\n[BO-4] DQ Score Comparison:")
    print(f"  Input  : {DQ_SCORE_INPUT}%")
    print(f"  Output : {DQ_SCORE_OUTPUT}%")

    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(labels, scores, color=colors, width=0.4)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.set_title("Data Quality Score: Before vs After Cleaning (BO-4)",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("DQ Score (%)")
    ax.axhline(100, color="gray", linestyle="--", linewidth=0.8)
    plt.tight_layout()
    save_fig("bo4_dq_score_comparison")

# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    conn = connect()

    kpi_revenue_by_country(conn)
    kpi_boxplot_revenue_by_product(conn)
    kpi_monthly_revenue(conn)
    kpi_transactions_by_dow(conn)
    kpi_top_products(conn)
    kpi_revenue_share_by_country(conn)
    kpi_dq_score_comparison()

    conn.close()
    print("\n[analysis] All KPIs computed and charts saved to reports/")