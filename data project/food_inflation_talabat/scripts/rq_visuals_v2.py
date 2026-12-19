import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", default="data/processed/menu_inflation_merged_v2.csv")
    ap.add_argument("--outdir", default="outputs/rq_figures_v2")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.merged)
    df["month"] = pd.to_datetime(df["month"], errors="coerce")

    # ---------- RQ1 ----------
    # "In the scrape month, how do avg delivery food prices compare with CPI/inflation level?"
    monthly = (df.dropna(subset=["month", "price", "cpi"])
                 .groupby("month", as_index=False)
                 .agg(avg_price=("price", "mean"),
                      avg_real_price=("inflation_adjusted_price", "mean"),
                      cpi=("cpi", "first"),
                      inflation_mom=("inflation_mom", "first")))

    if len(monthly) == 0:
        print("No usable rows for RQ1 (missing month/price/cpi).")
    elif len(monthly) == 1:
        m = monthly.iloc[0]
        fig, ax = plt.subplots()
        ax.bar(["Avg Nominal Price", "Avg CPI-Adjusted Price"], [m["avg_price"], m["avg_real_price"]])
        ax.set_title(f"RQ1: Avg Prices vs CPI (Snapshot) — {pd.to_datetime(m['month']).date()}")
        ax.set_ylabel("Price (EGP)")
        ax.text(0.02, 0.95,
                f"CPI: {m['cpi']:.3f}\nInflation m/m: {m['inflation_mom']:.3f}%",
                transform=ax.transAxes, va="top")
        fig.savefig(outdir / "RQ1_Snapshot_AvgPrice_vs_CPI_v2.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    else:
        # Multi-month: show trends
        fig, ax1 = plt.subplots()
        ax1.plot(monthly["month"], monthly["avg_price"], marker="o", label="Avg nominal price")
        ax1.plot(monthly["month"], monthly["avg_real_price"], marker="o", label="Avg CPI-adjusted price")
        ax1.set_title("RQ1: Average Prices vs CPI (Monthly)")
        ax1.set_xlabel("Month")
        ax1.set_ylabel("Price (EGP)")
        ax1.legend(loc="upper left")

        ax2 = ax1.twinx()
        ax2.plot(monthly["month"], monthly["cpi"], marker="s", label="CPI")
        ax2.set_ylabel("CPI (index)")

        fig.autofmt_xdate()
        fig.savefig(outdir / "RQ1_Monthly_AvgPrice_vs_CPI_v2.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # ---------- RQ2 ----------
    # "Are healthier menu options more expensive than fast-food?"
    df2 = df.dropna(subset=["price_group", "price"]).copy()
    healthy = df2.loc[df2["price_group"] == "healthy", "price"].astype(float).values
    fast = df2.loc[df2["price_group"] == "fast_food", "price"].astype(float).values

    if len(healthy) and len(fast):
        fig, ax = plt.subplots()
        ax.boxplot([healthy, fast], tick_labels=["healthy", "fast_food"], showfliers=False)
        ax.set_title("RQ2: Healthy vs Fast-Food Price Comparison")
        ax.set_ylabel("Price (EGP)")
        fig.savefig(outdir / "RQ2_Healthy_vs_FastFood_Boxplot_v2.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    else:
        print("Not enough rows for RQ2 boxplot.")

    # ---------- RQ3 ----------
    # "After adjusting for CPI, do higher-rated restaurants have higher/lower inflation-adjusted prices?"
    df3 = df.dropna(subset=["rating", "inflation_adjusted_price"]).copy()
    x = df3["rating"].astype(float).values
    y = df3["inflation_adjusted_price"].astype(float).values

    if len(x) >= 10:
        # scatter
        fig, ax = plt.subplots()
        ax.scatter(x, y, s=15)

        # regression line (simple)
        b1, b0 = np.polyfit(x, y, 1)  # slope, intercept
        xs = np.linspace(np.min(x), np.max(x), 100)
        ys = b1 * xs + b0
        ax.plot(xs, ys)

        ax.set_title("RQ3: Rating vs CPI-Adjusted Price (Real Price)")
        ax.set_xlabel("Restaurant rating")
        ax.set_ylabel("Inflation-adjusted price (EGP, base=100 CPI)")
        fig.savefig(outdir / "RQ3_Rating_vs_RealPrice_Scatter_v2.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    else:
        print("Not enough rows for RQ3 scatter/regression (need ~10+ with rating).")

    print("Saved RQ figures to:", outdir.resolve())

if __name__ == "__main__":
    main()
