import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def save_placeholder(outpath: Path, title: str, msg: str):
    fig, ax = plt.subplots()
    ax.set_title(title)
    ax.axis("off")
    ax.text(0.5, 0.5, msg, ha="center", va="center", wrap=True)
    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", default="data/processed/menu_inflation_merged_v2.csv")
    ap.add_argument("--outdir", default="outputs/rq_figures_v2")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    merged_path = Path(args.merged)
    if not merged_path.exists():
        raise FileNotFoundError(f"Missing merged file: {merged_path}. Run merge_menu_inflation_v2.py first.")

    df = pd.read_csv(merged_path)

    # Parse month
    if "month" in df.columns:
        df["month"] = pd.to_datetime(df["month"], errors="coerce")

    # -------------------------
    # RQ1: Snapshot vs CPI
    # -------------------------
    rq1_out = outdir / "RQ1_AvgPrice_vs_CPI_v2.png"
    rq1_need = ["month", "price", "cpi"]
    if all(c in df.columns for c in rq1_need) and df.dropna(subset=rq1_need).shape[0] > 0:
        # Build month summary
        agg_dict = {"avg_price": ("price", "mean"),
                    "cpi": ("cpi", "first")}
        if "inflation_adjusted_price" in df.columns:
            agg_dict["avg_real_price"] = ("inflation_adjusted_price", "mean")
        else:
            agg_dict["avg_real_price"] = ("price", "mean")

        if "inflation_mom" in df.columns:
            agg_dict["inflation_mom"] = ("inflation_mom", "first")

        monthly = (df.dropna(subset=rq1_need)
                     .groupby("month", as_index=False)
                     .agg(**{k: v for k, v in agg_dict.items()}))

        # If only 1 month => snapshot bar chart
        if len(monthly) == 1:
            m = monthly.iloc[0]
            fig, ax = plt.subplots()
            ax.bar(["Avg Nominal Price", "Avg CPI-Adjusted Price"],
                   [m["avg_price"], m["avg_real_price"]])
            ax.set_title(f"RQ1: Avg Prices vs CPI (Snapshot) — {pd.to_datetime(m['month']).date()}")
            ax.set_ylabel("Price (EGP)")

            txt = f"CPI: {m['cpi']:.3f}"
            if "inflation_mom" in monthly.columns and pd.notna(m.get("inflation_mom", np.nan)):
                txt += f"\nInflation m/m: {m['inflation_mom']}%"
            ax.text(0.02, 0.95, txt, transform=ax.transAxes, va="top")

            fig.savefig(rq1_out, dpi=200, bbox_inches="tight")
            plt.close(fig)
        else:
            # Multi-month => lines + CPI on right axis
            fig, ax1 = plt.subplots()
            ax1.plot(monthly["month"], monthly["avg_price"], marker="o", label="Avg nominal price")
            ax1.plot(monthly["month"], monthly["avg_real_price"], marker="o", label="Avg CPI-adjusted price")
            ax1.set_title("RQ1: Avg Prices vs CPI (Monthly)")
            ax1.set_xlabel("Month")
            ax1.set_ylabel("Price (EGP)")
            ax1.legend(loc="upper left")

            ax2 = ax1.twinx()
            ax2.plot(monthly["month"], monthly["cpi"], marker="s")
            ax2.set_ylabel("CPI (index)")
            fig.autofmt_xdate()

            fig.savefig(rq1_out, dpi=200, bbox_inches="tight")
            plt.close(fig)
    else:
        save_placeholder(
            rq1_out,
            "RQ1: Avg Prices vs CPI",
            "Not enough usable data for RQ1.\nNeed non-NaN columns: month, price, cpi.\nMake sure you merged CPI correctly into menu_inflation_merged_v2.csv."
        )

    # -------------------------
    # RQ2: Healthy vs Fast Food
    # -------------------------
    rq2_out = outdir / "RQ2_Healthy_vs_FastFood_Boxplot_v2.png"
    if all(c in df.columns for c in ["price_group", "price"]) and df.dropna(subset=["price_group", "price"]).shape[0] > 0:
        df2 = df.dropna(subset=["price_group", "price"]).copy()
        healthy = df2.loc[df2["price_group"] == "healthy", "price"].astype(float).values
        fast    = df2.loc[df2["price_group"] == "fast_food", "price"].astype(float).values

        if len(healthy) >= 2 and len(fast) >= 2:
            fig, ax = plt.subplots()
            ax.boxplot([healthy, fast], tick_labels=["healthy", "fast_food"], showfliers=False)
            ax.set_title("RQ2: Healthy vs Fast-Food Price Comparison")
            ax.set_ylabel("Price (EGP)")
            fig.savefig(rq2_out, dpi=200, bbox_inches="tight")
            plt.close(fig)
        else:
            save_placeholder(
                rq2_out,
                "RQ2: Healthy vs Fast-Food",
                "Not enough rows in one of the groups to plot.\nNeed at least 2 rows in each group."
            )
    else:
        save_placeholder(
            rq2_out,
            "RQ2: Healthy vs Fast-Food",
            "Missing usable columns: price_group and price.\nOr all rows are NaN."
        )

    # -------------------------
    # RQ3: Rating vs Real Price
    # -------------------------
    rq3_out = outdir / "RQ3_Rating_vs_RealPrice_v2.png"
    rq3_need = ["rating", "inflation_adjusted_price"]
    if all(c in df.columns for c in rq3_need) and df.dropna(subset=rq3_need).shape[0] >= 10:
        df3 = df.dropna(subset=rq3_need).copy()
        x = df3["rating"].astype(float).values
        y = df3["inflation_adjusted_price"].astype(float).values

        fig, ax = plt.subplots()
        ax.scatter(x, y, s=15)

        # simple regression line
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.linspace(np.min(x), np.max(x), 100)
        ax.plot(xs, slope * xs + intercept)

        ax.set_title("RQ3: Rating vs CPI-Adjusted Price (Real Price)")
        ax.set_xlabel("Restaurant rating")
        ax.set_ylabel("Inflation-adjusted price (EGP, CPI base=100)")
        fig.savefig(rq3_out, dpi=200, bbox_inches="tight")
        plt.close(fig)
    else:
        missing = []
        for c in rq3_need:
            if c not in df.columns:
                missing.append(c)
        msg = "Not enough usable data for RQ3.\n"
        if missing:
            msg += f"Missing columns: {missing}\n"
        msg += "Need at least ~10 rows where rating and inflation_adjusted_price are NOT NaN.\nIf ratings are empty, you must scrape/merge ratings into the dataset."
        save_placeholder(rq3_out, "RQ3: Rating vs CPI-Adjusted Price", msg)

    # Final print
    print("Saved RQ figures to:", outdir.resolve())
    print(" -", rq1_out.name)
    print(" -", rq2_out.name)
    print(" -", rq3_out.name)

if __name__ == "__main__":
    main()
