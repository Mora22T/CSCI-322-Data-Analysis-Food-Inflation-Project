from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

INFILE = Path("data/processed/menu_inflation_merged.csv")
OUTDIR = Path("outputs/figures")

def ensure_dirs():
    OUTDIR.mkdir(parents=True, exist_ok=True)

def load_data():
    df = pd.read_csv(INFILE)

    # Parse dates
    df["month"] = pd.to_datetime(df["month"], errors="coerce")
    if "scrape_date" in df.columns:
        df["scrape_date"] = pd.to_datetime(df["scrape_date"], errors="coerce")

    # Numeric conversions
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    if "rating" in df.columns:
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    if "inflation_mom" in df.columns:
        df["inflation_mom"] = pd.to_numeric(df["inflation_mom"], errors="coerce")
    if "cpi" in df.columns:
        df["cpi"] = pd.to_numeric(df["cpi"], errors="coerce")
    if "inflation_adjusted_price" in df.columns:
        df["inflation_adjusted_price"] = pd.to_numeric(df["inflation_adjusted_price"], errors="coerce")

    # Basic drop
    df = df.dropna(subset=["month", "price", "restaurant_name", "food_item"])
    return df

def fig1_avg_price_vs_inflation(df: pd.DataFrame):
    # Monthly aggregation
    monthly = (
        df.groupby("month", as_index=False)
          .agg(avg_price=("price", "mean"),
               inflation_mom=("inflation_mom", "first"),
               cpi=("cpi", "first"))
          .sort_values("month")
    )

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(monthly["month"], monthly["avg_price"], marker="o")
    ax1.set_title("Figure 1: Average Delivery Price vs National Inflation (Monthly)")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Average Delivery Price (EGP)")
    ax1.grid(True, alpha=0.3)

    # secondary axis for inflation (m/m)
    ax2 = ax1.twinx()
    ax2.plot(monthly["month"], monthly["inflation_mom"], marker="o")
    ax2.set_ylabel("Inflation (Headline m/m, %)")

    fig.tight_layout()
    fig.savefig(OUTDIR / "figure1_avg_price_vs_inflation.png", dpi=200)
    plt.close(fig)

def fig2_healthy_vs_fastfood_boxplot(df: pd.DataFrame):
    # Use price_group if available
    if "price_group" not in df.columns:
        print("WARNING: price_group not found. Skipping Figure 2.")
        return

    tmp = df[df["price_group"].isin(["healthy", "fast_food"])].copy()
    if tmp.empty:
        print("WARNING: No healthy/fast_food rows. Skipping Figure 2.")
        return

    groups = [tmp.loc[tmp["price_group"] == "healthy", "price"].dropna(),
              tmp.loc[tmp["price_group"] == "fast_food", "price"].dropna()]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(groups, labels=["healthy", "fast_food"], showfliers=False)
    ax.set_title("Figure 2: Healthy vs Fast-Food — Price Comparison (Boxplot)")
    ax.set_xlabel("Price Group")
    ax.set_ylabel("Price (EGP)")
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTDIR / "figure2_healthy_vs_fastfood_boxplot.png", dpi=200)
    plt.close(fig)

def fig3_price_distribution_by_category(df: pd.DataFrame, top_k: int = 6):
    # If category_norm exists, use it. Else fall back to category.
    cat_col = "category_norm" if "category_norm" in df.columns else ("category" if "category" in df.columns else None)
    if cat_col is None:
        print("WARNING: category column not found. Skipping Figure 3.")
        return

    top_cats = df[cat_col].fillna("unknown").value_counts().head(top_k).index.tolist()
    fig, ax = plt.subplots(figsize=(10, 5))

    for c in top_cats:
        vals = df.loc[df[cat_col] == c, "price"].dropna()
        if len(vals) < 10:
            continue
        ax.hist(vals, bins=30, density=True, alpha=0.35, label=str(c)[:25])

    ax.set_title("Figure 3: Price Distribution by Category (Histogram)")
    ax.set_xlabel("Price (EGP)")
    ax.set_ylabel("Density")
    ax.grid(True, alpha=0.3)
    ax.legend(title=f"Top {top_k} categories", fontsize=8)

    fig.tight_layout()
    fig.savefig(OUTDIR / "figure3_price_distribution_by_category.png", dpi=200)
    plt.close(fig)

def fig4_price_change_high_vs_low_rated(df: pd.DataFrame):
    if "rating" not in df.columns:
        print("WARNING: rating column not found. Skipping Figure 4.")
        return

    rest_month = (
        df.groupby(["restaurant_name", "month"], as_index=False)
          .agg(avg_price=("price", "mean"),
               rating=("rating", "mean"))
          .dropna(subset=["avg_price", "rating"])
          .sort_values(["restaurant_name", "month"])
    )

    # Need at least 2 months to show "change over time"
    if rest_month["month"].nunique() < 2:
        print("NOTE: Only 1 month found in menu data. Figure 4 will still be saved, but it won't show real change over time.")

    # Define high vs low by median restaurant rating
    med = rest_month["rating"].median()
    rest_month["rating_group"] = np.where(rest_month["rating"] >= med, "High Rated", "Low Rated")

    series = (
        rest_month.groupby(["month", "rating_group"], as_index=False)
                 .agg(group_avg_price=("avg_price", "mean"))
                 .sort_values("month")
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    for grp in ["High Rated", "Low Rated"]:
        g = series[series["rating_group"] == grp]
        ax.plot(g["month"], g["group_avg_price"], marker="o", label=grp)

    ax.set_title("Figure 4: Price Over Time for High vs Low Rated Restaurants")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average Price (EGP)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(OUTDIR / "figure4_price_over_time_high_vs_low_rated.png", dpi=200)
    plt.close(fig)

def main():
    ensure_dirs()
    df = load_data()

    fig1_avg_price_vs_inflation(df)
    fig2_healthy_vs_fastfood_boxplot(df)
    fig3_price_distribution_by_category(df)
    fig4_price_change_high_vs_low_rated(df)

    print("Saved figures to:", OUTDIR.resolve())

if __name__ == "__main__":
    main()
