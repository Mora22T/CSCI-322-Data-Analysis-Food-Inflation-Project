import argparse
from pathlib import Path
import pandas as pd
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--menu", default="data/processed/talabat_menu_clean.csv")
    ap.add_argument("--inflation", default="data/processed/inflation_monthly.csv")
    ap.add_argument("--out_item", default="data/processed/menu_inflation_merged.csv")
    ap.add_argument("--out_rest", default="data/processed/restaurant_month_prices.csv")
    args = ap.parse_args()

    menu = pd.read_csv(args.menu)
    infl = pd.read_csv(args.inflation)

    # Parse dates
    menu["scrape_date"] = pd.to_datetime(menu["scrape_date"], errors="coerce")
    menu["month"] = menu["scrape_date"].dt.to_period("M").dt.to_timestamp()

    infl["month"] = pd.to_datetime(infl["month"], errors="coerce")
    infl = infl.dropna(subset=["month"]).drop_duplicates(subset=["month"]).sort_values("month")

    # Sort for merge_asof
    menu = menu.sort_values("month")

    # ASOF merge: match each menu month to the latest inflation month <= it
    merged = pd.merge_asof(
        menu,
        infl,
        on="month",
        direction="backward",
        tolerance=pd.Timedelta("62D")  # allow up to ~2 months gap
    )

    # Inflation-adjusted price (real price)
    if "cpi" in merged.columns and merged["cpi"].notna().any():
        base_month = merged["month"].min()
        base_cpi_series = merged.loc[merged["month"] == base_month, "cpi"].dropna()
        base_cpi = float(base_cpi_series.iloc[0]) if len(base_cpi_series) else np.nan

        merged["inflation_adjusted_price"] = np.where(
            merged["cpi"].notna() & (merged["cpi"] > 0) & np.isfinite(base_cpi) & (base_cpi > 0),
            merged["price"] * (base_cpi / merged["cpi"]),
            np.nan
        )
    else:
        merged["inflation_adjusted_price"] = np.nan

    # Restaurant-month aggregation
    rest_month = (
        merged.groupby(["restaurant_name", "month"], as_index=False)
        .agg(
            avg_price=("price", "mean"),
            avg_real_price=("inflation_adjusted_price", "mean"),
            rating=("rating", "mean")
        )
        .sort_values(["restaurant_name", "month"])
    )

    # Price change % per restaurant (needs multiple months to be meaningful)
    rest_month["price_change_pct"] = rest_month.groupby("restaurant_name")["avg_price"].pct_change() * 100.0

    merged = merged.merge(
        rest_month[["restaurant_name", "month", "price_change_pct"]],
        on=["restaurant_name", "month"],
        how="left"
    ).rename(columns={"price_change_pct": "price_change_pct_per_restaurant"})

    Path(args.out_item).parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out_item, index=False)
    rest_month.to_csv(args.out_rest, index=False)

    print("Saved item-level:", args.out_item, "rows:", len(merged))
    print("Saved restaurant-month:", args.out_rest, "rows:", len(rest_month))
    print("Menu months:", merged["month"].nunique())
    print("Inflation matched rows (cpi not null):", merged["cpi"].notna().sum(), "/", len(merged))

if __name__ == "__main__":
    main()
