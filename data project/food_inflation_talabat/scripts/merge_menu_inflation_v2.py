import argparse
from pathlib import Path
import pandas as pd
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--menu", default="data/processed/talabat_menu_clean.csv")
    ap.add_argument("--inflation", default="data/processed/inflation_monthly.csv")
    ap.add_argument("--out_items", default="data/processed/menu_inflation_merged_v2.csv")
    ap.add_argument("--out_rest_month", default="data/processed/restaurant_month_prices_v2.csv")
    ap.add_argument("--force_month", default=None, help="YYYY-MM-01 (optional). If set, use this month for all rows.")
    args = ap.parse_args()

    menu = pd.read_csv(args.menu)
    infl = pd.read_csv(args.inflation)

    # --- Parse dates ---
    menu["scrape_date"] = pd.to_datetime(menu["scrape_date"], errors="coerce")
    infl["month"] = pd.to_datetime(infl["month"], errors="coerce")

    # --- Build menu month ---
    if args.force_month:
        forced = pd.to_datetime(args.force_month, errors="coerce")
        if pd.isna(forced):
            raise ValueError("--force_month must look like YYYY-MM-01")
        menu["month"] = forced
    else:
        menu["month"] = menu["scrape_date"].dt.to_period("M").dt.to_timestamp()

    # --- Sort for merge_asof ---
    menu = menu.sort_values("month")
    infl = infl.sort_values("month").dropna(subset=["month"])

    # --- Merge inflation using nearest previous month (backward) ---
    # Example: menu month = 2025-12-01, inflation available till 2025-11-01 -> it matches 2025-11-01
    merged = pd.merge_asof(
        menu,
        infl,
        on="month",
        direction="backward"
    )

    # --- Sanity: if still missing, inflation file may be empty or month parsing failed
    if merged["cpi"].isna().all():
        raise ValueError(
            "All CPI values are NaN after merge. "
            "Check inflation_monthly.csv month column parsing and that it contains valid months."
        )

    # --- Inflation-adjusted price ---
    merged["inflation_adjusted_price"] = merged["price"] * (100.0 / merged["cpi"])

    # --- Restaurant-month aggregation ---
    rest_month = (merged.groupby(["restaurant_name", "month"], as_index=False)
                        .agg(avg_price=("price", "mean"),
                             avg_real_price=("inflation_adjusted_price", "mean"),
                             avg_rating=("rating", "mean"),
                             cpi=("cpi", "first"),
                             inflation_mom=("inflation_mom", "first")))

    out_items = Path(args.out_items); out_items.parent.mkdir(parents=True, exist_ok=True)
    out_rest = Path(args.out_rest_month); out_rest.parent.mkdir(parents=True, exist_ok=True)

    merged.to_csv(out_items, index=False, encoding="utf-8-sig")
    rest_month.to_csv(out_rest, index=False, encoding="utf-8-sig")

    print("Saved item-level:", out_items, "rows:", len(merged))
    print("Saved restaurant-month:", out_rest, "rows:", len(rest_month))
    print("Menu months:", merged["month"].nunique())
    print("Inflation matched rows (cpi not null):", int(merged["cpi"].notna().sum()), "/", len(merged))

if __name__ == "__main__":
    main()
