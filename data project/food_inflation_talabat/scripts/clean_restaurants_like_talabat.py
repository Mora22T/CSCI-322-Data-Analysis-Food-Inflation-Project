import argparse
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
import re

def normalize_category_from_cuisines(cuisines: str) -> str:
    s = str(cuisines).lower()

    # You can edit these keywords anytime
    if any(k in s for k in ["healthy", "salad", "vegan", "vegetarian", "sushi", "seafood"]):
        return "healthy"
    if any(k in s for k in ["burger", "pizza", "fast food", "sandwich", "fried", "chicken", "grill", "bbq", "kebab"]):
        return "fast_food"
    if any(k in s for k in ["dessert", "bakery", "donut", "ice cream", "cafe", "coffee"]):
        return "desserts"
    if any(k in s for k in ["middle eastern", "arab", "egyptian", "lebanese", "turkish"]):
        return "middle_eastern"
    return "other"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", required=True)
    ap.add_argument("--encoding", default="cp1256")
    ap.add_argument("--scrape_date", default=None, help="YYYY-MM-DD. Default=today")
    ap.add_argument("--out", default="data/processed/restaurants_menu_clean.csv")
    ap.add_argument("--max_price", type=float, default=5000.0)
    ap.add_argument("--delivery_only", action="store_true", help="Keep only rows with Has Online delivery == Yes")
    args = ap.parse_args()

    infile = Path(args.infile)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(infile, encoding=args.encoding)

    # ---- Map columns to Talabat-like schema (proxy)
    # Required-ish fields:
    # restaurant_name, food_item (proxy), price (proxy), category, rating, scrape_date
    df_out = pd.DataFrame()
    df_out["restaurant_name"] = df.get("Restaurant Name")
    df_out["category"] = df.get("Cuisines")
    df_out["price"] = df.get("Average Cost for two")
    df_out["rating"] = df.get("Aggregate rating")

    # food_item is NOT available in this dataset -> proxy label
    df_out["food_item"] = "Average cost for two (proxy)"

    # scrape_date: user provided or today
    if args.scrape_date:
        scrape_date = pd.to_datetime(args.scrape_date, errors="raise")
    else:
        scrape_date = pd.to_datetime(datetime.now().strftime("%Y-%m-%d"))
    df_out["scrape_date"] = scrape_date.strftime("%Y-%m-%d")

    # Optional delivery filter
    if args.delivery_only and "Has Online delivery" in df.columns:
        mask = df["Has Online delivery"].astype(str).str.strip().str.lower().eq("yes")
        df_out = df_out.loc[mask].copy()

    # ---- Cleaning (same spirit as Talabat)
    # 1) Drop missing restaurant/price
    df_out["restaurant_name"] = df_out["restaurant_name"].astype(str).str.strip()
    df_out = df_out[df_out["restaurant_name"].ne("")].copy()

    # 2) Standardize price -> numeric
    df_out["price"] = pd.to_numeric(df_out["price"], errors="coerce")

    # 3) Rating -> numeric
    df_out["rating"] = pd.to_numeric(df_out["rating"], errors="coerce")

    # 4) Remove price <=0 or null
    df_out = df_out[df_out["price"].notna() & (df_out["price"] > 0)].copy()

    # 5) Remove outliers (insane prices)
    df_out = df_out[df_out["price"] < args.max_price].copy()

    # 6) Remove duplicates
    df_out = df_out.drop_duplicates(subset=["restaurant_name", "food_item", "price", "category", "rating"])

    # ---- Transformations
    # Month extracted
    df_out["month"] = pd.to_datetime(df_out["scrape_date"]).dt.to_period("M").dt.to_timestamp()

    # Category normalization + price_group
    df_out["category_norm"] = df_out["category"].apply(normalize_category_from_cuisines)
    df_out["price_group"] = np.where(df_out["category_norm"].eq("healthy"), "healthy", "fast_food")

    # Final column order
    cols = ["restaurant_name", "food_item", "price", "category", "rating", "scrape_date",
            "category_norm", "month", "price_group"]
    df_out = df_out[cols]

    df_out.to_csv(out, index=False, encoding="utf-8-sig")
    print("Saved:", out)
    print("Rows:", len(df_out))
    print("Columns:", df_out.columns.tolist())
    print(df_out.head(5).to_string(index=False))

if __name__ == "__main__":
    main()
