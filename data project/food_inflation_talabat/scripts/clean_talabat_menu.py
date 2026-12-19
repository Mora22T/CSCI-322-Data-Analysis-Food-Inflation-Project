import re
import pandas as pd

IN_PATH = r"data\raw\talabat_menu_big.csv"   # change to talabat_menu.csv if you didn’t rescrape
OUT_PATH = r"data\processed\talabat_menu_clean.csv"

OUTLIER_MAX = 5000  # rubric example

def strip_emojis_and_symbols(s: str) -> str:
    # Remove common emoji ranges + extra symbols
    s = re.sub(r"[\U00010000-\U0010ffff]", "", s)  # emojis/surrogates
    s = re.sub(r"[^\w\s\u0600-\u06FF&-]", "", s)   # keep Arabic letters too
    return s

def normalize_cat(cat: str) -> str:
    if pd.isna(cat):
        return ""
    s = str(cat).strip()
    s = strip_emojis_and_symbols(s)
    s = re.sub(r"\s+", " ", s).strip().lower()

    # Arabic → English normalization (extend as you see new categories)
    arabic_map = {
        "مشروبات ساخنه": "hot drinks",
        "مشروبات": "beverages",
    }
    if s in arabic_map:
        s = arabic_map[s]

    # common English categories normalization
    english_map = {
        "grills": "grill",
        "sandwiches": "sandwiches",
        "beverages": "beverages",
        "offers": "offers",
        "side items": "sides",
        "picks for you": "featured",
        "palestinian food": "middle eastern",
    }
    return english_map.get(s, s)

def price_group(row) -> str:
    """
    Required: price_group = healthy vs fast food
    Rule (document in report):
      - If category OR item name contains healthy keywords → healthy
      - Else → fast_food
    """
    cat = (row.get("category_norm") or "").lower()
    item = (row.get("food_item") or "")
    item = str(item).lower()

    healthy_keywords = [
        "healthy", "diet", "fit", "salad", "salads", "low", "light",
        "protein", "grilled", "bowl", "poke", "oats", "yogurt",
        "vegan", "vegetarian"
    ]

    if any(k in cat for k in healthy_keywords) or any(k in item for k in healthy_keywords):
        return "healthy"
    return "fast_food"

def main():
    df = pd.read_csv(IN_PATH)

    # Basic schema check
    required = ["restaurant_name", "food_item", "price", "category", "rating", "scrape_date"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing required columns: {missing}")

    print("Raw rows:", len(df))

    # Types
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["scrape_date"] = pd.to_datetime(df["scrape_date"], errors="coerce")

    # Remove invalid price/date rows (rubric)
    df = df.dropna(subset=["restaurant_name", "food_item", "price", "scrape_date"])
    df = df[df["price"] > 0]

    # Remove outliers (rubric example: insane prices like 5000 EGP)
    before_out = len(df)
    df = df[df["price"] < OUTLIER_MAX]
    print("Removed outliers:", before_out - len(df))

    # Remove duplicates (same restaurant+item+price+scrape_date)
    before_dup = len(df)
    df = df.drop_duplicates(subset=["restaurant_name", "food_item", "price", "scrape_date"])
    print("Removed duplicates:", before_dup - len(df))

    # Normalize categories
    df["category_norm"] = df["category"].apply(normalize_cat)

    # Required: month extracted from scraping date
    df["month"] = df["scrape_date"].dt.to_period("M").astype(str)  # "YYYY-MM"

    # Required: price_group healthy vs fast food
    df["price_group"] = df.apply(price_group, axis=1)

    # Save
    df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    print("Clean rows:", len(df))
    print("Saved:", OUT_PATH)

    # Quick quality summary
    print("\nTop normalized categories:")
    print(df["category_norm"].value_counts().head(10).to_string())

    print("\nprice_group counts:")
    print(df["price_group"].value_counts().to_string())

if __name__ == "__main__":
    main()
