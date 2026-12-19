import pandas as pd

path = r"data\raw\talabat_menu.csv"
df = pd.read_csv(path)

required = ["restaurant_name","food_item","price","category","rating","scrape_date"]
missing = [c for c in required if c not in df.columns]

print("Rows:", len(df))
print("Missing columns:", missing)

df["price"] = pd.to_numeric(df["price"], errors="coerce")
print("Bad price (non-numeric):", df["price"].isna().sum())
print("Price <= 0:", (df["price"] <= 0).sum())
print("Outliers (>=5000):", (df["price"] >= 5000).sum())

df["scrape_dt"] = pd.to_datetime(df["scrape_date"], errors="coerce")
print("Bad scrape_date:", df["scrape_dt"].isna().sum())
print("Unique scrape days:", df["scrape_dt"].dt.date.nunique(dropna=True))

dups = df.duplicated(subset=["restaurant_name","food_item","price","scrape_date"]).sum()
print("Duplicates:", dups)

print("\nTop categories:")
print(df["category"].fillna("").astype(str).str.strip().value_counts().head(10).to_string())
