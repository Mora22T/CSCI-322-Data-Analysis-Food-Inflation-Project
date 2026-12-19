import argparse
from pathlib import Path
import pandas as pd
import numpy as np

def find_header_row(df0: pd.DataFrame, max_scan: int = 60) -> int:
    """
    Finds the row that contains the table headers.
    We expect something like: Date | Headline (m/m) | Core (m/m) | ...
    """
    scan_n = min(max_scan, len(df0))
    for i in range(scan_n):
        row = df0.iloc[i].astype(str).str.strip()
        joined = " | ".join(row.tolist()).lower()
        if "date" in joined and "headline" in joined and "(m/m)" in joined:
            return i
    # fallback: any row that has 'date' and 'headline'
    for i in range(scan_n):
        row = df0.iloc[i].astype(str).str.strip()
        joined = " | ".join(row.tolist()).lower()
        if "date" in joined and "headline" in joined:
            return i
    raise ValueError("Could not find the header row that contains 'Date' and 'Headline'.")

def parse_percent_series(s: pd.Series) -> pd.Series:
    # Converts strings like "0.300%" to float (0.3)
    return (
        s.astype(str)
         .str.replace("%", "", regex=False)
         .str.replace(",", "", regex=False)
         .str.strip()
         .replace({"nan": np.nan, "None": np.nan, "": np.nan})
         .pipe(pd.to_numeric, errors="coerce")
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", required=True)
    ap.add_argument("--outfile", default="data/processed/inflation_monthly.csv")
    args = ap.parse_args()

    infile = Path(args.infile)
    if not infile.exists():
        raise FileNotFoundError(infile)

    # Read raw sheet without headers so we can detect where the header row is
    xls = pd.ExcelFile(infile, engine="openpyxl")
    sheet = xls.sheet_names[0]
    df0 = pd.read_excel(infile, sheet_name=sheet, header=None, engine="openpyxl")

    header_row = find_header_row(df0)
    df = pd.read_excel(infile, sheet_name=sheet, header=header_row, engine="openpyxl")
    df = df.dropna(how="all").copy()

    # Drop fully unnamed columns
    df = df.loc[:, ~df.columns.astype(str).str.lower().str.startswith("unnamed")]

    # Normalize column names
    df.columns = [str(c).strip() for c in df.columns]

    # Identify key columns (based on your preview)
    date_col = "Date"
    headline_col = None
    for c in df.columns:
        if "headline" in c.lower() and "(m/m)" in c.lower():
            headline_col = c
            break
    if date_col not in df.columns or headline_col is None:
        raise ValueError(f"Could not find required columns. Columns found: {df.columns.tolist()}")

    out = pd.DataFrame()

    # Parse "Nov 2025" → timestamp (first day of month)
    out["month"] = pd.to_datetime(df[date_col], errors="coerce")

    # Keep headline monthly inflation (m/m) as percent numbers (e.g., 0.3, 1.8, -0.5)
    out["inflation_mom"] = parse_percent_series(df[headline_col])

    # Remove non-data rows (footnotes etc.)
    out = out.dropna(subset=["month", "inflation_mom"]).copy()

    # Sort ascending by month
    out = out.sort_values("month").drop_duplicates(subset=["month"])

    # Build a CPI-like index from monthly inflation:
    # start at 100, then index_t = index_{t-1} * (1 + mom/100)
    out["cpi"] = 100 * (1 + out["inflation_mom"] / 100.0).cumprod()

    Path(args.outfile).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.outfile, index=False)

    print("Saved:", args.outfile)
    print("Rows:", len(out))
    print("Columns:", out.columns.tolist())
    print(out.tail(8).to_string(index=False))

if __name__ == "__main__":
    main()
