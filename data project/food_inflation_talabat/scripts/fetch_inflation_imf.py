import argparse
import requests
import pandas as pd

def parse_series_to_df(series_obj) -> pd.DataFrame:
    """
    IMF SDMX_JSON CompactData returns:
    CompactData -> DataSet -> Series -> Obs
    Obs contains @TIME_PERIOD and @OBS_VALUE
    """
    obs = series_obj.get("Obs", [])
    if isinstance(obs, dict):
        obs = [obs]
    df = pd.DataFrame(obs)

    # Normalize column names (they come with @ prefix)
    df = df.rename(columns={"@TIME_PERIOD": "month", "@OBS_VALUE": "cpi"})
    if df.empty or "month" not in df.columns or "cpi" not in df.columns:
        raise ValueError("Unexpected IMF response format (missing month/cpi).")

    df["month"] = pd.to_datetime(df["month"], errors="coerce")
    df["cpi"] = pd.to_numeric(df["cpi"], errors="coerce")

    df = df.dropna(subset=["month", "cpi"]).sort_values("month")
    # force month start (YYYY-MM-01) to match your merge logic
    df["month"] = df["month"].dt.to_period("M").dt.to_timestamp()

    # inflation from CPI
    df["inflation_mom"] = df["cpi"].pct_change() * 100.0
    df["inflation_yoy"] = df["cpi"].pct_change(12) * 100.0

    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01", help="YYYY-MM")
    ap.add_argument("--end", default="2025-12", help="YYYY-MM")
    ap.add_argument("--country", default="EG", help="IMF country code (EG for Egypt)")
    ap.add_argument("--indicator", default="PCPI_IX", help="IMF CPI indicator code")
    ap.add_argument("--out", default="data/processed/inflation_monthly.csv")
    args = ap.parse_args()

    url = (
        f"http://dataservices.imf.org/REST/SDMX_JSON.svc/CompactData/CPI/"
        f"M.{args.country}.{args.indicator}"
        f"?startPeriod={args.start}&endPeriod={args.end}"
    )

    r = requests.get(url, timeout=60)
    r.raise_for_status()
    j = r.json()

    series = j.get("CompactData", {}).get("DataSet", {}).get("Series", None)
    if series is None:
        raise ValueError("No Series found in IMF response. Try changing indicator/country/date range.")

    # Series can be dict or list (if multiple)
    if isinstance(series, list):
        # take first series by default
        series = series[0]

    df = parse_series_to_df(series)
    df.to_csv(args.out, index=False)

    print("Saved:", args.out)
    print("Rows:", len(df))
    print(df.tail(5).to_string(index=False))

if __name__ == "__main__":
    main()
