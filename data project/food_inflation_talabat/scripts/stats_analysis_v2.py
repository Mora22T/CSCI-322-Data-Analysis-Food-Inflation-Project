import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

def cohens_d(a, b):
    a = np.array(a, dtype=float); b = np.array(b, dtype=float)
    a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    pooled = np.sqrt(((a.std(ddof=1)**2) + (b.std(ddof=1)**2)) / 2)
    return (a.mean() - b.mean()) / pooled if pooled != 0 else np.nan

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", default="data/processed/menu_inflation_merged_v2.csv")
    ap.add_argument("--outdir", default="outputs/results_v2")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.merged)
    df["month"] = pd.to_datetime(df["month"], errors="coerce")

    results = {}

    # Q1 (reworded snapshot)
    months = df["month"].dropna().unique()
    results["q1_months_in_menu"] = int(len(months))
    if len(months) >= 1:
        m0 = pd.to_datetime(months[0])
        sub = df[df["month"] == m0].copy()
        results["q1_scrape_month"] = str(m0.date())
        results["q1_avg_price"] = float(sub["price"].mean())
        results["q1_avg_real_price"] = float(sub["inflation_adjusted_price"].mean())
        results["q1_cpi"] = float(sub["cpi"].dropna().iloc[0]) if sub["cpi"].notna().any() else np.nan
        results["q1_inflation_mom"] = float(sub["inflation_mom"].dropna().iloc[0]) if sub["inflation_mom"].notna().any() else np.nan
        results["q1_note"] = "Snapshot: compares avg menu prices with CPI/inflation level in the scrape month."
    else:
        results["q1_note"] = "No month found."

    # Q2: Healthy vs fast food (t-test)
    df2 = df.dropna(subset=["price_group", "price"]).copy()
    healthy = df2.loc[df2["price_group"] == "healthy", "price"].astype(float).values
    fast = df2.loc[df2["price_group"] == "fast_food", "price"].astype(float).values

    results["q2_n_healthy"] = int(len(healthy))
    results["q2_n_fast_food"] = int(len(fast))
    results["q2_mean_healthy"] = float(np.mean(healthy)) if len(healthy) else np.nan
    results["q2_mean_fast_food"] = float(np.mean(fast)) if len(fast) else np.nan

    if len(healthy) >= 2 and len(fast) >= 2:
        t_stat, p_val = stats.ttest_ind(healthy, fast, equal_var=False, nan_policy="omit")
        results["q2_t_stat"] = float(t_stat)
        results["q2_p_value"] = float(p_val)
        results["q2_cohens_d"] = float(cohens_d(healthy, fast))
    else:
        results["q2_note"] = "Not enough rows for t-test."

    # Q3 (reworded WITH inflation): rating -> inflation_adjusted_price level
    df3 = df.dropna(subset=["inflation_adjusted_price", "rating"]).copy()
    df3["is_healthy"] = (df3.get("price_group", "").astype(str) == "healthy").astype(int)

    if len(df3) >= 20:
        y = df3["inflation_adjusted_price"].astype(float)
        X = df3[["rating", "is_healthy"]].astype(float)
        X = sm.add_constant(X)
        model = sm.OLS(y, X).fit()

        results["q3_n"] = int(len(df3))
        results["q3_beta_rating"] = float(model.params.get("rating", np.nan))
        results["q3_p_rating"] = float(model.pvalues.get("rating", np.nan))
        results["q3_r2"] = float(model.rsquared)
        results["q3_note"] = "Q3 uses CPI-adjusted (real) prices in the scrape month (not price-inflation rate over time)."

        (outdir / "q3_regression_summary_v2.txt").write_text(model.summary().as_text(), encoding="utf-8")
    else:
        results["q3_note"] = "Not enough rows for regression (need ~20+ with rating)."

    res_df = pd.DataFrame([results])
    res_df.to_csv(outdir / "summary_results_v2.csv", index=False, encoding="utf-8-sig")

    print("Saved results to:", outdir.resolve())
    print(res_df.to_string(index=False))

if __name__ == "__main__":
    main()
