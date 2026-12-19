from pathlib import Path
import pandas as pd
import numpy as np

OUTDIR = Path("outputs/results")
INFILE = Path("data/processed/menu_inflation_merged.csv")

def ensure_dirs():
    OUTDIR.mkdir(parents=True, exist_ok=True)

def safe_imports():
    try:
        from scipy import stats
    except Exception as e:
        raise SystemExit("Missing scipy. Install: python -m pip install scipy") from e

    try:
        import statsmodels.api as sm
    except Exception as e:
        raise SystemExit("Missing statsmodels. Install: python -m pip install statsmodels") from e

    return stats, sm

def load_data():
    df = pd.read_csv(INFILE)
    df["month"] = pd.to_datetime(df["month"], errors="coerce")
    if "scrape_date" in df.columns:
        df["scrape_date"] = pd.to_datetime(df["scrape_date"], errors="coerce")

    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    if "rating" in df.columns:
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    if "inflation_mom" in df.columns:
        df["inflation_mom"] = pd.to_numeric(df["inflation_mom"], errors="coerce")
    if "cpi" in df.columns:
        df["cpi"] = pd.to_numeric(df["cpi"], errors="coerce")

    df = df.dropna(subset=["month", "price"])
    return df

def cohens_d(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    sa = np.var(a, ddof=1)
    sb = np.var(b, ddof=1)
    sp = ((na - 1) * sa + (nb - 1) * sb) / (na + nb - 2)
    return (np.mean(a) - np.mean(b)) / np.sqrt(sp) if sp > 0 else np.nan

def q1_price_vs_inflation(df, stats, sm):
    # Monthly averages for price + inflation
    monthly = (
        df.groupby("month", as_index=False)
          .agg(avg_price=("price", "mean"),
               inflation_mom=("inflation_mom", "first"),
               cpi=("cpi", "first"))
          .sort_values("month")
          .dropna(subset=["avg_price"])
    )

    out = {"q1_months": int(monthly["month"].nunique())}

    # Need at least 2 months to compute correlation/regression
    if monthly["month"].nunique() < 2 or monthly["inflation_mom"].isna().all():
        out["q1_note"] = "Insufficient months (or missing inflation values) to compute trend correlation/regression."
        return out, monthly

    # Correlation
    tmp = monthly.dropna(subset=["avg_price", "inflation_mom"])
    if len(tmp) >= 2:
        r, p = stats.pearsonr(tmp["avg_price"], tmp["inflation_mom"])
        out["q1_pearson_r"] = float(r)
        out["q1_pearson_p"] = float(p)

        # Simple regression: avg_price ~ inflation_mom
        X = sm.add_constant(tmp["inflation_mom"])
        y = tmp["avg_price"]
        model = sm.OLS(y, X).fit()
        out["q1_reg_beta_inflation_mom"] = float(model.params.get("inflation_mom", np.nan))
        out["q1_reg_p_inflation_mom"] = float(model.pvalues.get("inflation_mom", np.nan))
        out["q1_reg_r2"] = float(model.rsquared)
    else:
        out["q1_note"] = "Not enough non-missing monthly points after dropping NaNs."

    return out, monthly

def q2_healthy_vs_fastfood(df, stats):
    out = {}
    if "price_group" not in df.columns:
        out["q2_note"] = "price_group column not found."
        return out

    healthy = df.loc[df["price_group"] == "healthy", "price"].dropna()
    fast = df.loc[df["price_group"] == "fast_food", "price"].dropna()

    out["q2_n_healthy"] = int(len(healthy))
    out["q2_n_fast_food"] = int(len(fast))
    out["q2_mean_healthy"] = float(healthy.mean()) if len(healthy) else np.nan
    out["q2_mean_fast_food"] = float(fast.mean()) if len(fast) else np.nan

    if len(healthy) >= 2 and len(fast) >= 2:
        t, p = stats.ttest_ind(healthy, fast, equal_var=False)  # Welch
        out["q2_t_stat"] = float(t)
        out["q2_p_value"] = float(p)
        out["q2_cohens_d"] = float(cohens_d(healthy, fast))
    else:
        out["q2_note"] = "Not enough samples in one of the groups for t-test."

    return out

def q3_rating_effect(df, stats, sm):
    out = {}

    if "rating" not in df.columns or df["rating"].dropna().empty:
        out["q3_note"] = "rating column missing or empty."
        return out

    # Model A (preferred if multiple months exist): price_change_pct_per_restaurant ~ rating
    if "price_change_pct_per_restaurant" in df.columns:
        tmp = df.dropna(subset=["price_change_pct_per_restaurant", "rating"])
        # Need enough unique months for "inflation rate" idea
        if tmp["month"].nunique() >= 2 and len(tmp) >= 30:
            X = sm.add_constant(tmp["rating"])
            y = tmp["price_change_pct_per_restaurant"]
            model = sm.OLS(y, X).fit()
            out["q3_modelA_beta_rating"] = float(model.params.get("rating", np.nan))
            out["q3_modelA_p_rating"] = float(model.pvalues.get("rating", np.nan))
            out["q3_modelA_r2"] = float(model.rsquared)
        else:
            out["q3_modelA_note"] = "Not enough months/rows for price-change regression (needs multi-month data)."

    # Model B (fallback): price level ~ rating (cross-sectional)
    tmp2 = df.dropna(subset=["price", "rating"]).copy()
    if len(tmp2) >= 50:
        X = sm.add_constant(tmp2["rating"])
        y = tmp2["price"]
        model = sm.OLS(y, X).fit()
        out["q3_modelB_beta_rating"] = float(model.params.get("rating", np.nan))
        out["q3_modelB_p_rating"] = float(model.pvalues.get("rating", np.nan))
        out["q3_modelB_r2"] = float(model.rsquared)
    else:
        out["q3_modelB_note"] = "Not enough rows for fallback regression."

    return out

def save_outputs(summary: dict, monthly_df: pd.DataFrame):
    # Save summary json-like table
    flat = pd.DataFrame([summary])
    flat.to_csv(OUTDIR / "stats_summary.csv", index=False)

    # Save monthly series used for Q1
    monthly_df.to_csv(OUTDIR / "monthly_series_for_q1.csv", index=False)

    # Save a readable text file
    lines = []
    for k, v in summary.items():
        lines.append(f"{k}: {v}")
    (OUTDIR / "stats_summary.txt").write_text("\n".join(lines), encoding="utf-8")

def main():
    ensure_dirs()
    stats, sm = safe_imports()
    df = load_data()

    q1_out, monthly = q1_price_vs_inflation(df, stats, sm)
    q2_out = q2_healthy_vs_fastfood(df, stats)
    q3_out = q3_rating_effect(df, stats, sm)

    summary = {}
    summary.update(q1_out)
    summary.update(q2_out)
    summary.update(q3_out)

    save_outputs(summary, monthly)
    print("Saved results to:", OUTDIR.resolve())
    print(pd.DataFrame([summary]).to_string(index=False))

if __name__ == "__main__":
    main()
