"""Econometric credit risk modeling (PD, LGD, Expected Loss) & climate confounding audit.

Implements:
1. Borrower-grouped train/test splitting with strict zero-leakage assertions.
2. Macro panel dispersion, sampling-noise autocorrelation, and series-break audit.
3. Baseline vs. macro-augmented Binomial Logit PD models (AUC, Gini, Brier, AIC, McFadden R2).
4. Defaulted-loan LGD regressions with mark-to-market LTV collinearity diagnostics and
   foreclosure resolution-duration channel tests.
5. Point-in-Time Expected Loss (EL = PD * LGD * EAD) regime procyclicality audit (IFRS 9 gap).
6. Climate-macro confounding falsification battery (naive annual OLS vs. recession control
   and Two-Way Fixed Effects with state-clustered standard errors).
7. 30-year hazard compounding term structure with out-of-support temperature flagging and
   recession-control / LTV-basis sensitivity checks.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn import metrics
from statsmodels.stats.outliers_influence import variance_inflation_factor

from .synthetic_data import SyntheticCreditClimateBundle, generate_synthetic_bundle


def split_by_borrower(
    df: pd.DataFrame,
    id_col: str = "loan_id",
    test_size: float = 0.20,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Split a loan-quarter panel by unique borrower/loan ID to prevent cross-quarter leakage.

    All quarterly observations of a given loan are assigned strictly to either train or test.
    Ordering is invariant to row shuffling because unique IDs are sorted prior to permutation.
    """
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must lie strictly in (0, 1), got {test_size}")
    if id_col not in df.columns:
        raise KeyError(f"Column '{id_col}' not found in DataFrame")

    unique_ids = np.sort(df[id_col].dropna().unique())
    n_ids = len(unique_ids)
    if n_ids < 2:
        raise ValueError(f"Need at least 2 unique '{id_col}' values to split, got {n_ids}")

    n_test = max(1, min(n_ids - 1, int(round(n_ids * test_size))))
    rng = np.random.default_rng(seed)
    permuted = rng.permutation(unique_ids)
    test_ids = set(permuted[:n_test].tolist())
    train_ids = set(permuted[n_test:].tolist())

    # Strict anti-leakage assertion
    assert train_ids.isdisjoint(test_ids), "Borrower leakage detected across train/test splits"

    train_mask = df[id_col].isin(train_ids)
    train_df = df.loc[train_mask].copy()
    test_df = df.loc[~train_mask].copy()

    # Exact row conservation & disjointness assertions
    assert len(train_df) + len(test_df) == len(df), "Row conservation violated in borrower split"
    assert set(train_df[id_col].unique()).isdisjoint(set(test_df[id_col].unique())), (
        "Non-empty loan_id intersection after split"
    )
    return train_df, test_df, train_mask


def audit_macro_panel(
    income_wide: pd.DataFrame,
    macro_panel: pd.DataFrame,
) -> Dict[str, Any]:
    """Audit state income dispersion, interpolation hygiene, sampling noise, and 2013 series break."""
    reindexed = income_wide.reindex(columns=range(2000, 2016))
    n_interpolated = int(reindexed.isna().sum().sum())
    filled = reindexed.interpolate(axis=1, limit_direction="both")

    obs_years = range(2001, 2016)
    desc = filled.loc[:, obs_years].describe()
    cv = desc.loc["std"] / desc.loc["mean"]
    iqr_med = (desc.loc["75%"] - desc.loc["25%"]) / desc.loc["50%"]

    rank_corr_2001_2015 = float(filled[2001].rank().corr(filled[2015].rank()))

    neg_mask = macro_panel["income_growth"] < 0
    neg_by_year = macro_panel.assign(neg=neg_mask).groupby("year")["neg"].mean()

    sorted_panel = macro_panel.sort_values(["state", "year"])
    lag1_ac = sorted_panel.groupby("state")["income_growth"].apply(lambda s: s.autocorr(lag=1))

    growth_2013_mean = float(macro_panel.loc[macro_panel["year"] == 2013, "income_growth_pct"].mean())
    growth_post_ex2013 = float(
        macro_panel.loc[macro_panel["year"].isin([2011, 2012, 2014, 2015]), "income_growth_pct"].mean()
    )

    return {
        "n_states": int(len(filled)),
        "n_state_years": int(len(macro_panel)),
        "n_interpolated": n_interpolated,
        "mean_income_2001": float(desc.loc["mean", 2001]),
        "mean_income_2008": float(desc.loc["mean", 2008]),
        "mean_income_2009": float(desc.loc["mean", 2009]),
        "mean_income_2015": float(desc.loc["mean", 2015]),
        "cv_min": float(cv.min()),
        "cv_max": float(cv.max()),
        "iqr_over_median_2001": float(iqr_med.loc[2001]),
        "iqr_over_median_2015": float(iqr_med.loc[2015]),
        "rank_corr_2001_2015": rank_corr_2001_2015,
        "mean_annual_growth_pct": float(macro_panel["income_growth_pct"].mean()),
        "std_annual_growth_pct": float(macro_panel["income_growth_pct"].std()),
        "negative_growth_share_overall": float(neg_mask.mean()),
        "negative_growth_share_2008": float(neg_by_year.loc[2008]),
        "negative_growth_share_2009": float(neg_by_year.loc[2009]),
        "mean_lag1_growth_autocorr": float(lag1_ac.mean()),
        "growth_2013_mean_pct": growth_2013_mean,
        "growth_2011_2015_ex2013_mean_pct": growth_post_ex2013,
        "series_break_2013_delta_pp": growth_2013_mean - growth_post_ex2013,
    }


def fit_pd_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    full_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Fit Baseline vs. Macro-Augmented Binomial Logit PD models and evaluate out-of-sample metrics."""
    m_base = smf.glm(
        "default_flag ~ fico_orig + ltv_orig",
        family=sm.families.Binomial(),
        data=train_df,
    ).fit()

    m_macro = smf.glm(
        "default_flag ~ fico_orig + ltv_orig + income_growth_pct",
        family=sm.families.Binomial(),
        data=train_df,
    ).fit()

    scored = full_df.copy()
    scored["pd_baseline"] = m_base.predict(scored).to_numpy(dtype=float)
    scored["pd_macro"] = m_macro.predict(scored).to_numpy(dtype=float)

    metric_rows = []
    for name, mod in [("baseline_origination", m_base), ("macro_augmented", m_macro)]:
        p_tr = mod.predict(train_df).to_numpy(dtype=float)
        p_te = mod.predict(test_df).to_numpy(dtype=float)
        auc_tr = float(metrics.roc_auc_score(train_df["default_flag"], p_tr))
        auc_te = float(metrics.roc_auc_score(test_df["default_flag"], p_te))
        gini_te = 2.0 * auc_te - 1.0
        brier_te = float(metrics.brier_score_loss(test_df["default_flag"], p_te))
        mcfadden_r2 = float(1.0 - mod.llf / mod.llnull)
        metric_rows.append(
            {
                "model": name,
                "auc_train": auc_tr,
                "auc_test": auc_te,
                "gini_test": gini_te,
                "brier_test": brier_te,
                "aic_train": float(mod.aic),
                "mcfadden_r2": mcfadden_r2,
                "mean_pred_pd_full": float(mod.predict(full_df).mean()),
                "actual_default_rate_full": float(full_df["default_flag"].mean()),
            }
        )
    metrics_df = pd.DataFrame(metric_rows).set_index("model")

    # Period-level dynamics across macro regimes (illustrating origination-only loan-mix drift)
    period_avg = scored.groupby("time")[["default_flag", "pd_baseline", "pd_macro"]].mean()
    sub_windows = {
        "2001-2006 (t 1-24)": (1, 24),
        "2008-2010 (t 29-40)": (29, 40),
        "2011-2015 (t 41-60)": (41, 60),
    }
    sub_rows = []
    for label, (a, b) in sub_windows.items():
        sub_rows.append(
            {
                "window": label,
                "avg_pd_baseline": float(period_avg.loc[a:b, "pd_baseline"].mean()),
                "avg_pd_macro": float(period_avg.loc[a:b, "pd_macro"].mean()),
                "avg_actual_default_rate": float(period_avg.loc[a:b, "default_flag"].mean()),
                "avg_fico_orig": float(scored.loc[scored["time"].between(a, b), "fico_orig"].mean()),
            }
        )
    subperiod_df = pd.DataFrame(sub_rows).set_index("window")

    odds_ratios = {
        "baseline_fico_plus_100": float(np.exp(100.0 * m_base.params["fico_orig"])),
        "baseline_ltv_plus_10pp": float(np.exp(10.0 * m_base.params["ltv_orig"])),
        "macro_fico_plus_100": float(np.exp(100.0 * m_macro.params["fico_orig"])),
        "macro_ltv_plus_10pp": float(np.exp(10.0 * m_macro.params["ltv_orig"])),
        "macro_income_growth_plus_1pp": float(np.exp(m_macro.params["income_growth_pct"])),
    }

    return {
        "models": {"baseline_origination": m_base, "macro_augmented": m_macro},
        "metrics": metrics_df,
        "subperiod_dynamics": subperiod_df,
        "odds_ratios": odds_ratios,
        "peak_actual_default_rate": float(period_avg["default_flag"].max()),
        "peak_actual_default_time": int(period_avg["default_flag"].idxmax()),
        "scored_df": scored,
    }


def _rmse(model: Any, df: pd.DataFrame, target_col: str = "lgd") -> float:
    preds = model.predict(df).to_numpy(dtype=float)
    actual = df[target_col].to_numpy(dtype=float)
    return float(np.sqrt(np.mean((actual - preds) ** 2)))


def fit_lgd_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    full_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Fit defaulted-loan LGD OLS models, collinearity checks, and resolution-duration channel tests."""
    req_cols = [
        "lgd",
        "fico_orig",
        "ltv_orig",
        "income_growth_pct",
        "log_income",
        "ltv_current",
        "investor_flag",
    ]
    dd_all = full_df.loc[(full_df["default_flag"] == 1) & full_df["lgd"].notna()].copy()
    dd_train = train_df.loc[(train_df["default_flag"] == 1) & train_df["lgd"].notna()].copy()
    dd_test = test_df.loc[(test_df["default_flag"] == 1) & test_df["lgd"].notna()].copy()

    # Apples-to-apples complete-case subsets for strict nested model comparison
    cmp_train = dd_train.dropna(subset=req_cols).copy()
    cmp_test = dd_test.dropna(subset=req_cols).copy()

    m_base = smf.ols("lgd ~ fico_orig + ltv_orig + income_growth_pct", data=cmp_train).fit()
    m_inc = smf.ols("lgd ~ fico_orig + ltv_orig + income_growth_pct + log_income", data=cmp_train).fit()
    m_mtm = smf.ols(
        "lgd ~ fico_orig + ltv_orig + income_growth_pct + ltv_current + investor_flag",
        data=cmp_train,
    ).fit()

    assert int(m_base.nobs) == int(m_inc.nobs) == int(m_mtm.nobs) == len(cmp_train)

    comparison_rows = []
    for label, mod in [
        ("lgd_baseline", m_base),
        ("lgd_plus_log_income", m_inc),
        ("lgd_collateral_mtm", m_mtm),
    ]:
        comparison_rows.append(
            {
                "model": label,
                "n_train": int(mod.nobs),
                "n_test": int(len(cmp_test)),
                "r_squared": float(mod.rsquared),
                "adj_r_squared": float(mod.rsquared_adj),
                "aic": float(mod.aic),
                "rmse_train": _rmse(mod, cmp_train),
                "rmse_test": _rmse(mod, cmp_test),
            }
        )
    comparison_df = pd.DataFrame(comparison_rows).set_index("model")

    # Collinearity diagnostic: origination LTV vs. mark-to-market LTV
    design_cols = ["fico_orig", "ltv_orig", "income_growth_pct", "ltv_current", "investor_flag"]
    x_mat = sm.add_constant(cmp_train[design_cols].to_numpy(dtype=float))
    vifs = {
        col: float(variance_inflation_factor(x_mat, idx + 1))
        for idx, col in enumerate(design_cols)
    }
    collinearity = {
        "corr_ltv_orig_ltv_current": float(cmp_train["ltv_orig"].corr(cmp_train["ltv_current"])),
        "vif_ltv_orig": vifs["ltv_orig"],
        "vif_ltv_current": vifs["ltv_current"],
        "ltv_orig_coef_baseline": float(m_base.params["ltv_orig"]),
        "ltv_orig_pval_baseline": float(m_base.pvalues["ltv_orig"]),
        "ltv_orig_coef_with_mtm": float(m_mtm.params["ltv_orig"]),
        "ltv_orig_pval_with_mtm": float(m_mtm.pvalues["ltv_orig"]),
        "ltv_current_coef": float(m_mtm.params["ltv_current"]),
        "ltv_current_pval": float(m_mtm.pvalues["ltv_current"]),
        "investor_coef": float(m_mtm.params["investor_flag"]),
        "investor_pval": float(m_mtm.pvalues["investor_flag"]),
        "log_income_coef": float(m_inc.params["log_income"]),
        "log_income_pval": float(m_inc.pvalues["log_income"]),
        "lgd_change_for_10pct_higher_income": float(m_inc.params["log_income"] * np.log(1.10)),
    }

    # Foreclosure resolution-duration channel test
    res_df = dd_all.dropna(subset=["resolution_quarters", "log_income"]).copy()
    res_df["res_bucket"] = pd.cut(
        res_df["resolution_quarters"],
        bins=[-1.0, 2.0, 5.0, 8.0, np.inf],
        labels=["<=2 quarters", "3-5 quarters", "6-8 quarters", ">8 quarters"],
    )
    bucket_stats = (
        res_df.groupby("res_bucket", observed=True)["lgd"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "mean_lgd", "count": "n_defaults"})
    )
    m_res_pooled = smf.ols("resolution_quarters ~ log_income", data=res_df).fit(cov_type="HC1")
    m_res_year_fe = smf.ols("resolution_quarters ~ log_income + C(year)", data=res_df).fit(cov_type="HC1")

    resolution_channel = {
        "zero_lgd_cure_share": float((dd_all["lgd"] == 0.0).mean()),
        "n_defaults_total": int(len(dd_all)),
        "n_defaults_with_resolution": int(len(res_df)),
        "bucket_summary": bucket_stats,
        "res_on_log_income_coef": float(m_res_pooled.params["log_income"]),
        "res_on_log_income_pval_hc1": float(m_res_pooled.pvalues["log_income"]),
        "res_on_log_income_year_fe_coef": float(m_res_year_fe.params["log_income"]),
        "res_on_log_income_year_fe_pval_hc1": float(m_res_year_fe.pvalues["log_income"]),
        "quarters_change_for_10pct_higher_income": float(m_res_pooled.params["log_income"] * np.log(1.10)),
    }

    # Prediction-only missing LTV_current fill (training-set median; original DataFrame untouched)
    ltv_missing_mask = full_df["ltv_current"].isna()
    ltv_train_median = float(train_df["ltv_current"].median())
    assert np.isfinite(ltv_train_median)

    pred_input = full_df[design_cols].copy()
    pred_input.loc[ltv_missing_mask, "ltv_current"] = ltv_train_median

    scored = full_df.copy()
    scored["lgd_baseline_raw"] = m_base.predict(scored).to_numpy(dtype=float)
    scored["lgd_baseline"] = scored["lgd_baseline_raw"].clip(0.0, 1.0)
    scored["lgd_mtm_raw"] = m_mtm.predict(pred_input).to_numpy(dtype=float)
    scored["lgd_mtm"] = scored["lgd_mtm_raw"].clip(0.0, 1.0)

    # Hygiene assertions: original missingness preserved, non-missing predictions identical
    assert scored["ltv_current"].isna().equals(ltv_missing_mask)
    assert np.allclose(
        scored.loc[~ltv_missing_mask, "lgd_mtm_raw"].to_numpy(dtype=float),
        m_mtm.predict(full_df.loc[~ltv_missing_mask]).to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-12,
    )

    imputation_hygiene = {
        "n_missing_ltv_filled_for_prediction": int(ltv_missing_mask.sum()),
        "ltv_train_median_fill": ltv_train_median,
        "observed_defaults_lgd_gt_1": int((dd_all["lgd"] > 1.0).sum()),
        "raw_fitted_lgd_gt_1": int((scored["lgd_mtm_raw"] > 1.0).sum()),
    }

    return {
        "models": {
            "lgd_baseline": m_base,
            "lgd_plus_log_income": m_inc,
            "lgd_collateral_mtm": m_mtm,
            "resolution_pooled": m_res_pooled,
            "resolution_year_fe": m_res_year_fe,
        },
        "comparison": comparison_df,
        "collinearity": collinearity,
        "resolution_channel": resolution_channel,
        "imputation_hygiene": imputation_hygiene,
        "scored_df": scored,
    }


def evaluate_expected_loss_regimes(scored_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute Point-in-Time Expected Loss (EAD=1) and audit calm vs. crisis procyclicality."""
    df = scored_df.copy()
    df["el_mtm"] = df["pd_macro"] * df["lgd_mtm"]
    df["el_mtm_raw"] = df["pd_macro"] * df["lgd_mtm_raw"]
    df["el_baseline_lgd"] = df["pd_macro"] * df["lgd_baseline"]
    df["realized_loss"] = df["default_flag"] * df["lgd"].fillna(0.0)

    coverage_cols = ["el_mtm", "el_mtm_raw", "el_baseline_lgd", "realized_loss", "pd_macro", "lgd_mtm"]
    assert np.isfinite(df[coverage_cols].to_numpy(dtype=float)).all(), "Non-finite EL components detected"

    period_counts = df.groupby("time").size()
    period_valid = df.groupby("time")[coverage_cols].count()
    assert period_valid.eq(period_counts, axis=0).all().all(), "Incomplete period coverage in EL calculation"

    period_means = df.groupby("time")[coverage_cols].mean()

    mean_el_bounded = float(period_means["el_mtm"].mean())
    mean_el_raw = float(period_means["el_mtm_raw"].mean())
    mean_realized = float(period_means["realized_loss"].mean())
    annualized_el = float(1.0 - (1.0 - mean_el_bounded) ** 4)

    regimes = {
        "calm_2003_2007 (t 9-28)": (9, 28),
        "calm_2003_2006 (t 9-24)": (9, 24),
        "crisis_2008_2010 (t 29-40)": (29, 40),
        "post_crisis_2011_2015 (t 41-60)": (41, 60),
    }
    regime_rows = []
    for name, (a, b) in regimes.items():
        pred_avg = float(period_means.loc[a:b, "el_mtm"].mean())
        real_avg = float(period_means.loc[a:b, "realized_loss"].mean())
        regime_rows.append(
            {
                "regime": name,
                "avg_predicted_el": pred_avg,
                "avg_realized_loss": real_avg,
                "realized_to_predicted": float(real_avg / pred_avg) if pred_avg > 0 else np.nan,
                "provisioning_gap": float(pred_avg - real_avg),
            }
        )
    regime_df = pd.DataFrame(regime_rows).set_index("regime")

    return {
        "period_means": period_means,
        "regime_procyclicality": regime_df,
        "summary": {
            "n_periods": int(len(period_means)),
            "mean_quarterly_el_bounded": mean_el_bounded,
            "mean_quarterly_el_raw": mean_el_raw,
            "annualized_el_bounded": annualized_el,
            "mean_quarterly_realized_loss": mean_realized,
            "peak_el_value": float(period_means["el_mtm"].max()),
            "peak_el_time": int(period_means["el_mtm"].idxmax()),
            "peak_realized_loss_value": float(period_means["realized_loss"].max()),
            "peak_realized_loss_time": int(period_means["realized_loss"].idxmax()),
            "min_loans_early_t1_t12": int(period_counts.loc[1:12].min()),
            "max_loans_early_t1_t12": int(period_counts.loc[1:12].max()),
            "peak_loans_per_period": int(period_counts.max()),
            "peak_loans_time": int(period_counts.idxmax()),
        },
        "scored_df": df,
    }


def audit_climate_confounding(
    macro_panel: pd.DataFrame,
    yearly_macro: pd.DataFrame,
) -> Dict[str, Any]:
    """Run the climate-macro confounding falsification battery (Annual OLS vs. Recession Control vs. TWFE)."""
    temp_year_corr = float(np.corrcoef(yearly_macro["temp_national_F"], yearly_macro["year"])[0, 1])
    coldest_3 = (
        yearly_macro.sort_values("temp_national_F")[["year", "temp_national_F", "growth_pct"]]
        .head(3)
        .reset_index(drop=True)
    )

    state_mean_t = macro_panel.groupby("state")["temp_F"].transform("mean")
    colder_share = (
        macro_panel.assign(colder=macro_panel["temp_F"] < state_mean_t)
        .groupby("year")["colder"]
        .mean()
    )

    cl_all = {"cov_type": "cluster", "cov_kwds": {"groups": macro_panel["state"]}}
    panel_no_rec = macro_panel.loc[macro_panel["recession_2008_2009"] == 0].copy()
    cl_no_rec = {"cov_type": "cluster", "cov_kwds": {"groups": panel_no_rec["state"]}}

    specs = {
        "annual_naive": smf.ols("growth_pct ~ temp_national_F", data=yearly_macro).fit(),
        "annual_recession_ctrl": smf.ols(
            "growth_pct ~ temp_national_F + recession_2008_2009", data=yearly_macro
        ).fit(),
        "annual_ex_recession": smf.ols(
            "growth_pct ~ temp_national_F",
            data=yearly_macro.loc[yearly_macro["recession_2008_2009"] == 0],
        ).fit(),
        "annual_ex_2013_break": smf.ols(
            "growth_pct ~ temp_national_F",
            data=yearly_macro.loc[yearly_macro["series_break_2013"] == 0],
        ).fit(),
        "annual_recession_and_break": smf.ols(
            "growth_pct ~ temp_national_F + recession_2008_2009 + series_break_2013",
            data=yearly_macro,
        ).fit(),
        "panel_pooled": smf.ols("income_growth_pct ~ temp_F", data=macro_panel).fit(**cl_all),
        "panel_state_fe": smf.ols("income_growth_pct ~ temp_F + C(state)", data=macro_panel).fit(**cl_all),
        "panel_twfe_state_year": smf.ols(
            "income_growth_pct ~ temp_F + C(state) + C(year)", data=macro_panel
        ).fit(**cl_all),
        "panel_state_fe_ex_recession": smf.ols(
            "income_growth_pct ~ temp_F + C(state)", data=panel_no_rec
        ).fit(**cl_no_rec),
    }

    rows = []
    for name, mod in specs.items():
        temp_key = [k for k in mod.params.index if "temp" in k][0]
        rows.append(
            {
                "specification": name,
                "temp_coef": float(mod.params[temp_key]),
                "std_err": float(mod.bse[temp_key]),
                "p_value": float(mod.pvalues[temp_key]),
                "r_squared": float(mod.rsquared),
                "nobs": int(mod.nobs),
            }
        )
    table = pd.DataFrame(rows).set_index("specification")

    return {
        "models": specs,
        "confounding_table": table,
        "temp_year_corr_2001_2015": temp_year_corr,
        "coldest_years": coldest_3,
        "share_states_colder_2008": float(colder_share.loc[2008]),
        "share_states_colder_2009": float(colder_share.loc[2009]),
    }


def _simulate_term_structure_path(
    proj_df: pd.DataFrame,
    temp_col: str,
    growth_model: Any,
    pd_macro_model: Any,
    lgd_baseline_model: Any,
    lgd_mtm_model: Any,
    borrower_profile: Dict[str, float],
    hist_temp_min_f: float,
    hist_temp_max_f: float,
    scenario_label: str,
    include_recession_zero: bool = False,
) -> pd.DataFrame:
    """Compute a 30-year (2016-2045) hazard-compounded PD/LGD term structure with support flags."""
    df = proj_df.loc[proj_df["year"].between(2016, 2045), ["year", temp_col]].copy()
    df = df.rename(columns={temp_col: "temp_F"}).reset_index(drop=True)

    g_in = pd.DataFrame({"temp_national_F": df["temp_F"]})
    if include_recession_zero:
        g_in["recession_2008_2009"] = 0

    df["growth_pct"] = growth_model.predict(g_in).to_numpy(dtype=float)

    x_credit = df[["year"]].copy()
    x_credit["income_growth_pct"] = df["growth_pct"]
    for k, v in borrower_profile.items():
        x_credit[k] = v

    df["pd_q"] = pd_macro_model.predict(x_credit).to_numpy(dtype=float)
    df["pd_annual"] = 1.0 - (1.0 - df["pd_q"]) ** 4
    df["survival"] = (1.0 - df["pd_annual"]).cumprod()
    prev_survival = df["survival"].shift(1, fill_value=1.0)
    df["pd_marginal"] = df["pd_annual"] * prev_survival
    df["pd_cum"] = 1.0 - df["survival"]

    df["lgd_baseline"] = np.clip(lgd_baseline_model.predict(x_credit).to_numpy(dtype=float), 0.0, 1.0)
    df["lgd_mtm"] = np.clip(lgd_mtm_model.predict(x_credit).to_numpy(dtype=float), 0.0, 1.0)
    df["el_annual_cond"] = df["pd_annual"] * df["lgd_mtm"]

    df["out_of_support"] = (df["temp_F"] > hist_temp_max_f) | (df["temp_F"] < hist_temp_min_f)
    df["scenario"] = scenario_label
    return df


def project_climate_term_structure(
    climate_projections: pd.DataFrame,
    annual_naive_model: Any,
    annual_recession_model: Any,
    pd_macro_model: Any,
    lgd_baseline_model: Any,
    lgd_mtm_model: Any,
    loan_panel: pd.DataFrame,
    hist_temp_min_f: float,
    hist_temp_max_f: float,
) -> Dict[str, Any]:
    """Project 30-year PD/LGD term structures under SSP2-4.5 & SSP5-8.5 with sensitivity audits."""
    unique_loans = loan_panel.drop_duplicates("loan_id")
    defaults = loan_panel.loc[(loan_panel["default_flag"] == 1) & loan_panel["lgd"].notna()]

    rep_borrower = {
        "fico_orig": float(unique_loans["fico_orig"].median()),
        "ltv_orig": float(unique_loans["ltv_orig"].median()),
        "ltv_current": float(defaults["ltv_current"].median()),
        "investor_flag": 0.0,
    }

    ts_ssp245 = _simulate_term_structure_path(
        climate_projections, "ssp245_F", annual_naive_model, pd_macro_model,
        lgd_baseline_model, lgd_mtm_model, rep_borrower, hist_temp_min_f, hist_temp_max_f,
        scenario_label="ssp245_naive", include_recession_zero=False,
    )
    ts_ssp585 = _simulate_term_structure_path(
        climate_projections, "ssp585_F", annual_naive_model, pd_macro_model,
        lgd_baseline_model, lgd_mtm_model, rep_borrower, hist_temp_min_f, hist_temp_max_f,
        scenario_label="ssp585_naive", include_recession_zero=False,
    )
    ts_ssp245_rec_ctrl = _simulate_term_structure_path(
        climate_projections, "ssp245_F", annual_recession_model, pd_macro_model,
        lgd_baseline_model, lgd_mtm_model, rep_borrower, hist_temp_min_f, hist_temp_max_f,
        scenario_label="ssp245_recession_controlled", include_recession_zero=True,
    )

    rep_full_ltv = {**rep_borrower, "ltv_current": float(loan_panel["ltv_current"].median())}
    ts_ssp245_full_ltv = _simulate_term_structure_path(
        climate_projections, "ssp245_F", annual_naive_model, pd_macro_model,
        lgd_baseline_model, lgd_mtm_model, rep_full_ltv, hist_temp_min_f, hist_temp_max_f,
        scenario_label="ssp245_full_sample_ltv", include_recession_zero=False,
    )

    first_year = 2001 + (loan_panel.groupby("loan_id")["time"].min() - 1) // 4
    n_loans_2005_2008 = int(first_year.between(2005, 2008).sum())

    naive_pd_drop_pp = 100.0 * float(ts_ssp245["pd_annual"].iloc[0] - ts_ssp245["pd_annual"].iloc[-1])
    ctrl_pd_drop_pp = 100.0 * float(
        ts_ssp245_rec_ctrl["pd_annual"].iloc[0] - ts_ssp245_rec_ctrl["pd_annual"].iloc[-1]
    )

    sensitivity = {
        "representative_borrower": rep_borrower,
        "full_sample_median_ltv_current": rep_full_ltv["ltv_current"],
        "ssp245_temp_2016_F": float(ts_ssp245["temp_F"].iloc[0]),
        "ssp245_temp_2030_F": float(ts_ssp245.loc[ts_ssp245["year"] == 2030, "temp_F"].iloc[0]),
        "ssp245_temp_2045_F": float(ts_ssp245["temp_F"].iloc[-1]),
        "ssp585_temp_2045_F": float(ts_ssp585["temp_F"].iloc[-1]),
        "ssp245_out_of_support_years": int(ts_ssp245["out_of_support"].sum()),
        "ssp585_out_of_support_years": int(ts_ssp585["out_of_support"].sum()),
        "ssp245_pd_annual_2016": float(ts_ssp245["pd_annual"].iloc[0]),
        "ssp245_pd_annual_2045": float(ts_ssp245["pd_annual"].iloc[-1]),
        "ssp245_pd_cum_30y": float(ts_ssp245["pd_cum"].iloc[-1]),
        "ssp585_pd_cum_30y": float(ts_ssp585["pd_cum"].iloc[-1]),
        "ssp245_lgd_mtm_2016": float(ts_ssp245["lgd_mtm"].iloc[0]),
        "ssp245_lgd_mtm_2045": float(ts_ssp245["lgd_mtm"].iloc[-1]),
        "ssp245_lgd_mtm_2016_full_sample_ltv": float(ts_ssp245_full_ltv["lgd_mtm"].iloc[0]),
        "ssp245_rec_ctrl_growth_2045_pct": float(ts_ssp245_rec_ctrl["growth_pct"].iloc[-1]),
        "ssp245_naive_growth_2045_pct": float(ts_ssp245["growth_pct"].iloc[-1]),
        "ssp245_naive_pd_drop_2016_2045_pp": naive_pd_drop_pp,
        "ssp245_rec_ctrl_pd_drop_2016_2045_pp": ctrl_pd_drop_pp,
        "loans_entered_2005_2008": n_loans_2005_2008,
        "loans_total": int(len(first_year)),
        "avg_quarterly_default_rate": float(loan_panel["default_flag"].mean()),
    }

    return {
        "ssp245": ts_ssp245,
        "ssp585": ts_ssp585,
        "ssp245_recession_controlled": ts_ssp245_rec_ctrl,
        "ssp245_full_sample_ltv": ts_ssp245_full_ltv,
        "sensitivity": sensitivity,
    }


def run_full_pipeline(seed: int = 42, n_loans: int = 3000) -> Dict[str, Any]:
    """Execute the complete synthetic credit risk & climate confounding audit pipeline."""
    bundle: SyntheticCreditClimateBundle = generate_synthetic_bundle(seed=seed, n_loans=n_loans)
    macro_audit = audit_macro_panel(bundle.income_wide, bundle.macro_panel)

    train_df, test_df, _ = split_by_borrower(bundle.loan_panel, id_col="loan_id", test_size=0.20, seed=seed)

    pd_res = fit_pd_models(train_df, test_df, bundle.loan_panel)
    # Propagate scored PD columns cleanly without mutating train/test splits
    lgd_res = fit_lgd_models(train_df, test_df, pd_res["scored_df"])
    el_res = evaluate_expected_loss_regimes(lgd_res["scored_df"])
    climate_audit = audit_climate_confounding(bundle.macro_panel, bundle.yearly_macro)

    term_res = project_climate_term_structure(
        climate_projections=bundle.climate_projections,
        annual_naive_model=climate_audit["models"]["annual_naive"],
        annual_recession_model=climate_audit["models"]["annual_recession_ctrl"],
        pd_macro_model=pd_res["models"]["macro_augmented"],
        lgd_baseline_model=lgd_res["models"]["lgd_baseline"],
        lgd_mtm_model=lgd_res["models"]["lgd_collateral_mtm"],
        loan_panel=bundle.loan_panel,
        hist_temp_min_f=bundle.metadata["hist_temp_min_F"],
        hist_temp_max_f=bundle.metadata["hist_temp_max_F"],
    )

    return {
        "metadata": {
            **bundle.metadata,
            "n_train_loans": int(train_df["loan_id"].nunique()),
            "n_test_loans": int(test_df["loan_id"].nunique()),
            "n_train_rows": int(len(train_df)),
            "n_test_rows": int(len(test_df)),
        },
        "macro_audit": macro_audit,
        "pd": pd_res,
        "lgd": lgd_res,
        "expected_loss": el_res,
        "climate_confounding": climate_audit,
        "term_structure": term_res,
    }
