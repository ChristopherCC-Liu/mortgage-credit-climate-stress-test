"""Unit and integration tests for the sanitized mortgage credit & climate confounding pipeline."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from credit_climate.models import (
    audit_climate_confounding,
    audit_macro_panel,
    evaluate_expected_loss_regimes,
    fit_lgd_models,
    fit_pd_models,
    project_climate_term_structure,
    run_full_pipeline,
    split_by_borrower,
)
from credit_climate.synthetic_data import STATE_CODES, generate_synthetic_bundle


@pytest.fixture(scope="module")
def pipeline_results():
    """Run the full deterministic synthetic pipeline once per test module."""
    return run_full_pipeline(seed=42, n_loans=3000)


@pytest.fixture(scope="module")
def synthetic_bundle():
    """Generate the deterministic synthetic bundle once per test module."""
    return generate_synthetic_bundle(seed=42, n_loans=3000)


# ---------------------------------------------------------------------------
# 1. Synthetic generator determinism & structural integrity
# ---------------------------------------------------------------------------
def test_synthetic_generator_is_deterministic():
    b1 = generate_synthetic_bundle(seed=42, n_loans=250)
    b2 = generate_synthetic_bundle(seed=42, n_loans=250)
    b3 = generate_synthetic_bundle(seed=99, n_loans=250)

    pd.testing.assert_frame_equal(b1.income_wide, b2.income_wide)
    pd.testing.assert_frame_equal(b1.macro_panel, b2.macro_panel)
    pd.testing.assert_frame_equal(b1.yearly_macro, b2.yearly_macro)
    pd.testing.assert_frame_equal(b1.climate_projections, b2.climate_projections)
    pd.testing.assert_frame_equal(b1.loan_panel, b2.loan_panel)
    assert not b1.loan_panel["fico_orig"].equals(b3.loan_panel["fico_orig"])


def test_synthetic_bundle_schema_and_domain_bounds(synthetic_bundle):
    lp = synthetic_bundle.loan_panel
    mp = synthetic_bundle.macro_panel

    assert len(STATE_CODES) == 49
    assert len(mp) == 49 * 15
    assert set(mp["year"].unique()) == set(range(2001, 2016))
    assert lp["time"].min() >= 1 and lp["time"].max() <= 60
    assert lp["fico_orig"].between(500.0, 820.0).all()
    assert lp["ltv_orig"].between(50.0, 100.0).all()
    assert set(lp["default_flag"].unique()) == {0, 1}
    assert set(lp["investor_flag"].unique()) == {0, 1}

    # Verify non-default rows have NaN LGD and defaults have valid LGD including cures (0) and >1 tails
    assert lp.loc[lp["default_flag"] == 0, "lgd"].isna().all()
    defaults = lp.loc[lp["default_flag"] == 1]
    assert defaults["lgd"].notna().all()
    assert (defaults["lgd"] == 0.0).mean() > 0.10
    assert (defaults["lgd"] > 1.0).sum() > 0
    assert lp["ltv_current"].isna().sum() >= 15


# ---------------------------------------------------------------------------
# 2. Borrower-grouped splitting (zero cross-quarter leakage)
# ---------------------------------------------------------------------------
def test_split_by_borrower_prevents_leakage_and_conserves_rows(synthetic_bundle):
    lp = synthetic_bundle.loan_panel
    train_df, test_df, train_mask = split_by_borrower(lp, id_col="loan_id", test_size=0.20, seed=42)

    train_ids = set(train_df["loan_id"].unique())
    test_ids = set(test_df["loan_id"].unique())
    all_ids = set(lp["loan_id"].unique())

    assert train_ids.isdisjoint(test_ids)
    assert train_ids | test_ids == all_ids
    assert len(train_df) + len(test_df) == len(lp)
    assert int(train_mask.sum()) == len(train_df)
    assert abs(len(test_ids) / len(all_ids) - 0.20) < 0.01


def test_split_by_borrower_order_invariance_and_validation(synthetic_bundle):
    lp = synthetic_bundle.loan_panel
    shuffled = lp.sample(frac=1.0, random_state=7).reset_index(drop=True)

    tr1, te1, _ = split_by_borrower(lp, seed=42)
    tr2, te2, _ = split_by_borrower(shuffled, seed=42)

    assert set(tr1["loan_id"].unique()) == set(tr2["loan_id"].unique())
    assert set(te1["loan_id"].unique()) == set(te2["loan_id"].unique())

    with pytest.raises(ValueError):
        split_by_borrower(lp, test_size=1.0)
    with pytest.raises(ValueError):
        split_by_borrower(lp, test_size=0.0)
    with pytest.raises(KeyError):
        split_by_borrower(lp, id_col="nonexistent_col")


# ---------------------------------------------------------------------------
# 3. Macro panel audit (dispersion, autocorrelation, 2013 series break)
# ---------------------------------------------------------------------------
def test_macro_audit_detects_sampling_noise_recession_and_series_break(pipeline_results):
    ma = pipeline_results["macro_audit"]
    assert ma["n_states"] == 49
    assert ma["n_state_years"] == 735
    assert ma["n_interpolated"] == 0
    assert ma["mean_lag1_growth_autocorr"] < 0.0
    assert ma["negative_growth_share_2009"] > ma["negative_growth_share_overall"]
    assert ma["series_break_2013_delta_pp"] > 0.5


# ---------------------------------------------------------------------------
# 4. PD models: sign consistency, Gini/AUC bounds, macro lift
# ---------------------------------------------------------------------------
def test_pd_models_metrics_bounds_and_macro_improvement(pipeline_results):
    pd_res = pipeline_results["pd"]
    m_df = pd_res["metrics"]
    m_macro = pd_res["models"]["macro_augmented"]

    # Economic sign checks
    assert m_macro.params["fico_orig"] < 0.0
    assert m_macro.params["ltv_orig"] > 0.0
    assert m_macro.params["income_growth_pct"] < 0.0

    # Bounds and exact Gini = 2*AUC - 1 identity
    for model_name in ["baseline_origination", "macro_augmented"]:
        row = m_df.loc[model_name]
        assert 0.50 < row["auc_test"] < 1.0
        assert math.isclose(row["gini_test"], 2.0 * row["auc_test"] - 1.0, rel_tol=0.0, abs_tol=1e-12)
        assert 0.0 < row["brier_test"] < 0.25

    # Macro model improves out-of-sample discrimination and in-sample fit
    assert m_df.loc["macro_augmented", "auc_test"] > m_df.loc["baseline_origination", "auc_test"]
    assert m_df.loc["macro_augmented", "gini_test"] > m_df.loc["baseline_origination", "gini_test"]
    assert m_df.loc["macro_augmented", "aic_train"] < m_df.loc["baseline_origination", "aic_train"]
    assert m_df.loc["macro_augmented", "brier_test"] < m_df.loc["baseline_origination", "brier_test"]


def test_baseline_pd_exhibits_countercyclical_loan_mix_drift(pipeline_results):
    sub = pipeline_results["pd"]["subperiod_dynamics"]
    # Baseline origination-only PD falls in 2008-2010 even as actual defaults surge
    assert sub.loc["2008-2010 (t 29-40)", "avg_actual_default_rate"] > sub.loc["2001-2006 (t 1-24)", "avg_actual_default_rate"]
    assert sub.loc["2008-2010 (t 29-40)", "avg_pd_baseline"] < sub.loc["2001-2006 (t 1-24)", "avg_pd_baseline"]
    assert sub.loc["2008-2010 (t 29-40)", "avg_pd_macro"] > sub.loc["2001-2006 (t 1-24)", "avg_pd_macro"]


# ---------------------------------------------------------------------------
# 5. LGD models: collinearity, resolution channel, non-mutating imputation
# ---------------------------------------------------------------------------
def test_lgd_collinearity_and_complete_case_parity(pipeline_results):
    lgd_res = pipeline_results["lgd"]
    cmp_df = lgd_res["comparison"]
    coll = lgd_res["collinearity"]

    # Exact complete-case sample parity across all three LGD specs
    assert cmp_df["n_train"].nunique() == 1
    assert cmp_df["n_test"].nunique() == 1

    # Collinearity between ltv_orig and ltv_current attenuates ltv_orig
    assert coll["corr_ltv_orig_ltv_current"] > 0.50
    assert coll["vif_ltv_orig"] > 1.5
    assert coll["vif_ltv_current"] > 1.5
    assert coll["ltv_orig_coef_baseline"] > 0.0 and coll["ltv_orig_pval_baseline"] < 0.01
    assert coll["ltv_orig_pval_with_mtm"] > 0.05
    assert coll["ltv_current_coef"] > 0.0 and coll["ltv_current_pval"] < 0.01
    assert coll["investor_coef"] > 0.0 and coll["investor_pval"] < 0.05
    assert coll["log_income_coef"] < 0.0 and coll["log_income_pval"] < 0.01


def test_lgd_foreclosure_resolution_duration_channel(pipeline_results):
    rc = pipeline_results["lgd"]["resolution_channel"]
    buckets = rc["bucket_summary"]["mean_lgd"].to_numpy()
    # Strictly monotonic increase in mean LGD with longer foreclosure resolution time
    assert np.all(np.diff(buckets) > 0.0)
    # Higher state income predicts faster resolution (negative slope, HC1-significant)
    assert rc["res_on_log_income_coef"] < 0.0
    assert rc["res_on_log_income_pval_hc1"] < 0.01
    assert rc["res_on_log_income_year_fe_coef"] < 0.0
    assert rc["res_on_log_income_year_fe_pval_hc1"] < 0.01


def test_lgd_prediction_only_imputation_does_not_mutate_input(synthetic_bundle):
    lp = synthetic_bundle.loan_panel.copy()
    orig_na_mask = lp["ltv_current"].isna().copy()
    train_df, test_df, _ = split_by_borrower(lp, seed=42)
    pd_res = fit_pd_models(train_df, test_df, lp)
    lgd_res = fit_lgd_models(train_df, test_df, pd_res["scored_df"])

    assert lp["ltv_current"].isna().equals(orig_na_mask)
    assert lgd_res["scored_df"]["ltv_current"].isna().equals(orig_na_mask)
    assert lgd_res["scored_df"]["lgd_mtm"].notna().all()
    assert lgd_res["imputation_hygiene"]["n_missing_ltv_filled_for_prediction"] == int(orig_na_mask.sum())


# ---------------------------------------------------------------------------
# 6. Point-in-Time Expected Loss & IFRS 9 regime procyclicality
# ---------------------------------------------------------------------------
def test_expected_loss_identities_and_regime_procyclicality(pipeline_results):
    el_res = pipeline_results["expected_loss"]
    scored = el_res["scored_df"]
    regimes = el_res["regime_procyclicality"]
    summary = el_res["summary"]

    # Exact row-level EL = PD * LGD identity (EAD = 1)
    assert np.allclose(
        scored["el_mtm"].to_numpy(),
        (scored["pd_macro"] * scored["lgd_mtm"]).to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )
    # Annualized EL formula identity
    expected_ann = 1.0 - (1.0 - summary["mean_quarterly_el_bounded"]) ** 4
    assert math.isclose(summary["annualized_el_bounded"], expected_ann, rel_tol=0.0, abs_tol=1e-12)

    # Calm over-provisioning vs. crisis under-provisioning
    assert regimes.loc["calm_2003_2007 (t 9-28)", "realized_to_predicted"] < 1.0
    assert regimes.loc["calm_2003_2007 (t 9-28)", "provisioning_gap"] > 0.0
    assert regimes.loc["crisis_2008_2010 (t 29-40)", "realized_to_predicted"] > 1.0
    assert regimes.loc["crisis_2008_2010 (t 29-40)", "provisioning_gap"] < 0.0


# ---------------------------------------------------------------------------
# 7. Climate-macro confounding audit (full synthetic + controlled unit proof)
# ---------------------------------------------------------------------------
def test_climate_confounding_collapses_under_recession_control_and_twfe(pipeline_results):
    tbl = pipeline_results["climate_confounding"]["confounding_table"]

    # Naive annual OLS and State-FE-only panel exhibit spurious positive slopes
    assert tbl.loc["annual_naive", "temp_coef"] > 0.80
    assert tbl.loc["panel_state_fe", "temp_coef"] > 0.50
    assert tbl.loc["panel_state_fe", "p_value"] < 0.05

    # Recession control and Two-Way Fixed Effects (State + Year FE) collapse the spurious slope
    assert abs(tbl.loc["annual_recession_ctrl", "temp_coef"]) < abs(tbl.loc["annual_naive", "temp_coef"])
    assert tbl.loc["annual_recession_ctrl", "p_value"] > 0.10
    assert abs(tbl.loc["panel_twfe_state_year", "temp_coef"]) < abs(tbl.loc["panel_state_fe", "temp_coef"])
    assert tbl.loc["panel_twfe_state_year", "p_value"] > 0.10


def test_controlled_confounding_exact_zero_structural_recovery():
    """Controlled synthetic mini-panel with exact 0.0 structural climate effect + cold recession shock."""
    rng = np.random.default_rng(123)
    states = [f"S{i:02d}" for i in range(30)]
    years = list(range(2001, 2016))

    rows = []
    for s_idx, st in enumerate(states):
        base_t = 45.0 + 0.7 * s_idx
        base_g = 2.0 + 0.05 * s_idx
        for yr in years:
            is_rec = int(yr in (2008, 2009))
            # Cold shock coincides with recession; true causal temp -> growth slope is strictly 0.0
            t_shock = -2.0 if is_rec else rng.normal(0.0, 0.4)
            g_shock = -5.0 if is_rec else rng.normal(0.0, 0.3)
            temp_f = base_t + t_shock + rng.normal(0.0, 0.25)
            growth_pct = base_g + g_shock + rng.normal(0.0, 0.25)
            rows.append(
                {
                    "state": st,
                    "year": yr,
                    "temp_F": temp_f,
                    "income_growth_pct": growth_pct,
                    "recession_2008_2009": is_rec,
                    "series_break_2013": int(yr == 2013),
                }
            )
    mp = pd.DataFrame(rows)
    ym = (
        mp.groupby("year", as_index=False)
        .agg(
            growth_pct=("income_growth_pct", "mean"),
            temp_national_F=("temp_F", "mean"),
            recession_2008_2009=("recession_2008_2009", "first"),
            series_break_2013=("series_break_2013", "first"),
        )
    )
    audit = audit_climate_confounding(mp, ym)
    tbl = audit["confounding_table"]

    # Naive OLS and State-FE are heavily positively biased (> +1.5)
    assert tbl.loc["annual_naive", "temp_coef"] > 1.5
    assert tbl.loc["panel_state_fe", "temp_coef"] > 1.5
    # Recession control and TWFE recover the true 0.0 slope within tight tolerance
    assert abs(tbl.loc["annual_recession_ctrl", "temp_coef"]) < 0.35
    assert abs(tbl.loc["panel_twfe_state_year", "temp_coef"]) < 0.20


# ---------------------------------------------------------------------------
# 8. 30-year hazard compounding identities, delta method & sensitivity checks
# ---------------------------------------------------------------------------
def test_delta_method_and_out_of_support_flags(synthetic_bundle, pipeline_results):
    proj = synthetic_bundle.climate_projections
    meta = synthetic_bundle.metadata

    # Verify exact delta-method conversion: base_obs_F + 1.8 * (cmip_C - base_cmip_C)
    expected_245_f = meta["base_obs_F_2001_2014"] + 1.8 * (proj["ssp245_C"] - meta["base_cmip_C_2001_2014"])
    expected_585_f = meta["base_obs_F_2001_2014"] + 1.8 * (proj["ssp585_C"] - meta["base_cmip_C_2001_2014"])
    assert np.allclose(proj["ssp245_F"], expected_245_f, rtol=0.0, atol=1e-12)
    assert np.allclose(proj["ssp585_F"], expected_585_f, rtol=0.0, atol=1e-12)

    # High emissions warms more than intermediate emissions by 2045
    assert proj.loc[proj["year"] == 2045, "ssp585_F"].iloc[0] > proj.loc[proj["year"] == 2045, "ssp245_F"].iloc[0]

    # Out-of-support flags strictly match historical temperature boundaries
    ts_245 = pipeline_results["term_structure"]["ssp245"]
    expected_oos = (ts_245["temp_F"] > meta["hist_temp_max_F"]) | (ts_245["temp_F"] < meta["hist_temp_min_F"])
    assert ts_245["out_of_support"].equals(expected_oos)
    assert int(ts_245["out_of_support"].sum()) > 0


def test_hazard_compounding_identities_and_sensitivities(pipeline_results):
    ts_res = pipeline_results["term_structure"]
    sens = ts_res["sensitivity"]

    for key in ["ssp245", "ssp585", "ssp245_recession_controlled"]:
        df = ts_res[key]
        assert len(df) == 30
        assert list(df["year"]) == list(range(2016, 2046))

        # Exact annualization: PD_annual = 1 - (1 - PD_q)^4
        expected_ann = 1.0 - (1.0 - df["pd_q"]) ** 4
        assert np.allclose(df["pd_annual"], expected_ann, rtol=0.0, atol=1e-12)

        # Survival recursion, marginal PD, and cumulative PD identities
        expected_surv = (1.0 - df["pd_annual"]).cumprod()
        assert np.allclose(df["survival"], expected_surv, rtol=0.0, atol=1e-12)

        prev_surv = np.concatenate(([1.0], expected_surv.to_numpy()[:-1]))
        expected_marg = df["pd_annual"].to_numpy() * prev_surv
        assert np.allclose(df["pd_marginal"], expected_marg, rtol=0.0, atol=1e-12)
        assert np.allclose(df["pd_cum"], 1.0 - df["survival"], rtol=0.0, atol=1e-12)
        assert math.isclose(float(df["pd_marginal"].sum()), float(df["pd_cum"].iloc[-1]), rel_tol=0.0, abs_tol=1e-12)

        # Monotonicity and bounds
        assert np.all(np.diff(df["pd_cum"].to_numpy()) >= 0.0)
        assert df["pd_cum"].between(0.0, 1.0).all()

        # Conditional annual EL identity
        assert np.allclose(df["el_annual_cond"], df["pd_annual"] * df["lgd_mtm"], rtol=0.0, atol=1e-12)

    # Sensitivity checks: recession control shrinks spurious PD drop; full-sample LTV lowers 2016 LGD
    assert sens["ssp245_rec_ctrl_pd_drop_2016_2045_pp"] < sens["ssp245_naive_pd_drop_2016_2045_pp"]
    assert sens["ssp245_lgd_mtm_2016_full_sample_ltv"] < sens["ssp245_lgd_mtm_2016"]


def test_cli_runner_serialization_and_markdown_output(tmp_path):
    """End-to-end smoke test for examples/run_pipeline.py JSON & Markdown generation."""
    import importlib.util
    import json
    import pathlib

    runner_path = pathlib.Path(__file__).resolve().parents[1] / "examples" / "run_pipeline.py"
    spec = importlib.util.spec_from_file_location("run_pipeline_mod", runner_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)

    small_res = run_full_pipeline(seed=42, n_loans=400)
    summary = mod._serialize_summary(small_res)
    md = mod.format_markdown_report(summary)

    # Verify JSON round-trip and key report sections
    json_path = tmp_path / "summary.json"
    json_path.write_text(json.dumps(summary), encoding="utf-8")
    reloaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert reloaded["metadata"]["n_loans_generated"] == 400
    assert "## 5. Climate-Macro Confounding Falsification Audit" in md
    assert "panel_twfe_state_year" in md

