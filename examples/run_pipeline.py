#!/usr/bin/env python3
"""End-to-end runner for the sanitized Mortgage Credit Risk & Climate Confounding pipeline.

Usage:
    PYTHONPATH=src python3 examples/run_pipeline.py
    PYTHONPATH=src python3 examples/run_pipeline.py --seed 42 --n-loans 3000 --json-out /tmp/summary.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Dict

# Allow running directly without editable install
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from credit_climate.models import run_full_pipeline  # noqa: E402


def _serialize_summary(results: Dict[str, Any]) -> Dict[str, Any]:
    """Convert pipeline DataFrames and model objects into clean JSON-serializable summary metrics."""
    pd_models = results["pd"]["models"]
    lgd_models = results["lgd"]["models"]

    pd_coefs = {
        name: {
            k: {
                "coef": float(mod.params[k]),
                "std_err": float(mod.bse[k]),
                "p_value": float(mod.pvalues[k]),
            }
            for k in mod.params.index
        }
        for name, mod in pd_models.items()
    }

    lgd_coefs = {
        name: {
            k: {
                "coef": float(mod.params[k]),
                "std_err": float(mod.bse[k]),
                "p_value": float(mod.pvalues[k]),
            }
            for k in mod.params.index
        }
        for name, mod in lgd_models.items()
        if name.startswith("lgd_")
    }

    ts_245 = results["term_structure"]["ssp245"]
    key_years = ts_245.loc[ts_245["year"].isin([2016, 2020, 2030, 2040, 2045])].to_dict(
        orient="records"
    )

    return {
        "metadata": results["metadata"],
        "macro_audit": results["macro_audit"],
        "pd_metrics": results["pd"]["metrics"].reset_index().to_dict(orient="records"),
        "pd_coefs": pd_coefs,
        "pd_odds_ratios": results["pd"]["odds_ratios"],
        "pd_subperiod_dynamics": results["pd"]["subperiod_dynamics"].reset_index().to_dict(orient="records"),
        "pd_peak_actual_default_rate": results["pd"]["peak_actual_default_rate"],
        "pd_peak_actual_default_time": results["pd"]["peak_actual_default_time"],
        "lgd_comparison": results["lgd"]["comparison"].reset_index().to_dict(orient="records"),
        "lgd_coefs": lgd_coefs,
        "lgd_collinearity": results["lgd"]["collinearity"],
        "lgd_resolution_channel": {
            k: (v.reset_index().to_dict(orient="records") if k == "bucket_summary" else v)
            for k, v in results["lgd"]["resolution_channel"].items()
        },
        "lgd_imputation_hygiene": results["lgd"]["imputation_hygiene"],
        "expected_loss_summary": results["expected_loss"]["summary"],
        "expected_loss_regimes": results["expected_loss"]["regime_procyclicality"]
        .reset_index()
        .to_dict(orient="records"),
        "climate_confounding": {
            "temp_year_corr_2001_2015": results["climate_confounding"]["temp_year_corr_2001_2015"],
            "share_states_colder_2008": results["climate_confounding"]["share_states_colder_2008"],
            "share_states_colder_2009": results["climate_confounding"]["share_states_colder_2009"],
            "coldest_years": results["climate_confounding"]["coldest_years"].to_dict(orient="records"),
            "confounding_table": results["climate_confounding"]["confounding_table"]
            .reset_index()
            .to_dict(orient="records"),
        },
        "term_structure_sensitivity": results["term_structure"]["sensitivity"],
        "term_structure_ssp245_key_years": key_years,
    }


def format_markdown_report(summary: Dict[str, Any]) -> str:
    """Render a concise Markdown verification report from the serialized summary."""
    meta = summary["metadata"]
    macro = summary["macro_audit"]
    pd_or = summary["pd_odds_ratios"]
    coll = summary["lgd_collinearity"]
    res_ch = summary["lgd_resolution_channel"]
    imp = summary["lgd_imputation_hygiene"]
    el_sum = summary["expected_loss_summary"]
    cc = summary["climate_confounding"]
    sens = summary["term_structure_sensitivity"]

    lines = [
        "# Synthetic Mortgage Credit Risk & Climate Confounding Verification Summary",
        "",
        "## 1. Synthetic Panel & Borrower-Grouped Split",
        f"- Seed: `{meta['seed']}` | Loans: `{meta['n_loans_generated']}` "
        f"(Train `{meta['n_train_loans']}` loans / `{meta['n_train_rows']}` rows; "
        f"Test `{meta['n_test_loans']}` loans / `{meta['n_test_rows']}` rows; zero loan overlap)",
        f"- Total Loan-Quarters: `{meta['n_loan_quarters']}` | Defaults: `{meta['n_defaults']}` "
        f"({100.0 * meta['n_defaults'] / meta['n_loan_quarters']:.2f}% quarterly rate)",
        f"- Macro Panel: `{macro['n_states']}` states x 15 years (`{macro['n_state_years']}` rows) | "
        f"Interpolated cells: `{macro['n_interpolated']}`",
        f"- Cross-State Income CV: `{macro['cv_min']:.3f}` to `{macro['cv_max']:.3f}` | "
        f"2001 vs. 2015 Rank Corr: `{macro['rank_corr_2001_2015']:.3f}`",
        f"- Mean Nominal Growth: `{macro['mean_annual_growth_pct']:.2f}%` "
        f"(Std `{macro['std_annual_growth_pct']:.2f}%`) | "
        f"Lag-1 Growth Autocorr: `{macro['mean_lag1_growth_autocorr']:.3f}`",
        f"- Negative Growth Share: Overall `{100.0 * macro['negative_growth_share_overall']:.1f}%` | "
        f"2008 `{100.0 * macro['negative_growth_share_2008']:.1f}%` | "
        f"2009 `{100.0 * macro['negative_growth_share_2009']:.1f}%` | "
        f"2013 Series-Break Delta: `{macro['series_break_2013_delta_pp']:+.2f} pp`",
        "",
        "## 2. PD Models (Binomial Logit — Origination vs. Macro-Augmented)",
        "| Model | AUC Train | AUC Test | Gini Test | Brier Test | AIC Train | McFadden R2 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["pd_metrics"]:
        lines.append(
            f"| `{row['model']}` | {row['auc_train']:.4f} | {row['auc_test']:.4f} | "
            f"{row['gini_test']:.4f} | {row['brier_test']:.5f} | {row['aic_train']:.1f} | "
            f"{row['mcfadden_r2']:.4f} |"
        )
    lines.extend(
        [
            "",
            f"- Odds Ratios (Macro Model): FICO +100 -> `{pd_or['macro_fico_plus_100']:.3f}`, "
            f"LTV +10pp -> `{pd_or['macro_ltv_plus_10pp']:.3f}`, "
            f"Income Growth +1pp -> `{pd_or['macro_income_growth_plus_1pp']:.3f}`",
            "",
            "| Sub-Period | Avg PD (Baseline) | Avg PD (Macro) | Actual Default Rate | Avg FICO |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in summary["pd_subperiod_dynamics"]:
        lines.append(
            f"| {row['window']} | {row['avg_pd_baseline']:.4f} | {row['avg_pd_macro']:.4f} | "
            f"{row['avg_actual_default_rate']:.4f} | {row['avg_fico_orig']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 3. LGD Models, Collinearity & Resolution-Duration Channel",
            "| Model | N Train | N Test | R2 | Adj R2 | AIC | RMSE Train | RMSE Test |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary["lgd_comparison"]:
        lines.append(
            f"| `{row['model']}` | {row['n_train']} | {row['n_test']} | {row['r_squared']:.4f} | "
            f"{row['adj_r_squared']:.4f} | {row['aic']:.1f} | {row['rmse_train']:.4f} | "
            f"{row['rmse_test']:.4f} |"
        )

    lines.extend(
        [
            "",
            f"- Collinearity (`ltv_orig` vs. `ltv_current`): r = `{coll['corr_ltv_orig_ltv_current']:.3f}`, "
            f"VIF(`ltv_orig`) = `{coll['vif_ltv_orig']:.2f}`, VIF(`ltv_current`) = `{coll['vif_ltv_current']:.2f}`",
            f"- `ltv_orig` attenuation: `{coll['ltv_orig_coef_baseline']:+.4f}` (p=`{coll['ltv_orig_pval_baseline']:.4f}`) "
            f"-> `{coll['ltv_orig_coef_with_mtm']:+.4f}` (p=`{coll['ltv_orig_pval_with_mtm']:.4f}`) once `ltv_current` "
            f"(`{coll['ltv_current_coef']:+.4f}`, p=`{coll['ltv_current_pval']:.4f}`) enters; "
            f"`investor_flag` = `{coll['investor_coef']:+.4f}` (p=`{coll['investor_pval']:.4f}`)",
            f"- Income level (`log_income`): `{coll['log_income_coef']:+.4f}` (p=`{coll['log_income_pval']:.4f}`); "
            f"+10% state income -> `{coll['lgd_change_for_10pct_higher_income']:+.4f}` LGD",
            f"- Zero-LGD cure share: `{100.0 * res_ch['zero_lgd_cure_share']:.1f}%` | "
            f"Resolution quarters on `log_income` (HC1): `{res_ch['res_on_log_income_coef']:.2f}` "
            f"(p=`{res_ch['res_on_log_income_pval_hc1']:.4f}`), Year FE: "
            f"`{res_ch['res_on_log_income_year_fe_coef']:.2f}` "
            f"(p=`{res_ch['res_on_log_income_year_fe_pval_hc1']:.4f}`)",
            f"- Prediction-only LTV fill: `{imp['n_missing_ltv_filled_for_prediction']}` rows filled with train median "
            f"`{imp['ltv_train_median_fill']:.2f}` | Observed LGD > 1: `{imp['observed_defaults_lgd_gt_1']}`",
            "",
            "| Resolution Bucket | Mean LGD | Defaults |",
            "|---|---:|---:|",
        ]
    )
    for row in res_ch["bucket_summary"]:
        lines.append(f"| {row['res_bucket']} | {row['mean_lgd']:.4f} | {row['n_defaults']} |")

    lines.extend(
        [
            "",
            "## 4. Point-in-Time Expected Loss & IFRS 9 Regime Procyclicality",
            f"- Mean Quarterly EL (bounded): `{el_sum['mean_quarterly_el_bounded']:.5f}` "
            f"(raw: `{el_sum['mean_quarterly_el_raw']:.5f}`; annualized: `{100.0 * el_sum['annualized_el_bounded']:.2f}%`) "
            f"vs. Mean Realized Loss: `{el_sum['mean_quarterly_realized_loss']:.5f}`",
            f"- Peak Realized Loss: `{el_sum['peak_realized_loss_value']:.5f}` at `t={el_sum['peak_realized_loss_time']}` | "
            f"Early Sample Size (`t=1..12`): `{el_sum['min_loans_early_t1_t12']}..{el_sum['max_loans_early_t1_t12']}` "
            f"vs. Peak `{el_sum['peak_loans_per_period']}` at `t={el_sum['peak_loans_time']}`",
            "",
            "| Regime | Avg Predicted EL | Avg Realized Loss | Realized / Predicted | Provisioning Gap |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in summary["expected_loss_regimes"]:
        lines.append(
            f"| {row['regime']} | {row['avg_predicted_el']:.5f} | {row['avg_realized_loss']:.5f} | "
            f"{row['realized_to_predicted']:.3f} | {row['provisioning_gap']:+.5f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Climate-Macro Confounding Falsification Audit",
            f"- True Synthetic Structural Slope: `{meta['true_structural_temp_slope']:.2f}` | "
            f"Temp-Year Corr (2001-2015): `{cc['temp_year_corr_2001_2015']:+.3f}`",
            f"- Share of States Colder than Own Mean: 2008 `{100.0 * cc['share_states_colder_2008']:.1f}%`, "
            f"2009 `{100.0 * cc['share_states_colder_2009']:.1f}%`",
            "",
            "| Specification | Temp Coef | Std Err | p-value | R2 | N |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in cc["confounding_table"]:
        lines.append(
            f"| `{row['specification']}` | {row['temp_coef']:+.4f} | {row['std_err']:.4f} | "
            f"{row['p_value']:.4f} | {row['r_squared']:.4f} | {row['nobs']} |"
        )

    lines.extend(
        [
            "",
            "## 6. 30-Year Climate Term Structure & Extrapolation Sensitivity (2016-2045)",
            f"- Representative Borrower: FICO `{sens['representative_borrower']['fico_orig']:.1f}`, "
            f"Orig LTV `{sens['representative_borrower']['ltv_orig']:.1f}%`, "
            f"Default-Sample Median Current LTV `{sens['representative_borrower']['ltv_current']:.1f}%` "
            f"(Full-Sample Median `{sens['full_sample_median_ltv_current']:.1f}%`), Investor `0`",
            f"- Historical Temp Support (2001-2015): `[{meta['hist_temp_min_F']:.2f}, {meta['hist_temp_max_F']:.2f}] F`",
            f"- Out-of-Support Projected Years: SSP2-4.5 `{sens['ssp245_out_of_support_years']}/30`, "
            f"SSP5-8.5 `{sens['ssp585_out_of_support_years']}/30`",
            f"- SSP2-4.5 Naive Path: Annual PD `{100.0 * sens['ssp245_pd_annual_2016']:.2f}%` (2016) -> "
            f"`{100.0 * sens['ssp245_pd_annual_2045']:.2f}%` (2045), "
            f"30y Cumulative PD `{100.0 * sens['ssp245_pd_cum_30y']:.2f}%`, "
            f"LGD `{100.0 * sens['ssp245_lgd_mtm_2016']:.2f}%` -> `{100.0 * sens['ssp245_lgd_mtm_2045']:.2f}%`",
            f"- Recession-Control Sensitivity (SSP2-4.5): 2016->2045 Annual PD drop shrinks from "
            f"`{sens['ssp245_naive_pd_drop_2016_2045_pp']:.2f} pp` (naive) to "
            f"`{sens['ssp245_rec_ctrl_pd_drop_2016_2045_pp']:.2f} pp` (recession-controlled)",
            f"- LTV-Basis Sensitivity (2016 LGD): Default-Sample Median `{100.0 * sens['ssp245_lgd_mtm_2016']:.2f}%` "
            f"-> Full-Sample Median `{100.0 * sens['ssp245_lgd_mtm_2016_full_sample_ltv']:.2f}%`",
            f"- Cohort Concentration: `{sens['loans_entered_2005_2008']}/{sens['loans_total']}` loans entered in 2005-2008 "
            f"(avg quarterly default rate `{100.0 * sens['avg_quarterly_default_rate']:.2f}%`)",
            "",
            "| Year | Temp (F) | Out-of-Support | Growth (%) | PD (q) | PD (ann) | PD (cum) | LGD (MTM) | Cond EL (ann) |",
            "|---:|---:|:---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary["term_structure_ssp245_key_years"]:
        flag = "YES" if row["out_of_support"] else "no"
        lines.append(
            f"| {int(row['year'])} | {row['temp_F']:.2f} | {flag} | {row['growth_pct']:.2f} | "
            f"{row['pd_q']:.5f} | {row['pd_annual']:.5f} | {row['pd_cum']:.5f} | "
            f"{row['lgd_mtm']:.5f} | {row['el_annual_cond']:.5f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the sanitized synthetic mortgage credit & climate confounding pipeline."
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument("--n-loans", type=int, default=3000, help="Number of synthetic loans (default: 3000)")
    parser.add_argument("--json-out", type=pathlib.Path, default=None, help="Optional JSON output path")
    parser.add_argument("--md-out", type=pathlib.Path, default=None, help="Optional Markdown output path")
    args = parser.parse_args()

    results = run_full_pipeline(seed=args.seed, n_loans=args.n_loans)
    summary = _serialize_summary(results)
    md_report = format_markdown_report(summary)

    print(md_report)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_report, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
