"""Deterministic synthetic data generator for mortgage credit risk & climate stress testing.

All series are 100% synthetically generated via NumPy's PCG64 generator (default seed=42).
No proprietary or restricted loan-level datasets are read or redistributed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd

# 49 contiguous/continental U.S.-style state codes for balanced state-year panels (49 x 15 = 735).
STATE_CODES: Tuple[str, ...] = (
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA",
    "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA",
    "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM",
    "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD",
    "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
)

# Representative latitude-like climate band (0 = cool northern tier, 1 = warm southern tier)
_WARM_STATES = {"FL", "TX", "LA", "AZ", "MS", "AL", "GA", "SC", "CA", "NV", "NM", "AR", "OK", "NC", "TN"}
_COOL_STATES = {"AK", "ND", "MN", "ME", "MT", "WY", "VT", "NH", "WI", "SD", "ID", "MI", "NY", "IA", "WA"}
_CYCLICAL_HOUSING_STATES = {"NV", "FL", "AZ", "CA", "MI", "GA", "OH", "IL"}


@dataclass(frozen=True)
class SyntheticCreditClimateBundle:
    """Container holding all synthetic datasets for the end-to-end pipeline."""

    income_wide: pd.DataFrame          # Index: state, Columns: 2000..2015 nominal median income (USD)
    macro_panel: pd.DataFrame          # State-year panel (2001..2015): income, growth, temp_F, recession
    yearly_macro: pd.DataFrame         # National annual series (2001..2015): growth_pct, temp_national_F
    climate_projections: pd.DataFrame  # 2015..2045 CMIP-style C + delta-method F for SSP2-4.5 & SSP5-8.5
    loan_panel: pd.DataFrame           # Loan-quarter mortgage panel (time=1..60 -> 2001-Q1..2015-Q4)
    metadata: dict                     # DGP parameters and baseline constants


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _generate_macro_and_climate(
    rng: np.random.Generator,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Generate synthetic state income (2000-2015), temperature (2001-2015), and 2016-2045 scenarios.

    Crucially, the true structural effect of temperature on income growth is ZERO.
    However, 2008 and 2009 experience a synchronous nationwide cold anomaly coinciding with
    the macroeconomic recession, reproducing the exact confounding trap audited downstream.
    """
    years_all = np.arange(2000, 2016)
    years_obs = np.arange(2001, 2016)
    n_states = len(STATE_CODES)

    # State-level persistent characteristics
    base_income_2000 = rng.uniform(31_500.0, 54_000.0, size=n_states)
    state_drift = rng.uniform(0.017, 0.032, size=n_states)
    housing_beta = np.array(
        [1.45 if s in _CYCLICAL_HOUSING_STATES else rng.uniform(0.75, 1.15) for s in STATE_CODES]
    )

    # Common annual macro log-growth shocks for 2001..2015 (index 0..14)
    # Includes GFC recession in 2008-2009 and a definitional survey redesign jump in 2013
    common_macro_growth = np.array([
        -0.008,  # 2001 mild slowdown
        -0.002,  # 2002
         0.012,  # 2003
         0.018,  # 2004
         0.025,  # 2005
         0.028,  # 2006
         0.022,  # 2007
        -0.022,  # 2008 recession year 1
        -0.044,  # 2009 recession trough
        -0.004,  # 2010 weak recovery
         0.004,  # 2011
         0.016,  # 2012
         0.034,  # 2013 includes +2.0pp survey redesign measurement break
         0.011,  # 2014
         0.024,  # 2015
    ])

    # Build latent true log-income levels, then add transitory CPS-like survey sampling noise
    # Transitory level noise naturally creates negative lag-1 autocorrelation in annual growth rates.
    latent_log_inc = np.zeros((n_states, len(years_all)))
    latent_log_inc[:, 0] = np.log(base_income_2000)

    for idx, yr in enumerate(years_obs):
        shock = common_macro_growth[idx]
        is_recession = yr in (2008, 2009)
        state_scale = housing_beta if is_recession else np.ones(n_states)
        idio_perm = rng.normal(0.0, 0.012, size=n_states)
        # Note: true temperature effect on income is strictly 0.0
        latent_log_inc[:, idx + 1] = latent_log_inc[:, idx] + state_drift + state_scale * shock + idio_perm

    # Add transitory sampling error (~2.6% std in log level)
    survey_noise = rng.normal(0.0, 0.026, size=(n_states, len(years_all)))
    obs_income = np.round(np.exp(latent_log_inc + survey_noise), 0)

    income_wide = pd.DataFrame(obs_income, index=list(STATE_CODES), columns=years_all)
    income_wide.index.name = "state"

    # Compute annual growth rates (2001..2015 using 2000 as base)
    growth_wide = income_wide.pct_change(axis=1).loc[:, 2001:2015]

    # Generate state baseline annual temperatures (Fahrenheit)
    state_base_temp = np.array([
        rng.uniform(61.5, 69.5) if s in _WARM_STATES
        else rng.uniform(38.0, 46.5) if s in _COOL_STATES
        else rng.uniform(48.0, 58.0)
        for s in STATE_CODES
    ])
    # Center national baseline near 53.3 F
    state_base_temp = state_base_temp - state_base_temp.mean() + 53.30

    # National weather anomalies (2001..2015):
    # Near-zero linear trend across 2001-2015, with synchronous cold anomalies in 2008 & 2009
    nat_temp_anomaly = np.array([
         0.35,  # 2001
         0.20,  # 2002
         0.05,  # 2003
        -0.10,  # 2004
         0.45,  # 2005
         0.95,  # 2006
         0.40,  # 2007
        -1.30,  # 2008 cold + recession coincidence
        -1.18,  # 2009 cold + recession coincidence
        -0.25,  # 2010
        -0.15,  # 2011
         1.65,  # 2012 warm year
        -0.82,  # 2013 cool year + survey break
        -0.45,  # 2014
         0.55,  # 2015
    ])

    state_temp_records = []
    for s_idx, st in enumerate(STATE_CODES):
        for y_idx, yr in enumerate(years_obs):
            # Small state-level weather deviation so >90% of states are colder than average in 2008-09
            temp_f = state_base_temp[s_idx] + nat_temp_anomaly[y_idx] + rng.normal(0.0, 0.42)
            inc_val = float(income_wide.loc[st, yr])
            gr_val = float(growth_wide.loc[st, yr])
            state_temp_records.append(
                {
                    "state": st,
                    "year": int(yr),
                    "income": inc_val,
                    "log_income": float(np.log(inc_val)),
                    "income_growth": gr_val,
                    "income_growth_pct": 100.0 * gr_val,
                    "temp_F": float(temp_f),
                    "recession_2008_2009": int(yr in (2008, 2009)),
                    "series_break_2013": int(yr == 2013),
                }
            )

    macro_panel = pd.DataFrame(state_temp_records)

    yearly_macro = (
        macro_panel.groupby("year", as_index=False)
        .agg(
            income_mean=("income", "mean"),
            income_growth_mean=("income_growth", "mean"),
            growth_pct=("income_growth_pct", "mean"),
            temp_national_F=("temp_F", "mean"),
            recession_2008_2009=("recession_2008_2009", "first"),
            series_break_2013=("series_break_2013", "first"),
        )
        .sort_values("year")
        .reset_index(drop=True)
    )

    # Synthetic CMIP6-like ensemble medians (Celsius) for historical 2001-2014 & future 2015-2045
    cmip_hist_years = np.arange(2001, 2015)
    cmip_hist_c = 10.35 + 0.025 * (cmip_hist_years - 2007.5) + rng.normal(0.0, 0.08, size=len(cmip_hist_years))
    base_cmip_c = float(cmip_hist_c.mean())
    base_obs_f = float(
        yearly_macro.loc[yearly_macro["year"].between(2001, 2014), "temp_national_F"].mean()
    )

    proj_years = np.arange(2015, 2046)
    t_step = proj_years - 2015
    # SSP2-4.5: ~+1.65 C warming over 2015-2045 (+2.97 F relative to 2001-2014 baseline)
    # SSP5-8.5: ~+2.25 C warming over 2015-2045 (+4.05 F relative to 2001-2014 baseline)
    ssp245_c = base_cmip_c + 0.28 + 0.044 * t_step + 0.00018 * (t_step ** 2) + rng.normal(0.0, 0.03, size=len(proj_years))
    ssp585_c = base_cmip_c + 0.34 + 0.052 * t_step + 0.00055 * (t_step ** 2) + rng.normal(0.0, 0.03, size=len(proj_years))

    # Delta-method conversion to observed Fahrenheit baseline:
    # T_proj_F = T_obs_base_F + 1.8 * (T_cmip_C - T_cmip_base_C)
    ssp245_f = base_obs_f + 1.8 * (ssp245_c - base_cmip_c)
    ssp585_f = base_obs_f + 1.8 * (ssp585_c - base_cmip_c)

    climate_projections = pd.DataFrame(
        {
            "year": proj_years.astype(int),
            "ssp245_C": ssp245_c,
            "ssp585_C": ssp585_c,
            "ssp245_F": ssp245_f,
            "ssp585_F": ssp585_f,
        }
    )

    meta = {
        "base_cmip_C_2001_2014": base_cmip_c,
        "base_obs_F_2001_2014": base_obs_f,
        "hist_temp_min_F": float(yearly_macro["temp_national_F"].min()),
        "hist_temp_max_F": float(yearly_macro["temp_national_F"].max()),
        "true_structural_temp_slope": 0.0,
    }
    return income_wide, macro_panel, yearly_macro, climate_projections, meta


def _generate_loan_panel(
    rng: np.random.Generator,
    macro_panel: pd.DataFrame,
    n_loans: int = 3000,
) -> pd.DataFrame:
    """Generate a deterministic synthetic loan-quarter mortgage panel (time=1..60).

    Models:
    - Crisis-vintage entry concentration (heavily weighted toward 2005-2008 originations)
    - Counter-cyclical origination FICO mix shift (crisis-era cohorts have higher avg FICO)
    - Regional HPI cycle driving dynamic mark-to-market LTV (`ltv_current`)
    - Binomial default hazard driven by FICO, origination LTV, state income growth, and macro stress
    - Defaulted-loan LGD driven by mark-to-market LTV, investor status, income level/growth,
      cure probability (zero LGD), and foreclosure resolution duration (`resolution_quarters`)
    """
    # Lookup maps for (state, year) -> income, log_income, income_growth_pct
    macro_lookup = macro_panel.set_index(["state", "year"])[
        ["income", "log_income", "income_growth", "income_growth_pct"]
    ]

    # Regional quarterly HPI paths (time=1..60, base 100 at t=1)
    times = np.arange(1, 61)
    base_hpi = np.ones(60)
    for idx, t in enumerate(times):
        if t <= 24:      # 2001-2006 housing boom
            base_hpi[idx] = 100.0 * (1.015 ** (t - 1))
        elif t <= 40:    # 2007-2010 housing downturn
            peak = 100.0 * (1.015 ** 23)
            drop_frac = (t - 24) / 16.0
            base_hpi[idx] = peak * (1.0 - 0.27 * np.sin(0.5 * np.pi * drop_frac))
        else:            # 2011-2015 gradual recovery
            trough = 100.0 * (1.015 ** 23) * 0.73
            base_hpi[idx] = trough * (1.011 ** (t - 40))

    state_hpi = {}
    for st in STATE_CODES:
        amp = 1.35 if st in _CYCLICAL_HOUSING_STATES else rng.uniform(0.70, 1.05)
        st_path = 100.0 + amp * (base_hpi - 100.0) + rng.normal(0.0, 1.5, size=60)
        state_hpi[st] = np.maximum(st_path, 45.0)

    # Quarterly unobserved macro credit stress (drives IFRS 9 procyclicality gap)
    macro_stress = np.zeros(60)
    for idx, t in enumerate(times):
        if 1 <= t <= 8:
            macro_stress[idx] = -0.45
        elif 9 <= t <= 24:     # Calm boom 2003-2006
            macro_stress[idx] = -0.60
        elif 25 <= t <= 28:    # Early stress 2007
            macro_stress[idx] = -0.05
        elif 29 <= t <= 40:    # Crisis peak 2008-2010
            # Bell-shaped peak around t=35..36 (2009-Q3/Q4)
            macro_stress[idx] = 0.58 + 0.48 * np.exp(-0.5 * ((t - 35.5) / 2.5) ** 2)
        else:                  # Post-crisis normalization 2011-2015
            macro_stress[idx] = -0.25

    # Loan entry quarters: ~8% in 2001-2004, ~78% in 2005-2008, ~14% in 2009-2013
    cohort_probs = np.zeros(52)  # start times 1..52
    cohort_probs[0:16] = 0.08 / 16.0
    cohort_probs[16:32] = 0.78 / 16.0
    cohort_probs[32:52] = 0.14 / 20.0
    cohort_probs /= cohort_probs.sum()

    # State population-like weights
    raw_w = rng.uniform(0.4, 2.5, size=len(STATE_CODES))
    for i, st in enumerate(STATE_CODES):
        if st in ("CA", "TX", "FL", "NY", "IL", "PA", "OH", "GA", "NC", "MI"):
            raw_w[i] *= 3.0
    state_probs = raw_w / raw_w.sum()

    start_times = rng.choice(np.arange(1, 53), size=n_loans, p=cohort_probs)
    loan_states = rng.choice(STATE_CODES, size=n_loans, p=state_probs)

    records = []
    for loan_idx in range(n_loans):
        loan_id = loan_idx + 1
        t0 = int(start_times[loan_idx])
        st = str(loan_states[loan_idx])

        # Slight FICO tightening for later cohorts (induces counter-cyclical origination-only PD drift)
        fico_mean = 656.0 if t0 <= 20 else 676.0
        fico_orig = float(np.clip(rng.normal(fico_mean, 58.0), 500.0, 820.0))
        ltv_orig = float(np.clip(rng.normal(80.0, 10.5), 50.0, 100.0))
        investor_flag = int(rng.random() < 0.14)

        # Planned horizon before prepayment/refinancing if no default occurs
        planned_dur = int(np.clip(rng.geometric(p=0.055), 3, 60 - t0 + 1))
        end_t = min(60, t0 + planned_dur - 1)
        hpi_orig = float(state_hpi[st][t0 - 1])

        for t in range(t0, end_t + 1):
            yr = 2001 + (t - 1) // 4
            row_m = macro_lookup.loc[(st, yr)]
            inc_val = float(row_m["income"])
            log_inc = float(row_m["log_income"])
            gr_val = float(row_m["income_growth"])
            gr_pct = float(row_m["income_growth_pct"])

            # Mark-to-market LTV: gradual balance amortization divided by local HPI appreciation
            age_q = t - t0
            amort_factor = max(0.72, 1.0 - 0.0038 * age_q)
            hpi_curr = float(state_hpi[st][t - 1])
            ltv_curr = float(np.clip(ltv_orig * amort_factor * (hpi_orig / hpi_curr) + rng.normal(0.0, 2.5), 25.0, 175.0))

            # Quarterly default probability
            lin_pred = (
                -2.38
                - 0.0046 * fico_orig
                + 0.0215 * ltv_orig
                - 0.0640 * gr_pct
                + macro_stress[t - 1]
            )
            p_def = float(_sigmoid(np.array([lin_pred]))[0])
            defaulted = int(rng.random() < p_def)

            lgd_val = np.nan
            res_q = np.nan
            if defaulted == 1:
                # Foreclosure resolution duration: faster in richer states, slower in crisis congestion
                crisis_delay = 1.6 if 29 <= t <= 40 else 0.0
                expected_res = 62.5 - 5.35 * log_inc + crisis_delay
                res_q = float(np.clip(np.round(rng.normal(expected_res, 2.3)), 1.0, 16.0))

                # Cure / self-sale probability (~20%, higher in higher-income states & lower LTV)
                p_cure = float(
                    _sigmoid(np.array([-11.5 + 1.15 * log_inc - 0.025 * ltv_curr]))[0]
                )
                if rng.random() < p_cure:
                    lgd_val = 0.0
                else:
                    # Non-zero realized LGD driven by mark-to-market LTV, investor status, income, and resolution delay
                    # Note: ltv_orig has zero direct structural effect once ltv_current is known,
                    # reproducing the collinearity attenuation when ltv_current enters the model.
                    raw_lgd = (
                        2.98
                        + 0.0042 * ltv_curr
                        + 0.125 * investor_flag
                        - 0.0110 * gr_pct
                        - 0.275 * log_inc
                        + 0.036 * res_q
                        + rng.normal(0.0, 0.24)
                    )
                    lgd_val = float(np.clip(raw_lgd, 0.02, 1.48))

            records.append(
                {
                    "loan_id": loan_id,
                    "time": t,
                    "year": yr,
                    "state": st,
                    "fico_orig": round(fico_orig, 1),
                    "ltv_orig": round(ltv_orig, 2),
                    "ltv_current": round(ltv_curr, 2),
                    "investor_flag": investor_flag,
                    "income": inc_val,
                    "log_income": log_inc,
                    "income_growth": gr_val,
                    "income_growth_pct": gr_pct,
                    "default_flag": defaulted,
                    "lgd": lgd_val,
                    "resolution_quarters": res_q,
                }
            )
            if defaulted == 1:
                # Loan exits after default
                break

    loan_df = pd.DataFrame(records)

    # Inject realistic small missingness (~0.1%) in ltv_current to exercise prediction-only imputation hygiene
    n_missing_ltv = max(15, int(round(0.001 * len(loan_df))))
    miss_idx = rng.choice(loan_df.index.to_numpy(), size=n_missing_ltv, replace=False)
    loan_df.loc[miss_idx, "ltv_current"] = np.nan

    return loan_df


def generate_synthetic_bundle(
    seed: int = 42,
    n_loans: int = 3000,
) -> SyntheticCreditClimateBundle:
    """Generate the complete deterministic synthetic dataset bundle.

    Parameters
    ----------
    seed:
        Random seed for exact reproducibility (default: 42).
    n_loans:
        Number of unique synthetic residential mortgages to simulate (default: 3000).
    """
    rng = np.random.default_rng(seed)
    income_wide, macro_panel, yearly_macro, climate_projections, meta = _generate_macro_and_climate(rng)
    loan_panel = _generate_loan_panel(rng, macro_panel, n_loans=n_loans)
    meta["seed"] = seed
    meta["n_loans_requested"] = n_loans
    meta["n_loans_generated"] = int(loan_panel["loan_id"].nunique())
    meta["n_loan_quarters"] = int(len(loan_panel))
    meta["n_defaults"] = int(loan_panel["default_flag"].sum())
    return SyntheticCreditClimateBundle(
        income_wide=income_wide,
        macro_panel=macro_panel,
        yearly_macro=yearly_macro,
        climate_projections=climate_projections,
        loan_panel=loan_panel,
        metadata=meta,
    )
