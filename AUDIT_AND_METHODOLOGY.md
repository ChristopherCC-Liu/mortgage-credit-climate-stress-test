# Econometric Audit & Methodology Walkthrough

This document details the modeling specifications, validation controls, confounding falsification tests, and model-risk sensitivity disclosures implemented in `src/credit_climate/`. Every quantitative metric cited below comes directly from executing `PYTHONPATH=src python3 examples/run_pipeline.py` on the deterministic synthetic panel (`seed=42`, `n_loans=3000`).

---

## 1. Synthetic Panel Architecture & Leakage-Free Validation

### 1.1 Deterministic Synthetic Data Generating Process (`synthetic_data.py`)
Because restricted loan-level mortgage records cannot be redistributed publicly, the repository constructs a reproducible 60-quarter (`time = 1..60`, representing `2001-Q1` through `2015-Q4`) synthetic mortgage panel merged with a balanced 49-state annual macroeconomic and temperature panel (`735` state-years) and 30-year (`2016–2045`) climate trajectories:

- **Portfolio structure**: `3,000` unique loans yielding `33,652` loan-quarter observations and `1,049` defaults (`3.12%` quarterly default rate). Mirroring crisis-era securitized residential books, `2,335 / 3,000` loans (`77.8%`) enter the panel during `2005–2008`, while early quarters (`t = 1..12`) carry sparse active volumes (`15` to `129` loans vs. peak `1,424` loans at `t = 32`).
- **Known ground-truth climate neutrality**: In the synthetic DGP, the true structural slope of annual temperature on state income growth is explicitly `0.00`. However, `2008` and `2009` experience a synchronous nationwide cold anomaly coinciding with a sharp macroeconomic recession (`51.0%` of states experiencing negative nominal income growth in `2008`, rising to `79.6%` in `2009`). This creates a controlled testbed for econometric confounding falsification.

### 1.2 Borrower-Grouped Train/Test Splitting (`split_by_borrower`)
Random row-level splitting on panel credit data leaks borrower identity and serial correlation across quarters, artificially inflating out-of-sample AUC and deflating RMSE. To prevent cross-quarter leakage:

1. Unique `loan_id` values are sorted prior to deterministic permutation (`np.random.default_rng(seed)`), guaranteeing invariance to input row order.
2. Loans are partitioned `80% / 20%` (`2,400` train loans / `26,917` rows; `600` test loans / `6,735` rows).
3. Runtime assertions verify both `train_ids.isdisjoint(test_ids)` and exact row conservation (`len(train) + len(test) == len(full)`).

---

## 2. Macro Panel Hygiene: Series Breaks & Measurement Attenuation

Before merging regional income growth into quarterly loan records (mapping `year = 2001 + (time - 1) // 4` and assigning annual growth across all four quarters of the calendar year), `audit_macro_panel` checks three data-quality properties:

1. **Interpolation transparency**: The 2000–2015 state income matrix is explicitly reindexed and linearly interpolated (`0` cells required filling on the complete synthetic grid).
2. **Relative cross-state dispersion**: Nominal mean income rises from `$44,417` (`2001`) to `$69,647` (`2015`), stalling during the crisis (`$56,813` in `2008` -> `$55,102` in `2009`). While dollar standard deviation expands alongside levels, the coefficient of variation (`std / mean`) remains tightly bounded between `0.146` and `0.168`, and 2001-vs-2015 state rank correlation is `0.823`, confirming persistent cross-regional hierarchy.
3. **Sampling-noise attenuation & 2013 series break**:
   - Within-state lag-1 growth autocorrelation averages `-0.178`, reflecting transitory state-level survey sampling noise (a classic errors-in-variables mechanism that attenuates OLS/logit income-growth slopes toward zero).
   - A synthetic 2013 survey-redesign jump produces a `+1.42 pp` delta relative to surrounding post-crisis years (`2013` mean growth `5.70%` vs. `4.28%` across `2011, 2012, 2014, 2015`). Treating such definitional breaks as genuine economic expansion contaminates macro regressions if left unflagged.

---

## 3. Probability of Default (PD) Modeling & Counter-Cyclical Mix Drift

Two Binomial Logit GLMs are estimated strictly on training loans (`N = 26,917`) and evaluated on unseen test loans (`N = 6,735`):

| Model | AUC (Train) | AUC (Test) | Gini (Test) | Brier (Test) | AIC (Train) | McFadden $R^2$ |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_origination` (`fico_orig + ltv_orig`) | `0.5940` | `0.5910` | `0.1821` | `0.02886` | `7,445.5` | `0.0124` |
| `macro_augmented` (`+ income_growth_pct`) | `0.6841` | `0.7020` | `0.4041` | `0.02829` | `7,163.0` | `0.0502` |

### Key Findings
- **Economic magnitudes (Macro Model)**:
  - `+100` FICO points cuts default odds by `34.3%` (`coef = -0.0042`, `p < 0.0001`, `OR = 0.657`).
  - `+10 pp` origination LTV raises default odds by `27.9%` (`coef = +0.0246`, `p < 0.0001`, `OR = 1.279`).
  - `+1 pp` state income growth lowers default odds by `11.4%` (`coef = -0.1208`, `p < 0.0001`, `OR = 0.886`).
- **Counter-cyclical origination-only drift**: Because origination covariates are frozen at underwriting, the baseline model responds only to active loan-mix shifts. As average origination FICO in the active book rises from `661.3` (`2001–2006`) to `674.9` (`2008–2010`), baseline predicted PD drifts *downward* (`3.28% -> 3.12%`) precisely when realized defaults surge from `1.34%` to `5.93%` (peaking at `8.51%` at `t = 36`). Adding state income growth raises crisis-window predicted PD to `4.28%`, restoring cycle responsiveness while still falling short of the full crisis peak.

---

## 4. Loss Given Default (LGD): Collinearity & Foreclosure Resolution Channel

LGD regressions are estimated strictly on defaulted observations (`default_flag == 1`). To guarantee apples-to-apples comparisons across nested specifications, `fit_lgd_models` aligns all three OLS models onto identical complete-case training (`N = 846`) and test (`N = 201`) default subsets:

| Model | $R^2$ | Adj. $R^2$ | AIC | RMSE (Train) | RMSE (Test) |
|---|---:|---:|---:|---:|---:|
| `lgd_baseline` (`fico_orig + ltv_orig + income_growth_pct`) | `0.0812` | `0.0779` | `558.3` | `0.3350` | `0.3403` |
| `lgd_plus_log_income` (`+ log_income`) | `0.1252` | `0.1211` | `518.7` | `0.3268` | `0.3318` |
| `lgd_collateral_mtm` (`+ ltv_current + investor_flag`) | `0.1209` | `0.1156` | `524.9` | `0.3277` | `0.3363` |

### 4.1 Collinearity Audit (`ltv_orig` vs. `ltv_current`)
- Origination LTV and mark-to-market LTV are strongly correlated (`r = 0.758`, `VIF(ltv_orig) = 2.45`, `VIF(ltv_current) = 2.57`).
- In `lgd_baseline`, `ltv_orig` carries a highly significant positive coefficient (`+0.0055`, `p < 0.0001`). Once mark-to-market `ltv_current` (`+0.0071`, `p < 0.0001`) and `investor_flag` (`+0.0965`, `p = 0.0027`) enter the regression, `ltv_orig` attenuates and loses statistical significance (`-0.0019`, `p = 0.2905`), confirming that post-origination collateral repricing—rather than historical underwriting leverage alone—governs foreclosure severity (consistent with Qi & Yang, 2009).

### 4.2 Income Level & Foreclosure Resolution-Duration Channel
Adding `log_income` yields a strong negative slope (`-0.4520`, `p < 0.0001`; `+10%` higher regional income reduces LGD by `4.31 pp`). Three mechanisms support this channel in the data:

1. **Cure / voluntary self-sale mass**: `27.7%` of defaults resolve with exactly zero LGD (`lgd == 0.0`).
2. **Resolution-delay severity escalation**: Mean realized LGD rises monotonically with foreclosure duration—from `0.2381` (`<=2 quarters`, `n = 161`), `0.3793` (`3–5 quarters`, `n = 415`), and `0.4519` (`6–8 quarters`, `n = 356`) to `0.6311` (`>8 quarters`, `n = 117`), reflecting accrued interest, taxes, property deterioration, and legal carrying costs (Cordell et al., 2015; Campbell et al., 2011).
3. **Faster resolution in higher-income states**: Regressing `resolution_quarters` on `log_income` with HC1 heteroskedasticity-robust standard errors yields `-5.76` quarters per log-income unit (`p < 0.0001`, or `-0.55` quarters per `+10%` income), remaining virtually unchanged after adding Year Fixed Effects (`-5.61`, `p < 0.0001`).

### 4.3 Prediction-Only Imputation & LGD Capping Hygiene
- `34` loan-quarter records carry missing `ltv_current`. Missing values are imputed **solely in the prediction-input copy** using the training-set median (`80.98`), verified via runtime assertion so the underlying DataFrame and fitted OLS parameters remain untouched.
- Realized LGD exceeds `1.0` on `47` defaults due to carrying and legal costs exceeding liquidation proceeds. Predicted LGD is bounded to `[0, 1]` as a reporting convention; uncapped and bounded mean quarterly EL agree to four decimal places (`0.01023` vs. `0.01023`).

---

## 5. Point-in-Time Expected Loss & IFRS 9 Procyclicality

Computing one-quarter Expected Loss (`EL = PD_macro * LGD_mtm`, `EAD = 1.0`) across all `60` quarters with strict full-coverage assertions produces an equal-weight quarterly mean EL of `0.01023` (`4.03%` annualized via `1 - (1 - EL_q)^4`) vs. a mean realized quarterly loss rate of `0.00865` (peaking at `0.04105` in `t = 35`, `2009-Q3`).

| Regime | Avg Predicted EL | Avg Realized Loss | Realized / Predicted | Provisioning Gap (`Pred - Real`) |
|---|---:|---:|---:|---:|
| Calm `2003–2007` (`t = 9–28`) | `0.00722` | `0.00362` | `0.501` | `+0.00360` (over-provisioned) |
| Calm `2003–2006` (`t = 9–24`) | `0.00693` | `0.00332` | `0.479` | `+0.00361` (over-provisioned) |
| Crisis `2008–2010` (`t = 29–40`) | `0.01968` | `0.02685` | `1.365` | `-0.00717` (under-provisioned) |
| Post-Crisis `2011–2015` (`t = 41–60`) | `0.00728` | `0.00309` | `0.425` | `+0.00419` (over-provisioned) |

In this controlled synthetic DGP—where state income growth is the sole time-varying macro predictor while unobserved local house-price collapses and credit-market liquidity stress are omitted—a bank provisioning from this single-driver model over-provisions in benign years and under-provisions precisely when crisis losses hit regulatory capital hardest. This synthetic demonstration illustrates the mechanism motivating IFRS 9's shift toward forward-looking, multi-driver lifetime expected credit losses once significant credit deterioration occurs (IASB, 2014; Abad & Suarez, 2017).

---

## 6. Climate-Macro Confounding Falsification Audit

A naive reduced-form approach to climate credit stress testing regresses historical annual income growth on annual mean temperature and feeds future warming projections through the fitted slope. On short historical windows (`2001–2015`), this procedure is severely vulnerable to **macro-weather coincidence**:

- **No secular warming trend inside the window**: National temperature correlates weakly and negatively with calendar year over `2001–2015` (`r = -0.121`), ruling out a simple warming-trend confound.
- **Synchronous cold-crisis coincidence**: `2008` (`51.97°F`, growth `+0.05%`) and `2009` (`52.13°F`, growth `-2.98%`) are the two coldest years in the 15-year window—with `100.0%` of states colder than their own 2001–2015 mean in both years—while simultaneously coinciding with the financial crisis trough.

| Specification | Temp Coef | Std Err | p-value | $R^2$ | N |
|---|---:|---:|---:|---:|---:|
| `annual_naive` (`growth_pct ~ temp_national_F`) | `+1.5738` | `0.7114` | `0.0455` | `0.2735` | `15` |
| `annual_recession_ctrl` (`+ recession_2008_2009`) | `+0.0958` | `0.6798` | `0.8902` | `0.6334` | `15` |
| `annual_ex_recession` (drop 2008–2009) | `+0.1406` | `0.6525` | `0.8334` | `0.0042` | `13` |
| `annual_ex_2013_break` (drop 2013) | `+2.1233` | `0.6423` | `0.0063` | `0.4767` | `14` |
| `annual_recession_and_break` (`+ recession + 2013`) | `+0.7235` | `0.7630` | `0.3634` | `0.6981` | `15` |
| `panel_pooled` (state-clustered SE) | `+0.0058` | `0.0087` | `0.5031` | `0.0001` | `735` |
| `panel_state_fe` (`+ C(state)`, clustered SE) | `+1.2163` | `0.1923` | `<0.0001` | `0.0663` | `735` |
| **`panel_twfe_state_year`** (`+ C(state) + C(year)`, clustered SE) | **`-0.0468`** | **`0.4423`** | **`0.9156`** | **`0.2665`** | **`735`** |
| `panel_state_fe_ex_recession` (drop 2008–2009, clustered SE) | `+0.0833` | `0.2646` | `0.7530` | `0.0184` | `637` |

### Audit Conclusion
In this synthetic DGP (constructed with a zero true climate slope and a recession-coincident cold shock in `2008–2009`), both `annual_naive` (`+1.5738`, `p = 0.0455`) and one-way `panel_state_fe` (`+1.2163`, `p < 0.0001`) produce statistically significant **spurious positive slopes**—falsely implying that warming boosts household income growth. Introducing either an explicit recession indicator (`+0.0958`, `p = 0.8902`) or **Two-Way Fixed Effects** (`C(state) + C(year)` absorbing common macroeconomic shocks, `-0.0468`, `p = 0.9156`) demonstrates how controlling for shared macro shocks collapses and falsifies the apparent positive climate effect. Furthermore, dropping the cool `2013` series-break year amplifies the naive annual bias to `+2.1233` (`p = 0.0063`), showing the severe fragility of `N = 15` annual climate regressions.

---

## 7. 30-Year Hazard Compounding Term Structure & Sensitivity Disclosures

Delta-method climate projections convert CMIP-style Celsius trajectories to the historical observed Fahrenheit baseline (`53.26°F`, `2001–2014`) via `T_proj_F = T_obs_base_F + 1.8 * (T_cmip_C - T_cmip_base_C)`. For a representative owner-occupied borrower (`fico_orig = 671.0`, `ltv_orig = 80.2%`, default-sample median `ltv_current = 87.7%`, `investor_flag = 0`), quarterly hazards are compounded annually as:

$$\text{PD}_{\text{annual}, t} = 1 - (1 - \text{PD}_{q, t})^4, \quad S_t = \prod_{k=1}^{t}(1 - \text{PD}_{\text{annual}, k}), \quad \text{PD}_{\text{cum}, t} = 1 - S_t$$

$$\text{PD}_{\text{marginal}, t} = \text{PD}_{\text{annual}, t} \cdot S_{t-1}, \quad \text{EL}_{\text{annual, cond}, t} = \text{PD}_{\text{annual}, t} \cdot \text{LGD}_t$$

### Mandatory Model-Risk Disclosures & Caveats
1. **Confounded warming benefit**: In this synthetic DGP (constructed with a zero true climate slope and a recession-coincident cold shock), feeding `SSP2-4.5` through the naive annual climate slope makes annual PD decline from `8.52%` (`2016`) to `5.27%` (`2045`, a `3.25 pp` drop) and LGD from `34.41%` to `29.17%`. Substituting the recession-controlled climate equation collapses the 30-year annual PD reduction to just `0.24 pp` (projected 2045 income growth drops from `8.19%` to `4.24%`), showing that over `90%` of the projected credit improvement in this simulation is an artifact of the `2008–2009` cold-crisis coincidence rather than a physical benefit of warming.
2. **Prepayment-free, seasoning-free upper-bound cumulative PD**: The 30-year cumulative PD reaches `88.04%` (`SSP2-4.5`) and `85.36%` (`SSP5-8.5`). This level must be interpreted strictly as a model-setting upper bound—not a realistic lifetime default forecast—because:
   - Competing risks (prepayment, refinancing, amortization-driven equity accumulation) and loan-age seasoning decay are held frozen for 30 years.
   - `2,335 / 3,000` loans entered the calibration panel during `2005–2008` and traversed the financial crisis, lifting the baseline quarterly hazard (`3.12%`) far above long-run through-the-cycle norms.
3. **Out-of-support temperature extrapolation**: Historical national temperatures span `[51.97, 54.96]°F`. In `2016–2045`, **`16 / 30` years under `SSP2-4.5`** (reaching `56.44°F`) and **`20 / 30` years under `SSP5-8.5`** (reaching `57.61°F`) exceed historical support. Linearly extrapolating a short-sample reduced-form slope into unvisited climate regimes violates basic statistical support conditions and ignores nonlinear heat-stress thresholds documented in the micro-climate literature (Deryugina & Hsiang, 2014; BCBS, 2021a).
4. **Collateral LTV basis sensitivity**: Conditioning representative-borrower `ltv_current` on the defaulted-loan median (`87.7%`) reflects the conditional definition of LGD (`loss | default`). Substituting the full-sample median (`80.9%`) reduces 2016 projected LGD from `34.41%` to `29.60%` (`-4.81 pp`).
5. **Geographic aggregation & conditional EL caveat**: National delta-method averages mask acute regional physical hazards (coastal flooding, wildfire, localized extreme heat), and conditional annual EL figures (`PD_annual * LGD`) must not be summed directly into lifetime EL without survival weighting.

---

## References

- Abad, J., & Suarez, J. (2017). *Assessing the cyclical implications of IFRS 9: A recursive model*. ESRB Occasional Paper Series No. 12.
- Basel Committee on Banking Supervision (BCBS). (2021a). *Climate-related financial risks – measurement methodologies*. Bank for International Settlements.
- Basel Committee on Banking Supervision (BCBS). (2021b). *Climate-related risk drivers and their transmission channels*. Bank for International Settlements.
- Campbell, J. Y., Giglio, S., & Pathak, P. (2011). Forced sales and house prices. *American Economic Review*, 101(5), 2108–2131.
- Cordell, L., Geng, L., Goodman, L. S., & Yang, L. (2015). The cost of foreclosure delay. *Real Estate Economics*, 43(4), 916–956.
- Deryugina, T., & Hsiang, S. M. (2014). *Does the environment still matter? Daily temperature and income in the United States*. NBER Working Paper No. 20750.
- Elul, R., Souleles, N. S., Chomsisengphet, S., Glennon, D., & Hunt, R. (2010). What "triggers" mortgage default? *American Economic Review*, 100(2), 490–494.
- Foote, C. L., Gerardi, K., & Willen, P. S. (2008). Negative equity and foreclosure: Theory and evidence. *Journal of Urban Economics*, 64(2), 234–245.
- International Accounting Standards Board (IASB). (2014). *IFRS 9 Financial Instruments: Project Summary*. IFRS Foundation.
- Qi, M., & Yang, X. (2009). Loss given default of high loan-to-value residential mortgages. *Journal of Banking & Finance*, 33(5), 788–799.
