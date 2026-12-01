> [!NOTE]
> **脱敏展示版（Sanitized Showcase · All Rights Reserved · 非开源仅供招聘与技术审阅）**：个人信用风险计量建模与宏观-气候混淆检验项目（方法延伸自本人金融科技硕士课程研究），基于内置确定性合成面板（`seed=42`）离线一键复现。
> *Sanitized Showcase (All Rights Reserved — Portfolio Inspection Only, Non-Open-Source): Personal credit-risk modeling and climate-confounding audit pipeline (methods extended from my postgraduate FinTech coursework), executing offline on a deterministic synthetic panel (`seed=42`).*

# Mortgage Credit Risk (PD / LGD / IFRS 9 EL) & Climate-Macro Confounding Stress-Test Pipeline

**抵押贷款信用风险（PD / LGD / IFRS 9 预期损失）与气候-宏观混淆压力测试框架**

An end-to-end, reproducible Python econometrics & model-risk audit codebase demonstrating residential mortgage credit-risk modeling, IFRS 9 procyclicality diagnostics, and formal econometric falsification of spurious climate-macro regressions.

---

## 核心特性 / Key Capabilities

1. **防泄露借款人分组切分 / Leakage-Free Borrower-Grouped Validation (`split_by_borrower`)**
   - 按唯一贷款编号（`loan_id`）进行 80/20 分组切分并执行运行时断言，彻底杜绝同一笔抵押贷款跨季度同时出现在训练集与测试集的时间序列泄露；切分结果对输入行顺序完全不变。
   - Enforces disjoint borrower-level train/test splits with runtime anti-leakage and row-conservation assertions, invariant to input row order.
2. **违约概率建模 / Binomial Logit PD Modeling (`fit_pd_models`)**
   - 对比“仅发放期静态特征”（FICO + 发放期 LTV）与“宏观增强模型”（+ 州名义收入增长率），输出样本外 AUC、Gini（`2*AUC - 1`）、Brier 分数（5 位小数）、AIC、McFadden $R^2$ 与优势比，并揭示静态模型在危机期因贷款组合 FICO 漂移导致的逆周期误判。
   - Benchmarks origination-only vs. macro-augmented Binomial Logit models and documents how static models drift counter-cyclically during crises due to loan-mix shifts.
3. **违约损失率、共线性与止赎处置周期渠道 / LGD Collinearity & Resolution-Duration Channel (`fit_lgd_models`)**
   - 在严格对齐的完全案例违约子样本上对比基线 LGD、收入水平增强（`log_income`）与动态盯市抵押率（`ltv_current` + 投资性房产虚拟变量）三类 OLS 设定；输出 `ltv_orig` 与 `ltv_current` 的相关系数、VIF 及系数衰减诊断，并通过 HC1 稳健标准误与年份固定效应检验“高收入地区止赎处置更快 -> 应计利息与法律成本更低 -> LGD 更低”的传导机制。
   - Tests origination vs. mark-to-market LTV collinearity (correlation & VIF), zero-LGD cure share, HC1-robust foreclosure resolution-duration regressions, and non-mutating prediction-only missing-LTV imputation.
4. **时点预期损失与 IFRS 9 顺周期拨备诊断 / Point-in-Time Expected Loss & IFRS 9 Procyclicality (`evaluate_expected_loss_regimes`)**
   - 计算单季度 `EL = PD × LGD × EAD`（`EAD = 1`），分经济周期（平稳期 2003–2007、危机期 2008–2010、危机后 2011–2015）对比预测预期损失与实际实现损失，量化单宏观因子模型“平稳期超额拨备、危机期拨备不足”的结构性缺口。
   - Quantifies calm-period over-provisioning vs. crisis-period under-provisioning, illustrating the motivation for forward-looking IFRS 9 expected credit loss frameworks.
5. **气候-宏观混淆证伪审计与 30 年期限结构 / Climate-Macro Confounding Audit & 30-Year Term Structure (`audit_climate_confounding`, `project_climate_term_structure`)**
   - 揭示当全境偏冷年份与金融危机在短时间序列（2001–2015）内重合时，朴素年度 OLS 与单向州固定效应面板会产生显著的**伪正向温度斜率**；通过引入衰退控制变量与双向固定效应（State FE + Year FE，州聚类标准误）证实该斜率完全坍缩至统计不显著的零附近。
   - 采用 Delta 法映射 SSP2-4.5 与 SSP5-8.5 气候路径并构建 30 年（2016–2045）季度风险率复利期限结构（`1 - (1 - PD_q)^4`），显式标记超出历史温度支撑区间的外推年份，并给出衰退控制与 LTV 口径敏感性对比。

---

## 仓库结构 / Repository Layout

```text
mortgage-credit-climate-stress-test/
├── LICENSE                            # All Rights Reserved (Portfolio Inspection Notice)
├── README.md                          # Bilingual overview & quickstart
├── AUDIT_AND_METHODOLOGY.md           # Full econometric & model-risk audit walkthrough
├── pyproject.toml                     # Package & pytest configuration
├── requirements.txt                   # Core scientific Python dependencies
├── src/
│   └── credit_climate/
│       ├── __init__.py
│       ├── synthetic_data.py          # Deterministic (seed=42) synthetic macro/climate/loan DGP
│       └── models.py                  # PD, LGD, EL procyclicality, TWFE confounding & term structure
├── examples/
│   └── run_pipeline.py                # End-to-end CLI verification runner (Markdown & JSON output)
└── tests/
    └── test_credit_climate.py         # 16 unit & integration tests (leakage, identities, confounding)
```

---

## 快速运行 / Quickstart

Requires Python `>=3.10` with `numpy`, `pandas`, `scipy`, `statsmodels`, `scikit-learn`, and `pytest` (verified on Python `3.13.5`, `numpy 2.1.3`, `pandas 2.2.2`, `scipy 1.15.3`, `statsmodels 0.14.4`, `scikit-learn 1.6.1`, `pytest 8.3.4`).

```bash
# 1. Install dependencies (inside your preferred virtualenv / conda environment)
pip install -r requirements.txt

# 2. Run the end-to-end synthetic credit-risk & climate-confounding pipeline
PYTHONPATH=src python3 examples/run_pipeline.py

# Optional: export structured JSON & Markdown summaries
PYTHONPATH=src python3 examples/run_pipeline.py --json-out outputs/summary.json --md-out outputs/report.md

# 3. Run the full verification test suite (16 tests)
PYTHONPATH=src python3 -m pytest -v
```

---

## 合成基准复现结果 / Reproducible Synthetic Benchmark (`seed=42`, `n_loans=3000`)

All figures below reflect the controlled synthetic DGP (constructed with a zero true climate slope and a recession-coincident cold shock) and are produced verbatim by `PYTHONPATH=src python3 examples/run_pipeline.py`:

| Module / Diagnostic | Key Metric | Synthetic Result |
|---|---|---|
| **Sample & Split** | Loans / Loan-Quarters / Defaults | `3,000` loans (`2,400` train / `600` test, `0` overlap) · `33,652` rows · `1,049` defaults (`3.12%`/q) |
| **PD Discrimination** | Baseline -> Macro Test AUC / Gini | AUC `0.5910` -> `0.7020` · Gini `0.1821` -> `0.4041` · AIC `7,445.5` -> `7,163.0` · Brier `0.02886` -> `0.02829` |
| **LGD Collinearity** | `ltv_orig` attenuation with `ltv_current` | `r = 0.758` (`VIF 2.45 / 2.57`) · `ltv_orig` `+0.0055` (`p<0.0001`) -> `-0.0019` (`p=0.2905`); `ltv_current = +0.0071` (`p<0.0001`) |
| **Resolution Channel** | LGD by resolution time & HC1 OLS | `<=2q`: `0.2381` -> `>8q`: `0.6311` · `res_q ~ log_income` (Year FE, HC1): `-5.61` (`p<0.0001`) · Zero-LGD cure: `27.7%` |
| **IFRS 9 Procyclicality** | Realized / Predicted EL Ratio | Calm `2003–2007`: `0.501` (over-provisioned) · Crisis `2008–2010`: `1.365` (under-provisioned) |
| **Climate Confounding** | True Slope (`0.00`) vs. Naive vs. TWFE | Annual Naive `+1.5738` (`p=0.0455`) & State FE `+1.2163` (`p<0.0001`) -> Recession Ctrl `+0.0958` (`p=0.8902`) & TWFE `-0.0468` (`p=0.9156`) |
| **30y Extrapolation Audit** | Out-of-Support & Recession Sensitivity | SSP2-4.5: `16/30` yrs out of `[51.97, 54.96]°F` · Naive PD drop `3.25 pp` collapses to `0.24 pp` under recession control |

For full methodological details, econometric diagnostics, and model-risk disclosures, see [AUDIT_AND_METHODOLOGY.md](./AUDIT_AND_METHODOLOGY.md).

---

## 专有逻辑与脱敏边界说明 / Proprietary Scope & Redaction Note

- **本仓库展示范围 / Included in This Showcase**: 标准的抵押贷款计量信用风险建模（PD / LGD / 时点预期损失）、借款人分组防泄露验证、止赎处置周期渠道检验，以及气候-宏观混淆的双向固定效应证伪流程；全部结果均基于内置确定性合成面板（`seed=42`）可离线一键复现。
- **未公开的专有与扩展部分 / Withheld Scope**: 专有特征工程扩展、自动化多智能体报告与工作簿核查脚手架（audit harnesses），以及基于真实样本标定的实证参数与受限数据源均已保留在私有环境，未纳入本展示仓库。
- **版权声明 / Rights**: 本仓库保留所有权利（**All Rights Reserved**，非开源授权），详情参见 [LICENSE](./LICENSE)。

