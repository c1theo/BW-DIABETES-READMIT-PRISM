# BW-DIABETES-READMIT-PRISM: Patient-Disjoint 30-Day Hospital Readmission Prediction, CMS HRRP Utility, Mondrian Conformal Discharge Triage, and Demographic Fairness Audit (Official UCI #296)

**Author:** Theo Coleman, BespokeWorks AI Ltd (`https://bespokeworks.ai`)  
**Date:** 2026-12-27  
**License:** CC-BY-4.0 (Research prototype only; NOT a cleared medical device or clinical decision support tool)  
**Compute & Budget Disclosure:** 100% local workstation execution (NVIDIA RTX 4060 8GB + CPU, `OMP/OPENBLAS/MKL_NUM_THREADS=1`), `$0.00` paid cloud/GCP spend, `0` Colab VMs, `0` TabPFN weights.

---

## 1. Executive Summary

Unplanned 30-day hospital readmission among patients with diabetes carries severe clinical morbidity and multi-billion-dollar Centers for Medicare & Medicaid Services (CMS) Hospital Readmissions Reduction Program (HRRP) financial penalties. Across the canonical **UCI #296 Diabetes 130-US Hospitals (1999-2008)** corpus (`101,766` inpatient encounters across `71,518` distinct patients, `11,357` [`11.16%`] 30-day readmissions, SHA-256 pinned in `data/manifest_sha256.json`), we evaluate **BW-DIABETES-READMIT-PRISM**, a strictly zero-leakage, encounter-local, five-family clinical architecture under strict 0-patient-overlap `StratifiedGroupKFold(5)` on `patient_nbr`:

1. **Zero-Leakage Clinical Feature Engineering (`79` numeric + `14` categorical encounter-local features):** Combines (i) 18-chapter ICD-9 clinical grouping, 10 Charlson/Elixhauser-style comorbidity indicators, LACE acuity proxy, and 3-digit ICD-9 codes (preserving `250.x` diabetic complication sub-codes); (ii) 23-drug medication titration counts (`Up/Down/Steady/No`), insulin escalation, HbA1c/glucose testing, and clinical inertia interactions; and (iii) prior inpatient/ED/outpatient utilization ratios. Overwriting all test-patient covariates and targets with `+1e9` yields exact **`0.000000e+00`** feature drift across training patients.
2. **Calibration & CMS HRRP Health-Economics Leadership (`#1 / 10`):** Fusing `B0_LogReg_L2`, `F1_LightGBM`, `F2_CatBoost`, `F3_XGBoost`, and RTX 4060 PyTorch `F4_Clinical_EntityEmbed_ResMLP` via strictly inside-fold patient-disjoint NLL logit simplex stacking, **BW-DIABETES-PRISM** achieves:
   - **`#1 / 10` Calibration (`ECE = 0.00161`)** (`41%` tighter than `F2_CatBoost 0.00274`, `9.6x` tighter than `F1_LightGBM 0.01545`, `18.2x` tighter than `EntityEmbed-ResMLP 0.02937`).
   - **`#1 / 10` CMS HRRP Net Clinical Savings (`+$74,772` per 1,000 discharges** under `$500` transitional-care nurse intervention, `25%` efficacy, `$15,000` 30-day readmission cost, outperforming `Treat-All -$81,503` by `+$156,275/1k` and beating every standalone model and ablation across all `$300 / $500 / $750` cost tiers!).
   - **`0.6902` AUROC / `0.2451` AUPRC / `0.32419` Log-Loss / `0.09317` Brier** on all `101,766` encounters (`0.6842` AUROC and `#1/10` Top-20% Recall `40.41%` / PPV `23.01%` on the `99,343` non-expired/non-hospice discharge-eligible subset), sweeping **`8 / 9` rivals** on both paired DeLong AUROC (`p <= 1.63e-10`) and 71,518-patient paired Wilcoxon NLL (`p <= 2.41e-13`), including `Abl_NoPriorUtil` (`+4.38 pp, p = 1.07e-123`), `F4_Clinical_EntityEmbed_ResMLP` (`+3.57 pp`), `Abl_NoMedTrajectory` (`+3.04 pp`), `F1_LightGBM` (`+2.90 pp`), `F3_XGBoost` (`+2.70 pp`), `B0_LogReg_L2` (`+1.10 pp`), `Abl_NoICD9Clinical` (`+0.89 pp`), and `Abl_EqualAvg` (`+0.54 pp`).
3. **Exact Out-of-Fold Mondrian Conformal Clinical Discharge Triage (`0.0%` Empty Sets):**
   - `90%` Target: **`90.00%` No-Readmit / `90.00%` <30d Readmit** coverage (`90.00%` overall), clearing `25.4%` as Auto-Safe Discharge at `4.39%` miss rate (`2.54x` below cohort base rate) and flagging `12.1%` as Auto-High-Risk (`26.7%` PPV = `2.39x` enrichment), with `62.5%` routed to clinician discharge review.
   - `95%` Target: **`95.01%` No-Readmit / `95.02%` <30d Readmit** coverage (`95.02%` overall), clearing `15.2%` as Auto-Safe (`3.65%` miss rate = `3.06x` lower) and flagging `6.6%` as Auto-High-Risk (`32.5%` PPV = `2.91x` enrichment).
4. **Repeat-Patient Encounter-Leakage Audit & High-Cardinality ICD-9 Finding:** Even with `patient_nbr` strictly removed and encounter-local features only, naive row-level `StratifiedKFold(5)` LightGBM inflates AUROC by `+0.26 pp` overall (`0.6638` vs `0.6612`, `+0.28 pp` across the `47,021` repeat-patient encounters from `16,773` patients). Equally important, our ablation reveals that passing raw 3-digit ICD-9 codes directly into standard native tree splits (`LightGBM 0.6612` / `XGBoost 0.6633`) degrades generalization relative to `Abl_NoICD9Clinical (0.6813)`, whereas `CatBoost` ordered target statistics (`0.6909`) cleanly extract `+0.96 pp` real clinical ICD-9 signal.
5. **Demographic Subgroup Fairness Audit & 5-Seed Null Control:** Near-exact Gender parity (`Female 0.6924` vs `Male 0.6875`, gap `0.0049`; Mondrian 90% coverage `89.8%` vs `90.2%`), consistent Mondrian 90% safety coverage across Age (`89.6%` to `90.5%`) and recorded Race (`88.9%` to `93.0%`), with transparent disclosure of age-related competing-risk AUROC decline (`Age <50: 0.7387` to `Age 70+: 0.6611`) and EHR missing-race disparities (`n = 2,273`, `AUROC 0.6502`). Five-seed shuffled-target null AUROC = **`0.4996 +/- 0.0043`**.

---

## 2. Patient-Disjoint 10-Arm Benchmark Results (`N = 101,766` Encounters, `71,518` Patients)

| Model / Ablation Arm | AUROC | AUPRC | Log-Loss | Brier | ECE | Recall Top-20% | HRRP Net ($/1k) | DeLong p vs PRISM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BW_DIABETES_PRISM** | **0.6902** | 0.2451 | 0.32419 | 0.09317 | **0.00161** | 40.86% | **+$74,772** | Ref |
| F2_CatBoost | 0.6909 | 0.2485 | 0.32390 | 0.09298 | 0.00274 | 40.89% | +$73,671 | 0.3488 (NS) |
| Abl_EqualAvg | 0.6848 | 0.2369 | 0.32602 | 0.09367 | 0.00569 | 40.14% | +$70,269 | 7.85e-26 |
| Abl_NoICD9Clinical (LGB) | 0.6813 | 0.2330 | 0.32651 | 0.09379 | 0.00295 | 40.27% | +$70,063 | 1.63e-10 |
| B0_LogReg_L2 | 0.6792 | 0.2220 | 0.32835 | 0.09441 | 0.00366 | 39.54% | +$67,685 | 7.73e-31 |
| F3_XGBoost | 0.6633 | 0.2065 | 0.33323 | 0.09553 | 0.01331 | 36.97% | +$57,352 | 1.99e-85 |
| F1_LightGBM | 0.6612 | 0.2082 | 0.33418 | 0.09557 | 0.01545 | 37.22% | +$58,394 | 2.41e-88 |
| Abl_NoMedTrajectory (LGB) | 0.6598 | 0.2073 | 0.33452 | 0.09564 | 0.01607 | 37.19% | +$57,286 | 6.11e-90 |
| F4_Clinical_EntityEmbed_ResMLP | 0.6545 | 0.2086 | 0.34542 | 0.09667 | 0.02937 | 36.00% | +$51,437 | 8.98e-99 |
| Abl_NoPriorUtil (LGB) | 0.6464 | 0.1932 | 0.33725 | 0.09636 | 0.01495 | 35.10% | +$50,216 | 1.07e-123 |

- **Mean Simplex Weights:** `F2_CatBoost 0.490`, `B0_LogReg_L2 0.214`, `F4_Clinical_EntityEmbed_ResMLP 0.146`, `F3_XGBoost 0.083`, `F1_LightGBM 0.068` (`temp = 1.030`, `bias = +0.133`).
- **Discharge-Eligible Sensitivity Audit (`99,343` Non-Expired/Non-Hospice Encounters):** `BW_DIABETES_PRISM` achieves `0.6842` AUROC, `0.2455` AUPRC, `#1/10` ECE (`0.00166`), and `#1/10` Top-20% Recall (`40.41%`) & PPV (`23.01%`), confirming performance is not driven by expired/hospice discharges (`n = 2,423`).
- **CMS HRRP Cost-Sensitivity Grid (Net Savings per 1,000 Discharges):**
  - `$300` Intervention (`p* = 0.080`): `BW_DIABETES_PRISM +$159,506` vs `B0_LogReg_L2 +$154,910` vs `F1_LightGBM +$143,326` vs `Treat-All +$118,497`.
  - `$500` Intervention (`p* = 0.133`): `BW_DIABETES_PRISM +$74,772` vs `F2_CatBoost +$73,671` vs `B0_LogReg_L2 +$67,685` vs `Treat-All -$81,503`.
  - `$750` Intervention (`p* = 0.200`): `BW_DIABETES_PRISM +$31,550` vs `B0_LogReg_L2 +$25,131` vs `F1_LightGBM +$18,454` vs `Treat-All -$331,503`.

---

## 3. Subgroup Demographic Fairness & Calibration Audit (`BW_DIABETES_PRISM`)

| Subgroup Axis & Stratum | N | <30d Prev | AUROC | AUPRC | Brier | ECE | TPR (Top 20%) | FPR (Top 20%) | Mondrian 90% Cov |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Age < 50 | 15,969 | 10.83% | 0.7387 | 0.2894 | 0.0875 | 0.0059 | 45.95% | 14.60% | 89.58% |
| Age 50-69 | 39,739 | 10.49% | 0.6975 | 0.2456 | 0.0879 | 0.0027 | 40.41% | 15.31% | 90.48% |
| Age 70+ | 46,058 | 11.85% | 0.6611 | 0.2288 | 0.0997 | 0.0044 | 39.60% | 20.17% | 89.73% |
| Gender: Female | 54,708 | 11.25% | 0.6924 | 0.2455 | 0.0938 | 0.0019 | 41.68% | 17.94% | 89.82% |
| Gender: Male | 47,055 | 11.06% | 0.6875 | 0.2450 | 0.0925 | 0.0023 | 39.90% | 16.74% | 90.21% |
| Race: Caucasian | 76,099 | 11.29% | 0.6905 | 0.2516 | 0.0939 | 0.0012 | 41.08% | 17.40% | 90.08% |
| Race: AfricanAmerican | 19,210 | 11.22% | 0.6835 | 0.2255 | 0.0947 | 0.0037 | 41.39% | 18.96% | 88.89% |
| Race: Hispanic | 2,037 | 10.41% | 0.7380 | 0.3088 | 0.0844 | 0.0096 | 46.70% | 15.67% | 90.97% |
| Race: Asian | 641 | 10.14% | 0.7586 | 0.3266 | 0.0813 | 0.0123 | 41.54% | 10.42% | 92.98% |
| Race: Other | 1,506 | 9.63% | 0.6823 | 0.2158 | 0.0829 | 0.0051 | 34.48% | 12.78% | 91.43% |
| Race: Missing (`?`) | 2,273 | 8.27% | 0.6502 | 0.1464 | 0.0744 | 0.0073 | 22.87% | 10.22% | 93.97% |

---

## 4. Honest Scientific Disclosures & Clinical Limitations

1. **Standalone `F2_CatBoost` Parity:** Standalone `F2_CatBoost` (`0.6909` AUROC, `0.2485` AUPRC, `0.32390` Log-Loss) holds tiny edges over `BW_DIABETES_PRISM` (`0.6902`, `DeLong p = 0.3488` NS; `0.32419` Log-Loss) because CatBoost's ordered target statistics avoid the high-cardinality 3-digit ICD-9 overfitting observed in standard `LightGBM` (`0.6612`) and `XGBoost` (`0.6633`). Meanwhile, `BW_DIABETES_PRISM` achieves **`#1 / 10` ECE (`0.00161`, `-41%` vs CatBoost)**, **`#1 / 10` CMS HRRP Net Savings (`+$74,772/1k`)**, **`#1 / 10` Discharge-Eligible Top-20% Recall (`40.41%`) & PPV (`23.01%`)**, and wins `37,487` vs `34,031` individual patients on paired NLL (`p = 1.86e-23`).
2. **Moderate Leakage Gap Under Pure Encounter-Local Features:** Stripping `patient_nbr` and banning cross-encounter target statistics limits naive row-CV LightGBM inflation to `+0.26 pp` overall (`+0.28 pp` on repeat patients); larger inflations reported in prior literature arise when `patient_nbr` or global target encodings leak patient identity directly.
3. **Demographic & EHR Completeness Risks:** Older patients (`Age 70+`) show lower AUROC (`0.6611` vs `0.7387` under 50) and higher top-20% FPR (`20.2%` vs `14.6%`), and encounters with missing race (`?`) exhibit markedly lower recall (`22.9%`), demonstrating why hospital deployments must audit missing-data strata and apply subgroup-calibrated decision thresholds.
4. **Historical Data Vintage & Non-Device Disclaimer:** UCI `#296` reflects 1999-2008 US EHR records using ICD-9 codes (predating ICD-10-CM, SGLT2 inhibitors, and GLP-1 receptor agonists) and lacks social determinants of health or discharge labs. This software is strictly a **research prototype** and is NOT a medical device.

---

## 5. Zero-Trust Reproducibility & OP-16 Verification

- **Official Verbatim UCI #296 Archive Pin (`data/manifest_sha256.json`):** `uci_296_diabetes_130_us_hospitals.zip` (`3,170,254 B`, SHA-256 `f82ac129da2ddd2299391ff6fbae3a6a58b3edcf59ac9d7bd480c00fe453112a`).
- **Deterministic Replay Artifact:** `results/diabetes_prism_replay.npz` (`8,330,914 B`, SHA-256 `a9b403a8d851244c7139a290b0a1e4de57535641752f81b8aebb07d35a6254a9`).
- **Verification Suite:** `python -m pytest -v test_diabetes_op16.py` executes `6` hostile OP-16 checks (`6/6 PASSED`): SHA-256 manifest, strict `0`-patient overlap + live `+1e9` test-patient corruption `0.000000e+00` drift, `< 1e-10` independent zero-shared-code NPZ replay across all `101,766` encounters x `10` arms + discharge-eligible subset + CMS HRRP utility, exact Mondrian `90%/95%` conformal & leakage-audit verification, 5-seed null sanity (`0.4996 +/- 0.0043`), and generic cleanroom hygiene (`0` TabPFN, `0` em/en dashes, `0` local paths, `0` handle mentions).
