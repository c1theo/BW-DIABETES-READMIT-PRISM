# BW-DIABETES-READMIT-PRISM

**Patient-Disjoint 30-Day Hospital Readmission Prediction, CMS HRRP Clinical Utility, Mondrian Conformal Discharge Triage, and Demographic Fairness Audit (Official UCI #296)**

- **Author:** Theo Coleman, BespokeWorks AI Ltd (https://bespokeworks.ai)
- **Preprint #229 (CC-BY-4.0):** `BW_DIABETES_READMIT_PRISM_PREPRINT.pdf`
- **Full Technical Report:** `DIABETES_READMIT_PRISM_REPORT.md`
- **Disclaimer:** Research prototype only; NOT a cleared medical device or clinical decision support tool.

## Key Verified Findings (UCI #296: 101,766 Inpatient Encounters, 71,518 Distinct Patients)

1. **Zero-Leakage Encounter-Local Clinical Modeling:** Strict 0-patient-overlap `StratifiedGroupKFold(5)` on `patient_nbr` across 79 numeric + 14 categorical strictly encounter-local features (18-chapter ICD-9 & 10 Charlson/Elixhauser comorbidities + 3-digit ICD-9, 23-drug medication titration & HbA1c/insulin inertia, prior utilization ratios), verified at exact **`0.000000e+00`** drift under live `+1e9` test-patient corruption.
2. **#1/10 Calibration & #1/10 CMS HRRP Clinical Savings:**
   - **Calibration:** `ECE = 0.00161` (`41%` tighter than CatBoost `0.00274`, `9.6x` tighter than LightGBM `0.01545`).
   - **CMS HRRP Net Clinical Savings:** **`+$74,772` per 1,000 discharges** (`$500` intervention / `25%` efficacy / `$15,000` readmission cost; `+$156,275/1k` over `Treat-All -$81,503`; `#1` across all `$300/$500/$750` tiers).
   - **Discrimination:** `0.6902` AUROC / `0.2451` AUPRC / `0.32419` Log-Loss (`#1/10` Top-20% Recall `40.41%` & PPV `23.01%` on `99,343` non-expired/non-hospice discharges), sweeping `8/9` rivals on both paired DeLong AUROC (`p <= 1.63e-10`) and 71,518-patient Wilcoxon NLL (`p <= 2.41e-13`), while transparently disclosing standalone `F2_CatBoost` parity (`0.6909` AUROC, DeLong `p = 0.3488` NS) and diagnosing high-cardinality 3-digit ICD-9 overfitting in standard native LightGBM/XGBoost splits vs CatBoost ordered target statistics.
3. **Exact Mondrian Conformal Discharge Triage & Demographic Fairness:**
   - Out-of-fold Mondrian coverage: **`90.00% / 90.00%`** (`90%` target: `25.4%` Auto-Safe at `4.39%` miss rate, `12.1%` Auto-High-Risk at `26.7%` PPV, `0.0%` empty) and **`95.01% / 95.02%`** (`95%` target).
   - Fairness audit verifies Gender parity (`gap 0.0049`) and consistent Mondrian 90% coverage across Age (`89.6-90.5%`) and recorded Race (`88.9-93.0%`), transparently disclosing `Age 70+` competing-risk AUROC decline (`0.6611`) and missing-race EHR recall gaps (`22.9%`).

## Reproducibility

Raw official UCI #296 archive SHA-256 is pinned in `data/manifest_sha256.json`. Precomputed deterministic float64 replay probabilities across all 101,766 encounters x 10 arms are persisted in `results/diabetes_prism_replay.npz` (`0.000e+00` replay drift).

```bash
pip install -r requirements.txt
python -m pytest -v test_diabetes_op16.py
```

![BW-DIABETES-READMIT-PRISM Dashboard](results/fig1_bw_diabetes_readmit_prism_dashboard.png)
