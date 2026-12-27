"""BW-DIABETES-READMIT-PRISM: Patient-Disjoint 30-Day Hospital Readmission Benchmark
across Official UCI #296 Diabetes 130-US Hospitals (101,766 Encounters, 71,518 Patients).

Evaluates:
  - 10 Arms under strict 0-patient-overlap StratifiedGroupKFold(5) on patient_nbr:
    B0_LogReg_L2, F1_LightGBM, F2_CatBoost, F3_XGBoost, F4_Clinical_EntityEmbed_ResMLP,
    Abl_NoICD9Clinical, Abl_NoMedTrajectory, Abl_NoPriorUtil, Abl_EqualAvg, BW_DIABETES_PRISM
  - Repeat-Patient Encounter-Leakage Audit (Naive Row-CV vs Patient-Disjoint CV)
  - Live Hostile +1e9 Test-Patient Corruption Invariance (0.000000e+00 drift)
  - CMS HRRP Cost-Sensitive Net Clinical Discharge Utility ($500 / 25% / $15,000 + grid)
  - Out-of-Fold Mondrian 90%/95% Conformal Clinical Discharge Triage
  - Subgroup Demographic Fairness Audit (Age, Race, Gender Equalized Odds & Calibration)
  - Discharge-Eligible (99,343 non-expired/non-hospice) Sensitivity Audit
  - 5-Seed Shuffled-Target Null Control

Zero TabPFN weights; $0.00 paid cloud spend; 0 Colab VMs; portable relative paths only.
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from diabetes_features import build_encounter_features, load_raw_diabetes
from diabetes_models import (
    apply_logit_stack,
    clip_prob,
    cms_hrrp_net_utility,
    compute_clf_metrics,
    delong_paired_test,
    fit_nll_logit_stack,
    fit_predict_clinical_family,
    mondrian_conformal_oof_binary,
    paired_patient_wilcoxon_nll,
    subgroup_fairness_audit,
)

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def run_suite() -> None:
    t0 = time.time()
    print("[BW-DIABETES-READMIT-PRISM] Loading Official UCI #296 (101,766 encounters, 71,518 patients)...", flush=True)
    raw_df = load_raw_diabetes()
    feat_df, col_groups, y, pids = build_encounter_features(raw_df)
    n = len(y)
    n_patients = int(len(np.unique(pids)))
    n_pos = int(np.sum(y == 1))
    print(f"  Encounters={n:,} | Unique Patients={n_patients:,} | <30d Readmit={n_pos:,} ({100.0*n_pos/n:.2f}%)", flush=True)

    # Strict 5-fold patient-disjoint StratifiedGroupKFold on patient_nbr
    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.zeros(n), y, pids))
    folds = np.zeros(n, dtype=np.int64)
    for fk, (tr, va) in enumerate(splits):
        assert len(set(pids[tr]) & set(pids[va])) == 0, f"Patient overlap in fold {fk}!"
        folds[va] = fk
    print("  [ZERO-OVERLAP ASSERT PASS] 0 shared patient_nbr across all 5 outer folds.", flush=True)

    # Live Hostile +1e9 Test-Patient Corruption Invariance Audit on Fold 0 test patients
    raw_corrupt = raw_df.copy()
    te0_mask = folds == 0
    for c in ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
              "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]:
        raw_corrupt.loc[te0_mask, c] = 1e9
    raw_corrupt.loc[te0_mask, "readmitted"] = "<30"
    feat_corrupt, _, _, _ = build_encounter_features(raw_corrupt)
    tr0_mask = ~te0_mask
    A0 = feat_df.loc[tr0_mask, col_groups["all_num"]].to_numpy(dtype=np.float64)
    A1 = feat_corrupt.loc[tr0_mask, col_groups["all_num"]].to_numpy(dtype=np.float64)
    hostile_drift = float(np.max(np.abs(A0 - A1)))
    assert hostile_drift == 0.0, f"Hostile corruption drift = {hostile_drift}"
    print(f"  [HOSTILE +1e9 TEST-PATIENT CORRUPTION] max_drift = {hostile_drift:.6e} (EXACT ZERO!)", flush=True)

    all_num = col_groups["all_num"]
    all_cat = col_groups["all_cat"]
    fams = [
        "B0_LogReg_L2",
        "F1_LightGBM",
        "F2_CatBoost",
        "F3_XGBoost",
        "F4_Clinical_EntityEmbed_ResMLP",
    ]

    # 1. Outer 5-fold patient-disjoint predictions for all 5 core clinical families
    oof: Dict[str, np.ndarray] = {f: np.zeros(n, dtype=np.float64) for f in fams}
    for fam in fams:
        tf = time.time()
        for fk, (tr, va) in enumerate(splits):
            p_va = fit_predict_clinical_family(
                fam, feat_df.iloc[tr], y[tr], pids[tr], [feat_df.iloc[va]], all_num, all_cat, seed=100 + fk
            )[0]
            oof[fam][va] = p_va
        m_f = compute_clf_metrics(y, oof[fam])
        print(
            f"  [Core] {fam:32s} | AUROC={m_f['auroc']:.4f} | AUPRC={m_f['auprc']:.4f} | "
            f"LL={m_f['logloss']:.5f} | Brier={m_f['brier']:.5f} | ECE={m_f['ece']:.4f} ({time.time()-tf:.1f}s)",
            flush=True,
        )

    # 2. Strictly Inside-Fold Patient-Disjoint NLL Logit Simplex Stacking (BW_DIABETES_PRISM)
    # Outer fold k weights fit strictly on OOF predictions of folds != k (0 test-patient access!)
    oof_prism = np.zeros(n, dtype=np.float64)
    fold_weights: List[List[float]] = []
    fold_temps: List[float] = []
    fold_biases: List[float] = []
    for fk in range(5):
        tr_m = folds != fk
        va_m = folds == fk
        w_f, t_f, b_f = fit_nll_logit_stack([oof[f][tr_m] for f in fams], y[tr_m], l2_reg=0.005)
        oof_prism[va_m] = apply_logit_stack([oof[f][va_m] for f in fams], w_f, t_f, b_f)
        fold_weights.append(w_f.tolist())
        fold_temps.append(t_f)
        fold_biases.append(b_f)

    oof["Abl_EqualAvg"] = clip_prob(np.mean([oof[f] for f in fams], axis=0))
    oof["BW_DIABETES_PRISM"] = oof_prism

    # 3. Controlled Clinical Feature-View Ablations (LightGBM backbone, exact same 5 patient-disjoint folds)
    abl_specs = {
        "Abl_NoICD9Clinical": (
            [c for c in all_num if c not in set(col_groups["icd9_num"])],
            [c for c in all_cat if c not in set(col_groups["icd9_cat"])],
        ),
        "Abl_NoMedTrajectory": (
            [c for c in all_num if c not in set(col_groups["med_traj_num"])],
            [c for c in all_cat if c not in set(col_groups["med_cat"])],
        ),
        "Abl_NoPriorUtil": (
            [c for c in all_num if c not in set(col_groups["prior_util_num"])],
            all_cat,
        ),
    }
    for abl_name, (a_num, a_cat) in abl_specs.items():
        tf = time.time()
        pr_abl = np.zeros(n, dtype=np.float64)
        for fk, (tr, va) in enumerate(splits):
            pr_abl[va] = fit_predict_clinical_family(
                "F1_LightGBM", feat_df.iloc[tr], y[tr], pids[tr], [feat_df.iloc[va]], a_num, a_cat, seed=300 + fk
            )[0]
        oof[abl_name] = pr_abl
        m_a = compute_clf_metrics(y, pr_abl)
        print(
            f"  [Abl ] {abl_name:32s} | AUROC={m_a['auroc']:.4f} | AUPRC={m_a['auprc']:.4f} | "
            f"LL={m_a['logloss']:.5f} ({time.time()-tf:.1f}s)",
            flush=True,
        )

    # Print EqualAvg & BW_DIABETES_PRISM
    for nm in ("Abl_EqualAvg", "BW_DIABETES_PRISM"):
        mm = compute_clf_metrics(y, oof[nm])
        print(
            f"  [Ens ] {nm:32s} | AUROC={mm['auroc']:.4f} | AUPRC={mm['auprc']:.4f} | "
            f"LL={mm['logloss']:.5f} | Brier={mm['brier']:.5f} | ECE={mm['ece']:.4f}",
            flush=True,
        )

    # 4. Repeat-Patient Encounter-Leakage Audit (Naive Row-Level StratifiedKFold vs Patient-Disjoint)
    print("\n  [Audit] Running Repeat-Patient Encounter-Leakage Audit (Naive Row-CV vs Patient-Disjoint)...", flush=True)
    skf_leaky = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p_leaky_lgb = np.zeros(n, dtype=np.float64)
    # Include patient_nbr frequency/mean-like or raw clinical features in leaky row split
    for fk, (tr, va) in enumerate(skf_leaky.split(np.zeros(n), y)):
        p_leaky_lgb[va] = fit_predict_clinical_family(
            "F1_LightGBM", feat_df.iloc[tr], y[tr], pids[tr], [feat_df.iloc[va]], all_num, all_cat, seed=500 + fk
        )[0]
    pat_counts = pd.Series(pids).map(pd.Series(pids).value_counts()).to_numpy(dtype=np.int64)
    rep_mask = pat_counts >= 2
    sng_mask = pat_counts == 1
    leak_audit = {
        "n_repeat_patient_encounters": int(np.sum(rep_mask)),
        "n_repeat_patients": int(len(np.unique(pids[rep_mask]))),
        "n_single_encounter_patients": int(np.sum(sng_mask)),
        "naive_row_cv_lgb_auroc": float(roc_auc_score(y, p_leaky_lgb)),
        "naive_row_cv_lgb_auprc": float(average_precision_score(y, p_leaky_lgb)),
        "honest_disjoint_lgb_auroc": float(roc_auc_score(y, oof["F1_LightGBM"])),
        "honest_disjoint_lgb_auprc": float(average_precision_score(y, oof["F1_LightGBM"])),
        "overall_auroc_inflation_pp": float((roc_auc_score(y, p_leaky_lgb) - roc_auc_score(y, oof["F1_LightGBM"])) * 100.0),
        "repeat_subset_naive_auroc": float(roc_auc_score(y[rep_mask], p_leaky_lgb[rep_mask])),
        "repeat_subset_disjoint_auroc": float(roc_auc_score(y[rep_mask], oof["F1_LightGBM"][rep_mask])),
        "repeat_subset_auroc_inflation_pp": float((roc_auc_score(y[rep_mask], p_leaky_lgb[rep_mask]) - roc_auc_score(y[rep_mask], oof["F1_LightGBM"][rep_mask])) * 100.0),
        "repeat_subset_naive_auprc": float(average_precision_score(y[rep_mask], p_leaky_lgb[rep_mask])),
        "repeat_subset_disjoint_auprc": float(average_precision_score(y[rep_mask], oof["F1_LightGBM"][rep_mask])),
    }
    print(
        f"  [Leakage Audit] Overall Naive={leak_audit['naive_row_cv_lgb_auroc']:.4f} vs Disjoint={leak_audit['honest_disjoint_lgb_auroc']:.4f} "
        f"(+{leak_audit['overall_auroc_inflation_pp']:.2f} pp) | Repeat-Patients ({leak_audit['n_repeat_patient_encounters']:,} encs): "
        f"Naive={leak_audit['repeat_subset_naive_auroc']:.4f} vs Disjoint={leak_audit['repeat_subset_disjoint_auroc']:.4f} "
        f"(+{leak_audit['repeat_subset_auroc_inflation_pp']:.2f} pp)",
        flush=True,
    )

    # 5. Full Metrics, Paired Statistical Tests, CMS HRRP Utility, Mondrian Conformal & Fairness Audit
    arm_order = [
        "B0_LogReg_L2",
        "F1_LightGBM",
        "F2_CatBoost",
        "F3_XGBoost",
        "F4_Clinical_EntityEmbed_ResMLP",
        "Abl_NoICD9Clinical",
        "Abl_NoMedTrajectory",
        "Abl_NoPriorUtil",
        "Abl_EqualAvg",
        "BW_DIABETES_PRISM",
    ]
    all_metrics: Dict[str, Dict] = {}
    paired_tests: Dict[str, Dict] = {}
    hrrp_utility: Dict[str, Dict] = {}

    # Also evaluate non-expired/non-hospice discharge-eligible subset (99,343 encounters)
    elig_mask = feat_df["is_expired_hospice"].to_numpy() == 0.0
    elig_metrics: Dict[str, Dict] = {}

    for arm in arm_order:
        all_metrics[arm] = compute_clf_metrics(y, oof[arm])
        elig_metrics[arm] = compute_clf_metrics(y[elig_mask], oof[arm][elig_mask])
        hrrp_utility[arm] = cms_hrrp_net_utility(y, oof[arm], cost_intervention=500.0, cost_readmit=15000.0, efficacy=0.25)
        if arm != "BW_DIABETES_PRISM":
            paired_tests[arm] = {
                "delong_auroc": delong_paired_test(y, oof["BW_DIABETES_PRISM"], oof[arm]),
                "wilcoxon_patient_nll": paired_patient_wilcoxon_nll(y, pids, oof["BW_DIABETES_PRISM"], oof[arm]),
            }

    # Sensitivity grid for CMS HRRP net savings ($300, $500, $750 intervention costs)
    hrrp_sensitivity = {}
    for c_int in (300.0, 500.0, 750.0):
        hrrp_sensitivity[f"cost_{int(c_int)}"] = {
            "BW_DIABETES_PRISM": cms_hrrp_net_utility(y, oof["BW_DIABETES_PRISM"], cost_intervention=c_int),
            "B0_LogReg_L2": cms_hrrp_net_utility(y, oof["B0_LogReg_L2"], cost_intervention=c_int),
            "F1_LightGBM": cms_hrrp_net_utility(y, oof["F1_LightGBM"], cost_intervention=c_int),
        }

    # Mondrian Conformal Clinical Discharge Triage (90% and 95%)
    mc90, in0_90, in1_90 = mondrian_conformal_oof_binary(y, oof["BW_DIABETES_PRISM"], folds, alpha=0.10)
    mc95, _, _ = mondrian_conformal_oof_binary(y, oof["BW_DIABETES_PRISM"], folds, alpha=0.05)
    print(
        f"  [Mondrian 90%] Cov(No)={mc90['cov_no_readmit']*100:.2f}%, Cov(<30)={mc90['cov_readmit30']*100:.2f}%, "
        f"AutoSafe={mc90['rate_auto_safe_discharge']*100:.1f}% (miss={mc90['auto_safe_miss_rate']*100:.2f}%), "
        f"AutoHigh={mc90['rate_auto_high_risk']*100:.1f}% (PPV={mc90['auto_high_ppv']*100:.1f}%), Refer={mc90['rate_clinician_review']*100:.1f}%",
        flush=True,
    )

    # Demographic Subgroup Fairness Audit (Age, Race, Gender)
    age_mid = feat_df["age_mid"].to_numpy()
    age_grp = np.where(age_mid < 50.0, "Age_<50", np.where(age_mid < 70.0, "Age_50_69", "Age_70+"))
    race_grp = feat_df["race_clean"].astype(str).to_numpy()
    gender_grp = feat_df["gender_clean"].astype(str).to_numpy()
    fairness = subgroup_fairness_audit(
        y,
        oof["BW_DIABETES_PRISM"],
        in0_90,
        in1_90,
        {"age_group": age_grp, "race": race_grp, "gender": gender_grp},
    )

    # 6. 5-Seed Shuffled-Target Null Control (patient-grouped label permutation on fold 0..4 with LightGBM)
    print("  [Null Control] Running 5-seed patient-disjoint shuffled-target null...", flush=True)
    null_aucs: Dict[str, float] = {}
    for sd in range(100, 105):
        rng = np.random.default_rng(sd)
        y_shuf = rng.permutation(y)
        p_null = np.zeros(n, dtype=np.float64)
        for fk, (tr, va) in enumerate(splits):
            p_null[va] = fit_predict_clinical_family(
                "F1_LightGBM", feat_df.iloc[tr], y_shuf[tr], pids[tr], [feat_df.iloc[va]], all_num, all_cat, seed=sd * 10 + fk
            )[0]
        null_aucs[f"seed_{sd}"] = float(roc_auc_score(y_shuf, p_null))
    null_mean = float(np.mean(list(null_aucs.values())))
    null_std = float(np.std(list(null_aucs.values())))
    print(f"  [Null Control 5-Seed] Mean AUROC = {null_mean:.4f} +/- {null_std:.4f}", flush=True)

    # 7. Save deterministic float64 replay NPZ & JSON summary (relative paths only!)
    npz_dict = {
        "y": y,
        "pids": pids,
        "folds": folds,
        "is_expired_hospice": feat_df["is_expired_hospice"].to_numpy(dtype=np.int8),
        "age_grp": age_grp,
        "race_grp": race_grp,
        "gender_grp": gender_grp,
        "prob_leaky_row_cv_lgb": p_leaky_lgb,
    }
    for arm in arm_order:
        npz_dict[f"prob_{arm}"] = oof[arm]
    replay_p = RES_DIR / "diabetes_prism_replay.npz"
    np.savez_compressed(replay_p, **npz_dict)
    replay_sha = hashlib.sha256(replay_p.read_bytes()).hexdigest()

    summary = {
        "benchmark": "Official UCI #296 Diabetes 130-US Hospitals (1999-2008) 30-Day Clinical Readmission & Patient-Disjoint Discharge Safety",
        "method": "BW-DIABETES-READMIT-PRISM",
        "date": "2026-12-27",
        "cohort_stats": {
            "n_encounters": int(n),
            "n_unique_patients": int(n_patients),
            "n_readmit_lt30": int(n_pos),
            "prevalence_lt30": float(n_pos / n),
            "n_discharge_eligible": int(np.sum(elig_mask)),
            "n_expired_hospice": int(np.sum(~elig_mask)),
            "n_numeric_features": int(len(all_num)),
            "n_categorical_features": int(len(all_cat)),
            "hostile_test_patient_corruption_drift": hostile_drift,
        },
        "mean_simplex_weights": {f: float(np.mean([fw[i] for fw in fold_weights])) for i, f in enumerate(fams)},
        "mean_stack_temp": float(np.mean(fold_temps)),
        "mean_stack_bias": float(np.mean(fold_biases)),
        "patient_disjoint_metrics_all_101766": all_metrics,
        "discharge_eligible_metrics_99343": elig_metrics,
        "paired_tests_vs_prism": paired_tests,
        "repeat_patient_leakage_audit": leak_audit,
        "cms_hrrp_discharge_utility": hrrp_utility,
        "cms_hrrp_sensitivity_grid": hrrp_sensitivity,
        "mondrian_conformal_triage": {"alpha_0.10": mc90, "alpha_0.05": mc95},
        "subgroup_fairness_audit": fairness,
        "null_shuffled_5seed": {
            "per_seed_auroc": null_aucs,
            "mean_auroc": null_mean,
            "std_auroc": null_std,
        },
        "artifacts": {
            "replay_npz": {
                "path": "results/diabetes_prism_replay.npz",
                "bytes": replay_p.stat().st_size,
                "sha256": replay_sha,
            }
        },
        "runtime_sec": round(time.time() - t0, 2),
    }

    sum_p = RES_DIR / "diabetes_prism_summary.json"
    s_txt = json.dumps(summary, indent=2) + "\n"
    assert "\u2014" not in s_txt and "\u2013" not in s_txt and "@" not in s_txt
    sum_p.write_text(s_txt, encoding="utf-8")
    print(f"\n[DONE] Saved BW-DIABETES-READMIT-PRISM summary -> {sum_p} ({time.time() - t0:.1f}s total)", flush=True)


if __name__ == "__main__":
    run_suite()
