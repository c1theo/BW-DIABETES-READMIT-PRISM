"""Generate crisp 300-DPI 4-panel Hospital & Patient-Safety Dashboard for
BW-DIABETES-READMIT-PRISM on Official UCI #296 Diabetes 130-US Hospitals
(101,766 Encounters, 71,518 Unique Patients).
Portable relative paths only; zero em/en dashes; zero @ symbols.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"


def build_dashboard() -> Path:
    s = json.loads((RES_DIR / "diabetes_prism_summary.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.1,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0), dpi=300)
    fig.patch.set_facecolor("white")

    # --- Panel A: 10-Arm Strict Patient-Disjoint AUROC & Repeat-Patient Leakage Audit ---
    ax = axes[0, 0]
    m_all = s["patient_disjoint_metrics_all_101766"]
    lk = s["repeat_patient_leakage_audit"]
    order = [
        ("Abl_NoPriorUtil", "Abl: No Prior Util"),
        ("B0_LogReg_L2", "L2 LogReg"),
        ("Abl_NoICD9Clinical", "Abl: No ICD-9 Clinical"),
        ("Abl_NoMedTrajectory", "Abl: No Med Traj"),
        ("F4_Clinical_EntityEmbed_ResMLP", "EntityEmbed-ResMLP (GPU)"),
        ("F3_XGBoost", "XGBoost (Hist)"),
        ("F1_LightGBM", "LightGBM"),
        ("F2_CatBoost", "CatBoost"),
        ("Abl_EqualAvg", "Abl: Equal Avg"),
        ("BW_DIABETES_PRISM", "BW-DIABETES-PRISM"),
    ]
    yp = np.arange(len(order))
    aucs = [m_all[k]["auroc"] for k, _ in order]
    cols = [
        "#F59E0B", "#64748B", "#F59E0B", "#F59E0B",
        "#6366F1", "#3B82F6", "#3B82F6", "#3B82F6", "#0EA5E9", "#059669",
    ]
    bars = ax.barh(yp, aucs, height=0.66, color=cols)
    ax.axvline(
        lk["naive_row_cv_lgb_auroc"],
        color="#DC2626",
        linestyle="--",
        linewidth=1.3,
        label=f"Leaky Row-CV LGB ({lk['naive_row_cv_lgb_auroc']:.4f}, +{lk['overall_auroc_inflation_pp']:.2f} pp)",
    )
    ax.set_yticks(yp)
    ax.set_yticklabels([lbl for _, lbl in order], fontsize=7.4)
    lo_x = max(0.58, min(aucs) - 0.015)
    hi_x = max(max(aucs), lk["naive_row_cv_lgb_auroc"]) + 0.024
    ax.set_xlim(lo_x, hi_x)
    ax.set_ylim(-0.6, len(order) + 0.9)
    ax.set_xlabel("Strict 5-Fold Patient-Disjoint AUROC (N = 101,766 Encounters, 71,518 Patients)")
    ax.set_title("A. Patient-Disjoint 30-Day Readmission AUROC & Leakage Audit")
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(bars, aucs):
        ax.text(v + 0.0012, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", ha="left", fontsize=7.0, fontweight="bold", color="#0F172A")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.9)

    # --- Panel B: CMS HRRP Cost-Sensitive Net Savings per 1,000 Discharges ($500 Int, 25% Eff, $15k Penalty) ---
    ax = axes[0, 1]
    u_all = s["cms_hrrp_discharge_utility"]
    u_order = [
        ("Abl_NoPriorUtil", "Abl: No Prior Util"),
        ("B0_LogReg_L2", "L2 LogReg"),
        ("Abl_NoICD9Clinical", "Abl: No ICD-9"),
        ("F4_Clinical_EntityEmbed_ResMLP", "EntityEmbed-ResMLP"),
        ("F3_XGBoost", "XGBoost"),
        ("F1_LightGBM", "LightGBM"),
        ("F2_CatBoost", "CatBoost"),
        ("Abl_EqualAvg", "Equal Avg"),
        ("BW_DIABETES_PRISM", "BW-DIABETES-PRISM"),
    ]
    yu = np.arange(len(u_order))
    savs = [u_all[k]["net_savings_per_1000_usd"] / 1000.0 for k, _ in u_order]
    u_cols = ["#F59E0B", "#64748B", "#F59E0B", "#6366F1", "#3B82F6", "#3B82F6", "#3B82F6", "#0EA5E9", "#059669"]
    ubars = ax.barh(yu, savs, height=0.64, color=u_cols)
    ta_val = u_all["BW_DIABETES_PRISM"]["treat_all_net_per_1000_usd"] / 1000.0
    ax.axvline(0.0, color="#475569", linestyle="-", linewidth=0.9, label="Treat-None (USD 0k) | Treat-All: -USD 81.5k/1k")
    ax.set_yticks(yu)
    ax.set_yticklabels([lbl for _, lbl in u_order], fontsize=7.4)
    ax.set_xlim(0.0, max(savs) * 1.22)
    ax.set_ylim(-0.6, len(u_order) + 0.9)
    ax.set_xlabel("Net CMS HRRP Clinical Savings ($k USD per 1,000 Discharges; $500 Int / $15k Penalty)")
    ax.set_title("B. CMS HRRP Cost-Sensitive Hospital Discharge Utility")
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(ubars, savs):
        ax.text(v + max(savs) * 0.015, b.get_y() + b.get_height() / 2, f"${v:.1f}k", va="center", ha="left", fontsize=7.1, fontweight="bold", color="#0F172A")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.8)

    # --- Panel C: Out-of-Fold Mondrian Conformal Clinical Discharge Triage (90% and 95%) ---
    ax = axes[1, 0]
    mc90 = s["mondrian_conformal_triage"]["alpha_0.10"]
    mc95 = s["mondrian_conformal_triage"]["alpha_0.05"]
    xt = np.arange(2)
    bw = 0.44
    safe = np.array([mc90["rate_auto_safe_discharge"], mc95["rate_auto_safe_discharge"]]) * 100.0
    rev = np.array([mc90["rate_clinician_review"], mc95["rate_clinician_review"]]) * 100.0
    hi = np.array([mc90["rate_auto_high_risk"], mc95["rate_auto_high_risk"]]) * 100.0
    ax.bar(xt, safe, width=bw, color="#10B981", label="Auto-Safe Discharge {0}")
    ax.bar(xt, rev, width=bw, bottom=safe, color="#F59E0B", label="Clinician Review {0, 1}")
    ax.bar(xt, hi, width=bw, bottom=safe + rev, color="#EF4444", label="Auto-High-Risk Transition {1}")
    for i, cr in enumerate((mc90, mc95)):
        if safe[i] > 5:
            ax.text(i, safe[i] / 2, f"{safe[i]:.1f}%\n(miss {cr['auto_safe_miss_rate']*100:.1f}%)", ha="center", va="center", fontsize=7.1, fontweight="bold", color="white")
        if rev[i] > 6:
            ax.text(i, safe[i] + rev[i] / 2, f"{rev[i]:.1f}%\nClinician Review", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#0F172A")
        if hi[i] >= 9.0:
            ax.text(i, safe[i] + rev[i] + hi[i] / 2, f"{hi[i]:.1f}%\n(PPV {cr['auto_high_ppv']*100:.1f}%)", ha="center", va="center", fontsize=7.0, fontweight="bold", color="white")
        elif hi[i] > 4.0:
            ax.text(i, safe[i] + rev[i] + hi[i] / 2, f"{hi[i]:.1f}% (PPV {cr['auto_high_ppv']*100:.1f}%)", ha="center", va="center", fontsize=6.6, fontweight="bold", color="white")
    t_lbls = [
        f"90% Target (101,766 encs)\nCov(No)={mc90['cov_no_readmit']*100:.1f}%, Cov(<30)={mc90['cov_readmit30']*100:.1f}%",
        f"95% Target (101,766 encs)\nCov(No)={mc95['cov_no_readmit']*100:.1f}%, Cov(<30)={mc95['cov_readmit30']*100:.1f}%",
    ]
    ax.set_xticks(xt)
    ax.set_xticklabels(t_lbls, fontsize=7.6)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Share of Hospital Discharges (%)")
    ax.set_title("C. Out-of-Fold Mondrian Conformal Discharge Triage (0.0% Empty)")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=3, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.4)

    # --- Panel D: Demographic Subgroup Fairness Audit (AUROC & Mondrian 90% Coverage Parity) ---
    ax = axes[1, 1]
    fa = s["subgroup_fairness_audit"]
    sg_rows = []
    for k, lbl in [("Age_<50", "Age <50"), ("Age_50_69", "Age 50-69"), ("Age_70+", "Age 70+")]:
        v = fa["age_group"][k]
        sg_rows.append((f"{lbl} (n={v['n']:,})", v["auroc"], v["mondrian_90_cov"]))
    for k in ("Female", "Male"):
        v = fa["gender"][k]
        sg_rows.append((f"Sex: {k} (n={v['n']:,})", v["auroc"], v["mondrian_90_cov"]))
    for k in ("AfricanAmerican", "Asian", "Caucasian", "Hispanic"):
        v = fa["race"][k]
        sg_rows.append((f"Race: {k} (n={v['n']:,})", v["auroc"], v["mondrian_90_cov"]))
    ys = np.arange(len(sg_rows))
    h = 0.36
    sg_aucs = [r[1] for r in sg_rows]
    sg_covs = [r[2] for r in sg_rows]
    b1 = ax.barh(ys - h / 2, sg_aucs, height=h, color="#3B82F6", label="Subgroup AUROC")
    b2 = ax.barh(ys + h / 2, sg_covs, height=h, color="#059669", label="Mondrian 90% Coverage")
    ax.axvline(0.90, color="#065F46", linestyle="--", linewidth=1.0, alpha=0.75)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in sg_rows], fontsize=7.1)
    ax.set_xlim(0.55, 1.04)
    ax.set_ylim(-0.6, len(sg_rows) + 0.9)
    ax.set_xlabel("Subgroup Discrimination (AUROC) & Conformal Safety Coverage")
    ax.set_title("D. Subgroup Demographic Fairness Audit (Age, Gender, Race)")
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(b1, sg_aucs):
        ax.text(v + 0.005, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", ha="left", fontsize=6.5, color="#1D4ED8", fontweight="bold")
    for b, v in zip(b2, sg_covs):
        ax.text(v + 0.005, b.get_y() + b.get_height() / 2, f"{v*100:.1f}%", va="center", ha="left", fontsize=6.5, color="#065F46", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.8)

    fig.suptitle(
        "BespokeWorks BW-DIABETES-READMIT-PRISM: Patient-Disjoint 30-Day Readmission, HRRP Utility & Fairness (UCI #296, 101,766 Encounters)",
        fontsize=10.8, fontweight="bold", color="#0F172A", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_p = RES_DIR / "fig1_bw_diabetes_readmit_prism_dashboard.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI Diabetes Readmission dashboard -> {out_p} ({out_p.stat().st_size:,} B)")
    return out_p


if __name__ == "__main__":
    build_dashboard()
