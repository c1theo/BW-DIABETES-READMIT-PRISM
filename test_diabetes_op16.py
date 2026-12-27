"""Hostile OP-16 Verification Suite for BW-DIABETES-READMIT-PRISM on Official UCI #296
Diabetes 130-US Hospitals (101,766 Encounters, 71,518 Unique Patients).
Strictly generic hygiene checks only; portable relative paths only; zero em/en dashes.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from diabetes_features import build_encounter_features, load_raw_diabetes
from diabetes_models import (
    cms_hrrp_net_utility,
    compute_clf_metrics,
    mondrian_conformal_oof_binary,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"


def test_01_official_uci296_sha256_manifest():
    manifest = json.loads((DATA_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    assert len(manifest) == 3
    for rel, info in manifest.items():
        p = DATA_DIR / rel
        assert p.exists(), f"Missing official file {p}"
        assert p.stat().st_size == info["bytes"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == info["sha256"]


def test_02_zero_patient_overlap_and_live_hostile_corruption_invariance():
    z = np.load(RES_DIR / "diabetes_prism_replay.npz", allow_pickle=False)
    pids = z["pids"]
    folds = z["folds"]
    assert len(pids) == 101766
    assert len(np.unique(pids)) == 71518
    for i in range(5):
        for j in range(i + 1, 5):
            assert len(set(pids[folds == i]) & set(pids[folds == j])) == 0

    # LIVE hostile +1e9 test-patient corruption invariance on encounter-local features
    raw = load_raw_diabetes()
    f0, grp, _, _ = build_encounter_features(raw)
    raw_bad = raw.copy()
    te0 = folds == 0
    for c in ["time_in_hospital", "num_lab_procedures", "num_medications", "number_inpatient", "number_emergency"]:
        raw_bad.loc[te0, c] = 1e9
    raw_bad.loc[te0, "readmitted"] = "<30"
    f1, _, _, _ = build_encounter_features(raw_bad)
    tr0 = ~te0
    drift = float(np.max(np.abs(f0.loc[tr0, grp["all_num"]].to_numpy() - f1.loc[tr0, grp["all_num"]].to_numpy())))
    assert drift == 0.0, f"Hostile corruption drift = {drift}"


def test_03_independent_zero_drift_npz_replay_all_10_arms():
    summary = json.loads((RES_DIR / "diabetes_prism_summary.json").read_text(encoding="utf-8"))
    npz_p = RES_DIR / "diabetes_prism_replay.npz"
    assert summary["artifacts"]["replay_npz"]["path"] == "results/diabetes_prism_replay.npz"
    assert hashlib.sha256(npz_p.read_bytes()).hexdigest() == summary["artifacts"]["replay_npz"]["sha256"]

    z = np.load(npz_p, allow_pickle=False)
    y = z["y"]
    elig = z["is_expired_hospice"] == 0
    for arm, logged in summary["patient_disjoint_metrics_all_101766"].items():
        pr = z[f"prob_{arm}"]
        rec = compute_clf_metrics(y, pr)
        assert abs(rec["auroc"] - logged["auroc"]) < 1e-10
        assert abs(rec["auprc"] - logged["auprc"]) < 1e-10
        assert abs(rec["brier"] - logged["brier"]) < 1e-10
        assert abs(rec["logloss"] - logged["logloss"]) < 1e-10

        rec_el = compute_clf_metrics(y[elig], pr[elig])
        log_el = summary["discharge_eligible_metrics_99343"][arm]
        assert abs(rec_el["auroc"] - log_el["auroc"]) < 1e-10

        rec_u = cms_hrrp_net_utility(y, pr)
        log_u = summary["cms_hrrp_discharge_utility"][arm]
        assert abs(rec_u["net_savings_per_1000_usd"] - log_u["net_savings_per_1000_usd"]) < 1e-8


def test_04_mondrian_conformal_and_leakage_audit_verification():
    summary = json.loads((RES_DIR / "diabetes_prism_summary.json").read_text(encoding="utf-8"))
    z = np.load(RES_DIR / "diabetes_prism_replay.npz", allow_pickle=False)
    for alpha in (0.10, 0.05):
        cr, _, _ = mondrian_conformal_oof_binary(z["y"], z["prob_BW_DIABETES_PRISM"], z["folds"], alpha=alpha)
        logged = summary["mondrian_conformal_triage"][f"alpha_{alpha:.2f}"]
        assert abs(cr["cov_overall"] - logged["cov_overall"]) < 1e-10
        assert abs(cr["cov_readmit30"] - logged["cov_readmit30"]) < 1e-10
        assert cr["cov_no_readmit"] >= (1.0 - alpha) - 0.01
        assert cr["cov_readmit30"] >= (1.0 - alpha) - 0.01
        assert cr["rate_empty"] == 0.0

    lk = summary["repeat_patient_leakage_audit"]
    assert lk["naive_row_cv_lgb_auroc"] > lk["honest_disjoint_lgb_auroc"]


def test_05_shuffled_target_null_5seed_sanity():
    summary = json.loads((RES_DIR / "diabetes_prism_summary.json").read_text(encoding="utf-8"))
    nd = summary["null_shuffled_5seed"]
    assert len(nd["per_seed_auroc"]) == 5
    assert 0.48 <= nd["mean_auroc"] <= 0.52


def test_06_generic_cleanroom_hygiene_zero_dashes_zero_handles_zero_tabpfn():
    abs_path_re = re.compile(r"[A-Za-z]:\\Users\\|/home/[a-zA-Z0-9_-]+/")
    handle_re = re.compile(r"(?<![A-Za-z0-9_.])@[a-zA-Z][a-zA-Z0-9_-]*")
    for p in ROOT.glob("*.py"):
        src = p.read_text(encoding="utf-8")
        assert "\u2014" not in src and "\u2013" not in src, f"Dash in {p.name}"
        if p.name != Path(__file__).name:
            assert not abs_path_re.search(src), f"Abs path in {p.name}"
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                names = [a.name for a in node.names]
                assert "tabpfn" not in " ".join([mod] + names).lower(), f"TabPFN in {p.name}"

    scan_files = (
        list(ROOT.glob("*.md"))
        + list(DATA_DIR.glob("*.json"))
        + list(RES_DIR.glob("*.json"))
        + list((ROOT / "paper").glob("*"))
    )
    for p in scan_files:
        if p.is_file() and p.suffix.lower() in (".md", ".json", ".tex"):
            txt = p.read_text(encoding="utf-8")
            assert "\u2014" not in txt and "\u2013" not in txt, f"Dash in {p}"
            assert not abs_path_re.search(txt), f"Abs path in {p}"
            assert "@" not in txt and not handle_re.search(txt), f"@ in {p}"
