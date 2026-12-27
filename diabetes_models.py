"""Clinical Models, Entity-Embedding ResMLP (RTX 4060), Statistical Tests,
Mondrian Conformal Clinical Discharge Triage, CMS HRRP Utility & Fairness Audit
for BW-DIABETES-READMIT-PRISM (Official UCI #296: 101,766 Encounters, 71,518 Patients).
Zero TabPFN weights; zero em/en dashes; portable relative paths only.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from typing import Dict, List, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.stats import norm, rankdata, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


def clip_prob(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def logit(p: np.ndarray) -> np.ndarray:
    q = clip_prob(p)
    return np.log(q / (1.0 - q))


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_c = np.clip(np.asarray(z, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_c))


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = clip_prob(p)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < n_bins - 1 else p <= edges[i + 1])
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def compute_clf_metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y, dtype=np.int64)
    p = clip_prob(p)
    top20_thr = float(np.quantile(p, 0.80))
    pred20 = (p >= top20_thr).astype(np.int64)
    pos = y == 1
    neg = y == 0
    tpr20 = float(np.mean(pred20[pos] == 1)) if np.any(pos) else 0.0
    fpr20 = float(np.mean(pred20[neg] == 1)) if np.any(neg) else 0.0
    ppv20 = float(np.mean(y[pred20 == 1] == 1)) if np.any(pred20 == 1) else 0.0
    return {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "logloss": float(log_loss(y, p)),
        "ece": expected_calibration_error(y, p, n_bins=15),
        "recall_top20": tpr20,
        "fpr_top20": fpr20,
        "ppv_top20": ppv20,
    }


def delong_paired_test(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> Dict[str, float]:
    """Exact fast O(n log n) Sun & Xu (2014) DeLong paired AUROC test for N = 101,766."""
    y = np.asarray(y_true, dtype=np.int64)
    pos = y == 1
    neg = y == 0
    m = int(np.sum(pos))
    n = int(np.sum(neg))

    def _structural(scores: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        x = scores[pos]
        z = scores[neg]
        tx = rankdata(x)
        tz = rankdata(z)
        t_all = rankdata(np.concatenate([x, z]))
        v10 = (t_all[:m] - tx) / n
        v01 = 1.0 - (t_all[m:] - tz) / m
        auc = float(np.mean(v10))
        return auc, v10, v01

    auc_a, v10_a, v01_a = _structural(np.asarray(p_a, dtype=np.float64))
    auc_b, v10_b, v01_b = _structural(np.asarray(p_b, dtype=np.float64))
    d10 = v10_a - v10_b
    d01 = v01_a - v01_b
    var_diff = float(np.var(d10, ddof=1) / m + np.var(d01, ddof=1) / n)
    se = float(np.sqrt(max(var_diff, 1e-18)))
    z_stat = float((auc_a - auc_b) / se)
    p_val = float(2.0 * norm.sf(abs(z_stat)))
    return {"diff": float(auc_a - auc_b), "se": se, "z": z_stat, "p_two_sided": p_val}


def paired_patient_wilcoxon_nll(
    y: np.ndarray, pids: np.ndarray, p_prism: np.ndarray, p_base: np.ndarray
) -> Dict[str, float]:
    """Two-sided paired Wilcoxon signed-rank test on patient-mean NLL across all 71,518 unique patients."""
    y = np.asarray(y, dtype=np.float64)
    pa = clip_prob(p_prism)
    pb = clip_prob(p_base)
    nll_a = -(y * np.log(pa) + (1.0 - y) * np.log(1.0 - pa))
    nll_b = -(y * np.log(pb) + (1.0 - y) * np.log(1.0 - pb))
    df_p = pd.DataFrame({"pid": pids, "diff": nll_b - nll_a}).groupby("pid", sort=False)["diff"].mean()
    diff = df_p.to_numpy(dtype=np.float64)
    nz = diff[diff != 0.0]
    p_val = float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) > 0 else 1.0
    return {
        "n_patients": int(len(diff)),
        "mean_nll_gain": float(np.mean(diff)),
        "wins": int(np.sum(diff > 0)),
        "ties": int(np.sum(diff == 0)),
        "losses": int(np.sum(diff < 0)),
        "p_two_sided": p_val,
    }


def fit_nll_logit_stack(
    probs_list: Sequence[np.ndarray], y: np.ndarray, l2_reg: float = 0.005
) -> Tuple[np.ndarray, float, float]:
    """Convex simplex weights in logit space + global temperature & intercept calibration."""
    M = np.column_stack([logit(p) for p in probs_list])
    y_f = np.asarray(y, dtype=np.float64)
    k = M.shape[1]
    u = np.ones(k, dtype=np.float64) / k

    def obj(params: np.ndarray) -> float:
        w = params[:k]
        temp = params[k]
        bias = params[k + 1]
        z = temp * (M @ w) + bias
        p = sigmoid(z)
        nll = -float(np.mean(y_f * np.log(clip_prob(p)) + (1.0 - y_f) * np.log(1.0 - clip_prob(p))))
        reg = l2_reg * float(np.sum((w - u) ** 2)) + 1e-4 * float((temp - 1.0) ** 2 + bias ** 2)
        return nll + reg

    x0 = np.concatenate([u, [1.0, 0.0]])
    bounds = [(0.0, 1.0)] * k + [(0.4, 2.5), (-1.5, 1.5)]
    cons = [{"type": "eq", "fun": lambda x: float(np.sum(x[:k]) - 1.0)}]
    res = minimize(obj, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 250, "ftol": 1e-10})
    w = np.maximum(res.x[:k], 0.0)
    w = w / np.sum(w)
    return w, float(res.x[k]), float(res.x[k + 1])


def apply_logit_stack(probs_list: Sequence[np.ndarray], w: np.ndarray, temp: float, bias: float) -> np.ndarray:
    M = np.column_stack([logit(p) for p in probs_list])
    return clip_prob(sigmoid(temp * (M @ w) + bias))


def cms_hrrp_net_utility(
    y: np.ndarray,
    p: np.ndarray,
    cost_intervention: float = 500.0,
    cost_readmit: float = 15000.0,
    efficacy: float = 0.25,
) -> Dict[str, float]:
    """CMS Hospital Readmissions Reduction Program (HRRP) Net Clinical Utility per 1,000 discharges.
    Intervene when expected avoided readmission cost p * efficacy * cost_readmit >= cost_intervention,
    i.e., Bayes decision threshold p* = cost_intervention / (efficacy * cost_readmit).
    """
    y = np.asarray(y, dtype=np.int64)
    p = clip_prob(p)
    thr = cost_intervention / (efficacy * cost_readmit)
    intervene = p >= thr
    n = len(y)
    tp = int(np.sum(intervene & (y == 1)))
    n_int = int(np.sum(intervene))
    gross_saved = tp * efficacy * cost_readmit
    total_cost = n_int * cost_intervention
    net_savings_per_1k = (gross_saved - total_cost) * (1000.0 / n)
    # Treat-all baseline savings per 1,000 discharges
    treat_all_per_1k = (float(np.sum(y == 1)) * efficacy * cost_readmit - n * cost_intervention) * (1000.0 / n)
    return {
        "decision_threshold": float(thr),
        "intervention_rate": float(n_int / n),
        "readmit_capture_rate": float(tp / max(int(np.sum(y == 1)), 1)),
        "ppv_intervened": float(tp / max(n_int, 1)),
        "net_savings_per_1000_usd": float(net_savings_per_1k),
        "treat_all_net_per_1000_usd": float(treat_all_per_1k),
        "gain_over_treat_all_per_1000_usd": float(net_savings_per_1k - treat_all_per_1k),
    }


def mondrian_conformal_oof_binary(
    y: np.ndarray, p: np.ndarray, folds: np.ndarray, alpha: float = 0.10
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Strictly out-of-fold Mondrian Conformal Prediction (class-conditional quantiles on folds != k)."""
    y = np.asarray(y, dtype=np.int64)
    p = clip_prob(p)
    folds = np.asarray(folds, dtype=np.int64)
    n = len(y)
    in_0 = np.zeros(n, dtype=bool)
    in_1 = np.zeros(n, dtype=bool)
    for fk in np.unique(folds):
        cal = folds != fk
        te = folds == fk
        s0 = p[cal & (y == 0)]
        s1 = 1.0 - p[cal & (y == 1)]
        q0 = float(np.quantile(s0, min(np.ceil((len(s0) + 1) * (1.0 - alpha)) / len(s0), 1.0), method="higher"))
        q1 = float(np.quantile(s1, min(np.ceil((len(s1) + 1) * (1.0 - alpha)) / len(s1), 1.0), method="higher"))
        in_0[te] = p[te] <= q0
        in_1[te] = (1.0 - p[te]) <= q1

    cov_0 = float(np.mean(in_0[y == 0]))
    cov_1 = float(np.mean(in_1[y == 1]))
    cov_all = float(np.mean(np.where(y == 1, in_1, in_0)))
    auto_safe = in_0 & (~in_1)
    auto_high = (~in_0) & in_1
    refer = in_0 & in_1
    empty = (~in_0) & (~in_1)
    res = {
        "alpha": float(alpha),
        "target_coverage": float(1.0 - alpha),
        "cov_no_readmit": cov_0,
        "cov_readmit30": cov_1,
        "cov_overall": cov_all,
        "rate_auto_safe_discharge": float(np.mean(auto_safe)),
        "rate_auto_high_risk": float(np.mean(auto_high)),
        "rate_clinician_review": float(np.mean(refer)),
        "rate_empty": float(np.mean(empty)),
        "auto_safe_miss_rate": float(np.mean(y[auto_safe] == 1)) if np.any(auto_safe) else 0.0,
        "auto_high_ppv": float(np.mean(y[auto_high] == 1)) if np.any(auto_high) else 0.0,
    }
    return res, in_0, in_1


def subgroup_fairness_audit(
    y: np.ndarray, p: np.ndarray, in_0_90: np.ndarray, in_1_90: np.ndarray, groups: Dict[str, np.ndarray]
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Comprehensive demographic subgroup fairness audit (Age, Race, Gender):
    AUROC, AUPRC, Brier, ECE, Recall@Top20%, FPR@Top20%, Equalized Odds gap, and Mondrian 90% coverage.
    """
    y = np.asarray(y, dtype=np.int64)
    p = clip_prob(p)
    top20_thr = float(np.quantile(p, 0.80))
    pred20 = (p >= top20_thr).astype(np.int64)
    covered90 = np.where(y == 1, in_1_90, in_0_90)

    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for axis_name, arr in groups.items():
        axis_dict: Dict[str, Dict[str, float]] = {}
        tprs, fprs, aucs = [], [], []
        for val in sorted(pd.unique(arr).tolist()):
            m = arr == val
            n_g = int(np.sum(m))
            if n_g < 100 or int(np.sum(y[m] == 1)) < 15:
                continue
            yg, pg = y[m], p[m]
            p20g = pred20[m]
            tpr = float(np.mean(p20g[yg == 1] == 1))
            fpr = float(np.mean(p20g[yg == 0] == 1))
            auc = float(roc_auc_score(yg, pg))
            tprs.append(tpr)
            fprs.append(fpr)
            aucs.append(auc)
            axis_dict[str(val)] = {
                "n": n_g,
                "prevalence": float(np.mean(yg)),
                "auroc": auc,
                "auprc": float(average_precision_score(yg, pg)),
                "brier": float(brier_score_loss(yg, pg)),
                "ece": expected_calibration_error(yg, pg, n_bins=10),
                "tpr_top20": tpr,
                "fpr_top20": fpr,
                "mondrian_90_cov": float(np.mean(covered90[m])),
            }
        axis_dict["_summary_gaps"] = {
            "auroc_gap": float(max(aucs) - min(aucs)) if aucs else 0.0,
            "tpr_equal_opp_gap": float(max(tprs) - min(tprs)) if tprs else 0.0,
            "fpr_gap": float(max(fprs) - min(fprs)) if fprs else 0.0,
        }
        out[axis_name] = axis_dict
    return out


# =============================================================================
# STRICTLY INSIDE-FOLD CATEGORICAL ENCODING & 5-FAMILY MODEL TRAINER
# =============================================================================
def _encode_cats_for_fold(
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    pids_tr: np.ndarray,
    df_eval_list: List[pd.DataFrame],
    cat_cols: List[str],
    smooth: float = 30.0,
) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray, List[np.ndarray], List[int]]:
    """Strictly inside-fold encoding:
    - Out-of-fold patient-grouped smoothed target encoding + frequency encoding for LogReg/linear features
    - Integer category indices (0=UNK) for Entity Embeddings & tree categoricals
    """
    prior = float(np.mean(y_tr))
    n_tr = len(df_tr)
    te_tr_list: List[np.ndarray] = []
    te_ev_lists: List[List[np.ndarray]] = [[] for _ in df_eval_list]
    idx_tr_list: List[np.ndarray] = []
    idx_ev_lists: List[List[np.ndarray]] = [[] for _ in df_eval_list]
    cardinalities: List[int] = []

    inner_sgkf = StratifiedGroupKFold(n_splits=3)
    inner_splits = list(inner_sgkf.split(np.zeros(n_tr), y_tr, pids_tr))

    for col in cat_cols:
        s_tr = df_tr[col].astype(str).to_numpy()
        # Vocabulary from train ONLY (min frequency >= 10 -> else UNK=0)
        vc = pd.Series(s_tr).value_counts()
        keep = vc[vc >= 10].index.tolist()
        vocab = {v: i + 1 for i, v in enumerate(keep)}
        cardinalities.append(len(vocab) + 1)

        idx_tr = np.array([vocab.get(v, 0) for v in s_tr], dtype=np.int64)
        idx_tr_list.append(idx_tr)
        for j, dfe in enumerate(df_eval_list):
            se = dfe[col].astype(str).to_numpy()
            idx_ev_lists[j].append(np.array([vocab.get(v, 0) for v in se], dtype=np.int64))

        # Inside-train OOF patient-grouped smoothed target encoding (zero target memorization!)
        te_tr = np.full(n_tr, prior, dtype=np.float32)
        for itr, iva in inner_splits:
            tmp = pd.DataFrame({"c": s_tr[itr], "y": y_tr[itr]}).groupby("c")["y"].agg(["count", "sum"])
            mp = ((tmp["sum"] + smooth * prior) / (tmp["count"] + smooth)).to_dict()
            te_tr[iva] = np.array([mp.get(v, prior) for v in s_tr[iva]], dtype=np.float32)

        # Full-train smoothed map for eval splits
        tmp_full = pd.DataFrame({"c": s_tr, "y": y_tr}).groupby("c")["y"].agg(["count", "sum"])
        mp_full = ((tmp_full["sum"] + smooth * prior) / (tmp_full["count"] + smooth)).to_dict()
        freq_map = (vc / float(n_tr)).to_dict()

        freq_tr = np.array([freq_map.get(v, 0.0) for v in s_tr], dtype=np.float32)
        te_tr_list.extend([te_tr, np.log1p(freq_tr * 100.0).astype(np.float32)])
        for j, dfe in enumerate(df_eval_list):
            se = dfe[col].astype(str).to_numpy()
            te_ev = np.array([mp_full.get(v, prior) for v in se], dtype=np.float32)
            fr_ev = np.array([freq_map.get(v, 0.0) for v in se], dtype=np.float32)
            te_ev_lists[j].extend([te_ev, np.log1p(fr_ev * 100.0).astype(np.float32)])

    te_tr_mat = np.column_stack(te_tr_list).astype(np.float32)
    te_ev_mats = [np.column_stack(lst).astype(np.float32) for lst in te_ev_lists]
    idx_tr_mat = np.column_stack(idx_tr_list).astype(np.int64)
    idx_ev_mats = [np.column_stack(lst).astype(np.int64) for lst in idx_ev_lists]
    return te_tr_mat, te_ev_mats, idx_tr_mat, idx_ev_mats, cardinalities


class ClinicalEntityEmbedResMLP(nn.Module):
    """RTX 4060 Clinical Entity-Embedding + Residual MLP for 30-day Hospital Readmission."""

    def __init__(self, n_num: int, cardinalities: List[int], hidden: int = 192, dropout: float = 0.25):
        super().__init__()
        self.embs = nn.ModuleList()
        emb_tot = 0
        for card in cardinalities:
            dim = min(20, max(4, (card + 1) // 2))
            self.embs.append(nn.Embedding(card, dim))
            emb_tot += dim
        self.in_proj = nn.Sequential(
            nn.Linear(n_num + emb_tot, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.b1 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.b2 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()
        self.head = nn.Linear(hidden, 1)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        e_list = [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        x = torch.cat([x_num] + e_list, dim=1)
        h = self.in_proj(x)
        h = self.act(h + 0.5 * self.b1(h))
        h = self.act(h + 0.5 * self.b2(h))
        return self.head(h).squeeze(-1)


def train_predict_entity_resmlp(
    X_num_tr: np.ndarray,
    X_cat_tr: np.ndarray,
    y_tr: np.ndarray,
    eval_pairs: List[Tuple[np.ndarray, np.ndarray]],
    cardinalities: List[int],
    seed: int = 42,
    epochs: int = 14,
) -> List[np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sc = StandardScaler()
    Xn_tr = np.clip(sc.fit_transform(X_num_tr), -8.0, 8.0).astype(np.float32)
    Xn_evs = [np.clip(sc.transform(xn), -8.0, 8.0).astype(np.float32) for xn, _ in eval_pairs]

    model = ClinicalEntityEmbedResMLP(Xn_tr.shape[1], cardinalities, hidden=192, dropout=0.25).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    tn_tr = torch.from_numpy(Xn_tr)
    tc_tr = torch.from_numpy(X_cat_tr)
    ty_tr = torch.from_numpy(y_tr.astype(np.float32))
    n = len(y_tr)
    bs = 512
    rng = np.random.default_rng(seed)

    swa_state: Dict[str, torch.Tensor] | None = None
    swa_n = 0
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            xb_n = tn_tr[idx].to(dev, non_blocking=True)
            xb_c = tc_tr[idx].to(dev, non_blocking=True)
            yb = ty_tr[idx].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb_n, xb_c), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep >= epochs - 4:
            if swa_state is None:
                swa_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                for k, v in model.state_dict().items():
                    swa_state[k] += v.detach()
            swa_n += 1

    if swa_state is not None and swa_n > 0:
        for k in swa_state:
            swa_state[k] = swa_state[k] / float(swa_n)
        model.load_state_dict(swa_state)

    model.eval()
    preds: List[np.ndarray] = []
    with torch.no_grad():
        for xn_e, (_, xc_e) in zip(Xn_evs, eval_pairs):
            out_chunks = []
            for i in range(0, len(xn_e), 2048):
                xb_n = torch.from_numpy(xn_e[i : i + 2048]).to(dev)
                xb_c = torch.from_numpy(xc_e[i : i + 2048]).to(dev)
                out_chunks.append(torch.sigmoid(model(xb_n, xb_c)).cpu().numpy())
            preds.append(clip_prob(np.concatenate(out_chunks)))
    return preds


def fit_predict_clinical_family(
    fam: str,
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    pids_tr: np.ndarray,
    df_eval_list: List[pd.DataFrame],
    num_cols: List[str],
    cat_cols: List[str],
    seed: int = 42,
) -> List[np.ndarray]:
    """Fit any of the 5 orthogonal clinical families strictly on df_tr and predict on df_eval_list."""
    Xn_tr = df_tr[num_cols].to_numpy(dtype=np.float32)
    Xn_evs = [dfe[num_cols].to_numpy(dtype=np.float32) for dfe in df_eval_list]

    te_tr, te_evs, idx_tr, idx_evs, cards = _encode_cats_for_fold(df_tr, y_tr, pids_tr, df_eval_list, cat_cols)

    if fam == "B0_LogReg_L2":
        sc = StandardScaler()
        X_tr_f = np.clip(sc.fit_transform(np.hstack([Xn_tr, te_tr])), -8.0, 8.0)
        X_ev_fs = [np.clip(sc.transform(np.hstack([xn, te])), -8.0, 8.0) for xn, te in zip(Xn_evs, te_evs)]
        clf = LogisticRegression(C=0.15, max_iter=1000, random_state=seed)
        clf.fit(X_tr_f, y_tr)
        return [clip_prob(clf.predict_proba(xe)[:, 1]) for xe in X_ev_fs]

    if fam == "F1_LightGBM":
        # Numeric + inside-fold smoothed TE + integer categoricals
        X_tr_lgb = np.hstack([Xn_tr, te_tr, idx_tr.astype(np.float32)])
        X_ev_lgbs = [np.hstack([xn, te, ix.astype(np.float32)]) for xn, te, ix in zip(Xn_evs, te_evs, idx_evs)]
        n_cont = Xn_tr.shape[1] + te_tr.shape[1]
        cat_idx = list(range(n_cont, n_cont + idx_tr.shape[1]))
        clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=450,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=60,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=5.0,
            force_col_wise=True,
            n_jobs=1,
            random_state=seed,
            verbose=-1,
        )
        clf.fit(X_tr_lgb, y_tr, categorical_feature=cat_idx)
        return [clip_prob(clf.predict_proba(xe)[:, 1]) for xe in X_ev_lgbs]

    if fam == "F2_CatBoost":
        # Numeric + native string categoricals (CatBoost ordered target statistics!)
        tr_cb = pd.concat([df_tr[num_cols].reset_index(drop=True), df_tr[cat_cols].astype(str).reset_index(drop=True)], axis=1)
        ev_cbs = [
            pd.concat([dfe[num_cols].reset_index(drop=True), dfe[cat_cols].astype(str).reset_index(drop=True)], axis=1)
            for dfe in df_eval_list
        ]
        clf = CatBoostClassifier(
            loss_function="Logloss",
            iterations=650,
            learning_rate=0.045,
            depth=6,
            l2_leaf_reg=8.0,
            allow_writing_files=False,
            used_ram_limit="2gb",
            random_seed=seed,
            thread_count=1,
            verbose=0,
        )
        clf.fit(tr_cb, y_tr, cat_features=cat_cols)
        return [clip_prob(clf.predict_proba(xe)[:, 1]) for xe in ev_cbs]

    if fam == "F3_XGBoost":
        # Numeric + inside-fold smoothed TE + pandas category native optimal partitioning
        tr_x = pd.DataFrame(np.hstack([Xn_tr, te_tr]))
        ev_xs = [pd.DataFrame(np.hstack([xn, te])) for xn, te in zip(Xn_evs, te_evs)]
        base_c = tr_x.shape[1]
        for ci in range(idx_tr.shape[1]):
            cats = list(range(cards[ci]))
            tr_x[base_c + ci] = pd.Categorical(idx_tr[:, ci], categories=cats)
            for j, ev_x in enumerate(ev_xs):
                ev_x[base_c + ci] = pd.Categorical(idx_evs[j][:, ci], categories=cats)
        clf = xgb.XGBClassifier(
            objective="binary:logistic",
            n_estimators=450,
            learning_rate=0.03,
            max_depth=5,
            min_child_weight=25.0,
            subsample=0.80,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=6.0,
            tree_method="hist",
            enable_categorical=True,
            max_cat_to_onehot=4,
            eval_metric="logloss",
            n_jobs=1,
            random_state=seed,
        )
        clf.fit(tr_x, y_tr)
        return [clip_prob(clf.predict_proba(xe)[:, 1]) for xe in ev_xs]

    if fam == "F4_Clinical_EntityEmbed_ResMLP":
        X_tr_cont = np.hstack([Xn_tr, te_tr])
        eval_pairs = [(np.hstack([xn, te]), ix) for xn, te, ix in zip(Xn_evs, te_evs, idx_evs)]
        return train_predict_entity_resmlp(X_tr_cont, idx_tr, y_tr, eval_pairs, cards, seed=seed, epochs=14)

    raise ValueError(f"Unknown family: {fam}")
