"""Multi-output Bayesian HPO, group-aware split conformal calibration, and exact 2D-EHVI.

Usage:
    python run_conformal_and_al.py --data-dir ./data --out-dir ./outputs/conformal
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import optuna
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, RepeatedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from features import assign_alloy_system, get_nested_feature_sets, load_cleaned_a1_a2

optuna.logging.set_verbosity(optuna.logging.WARNING)


def fit_boot_ensemble_pred(X_tr, y_tr, X_eval_list, params, n_boot: int = 20, seed: int = 42):
    out = [np.zeros((n_boot, len(X_ev))) for X_ev in X_eval_list]
    for b in range(n_boot):
        idx = np.random.RandomState(seed + b).choice(len(X_tr), len(X_tr), replace=True)
        mdl = XGBRegressor(**params, random_state=seed + b, n_jobs=-1).fit(X_tr[idx], y_tr[idx])
        for i, X_ev in enumerate(X_eval_list):
            out[i][b] = mdl.predict(X_ev)
    return [(arr.mean(axis=0), arr.std(axis=0) + 1e-3) for arr in out]


def summarize_conformal(cache: List[Dict], alpha: float = 0.10, mode: str = "group_joint") -> Dict:
    cov_u, cov_e, cov_jr, cov_jg, w_u, w_e, qs_u, qs_e = [], [], [], [], [], [], [], []
    err_u_all, sig_u_all, err_e_all, sig_e_all = [], [], [], []

    for d in cache:
        ru_cal = np.abs(d["yu_cal"] - d["mu_u_cal"]) / d["sig_u_cal"]
        re_cal = np.abs(d["ye_cal"] - d["mu_e_cal"]) / d["sig_e_cal"]

        if mode == "group_joint":
            s_row = np.maximum(ru_cal, re_cal)
            grp_s = pd.DataFrame({"g": d["cal_grp"], "s": s_row}).groupby("g")["s"].max().values
            ng = len(grp_s)
            ql = min(1.0, np.ceil((ng + 1) * (1.0 - alpha)) / ng)
            qu = qe = float(np.quantile(grp_s, ql, method="higher"))
        elif mode == "row_joint":
            s_row = np.maximum(ru_cal, re_cal)
            nr = len(s_row)
            ql = min(1.0, np.ceil((nr + 1) * (1.0 - alpha)) / nr)
            qu = qe = float(np.quantile(s_row, ql, method="higher"))
        else:
            nr = len(ru_cal)
            ql = min(1.0, np.ceil((nr + 1) * (1.0 - alpha)) / nr)
            qu = float(np.quantile(ru_cal, ql, method="higher"))
            qe = float(np.quantile(re_cal, ql, method="higher"))

        qs_u.append(qu)
        qs_e.append(qe)
        in_u = np.abs(d["yu_te"] - d["mu_u_te"]) <= qu * d["sig_u_te"]
        in_e = np.abs(d["ye_te"] - d["mu_e_te"]) <= qe * d["sig_e_te"]
        both = in_u & in_e
        jg = pd.DataFrame({"g": d["te_grp"], "b": both}).groupby("g")["b"].all().mean()

        cov_u.append(in_u.mean())
        cov_e.append(in_e.mean())
        cov_jr.append(both.mean())
        cov_jg.append(jg)
        w_u.append(np.mean(2.0 * qu * d["sig_u_te"]))
        w_e.append(np.mean(2.0 * qe * d["sig_e_te"]))
        err_u_all.append(np.abs(d["yu_te"] - d["mu_u_te"]))
        sig_u_all.append(d["sig_u_te"])
        err_e_all.append(np.abs(d["ye_te"] - d["mu_e_te"]))
        sig_e_all.append(d["sig_e_te"])

    return {
        "Method": f"{mode}_{int((1 - alpha) * 100)}%",
        "Target_Coverage": 1.0 - alpha,
        "q_UTS": round(float(np.mean(qs_u)), 3),
        "q_EL": round(float(np.mean(qs_e)), 3),
        "UTS_Coverage": round(float(np.mean(cov_u)), 4),
        "EL_Coverage": round(float(np.mean(cov_e)), 4),
        "Joint_Row_Coverage": round(float(np.mean(cov_jr)), 4),
        "Joint_Group_Coverage": round(float(np.mean(cov_jg)), 4),
        "Mean_Width_UTS(MPa)": round(float(np.mean(w_u)), 2),
        "Mean_Width_EL(%)": round(float(np.mean(w_e)), 2),
        "Spearman_UTS": round(float(spearmanr(np.concatenate(err_u_all), np.concatenate(sig_u_all))[0]), 4),
        "Spearman_EL": round(float(spearmanr(np.concatenate(err_e_all), np.concatenate(sig_e_all))[0]), 4),
    }


def extract_pareto_2d(pts: np.ndarray) -> np.ndarray:
    if len(pts) == 0:
        return np.empty((0, 2))
    p = pts[np.argsort(-pts[:, 0])]
    front, max_y = [], -1e9
    for row in p:
        if row[1] > max_y:
            front.append(row)
            max_y = row[1]
    return np.array(front)


def hv_from_front(front: np.ndarray) -> float:
    if len(front) == 0:
        return 0.0
    return float(np.sum(front[:, 0] * np.diff(np.concatenate([[0.0], front[:, 1]]))))


def exact_2d_ehvi_vectorized(front, mu_u, sig_u, mu_e, sig_e):
    """Exact analytical 2D expected hypervolume improvement evaluated across all candidates."""
    def _psi(a, mu, sig):
        z = (a - mu) / sig
        return sig * norm.pdf(z) + (mu - a) * norm.sf(z)

    if len(front) == 0:
        return np.maximum(0.0, _psi(0.0, mu_u, sig_u) * _psi(0.0, mu_e, sig_e))

    f = front[np.argsort(front[:, 0])]
    u_lo = np.concatenate([[0.0], f[:, 0]])
    u_hi = np.concatenate([f[:, 0], [np.inf]])
    y_fl = np.concatenate([f[:, 1], [0.0]])
    ehvi = np.zeros_like(mu_u, dtype=float)
    for i in range(len(u_lo)):
        eu = _psi(u_lo[i], mu_u, sig_u)
        if np.isfinite(u_hi[i]):
            eu = eu - _psi(u_hi[i], mu_u, sig_u)
        ehvi += eu * _psi(y_fl[i], mu_e, sig_e)
    return np.maximum(0.0, ehvi)


def run_active_learning_benchmark(X_all, y_uts, y_el, n_steps: int = 100, n_repeats: int = 25):
    u_norm = (y_uts - y_uts.min()) / (y_uts.max() - y_uts.min())
    e_norm = (y_el - y_el.min()) / (y_el.max() - y_el.min())
    Y_2d = np.column_stack([u_norm, e_norm])
    max_hv = hv_from_front(extract_pareto_2d(Y_2d))
    target_hv_90 = 0.90 * max_hv

    al_xgb = dict(
        n_estimators=70, max_depth=4, learning_rate=0.06,
        subsample=0.80, colsample_bytree=0.75, min_child_weight=1,
        reg_alpha=0.0, reg_lambda=1.0,
    )
    n_total = len(X_all)
    n_init = max(15, int(0.05 * n_total))

    results = {}
    for strategy in ("EHVI", "Greedy", "Random"):
        hv_curves = np.zeros((n_repeats, n_steps + 1))
        hit_steps = []
        for rep in range(n_repeats):
            rng = np.random.RandomState(200 + rep)
            labeled = list(rng.choice(n_total, n_init, replace=False))
            unlabeled = [i for i in range(n_total) if i not in labeled]
            cur_front = extract_pareto_2d(Y_2d[labeled])
            cur_hv = hv_from_front(cur_front)
            hv_curves[rep, 0] = cur_hv / max_hv * 100.0
            found_step = n_steps

            for step in range(1, n_steps + 1):
                if strategy == "Random":
                    pick_idx = int(rng.choice(len(unlabeled)))
                else:
                    X_un = X_all[unlabeled]
                    p_u, p_e = [], []
                    for k in range(6):
                        b_idx = rng.choice(len(labeled), len(labeled), replace=True)
                        lbl_b = [labeled[i] for i in b_idx]
                        p_u.append(XGBRegressor(**al_xgb, random_state=rep * 100 + k, n_jobs=1).fit(X_all[lbl_b], u_norm[lbl_b]).predict(X_un))
                        p_e.append(XGBRegressor(**al_xgb, random_state=rep * 100 + k, n_jobs=1).fit(X_all[lbl_b], e_norm[lbl_b]).predict(X_un))
                    p_u, p_e = np.array(p_u), np.array(p_e)
                    mu_u, sig_u = p_u.mean(axis=0), p_u.std(axis=0) + 1e-4
                    mu_e, sig_e = p_e.mean(axis=0), p_e.std(axis=0) + 1e-4
                    if strategy == "Greedy":
                        acq = exact_2d_ehvi_vectorized(cur_front, mu_u, np.full_like(sig_u, 1e-6), mu_e, np.full_like(sig_e, 1e-6))
                    else:
                        acq = exact_2d_ehvi_vectorized(cur_front, mu_u, sig_u, mu_e, sig_e)
                    pick_idx = int(np.argmax(acq))

                chosen = unlabeled.pop(pick_idx)
                labeled.append(chosen)
                cur_front = extract_pareto_2d(np.vstack([cur_front, Y_2d[chosen]]))
                cur_hv = hv_from_front(cur_front)
                hv_curves[rep, step] = cur_hv / max_hv * 100.0
                if cur_hv >= target_hv_90 and found_step == n_steps:
                    found_step = step
            hit_steps.append(found_step)

        results[strategy] = {
            "avg_steps_90pct": round(float(np.mean(hit_steps)), 2),
            "hv_step20": round(float(hv_curves[:, 20].mean()), 2),
            "hv_step40": round(float(hv_curves[:, 40].mean()), 2),
        }
    results["speedup_vs_random"] = round(
        results["Random"]["avg_steps_90pct"] / max(results["EHVI"]["avg_steps_90pct"], 1e-3), 2
    )
    return results


def main():
    parser = argparse.ArgumentParser(description="Multi-output HPO, group-aware conformal CP, and 2D-EHVI.")
    parser.add_argument("--data-dir", required=True, help="Directory with curated CSV files.")
    parser.add_argument("--out-dir", default="./outputs/conformal", help="Output directory.")
    parser.add_argument("--hpo-trials", type=int, default=40, help="Number of Optuna HPO trials.")
    parser.add_argument("--skip-al", action="store_true", help="Skip 100-step 2D-EHVI active-learning benchmark.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_a1, _, elem_a1, elem_a2 = load_cleaned_a1_a2(args.data_dir)
    fs_a1, _ = get_nested_feature_sets(elem_a1, elem_a2)
    cols_m3 = list(dict.fromkeys([c for c in fs_a1["M3 (Full PIML)"] if c in df_a1.columns and not c.startswith("Phi_")]))

    target_cols = ["UTS(MPa)", "YS(MPa)", "EL(%)"]
    sub = df_a1.dropna(subset=target_cols).reset_index(drop=True)
    X_all = sub[cols_m3].fillna(sub[cols_m3].median()).values
    Y_mo = sub[target_cols].values
    y_uts = sub["UTS(MPa)"].values
    y_el = sub["EL(%)"].values
    comp_groups = sub[elem_a1].fillna(0.0).round(2).astype(str).agg("_".join, axis=1).values

    kf_hpo = KFold(n_splits=5, shuffle=True, random_state=42)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 0.90),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 8),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
            "random_state": 42,
            "n_jobs": -1,
        }
        oof = np.zeros_like(Y_mo, dtype=float)
        for tr, te in kf_hpo.split(X_all):
            for j in range(Y_mo.shape[1]):
                oof[te, j] = XGBRegressor(**params).fit(X_all[tr], Y_mo[tr, j]).predict(X_all[te])
        return float(np.mean([r2_score(Y_mo[:, i], oof[:, i]) for i in range(Y_mo.shape[1])]))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=args.hpo_trials)
    best_xgb = study.best_params.copy()

    rkf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=2026)
    cv_summary = {}
    for j, col in enumerate(target_cols):
        r2s, rmses = [], []
        for tr, te in rkf.split(X_all):
            pred = XGBRegressor(**best_xgb, random_state=2026, n_jobs=-1).fit(X_all[tr], Y_mo[tr, j]).predict(X_all[te])
            r2s.append(r2_score(Y_mo[te, j], pred))
            rmses.append(root_mean_squared_error(Y_mo[te, j], pred))
        cv_summary[col] = {
            "R2_mean": round(float(np.mean(r2s)), 4),
            "R2_std": round(float(np.std(r2s)), 4),
            "RMSE_mean": round(float(np.mean(rmses)), 3),
            "RMSE_std": round(float(np.std(rmses)), 3),
        }

    gkf = GroupKFold(n_splits=5)
    cp_cache = []
    for f_i, (trcal_idx, te_idx) in enumerate(gkf.split(X_all, y_uts, groups=comp_groups)):
        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42 + f_i)
        s_tr, s_cal = next(gss.split(X_all[trcal_idx], y_uts[trcal_idx], groups=comp_groups[trcal_idx]))
        tr_idx, cal_idx = trcal_idx[s_tr], trcal_idx[s_cal]

        (mu_u_cal, sig_u_cal), (mu_u_te, sig_u_te) = fit_boot_ensemble_pred(
            X_all[tr_idx], y_uts[tr_idx], [X_all[cal_idx], X_all[te_idx]], best_xgb, n_boot=20, seed=f_i * 100
        )
        (mu_e_cal, sig_e_cal), (mu_e_te, sig_e_te) = fit_boot_ensemble_pred(
            X_all[tr_idx], y_el[tr_idx], [X_all[cal_idx], X_all[te_idx]], best_xgb, n_boot=20, seed=f_i * 100 + 50
        )
        cp_cache.append({
            "cal_grp": comp_groups[cal_idx], "te_grp": comp_groups[te_idx],
            "yu_cal": y_uts[cal_idx], "ye_cal": y_el[cal_idx],
            "yu_te": y_uts[te_idx], "ye_te": y_el[te_idx],
            "mu_u_cal": mu_u_cal, "sig_u_cal": sig_u_cal,
            "mu_e_cal": mu_e_cal, "sig_e_cal": sig_e_cal,
            "mu_u_te": mu_u_te, "sig_u_te": sig_u_te,
            "mu_e_te": mu_e_te, "sig_e_te": sig_e_te,
        })

    cp_rows = [
        summarize_conformal(cp_cache, alpha=0.10, mode="group_joint"),
        summarize_conformal(cp_cache, alpha=0.20, mode="group_joint"),
        summarize_conformal(cp_cache, alpha=0.10, mode="row_joint"),
        summarize_conformal(cp_cache, alpha=0.10, mode="marginal_single"),
        summarize_conformal(cp_cache, alpha=0.20, mode="marginal_single"),
    ]
    df_cp = pd.DataFrame(cp_rows)
    df_cp.to_csv(out_dir / "table_conformal_group_summary.csv", index=False)

    quantiles = {
        "group_joint_90": float(df_cp.loc[df_cp["Method"] == "group_joint_90%", "q_UTS"].values[0]),
        "group_joint_80": float(df_cp.loc[df_cp["Method"] == "group_joint_80%", "q_UTS"].values[0]),
        "row_joint_90": float(df_cp.loc[df_cp["Method"] == "row_joint_90%", "q_UTS"].values[0]),
        "marg_uts_90": float(df_cp.loc[df_cp["Method"] == "marginal_single_90%", "q_UTS"].values[0]),
        "marg_el_90": float(df_cp.loc[df_cp["Method"] == "marginal_single_90%", "q_EL"].values[0]),
        "marg_uts_80": float(df_cp.loc[df_cp["Method"] == "marginal_single_80%", "q_UTS"].values[0]),
        "marg_el_80": float(df_cp.loc[df_cp["Method"] == "marginal_single_80%", "q_EL"].values[0]),
    }

    alphas_grid = np.linspace(0.05, 0.99, 20)
    all_yu = np.concatenate([d["yu_te"] for d in cp_cache])
    all_mu = np.concatenate([d["mu_u_te"] for d in cp_cache])
    all_sg = np.concatenate([d["sig_u_te"] for d in cp_cache])
    uq_scale = round(quantiles["marg_uts_90"] / 1.645, 3)

    oof_mu_gpr, oof_sd_gpr = np.zeros(len(X_all)), np.zeros(len(X_all))
    for tr, te in gkf.split(X_all, y_uts, groups=comp_groups):
        sc = StandardScaler()
        kern = ConstantKernel(1.0) * Matern(nu=2.5) + WhiteKernel(noise_level=1.0)
        gpr = GaussianProcessRegressor(kernel=kern, normalize_y=True, random_state=42)
        gpr.fit(sc.fit_transform(X_all[tr]), y_uts[tr])
        oof_mu_gpr[te], oof_sd_gpr[te] = gpr.predict(sc.transform(X_all[te]), return_std=True)

    def ece_score(yt, mu, sg):
        obs = np.array([np.mean(np.abs(yt - mu) <= norm.ppf(0.5 + a / 2.0) * sg) for a in alphas_grid])
        return round(float(np.mean(np.abs(obs - alphas_grid))), 4)

    ece_summary = {
        "raw_xgb_ece": ece_score(all_yu, all_mu, all_sg),
        "conformal_xgb_ece": ece_score(all_yu, all_mu, all_sg * uq_scale),
        "gpr_matern52_ece": ece_score(y_uts, oof_mu_gpr, oof_sd_gpr),
    }

    sub["Alloy_System"] = assign_alloy_system(sub)
    loso_cp_rows = []
    sys_counts = sub["Alloy_System"].value_counts()
    for sys_nm in [s for s, cnt in sys_counts.items() if cnt >= 20 and s != "Other-Mg"]:
        te_m = (sub["Alloy_System"] == sys_nm).values
        trcal_idx = np.where(~te_m)[0]
        te_idx = np.where(te_m)[0]
        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=77)
        s_tr, s_cal = next(gss.split(X_all[trcal_idx], y_uts[trcal_idx], groups=comp_groups[trcal_idx]))
        tr_idx, cal_idx = trcal_idx[s_tr], trcal_idx[s_cal]

        (mu_u_c, sg_u_c), (mu_u_t, sg_u_t) = fit_boot_ensemble_pred(
            X_all[tr_idx], y_uts[tr_idx], [X_all[cal_idx], X_all[te_idx]], best_xgb, n_boot=15, seed=300
        )
        (mu_e_c, sg_e_c), (mu_e_t, sg_e_t) = fit_boot_ensemble_pred(
            X_all[tr_idx], y_el[tr_idx], [X_all[cal_idx], X_all[te_idx]], best_xgb, n_boot=15, seed=350
        )

        s_row_c = np.maximum(np.abs(y_uts[cal_idx] - mu_u_c) / sg_u_c, np.abs(y_el[cal_idx] - mu_e_c) / sg_e_c)
        grp_s = pd.DataFrame({"g": comp_groups[cal_idx], "s": s_row_c}).groupby("g")["s"].max().values
        ng = len(grp_s)
        q90 = float(np.quantile(grp_s, min(1.0, np.ceil((ng + 1) * 0.90) / ng), method="higher"))
        q80 = float(np.quantile(grp_s, min(1.0, np.ceil((ng + 1) * 0.80) / ng), method="higher"))

        for tag, qv in [("LOSO_GroupJoint_90%", q90), ("LOSO_GroupJoint_80%", q80)]:
            iu = np.abs(y_uts[te_idx] - mu_u_t) <= qv * sg_u_t
            ie = np.abs(y_el[te_idx] - mu_e_t) <= qv * sg_e_t
            loso_cp_rows.append({
                "System": sys_nm,
                "n_test": int(len(te_idx)),
                "Scheme": tag,
                "q_calib": round(qv, 3),
                "LOSO_UTS_Cov": round(float(iu.mean()), 4),
                "LOSO_EL_Cov": round(float(ie.mean()), 4),
                "LOSO_JointRow_Cov": round(float((iu & ie).mean()), 4),
                "Mean_Width_UTS(MPa)": round(float(np.mean(2.0 * qv * sg_u_t)), 2),
            })

    pd.DataFrame(loso_cp_rows).to_csv(out_dir / "table_conformal_loso_coverage.csv", index=False)

    al_summary = None if args.skip_al else run_active_learning_benchmark(X_all, y_uts, y_el)

    summary = {
        "BEST_XGB_PARAMS": best_xgb,
        "Independent_3x5_CV": cv_summary,
        "Conformal_Quantiles": quantiles,
        "ECE_Comparison": ece_summary,
        "Active_Learning_2D_EHVI": al_summary,
    }
    (out_dir / "conformal_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved HPO, conformal calibration, and active-learning outputs to {out_dir}")


if __name__ == "__main__":
    main()
