"""Controlled stage-masking ablation, matched-N benchmark, and M0-M3 cross-validation.

Usage:
    python run_stage_masking_and_cv.py --data-dir ./data --out-dir ./outputs/cv
"""

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, RepeatedKFold
from xgboost import XGBRegressor

from features import (
    ELEM_ALL,
    PROC_A1,
    get_nested_feature_sets,
    load_cleaned_a1_a2,
)

TARGETS = ["UTS(MPa)", "YS(MPa)", "EL(%)"]
BASE_XGB = dict(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.80,
    colsample_bytree=0.75,
    reg_lambda=2.5,
    n_jobs=-1,
)


def eval_repeated_cv(df: pd.DataFrame, feat_cols: List[str], label: str, seed: int = 42) -> List[Dict]:
    rkf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=seed)
    valid = list(dict.fromkeys([c for c in feat_cols if c in df.columns]))
    X_df = pd.get_dummies(df[valid], drop_first=True)
    rows = []
    for target in TARGETS:
        if target not in df.columns:
            continue
        mask = df[target].notna().values
        X_sub = X_df.loc[mask].values
        y_sub = df.loc[mask, target].values
        r2_tr, r2_te, rmse_te, mae_te = [], [], [], []
        for tr, te in rkf.split(X_sub):
            model = XGBRegressor(**BASE_XGB, random_state=seed)
            model.fit(X_sub[tr], y_sub[tr])
            r2_tr.append(r2_score(y_sub[tr], model.predict(X_sub[tr])))
            pred = model.predict(X_sub[te])
            r2_te.append(r2_score(y_sub[te], pred))
            rmse_te.append(root_mean_squared_error(y_sub[te], pred))
            mae_te.append(mean_absolute_error(y_sub[te], pred))
        rows.append({
            "Experiment": label,
            "Target": target,
            "Train_R2": float(np.mean(r2_tr)),
            "Test_R2": float(np.mean(r2_te)),
            "Test_R2_std": float(np.std(r2_te)),
            "Test_RMSE": float(np.mean(rmse_te)),
            "Test_RMSE_std": float(np.std(rmse_te)),
            "Test_MAE": float(np.mean(mae_te)),
            "Test_MAE_std": float(np.std(mae_te)),
            "Overfit_Gap": float(np.mean(r2_tr) - np.mean(r2_te)),
        })
    return rows


def eval_group_cv_by_comp(
    df: pd.DataFrame,
    elem_cols: List[str],
    feat_cols: List[str],
    subset_name: str,
    model_name: str,
) -> List[Dict]:
    comp_id = df[elem_cols].fillna(0.0).round(2).astype(str).agg("_".join, axis=1)
    valid = list(dict.fromkeys([c for c in feat_cols if c in df.columns]))
    X_df = pd.get_dummies(df[valid], drop_first=True)
    gkf = GroupKFold(n_splits=5)
    rows = []
    for target in TARGETS:
        if target not in df.columns:
            continue
        mask = df[target].notna().values
        X_sub = X_df.loc[mask].values
        y_sub = df.loc[mask, target].values
        groups = comp_id.loc[mask].values
        oof = np.zeros(len(y_sub))
        for tr, te in gkf.split(X_sub, y_sub, groups=groups):
            model = XGBRegressor(**BASE_XGB, random_state=42)
            model.fit(X_sub[tr], y_sub[tr])
            oof[te] = model.predict(X_sub[te])
        rows.append({
            "Subset": subset_name,
            "Model": model_name,
            "Target": target,
            "GroupCV_R2": float(r2_score(y_sub, oof)),
            "GroupCV_RMSE": float(root_mean_squared_error(y_sub, oof)),
            "GroupCV_MAE": float(mean_absolute_error(y_sub, oof)),
        })
    return rows


def run_equal_n_benchmark(
    df_a1: pd.DataFrame,
    df_b: pd.DataFrame,
    elem_a1: List[str],
    elem_b: List[str],
    proc_b: List[str],
    n_repeats: int = 10,
) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        mask_a1 = df_a1[target].notna().values
        X_a1 = pd.get_dummies(df_a1.loc[mask_a1, elem_a1 + PROC_A1], drop_first=True).values
        y_a1 = df_a1.loc[mask_a1, target].values

        mask_b = df_b[target].notna().values
        df_b_v = df_b.loc[mask_b].reset_index(drop=True)
        X_b_all = pd.get_dummies(df_b_v[elem_b + proc_b], drop_first=True).values
        y_b_all = df_b_v[target].values

        a1_r2, a1_rmse = [], []
        beq_r2, beq_rmse = [], []
        bfull_r2, bfull_rmse = [], []

        for rep in range(n_repeats):
            kf = RepeatedKFold(n_splits=5, n_repeats=1, random_state=100 + rep)

            p_a1 = np.zeros(len(y_a1))
            for tr, te in kf.split(X_a1):
                p_a1[te] = XGBRegressor(**BASE_XGB, random_state=rep).fit(X_a1[tr], y_a1[tr]).predict(X_a1[te])
            a1_r2.append(r2_score(y_a1, p_a1))
            a1_rmse.append(root_mean_squared_error(y_a1, p_a1))

            rng = np.random.RandomState(500 + rep)
            idx = rng.choice(len(y_b_all), size=min(len(y_a1), len(y_b_all)), replace=False)
            X_beq, y_beq = X_b_all[idx], y_b_all[idx]
            p_beq = np.zeros(len(y_beq))
            for tr, te in kf.split(X_beq):
                p_beq[te] = XGBRegressor(**BASE_XGB, random_state=rep).fit(X_beq[tr], y_beq[tr]).predict(X_beq[te])
            beq_r2.append(r2_score(y_beq, p_beq))
            beq_rmse.append(root_mean_squared_error(y_beq, p_beq))

            if rep < 3:
                p_bf = np.zeros(len(y_b_all))
                for tr, te in kf.split(X_b_all):
                    p_bf[te] = XGBRegressor(**BASE_XGB, random_state=rep).fit(X_b_all[tr], y_b_all[tr]).predict(X_b_all[te])
                bfull_r2.append(r2_score(y_b_all, p_bf))
                bfull_rmse.append(root_mean_squared_error(y_b_all, p_bf))

        rows.extend([
            {
                "Setting": f"A1 FullProc (n={len(y_a1)})",
                "Target": target,
                "R2_mean": float(np.mean(a1_r2)),
                "R2_std": float(np.std(a1_r2)),
                "RMSE_mean": float(np.mean(a1_rmse)),
                "RMSE_std": float(np.std(a1_rmse)),
            },
            {
                "Setting": f"Main B Matched-N (n={len(y_a1)})",
                "Target": target,
                "R2_mean": float(np.mean(beq_r2)),
                "R2_std": float(np.std(beq_r2)),
                "RMSE_mean": float(np.mean(beq_rmse)),
                "RMSE_std": float(np.std(beq_rmse)),
            },
            {
                "Setting": f"Main B Full (n={len(y_b_all)})",
                "Target": target,
                "R2_mean": float(np.mean(bfull_r2)),
                "R2_std": float(np.std(bfull_r2)),
                "RMSE_mean": float(np.mean(bfull_rmse)),
                "RMSE_std": float(np.std(bfull_rmse)),
            },
        ])
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Stage masking, equal-N benchmark, and M0-M3 CV.")
    parser.add_argument("--data-dir", required=True, help="Directory with curated CSV files.")
    parser.add_argument("--out-dir", default="./outputs/cv", help="Output directory for CSV tables.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_a1, df_a2, elem_a1, elem_a2 = load_cleaned_a1_a2(args.data_dir)
    df_a3 = pd.read_csv(f"{args.data_dir}/Subset_A3.csv")
    df_b = pd.read_csv(f"{args.data_dir}/Main_DB_B.csv")

    proc_ext = PROC_A1 + ["Extrusion_Speed(m/min)", "Process-Heat treatment"]
    elem_a3 = [c for c in ELEM_ALL if c in df_a3.columns and df_a3[c].fillna(0).std() > 0]
    proc_a3 = [c for c in proc_ext if c in df_a3.columns]
    elem_b = [c for c in ELEM_ALL if c in df_b.columns and df_b[c].fillna(0).std() > 0]
    proc_b = [c for c in proc_ext if c in df_b.columns]

    df_a3 = df_a3.drop_duplicates(subset=elem_a3 + proc_a3 + ["UTS(MPa)", "EL(%)"], keep="first").reset_index(drop=True)
    df_b = df_b.drop_duplicates(subset=elem_b + proc_b + ["UTS(MPa)", "EL(%)"], keep="first").reset_index(drop=True)

    aging_cols = ["Aging_Temp(°C)", "Aging_Time(h)"]
    solhg_cols = ["Solution_Temp(°C)", "Solution_Time(h)", "Homogenization_Temp(°C)", "Homogenization_Time(h)"]
    extr_cols = ["Extrusion_Temp(°C)", "Extrusion_Ratio"]

    masking_exps = {
        "Control (Comp+FullProc)": elem_a1 + PROC_A1,
        "Exp 1 (Drop Aging)": elem_a1 + [c for c in PROC_A1 if c not in aging_cols],
        "Exp 2 (Drop Sol+Homog)": elem_a1 + [c for c in PROC_A1 if c not in solhg_cols],
        "Exp 3 (Drop Extrusion)": elem_a1 + [c for c in PROC_A1 if c not in extr_cols],
        "Exp 4 (Comp Only)": elem_a1,
    }
    res_masking = pd.DataFrame([
        row for name, cols in masking_exps.items()
        for row in eval_repeated_cv(df_a1, cols, name, seed=42)
    ])
    ctrl = res_masking[res_masking["Experiment"] == "Control (Comp+FullProc)"].set_index("Target")
    res_masking["Delta_R2_vs_Ctrl"] = res_masking.apply(
        lambda r: r["Test_R2"] - ctrl.loc[r["Target"], "Test_R2"], axis=1
    )
    res_masking["Delta_RMSE_vs_Ctrl"] = res_masking.apply(
        lambda r: r["Test_RMSE"] - ctrl.loc[r["Target"], "Test_RMSE"], axis=1
    )
    res_masking.to_csv(out_dir / "table_stage_masking_A1.csv", index=False)

    res_eq = run_equal_n_benchmark(df_a1, df_b, elem_a1, elem_b, proc_b, n_repeats=10)
    res_eq.to_csv(out_dir / "table_equal_n_A1_vs_MainB.csv", index=False)

    res_comp = pd.DataFrame(
        eval_repeated_cv(df_a1, elem_a1 + PROC_A1, f"A1 (n={len(df_a1)})")
        + eval_repeated_cv(df_a3, elem_a3 + proc_a3, f"A3 (n={len(df_a3)})")
        + eval_repeated_cv(df_b, elem_b + proc_b, f"Main B (n={len(df_b)})")
    )
    res_comp.to_csv(out_dir / "table_process_completeness_cv.csv", index=False)

    fs_a1, fs_a2 = get_nested_feature_sets(elem_a1, elem_a2)
    res_abl_a1 = pd.DataFrame([
        r for tier, cols in fs_a1.items() for r in eval_repeated_cv(df_a1, cols, tier)
    ]).assign(Subset="A1")
    res_abl_a2 = pd.DataFrame([
        r for tier, cols in fs_a2.items() for r in eval_repeated_cv(df_a2, cols, tier)
    ]).assign(Subset="A2")
    pd.concat([res_abl_a1, res_abl_a2], ignore_index=True).to_csv(
        out_dir / "table_feature_tier_ablation.csv", index=False
    )

    res_grp = pd.DataFrame(
        eval_group_cv_by_comp(df_a1, elem_a1, fs_a1["M0 (Comp+Proc)"], "A1", "M0 (Comp+Proc)")
        + eval_group_cv_by_comp(df_a1, elem_a1, fs_a1["M3 (Full PIML)"], "A1", "M3 (Full PIML)")
        + eval_group_cv_by_comp(df_a2, elem_a2, fs_a2["M0 (Comp+Proc)"], "A2", "M0 (Comp+Proc)")
        + eval_group_cv_by_comp(df_a2, elem_a2, fs_a2["M3 (Full PIML)"], "A2", "M3 (Full PIML)")
    )
    res_grp.to_csv(out_dir / "table_group_cv_unseen_comp.csv", index=False)
    print(f"Saved stage masking, equal-N, and CV tables to {out_dir}")


if __name__ == "__main__":
    main()
