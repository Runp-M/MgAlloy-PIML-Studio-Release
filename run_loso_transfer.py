"""Modular leave-one-system-out (LOSO) transfer and 5-NN domain-shift diagnostics.

Usage:
    python run_loso_transfer.py --data-dir ./data --out-dir ./outputs/loso
"""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

from features import (
    CAL_A1,
    CAL_A2,
    MECH_A1,
    MECH_A2,
    PHYS_COMMON,
    PROC_A1,
    PROC_A2,
    assign_alloy_system,
    load_cleaned_a1_a2,
)

LOSO_XGB = dict(
    n_estimators=220,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.78,
    colsample_bytree=0.78,
    reg_lambda=3.5,
    n_jobs=-1,
)


def build_modular_feature_sets(
    elem: List[str], proc: List[str], atomic: List[str], cal: List[str], mech: List[str]
) -> Dict[str, List[str]]:
    return {
        "M0 (Comp+Proc)": elem + proc,
        "M1 (+Atomic)": elem + proc + atomic,
        "M2 (+CALPHAD)": elem + proc + cal,
        "M3 (Full PIML)": elem + proc + atomic + cal + mech,
        "M3-transfer": proc + atomic + cal + mech,
        "Process-only": proc,
        "M3-Atomic": proc + cal + mech,
        "M3-CALPHAD": proc + atomic + mech,
        "M3-Constitutive": proc + atomic + cal,
    }


def run_modular_loso(
    df: pd.DataFrame,
    model_dict: Dict[str, List[str]],
    subset_name: str,
    targets: Tuple[str, ...] = ("UTS(MPa)", "YS(MPa)", "EL(%)"),
    min_samples: int = 20,
    n_seeds: int = 5,
) -> pd.DataFrame:
    rows = []
    for target in targets:
        if target not in df.columns:
            continue
        sub = df.dropna(subset=[target]).reset_index(drop=True)
        counts = sub["Alloy_System"].value_counts()
        test_systems = [s for s, c in counts.items() if c >= min_samples and s != "Other-Mg"]

        y_all_te = np.concatenate([
            sub.loc[sub["Alloy_System"] == s, target].values for s in test_systems
        ])
        pooled_preds = {m: [[] for _ in range(n_seeds)] for m in model_dict}

        for sys_name in test_systems:
            te_mask = (sub["Alloy_System"] == sys_name).values
            tr_mask = ~te_mask
            y_tr = sub.loc[tr_mask, target].values
            y_te = sub.loc[te_mask, target].values

            for m_name, cols in model_dict.items():
                cols_v = list(dict.fromkeys([c for c in cols if c in sub.columns]))
                X_tr = sub.loc[tr_mask, cols_v].values
                X_te = sub.loc[te_mask, cols_v].values
                rmses, maes = [], []
                for s in range(n_seeds):
                    mdl = XGBRegressor(**LOSO_XGB, random_state=42 + s * 17)
                    mdl.fit(X_tr, y_tr)
                    pred = mdl.predict(X_te)
                    rmses.append(root_mean_squared_error(y_te, pred))
                    maes.append(mean_absolute_error(y_te, pred))
                    pooled_preds[m_name][s].append(pred)
                rows.append({
                    "Subset": subset_name,
                    "Target": target,
                    "System": sys_name,
                    "n_test": int(te_mask.sum()),
                    "Model": m_name,
                    "RMSE": float(np.mean(rmses)),
                    "RMSE_std": float(np.std(rmses)),
                    "MAE": float(np.mean(maes)),
                    "MAE_std": float(np.std(maes)),
                })

        for m_name in model_dict:
            ov_r = [
                root_mean_squared_error(y_all_te, np.concatenate(pooled_preds[m_name][s]))
                for s in range(n_seeds)
            ]
            ov_m = [
                mean_absolute_error(y_all_te, np.concatenate(pooled_preds[m_name][s]))
                for s in range(n_seeds)
            ]
            rows.append({
                "Subset": subset_name,
                "Target": target,
                "System": "Overall",
                "n_test": int(len(y_all_te)),
                "Model": m_name,
                "RMSE": float(np.mean(ov_r)),
                "RMSE_std": float(np.std(ov_r)),
                "MAE": float(np.mean(ov_m)),
                "MAE_std": float(np.std(ov_m)),
            })
    return pd.DataFrame(rows)


def compute_domain_alignment(
    df: pd.DataFrame,
    cols_raw: List[str],
    cols_phys: List[str],
    df_mod: pd.DataFrame,
    subset_name: str,
    min_samples: int = 20,
) -> pd.DataFrame:
    sub = df.dropna(subset=["UTS(MPa)"]).reset_index(drop=True)
    counts = sub["Alloy_System"].value_counts()
    test_systems = [s for s, c in counts.items() if c >= min_samples and s != "Other-Mg"]

    c_raw = list(dict.fromkeys([
        c for c in cols_raw if c in sub.columns and sub[c].notna().any() and sub[c].dropna().std() > 1e-6
    ]))
    c_phys = list(dict.fromkeys([
        c for c in cols_phys if c in sub.columns and sub[c].notna().any() and sub[c].dropna().std() > 1e-6
    ]))

    rows = []
    for sys_name in test_systems:
        te = (sub["Alloy_System"] == sys_name).values
        tr = ~te

        def mean_5nn_dist(cols: List[str]) -> float:
            meds = sub[cols].median().fillna(0.0)
            X_all = sub[cols].fillna(meds).values
            mu, sd = X_all.mean(axis=0), X_all.std(axis=0) + 1e-6
            Xs = (X_all - mu) / sd
            dmat = cdist(Xs[te], Xs[tr], metric="euclidean") / np.sqrt(len(cols))
            return float(np.mean(np.sort(dmat, axis=1)[:, :5]))

        d_raw = mean_5nn_dist(c_raw)
        d_phys = mean_5nn_dist(c_phys)
        r_m0 = df_mod[
            (df_mod["Target"] == "UTS(MPa)")
            & (df_mod["System"] == sys_name)
            & (df_mod["Model"] == "M0 (Comp+Proc)")
        ]["RMSE"].values[0]
        r_m3 = df_mod[
            (df_mod["Target"] == "UTS(MPa)")
            & (df_mod["System"] == sys_name)
            & (df_mod["Model"] == "M3-transfer")
        ]["RMSE"].values[0]

        rows.append({
            "Subset": subset_name,
            "System": sys_name,
            "n_test": int(te.sum()),
            "Norm_5NN_M0": round(d_raw, 4),
            "Norm_5NN_M3transfer": round(d_phys, 4),
            "DomainShift_Change_pct": round((d_phys - d_raw) / d_raw * 100.0, 2),
            "UTS_RMSE_M0": round(r_m0, 2),
            "UTS_RMSE_M3transfer": round(r_m3, 2),
            "UTS_RMSE_Change_pct": round((r_m3 - r_m0) / r_m0 * 100.0, 2),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Modular LOSO transfer and domain-shift diagnostics.")
    parser.add_argument("--data-dir", required=True, help="Directory with curated CSV files.")
    parser.add_argument("--out-dir", default="./outputs/loso", help="Output directory.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_a1, df_a2, elem_a1, elem_a2 = load_cleaned_a1_a2(args.data_dir)
    df_a1["Alloy_System"] = assign_alloy_system(df_a1)
    df_a2["Alloy_System"] = assign_alloy_system(df_a2)

    cal_a1_v = [c for c in CAL_A1 if c in df_a1.columns]
    cal_a2_v = [c for c in CAL_A2 if c in df_a2.columns]
    mech_a1_v = [c for c in MECH_A1 if c in df_a1.columns]
    mech_a2_v = [c for c in MECH_A2 if c in df_a2.columns]

    models_a1 = build_modular_feature_sets(elem_a1, PROC_A1, PHYS_COMMON + ["Proc_P_aging"], cal_a1_v, mech_a1_v)
    models_a2 = build_modular_feature_sets(elem_a2, PROC_A2, PHYS_COMMON + ["Proc_Z_proxy"], cal_a2_v, mech_a2_v)

    mod_a1 = run_modular_loso(df_a1, models_a1, "A1", n_seeds=5)
    mod_a2 = run_modular_loso(df_a2, models_a2, "A2", n_seeds=5)
    pd.concat([mod_a1, mod_a2], ignore_index=True).to_csv(
        out_dir / "table_modular_loso_all_targets.csv", index=False
    )

    align_df = pd.concat([
        compute_domain_alignment(df_a1, models_a1["M0 (Comp+Proc)"], models_a1["M3-transfer"], mod_a1, "A1"),
        compute_domain_alignment(df_a2, models_a2["M0 (Comp+Proc)"], models_a2["M3-transfer"], mod_a2, "A2"),
    ], ignore_index=True)
    align_df.to_csv(out_dir / "table_domain_alignment_loso.csv", index=False)
    print(f"Saved LOSO and domain-alignment tables to {out_dir}")


if __name__ == "__main__":
    main()
