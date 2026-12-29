"""Ridge-residual Hybrid extrapolation stress test and external paper-level blind validation.

Usage:
    python run_hybrid_and_blind_test.py --data-dir ./data --external-csv ./data/Independent_External_A1.csv --conformal-json ./outputs/conformal/conformal_summary.json --out-dir ./outputs/blind_test
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from features import (
    build_m3_features_external,
    get_nested_feature_sets,
    load_cleaned_a1_a2,
)


class FastRidge:
    """Closed-form L2-regularized linear regressor for upper-tail extrapolation."""

    def __init__(self, alpha: float = 50.0):
        self.alpha = float(alpha)

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.y_mean_ = float(np.mean(y))
        n_feat = X.shape[1]
        self.coef_ = np.linalg.solve(
            X.T @ X + self.alpha * np.eye(n_feat), X.T @ (y - self.y_mean_)
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.y_mean_ + X @ self.coef_


def assign_external_family(row: pd.Series) -> str:
    if row["Gd"] > 0.5 and row["Y"] > 0.2 and row["Zn"] > 0.1:
        return "Mg-Gd-Y-Zn"
    if row["Nd"] > 0.5:
        return "Mg-Nd-RE"
    if row["Zn"] > 1.0 and row["Zr"] > 0.1:
        return "Mg-Zn-Zr"
    if row["Al"] > 1.0 and row["Zn"] > 0.2:
        return "Mg-Al-Zn"
    return "Other-RE/Mg"


def summarize_slice(df_s: pd.DataFrame, label: str) -> dict:
    yu, yys, ye = df_s["UTS(MPa)"].values, df_s["YS(MPa)"].values, df_s["EL(%)"].values
    pu, pys, pe = df_s["UTS_Pred_XGB"].values, df_s["YS_Pred_XGB"].values, df_s["EL_Pred_XGB"].values
    puh, peh = df_s["UTS_Pred_Hybrid"].values, df_s["EL_Pred_Hybrid"].values
    n = len(df_s)
    r2_ok = n >= 5
    return {
        "Slice": label,
        "N": n,
        "DOIs": int(df_s["DOI"].nunique()),
        "UTS_XGB_R2": round(r2_score(yu, pu), 3) if r2_ok else np.nan,
        "UTS_XGB_RMSE": round(float(np.sqrt(mean_squared_error(yu, pu))), 2),
        "UTS_XGB_MAE": round(float(mean_absolute_error(yu, pu)), 2),
        "UTS_XGB_Spearman": round(float(spearmanr(yu, pu).statistic), 3) if n >= 3 else np.nan,
        "UTS_Hybrid_R2": round(r2_score(yu, puh), 3) if r2_ok else np.nan,
        "UTS_Hybrid_RMSE": round(float(np.sqrt(mean_squared_error(yu, puh))), 2),
        "UTS_Hybrid_MAE": round(float(mean_absolute_error(yu, puh)), 2),
        "UTS_Hybrid_Spearman": round(float(spearmanr(yu, puh).statistic), 3) if n >= 3 else np.nan,
        "YS_XGB_RMSE": round(float(np.sqrt(mean_squared_error(yys, pys))), 2),
        "EL_XGB_RMSE": round(float(np.sqrt(mean_squared_error(ye, pe))), 2),
        "EL_XGB_MAE": round(float(mean_absolute_error(ye, pe)), 2),
        "EL_Hybrid_RMSE": round(float(np.sqrt(mean_squared_error(ye, peh))), 2),
        "EL_Hybrid_MAE": round(float(mean_absolute_error(ye, peh)), 2),
        "Cov_UTS_Marg90(%)": round(float(df_s["Hit_UTS_Marg90"].mean() * 100.0), 1),
        "Cov_EL_Marg90(%)": round(float(df_s["Hit_EL_Marg90"].mean() * 100.0), 1),
        "Cov_Joint_GJ90(%)": round(float(df_s["Hit_Joint_GJ90"].mean() * 100.0), 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Dual-surrogate training and external DOI blind validation.")
    parser.add_argument("--data-dir", required=True, help="Directory with curated A1/A2 CSV files.")
    parser.add_argument("--external-csv", required=True, help="Path to Independent_External_A1.csv.")
    parser.add_argument("--conformal-json", required=True, help="Path to conformal_summary.json from run_conformal_and_al.py.")
    parser.add_argument("--out-dir", default="./outputs/blind_test", help="Output directory.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_a1, _, elem_a1, elem_a2 = load_cleaned_a1_a2(args.data_dir)
    fs_a1, _ = get_nested_feature_sets(elem_a1, elem_a2)
    cols_m3 = list(dict.fromkeys([c for c in fs_a1["M3 (Full PIML)"] if c in df_a1.columns and not c.startswith("Phi_")]))

    c5_info = json.loads(Path(args.conformal_json).read_text(encoding="utf-8"))
    best_xgb = c5_info["BEST_XGB_PARAMS"]
    cp_q = c5_info["Conformal_Quantiles"]

    sub_tr = df_a1.dropna(subset=["UTS(MPa)", "YS(MPa)", "EL(%)"]).reset_index(drop=True)
    med_tr = sub_tr[cols_m3].median()
    X_tr = sub_tr[cols_m3].fillna(med_tr)
    X_tr_arr = X_tr.values
    y_u_tr = sub_tr["UTS(MPa)"].values
    y_ys_tr = sub_tr["YS(MPa)"].values
    y_e_tr = sub_tr["EL(%)"].values

    ens_u, ens_ys, ens_e = [], [], []
    for k in range(25):
        ik = np.random.RandomState(k).choice(len(X_tr), len(X_tr), replace=True)
        ens_u.append(XGBRegressor(**best_xgb, random_state=k, n_jobs=-1).fit(X_tr.iloc[ik], y_u_tr[ik]))
        ens_ys.append(XGBRegressor(**best_xgb, random_state=k, n_jobs=-1).fit(X_tr.iloc[ik], y_ys_tr[ik]))
        ens_e.append(XGBRegressor(**best_xgb, random_state=k, n_jobs=-1).fit(X_tr.iloc[ik], y_e_tr[ik]))

    hyb_u, hyb_e = [], []
    for k in range(15):
        ik = np.random.RandomState(500 + k).choice(len(X_tr_arr), len(X_tr_arr), replace=True)
        sc = StandardScaler()
        Xs = sc.fit_transform(X_tr_arr[ik])
        for target_arr, store in [(y_u_tr, hyb_u), (y_e_tr, hyb_e)]:
            lin = FastRidge(alpha=50.0).fit(Xs, target_arr[ik])
            rm = XGBRegressor(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.80, colsample_bytree=0.75, reg_lambda=5.0,
                random_state=500 + k, n_jobs=-1,
            ).fit(X_tr_arr[ik], target_arr[ik] - lin.predict(Xs))
            store.append((sc, lin, rm))

    ext_raw = pd.read_csv(args.external_csv)
    ext_df = build_m3_features_external(ext_raw)
    ext_df["Alloy_Family"] = ext_df.apply(assign_external_family, axis=1)
    X_ext = ext_df[cols_m3].fillna(med_tr)

    pu_all = np.array([m.predict(X_ext) for m in ens_u])
    pys_all = np.array([m.predict(X_ext) for m in ens_ys])
    pe_all = np.array([m.predict(X_ext) for m in ens_e])

    ext_df["UTS_Pred_XGB"] = pu_all.mean(axis=0)
    ext_df["UTS_Std_Raw"] = pu_all.std(axis=0) + 1e-3
    ext_df["YS_Pred_XGB"] = pys_all.mean(axis=0)
    ext_df["EL_Pred_XGB"] = pe_all.mean(axis=0)
    ext_df["EL_Std_Raw"] = pe_all.std(axis=0) + 1e-3

    ext_df["UTS_Pred_Hybrid"] = np.mean(
        [lin.predict(sc.transform(X_ext.values)) + rm.predict(X_ext.values) for sc, lin, rm in hyb_u],
        axis=0,
    )
    ext_df["EL_Pred_Hybrid"] = np.mean(
        [lin.predict(sc.transform(X_ext.values)) + rm.predict(X_ext.values) for sc, lin, rm in hyb_e],
        axis=0,
    )

    ext_df["UTS_HalfW_Marg90"] = cp_q["marg_uts_90"] * ext_df["UTS_Std_Raw"]
    ext_df["EL_HalfW_Marg90"] = cp_q["marg_el_90"] * ext_df["EL_Std_Raw"]
    ext_df["UTS_HalfW_GJ90"] = cp_q["group_joint_90"] * ext_df["UTS_Std_Raw"]
    ext_df["EL_HalfW_GJ90"] = cp_q["group_joint_90"] * ext_df["EL_Std_Raw"]

    u_err = np.abs(ext_df["UTS(MPa)"] - ext_df["UTS_Pred_XGB"])
    e_err = np.abs(ext_df["EL(%)"] - ext_df["EL_Pred_XGB"])
    ext_df["Hit_UTS_Marg90"] = u_err <= ext_df["UTS_HalfW_Marg90"]
    ext_df["Hit_EL_Marg90"] = e_err <= ext_df["EL_HalfW_Marg90"]
    ext_df["Hit_Joint_GJ90"] = (u_err <= ext_df["UTS_HalfW_GJ90"]) & (e_err <= ext_df["EL_HalfW_GJ90"])

    slices = [
        (ext_df, "All External DOIs"),
        (ext_df[ext_df["UTS(MPa)"] <= 483.0], "In-Range (UTS <= 483 MPa)"),
        (ext_df[ext_df["DOI"] != "10.3390/ma17112734"], "Conventional Ram Speed (Excl. 0.1 mm/s)"),
        (ext_df[ext_df["UTS(MPa)"] > 483.0], "Upper-Tail (> 483 MPa)"),
    ] + [
        (ext_df[ext_df["Alloy_Family"] == fam], f"Family: {fam}")
        for fam in ("Mg-Gd-Y-Zn", "Mg-Zn-Zr", "Mg-Nd-RE", "Other-RE/Mg")
    ]

    summary_df = pd.DataFrame([summarize_slice(s, lbl) for s, lbl in slices if len(s) > 0])
    summary_df.to_csv(out_dir / "table_external_blind_test_metrics.csv", index=False)

    detail_cols = [
        "DOI", "Year", "Alloy_Name", "Alloy_Family",
        "UTS(MPa)", "UTS_Pred_XGB", "UTS_Pred_Hybrid", "UTS_HalfW_Marg90", "Hit_UTS_Marg90",
        "YS(MPa)", "YS_Pred_XGB",
        "EL(%)", "EL_Pred_XGB", "EL_Pred_Hybrid", "EL_HalfW_Marg90", "Hit_EL_Marg90",
        "Hit_Joint_GJ90",
    ]
    ext_df[detail_cols].round(3).to_csv(out_dir / "external_blind_test_predictions.csv", index=False)
    print(f"Saved external blind-test metrics and predictions to {out_dir}")


if __name__ == "__main__":
    main()
