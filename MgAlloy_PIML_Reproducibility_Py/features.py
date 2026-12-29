"""Feature definitions, dataset sanitization, and multiscale descriptor builders.

Dependencies:
    numpy>=1.24, pandas>=2.0, scipy>=1.11, scikit-learn>=1.4, xgboost>=2.0, optuna>=3.5
"""

from typing import Dict, List
import numpy as np
import pandas as pd

ELEM_ALL: List[str] = [
    "Mg", "Nd", "Ce", "La", "Zn", "Sn", "Al", "Ca", "Zr", "Ag", "Ho", "Mn",
    "Y", "Gd", "Cu", "Si", "Li", "Yb", "Th", "Sb", "Pr", "Ga", "Be", "Fe",
    "Ni", "Sc", "Tb", "Dy", "Er", "Sr", "Bi", "Sm", "Re",
]

ELEM_12: List[str] = [
    "Mg", "Nd", "Ce", "Zn", "Al", "Zr", "Mn", "Y", "Gd", "Cu", "Dy", "Er",
]
SOLUTE_11: List[str] = [e for e in ELEM_12 if e != "Mg"]
RE_12: List[str] = ["Nd", "Ce", "Y", "Gd", "Dy", "Er"]

PROC_A1: List[str] = [
    "Solution_Temp(°C)", "Solution_Time(h)",
    "Homogenization_Temp(°C)", "Homogenization_Time(h)",
    "Extrusion_Temp(°C)", "Extrusion_Ratio",
    "Aging_Temp(°C)", "Aging_Time(h)",
]

PROC_A2: List[str] = [
    "Homogenization_Temp(°C)", "Homogenization_Time(h)",
    "Extrusion_Temp(°C)", "Extrusion_Ratio", "Extrusion_Speed(m/min)",
    "Aging_Temp(°C)", "Aging_Time(h)",
]

PHYS_COMMON: List[str] = [
    "Phys_delta(%)", "Phys_dH_mix(kJ/mol)", "Phys_dS_mix(J/molK)",
    "Phys_VEC", "Phys_dChi", "Phys_RE_total(wt%)", "Phys_RE_Zn_at_ratio",
]

CAL_A1: List[str] = [
    "CAL_T_liq(C)", "CAL_T_sol(C)", "CAL_FreezeRange(C)",
    "CAL_HT_f_HCP_Mg", "CAL_HT_f_undissolved", "CAL_Aging_f_precip",
    "CAL_d_f_HCP_HT_Ag", "CAL_Undiss_to_Precip",
]

CAL_A2: List[str] = [
    "CAL_T_liq(C)", "CAL_T_sol(C)", "CAL_FreezeRange(C)",
    "CAL_Extr_f_HCP_Mg", "CAL_Extr_f_SecPhase", "CAL_Pre_f_HCP_Mg",
    "CAL_Pre_f_undissolved", "CAL_d_f_HCP_Pre_Extr",
]

MECH_A1: List[str] = [
    "Phys_Solute_total(wt%)", "Mech_Labusch_SS",
    "Mech_Weighted_Solute", "Mech_Orowan_Precip", "Proc_ln_ER",
]

MECH_A2: List[str] = [
    "Phys_Solute_total(wt%)", "Mech_Labusch_SS",
    "Mech_Weighted_Solute", "Mech_Orowan_Sec", "Proc_ln_ER",
]

AW: Dict[str, float] = {
    "Mg": 24.305, "Nd": 144.242, "Ce": 140.116, "Zn": 65.38,
    "Al": 26.982, "Zr": 91.224, "Mn": 54.938, "Y": 88.906,
    "Gd": 157.25, "Cu": 63.546, "Dy": 162.50, "Er": 167.259,
}
RAD: Dict[str, float] = {
    "Mg": 1.60, "Nd": 1.82, "Ce": 1.823, "Zn": 1.393,
    "Al": 1.431, "Zr": 1.601, "Mn": 1.277, "Y": 1.80,
    "Gd": 1.80, "Cu": 1.277, "Dy": 1.773, "Er": 1.755,
}
CHI: Dict[str, float] = {
    "Mg": 1.31, "Nd": 1.14, "Ce": 1.12, "Zn": 1.65,
    "Al": 1.61, "Zr": 1.33, "Mn": 1.55, "Y": 1.22,
    "Gd": 1.20, "Cu": 1.90, "Dy": 1.22, "Er": 1.24,
}
VEC: Dict[str, float] = {
    "Mg": 2.0, "Nd": 3.0, "Ce": 3.0, "Zn": 12.0,
    "Al": 3.0, "Zr": 4.0, "Mn": 7.0, "Y": 3.0,
    "Gd": 3.0, "Cu": 11.0, "Dy": 3.0, "Er": 3.0,
}
DH_PAIR: Dict[tuple, float] = {
    ("Mg", "Nd"): -6.0, ("Mg", "Ce"): -6.0, ("Mg", "Zn"): -4.0, ("Mg", "Al"): -2.0,
    ("Mg", "Zr"): 6.0, ("Mg", "Mn"): 10.0, ("Mg", "Y"): -6.0, ("Mg", "Gd"): -6.0,
    ("Mg", "Cu"): -3.0, ("Mg", "Dy"): -6.0, ("Mg", "Er"): -6.0,
    ("Nd", "Zn"): -31.0, ("Zn", "Y"): -31.0, ("Zn", "Gd"): -31.0, ("Zn", "Zr"): -29.0,
    ("Zr", "Y"): 9.0, ("Zr", "Gd"): 9.0, ("Zr", "Nd"): 10.0,
    ("Zn", "Ce"): -31.0, ("Zn", "Dy"): -31.0, ("Zn", "Er"): -31.0,
}


def active_elements(df: pd.DataFrame) -> List[str]:
    return [c for c in ELEM_ALL if c in df.columns and df[c].fillna(0.0).std() > 0]


def sanitize_dataset(
    df: pd.DataFrame,
    elem_cols: List[str],
    proc_cols: List[str],
    max_uts_spread: float = 45.0,
) -> pd.DataFrame:
    """Remove exact duplicates and conflicting replicate groups with UTS spread > threshold."""
    df_c = df.copy()
    key_cols = [c for c in elem_cols + proc_cols if c in df_c.columns]
    df_c["_tmp_key"] = (
        df_c[key_cols].fillna(-9999.0).round(3).astype(str).agg("|".join, axis=1)
    )
    df_c = df_c.drop_duplicates(
        subset=["_tmp_key", "UTS(MPa)", "EL(%)"], keep="first"
    ).reset_index(drop=True)
    grp_spread = df_c.groupby("_tmp_key")["UTS(MPa)"].transform(
        lambda s: s.max() - s.min()
    )
    return df_c[grp_spread <= max_uts_spread].drop(columns=["_tmp_key"]).reset_index(drop=True)


def add_constitutive_features(df: pd.DataFrame, mode: str = "A1") -> pd.DataFrame:
    """Compute thermal-exposure, cross-state thermodynamic, and constitutive proxies."""
    d = df.copy()
    solute = (100.0 - d["Mg"].fillna(100.0)).clip(lower=0.0)
    delta = d["Phys_delta(%)"].fillna(0.0).clip(lower=0.0)
    re_wt = d["Phys_RE_total(wt%)"].fillna(0.0)

    d["Phys_Solute_total(wt%)"] = solute
    d["Mech_Labusch_SS"] = (solute ** (2.0 / 3.0)) * delta
    d["Mech_Weighted_Solute"] = (
        2.5 * re_wt
        + 1.0 * d["Zn"].fillna(0.0)
        + 0.6 * d["Al"].fillna(0.0)
        + 0.8 * d.get("Sn", pd.Series(0.0, index=d.index)).fillna(0.0)
        + 1.2 * d.get("Ca", pd.Series(0.0, index=d.index)).fillna(0.0)
    )
    d["Proc_ln_ER"] = np.log1p(d["Extrusion_Ratio"].fillna(0.0).clip(lower=0.0))

    if mode == "A1":
        ag_t_c = d["Aging_Temp(°C)"].fillna(0.0)
        ag_h = d["Aging_Time(h)"].fillna(0.0).clip(lower=0.0)
        d["Proc_P_aging"] = np.where(
            ag_t_c > 0, (ag_t_c + 273.15) * (np.log10(ag_h + 1.0) + 20.0) / 1000.0, 0.0
        )
        f_hcp_ht = d["CAL_HT_f_HCP_Mg"].fillna(1.0).clip(0.0, 1.0)
        f_undiss = (1.0 - f_hcp_ht).clip(0.0, 1.0)
        f_prec = d["CAL_Aging_f_precip"].fillna(0.0).clip(0.0, 1.0)
        d["CAL_HT_f_undissolved"] = f_undiss
        d["Mech_Orowan_Precip"] = np.sqrt(f_prec)
        d["CAL_d_f_HCP_HT_Ag"] = np.where(ag_t_c > 0, f_hcp_ht - (1.0 - f_prec), 0.0)
        d["CAL_Undiss_to_Precip"] = f_undiss / (f_prec + 0.02)
    else:
        es = d["Extrusion_Speed(m/min)"].fillna(1.0).clip(lower=1e-3)
        er = d["Extrusion_Ratio"].fillna(10.0).clip(lower=1.0)
        et = d["Extrusion_Temp(°C)"].replace(0, np.nan).fillna(350.0)
        d["Proc_Z_proxy"] = np.log(es * er) + 135000.0 / (8.314 * (et + 273.15))
        f_sec = d["CAL_Extr_f_SecPhase"].fillna(0.0).clip(0.0, 1.0)
        f_pre_hcp = d["CAL_Pre_f_HCP_Mg"].fillna(1.0).clip(0.0, 1.0)
        f_ext_hcp = d["CAL_Extr_f_HCP_Mg"].fillna(1.0).clip(0.0, 1.0)
        d["Mech_Orowan_Sec"] = np.sqrt(f_sec)
        d["CAL_Pre_f_undissolved"] = (1.0 - f_pre_hcp).clip(0.0, 1.0)
        d["CAL_d_f_HCP_Pre_Extr"] = f_pre_hcp - f_ext_hcp

    return d


def build_m3_features_external(df_in: pd.DataFrame) -> pd.DataFrame:
    """Build the 41-dimensional A1 M3 descriptor vector for external test records."""
    df = df_in.copy()
    mols = np.column_stack([df[e].fillna(0.0).values / AW[e] for e in ELEM_12])
    at_f = mols / mols.sum(axis=1, keepdims=True)

    r_arr = np.array([RAD[e] for e in ELEM_12])
    r_bar = at_f @ r_arr
    df["Phys_delta(%)"] = 100.0 * np.sqrt(
        np.sum(at_f * ((1.0 - r_arr[None, :] / r_bar[:, None]) ** 2), axis=1)
    )

    dh = np.zeros(len(df))
    for (e1, e2), val in DH_PAIR.items():
        i, j = ELEM_12.index(e1), ELEM_12.index(e2)
        dh += 4.0 * val * at_f[:, i] * at_f[:, j]
    df["Phys_dH_mix(kJ/mol)"] = dh
    df["Phys_dS_mix(J/molK)"] = -8.314 * np.sum(
        np.where(at_f > 0, at_f * np.log(np.where(at_f > 0, at_f, 1.0)), 0.0), axis=1
    )
    df["Phys_VEC"] = at_f @ np.array([VEC[e] for e in ELEM_12])

    c_arr = np.array([CHI[e] for e in ELEM_12])
    c_bar = at_f @ c_arr
    df["Phys_dChi"] = np.sqrt(np.sum(at_f * ((c_arr[None, :] - c_bar[:, None]) ** 2), axis=1))

    df["Phys_RE_total(wt%)"] = df[RE_12].fillna(0.0).sum(axis=1)
    re_at = at_f[:, [ELEM_12.index(e) for e in RE_12]].sum(axis=1)
    zn_at = at_f[:, ELEM_12.index("Zn")]
    df["Phys_RE_Zn_at_ratio"] = np.where(
        zn_at > 1e-9, np.minimum(re_at / np.where(zn_at > 1e-9, zn_at, 1.0), 20.0), 0.0
    )

    df["Proc_P_aging"] = np.where(
        df["Aging_Temp(°C)"] > 0,
        (df["Aging_Temp(°C)"] + 273.15)
        * (20.0 + np.log10(df["Aging_Time(h)"].clip(lower=0.0) + 1.0))
        / 1000.0,
        0.0,
    )
    df["CAL_HT_f_undissolved"] = (1.0 - df["CAL_HT_f_HCP_Mg"]).clip(0.0, 1.0)
    df["CAL_d_f_HCP_HT_Ag"] = np.where(
        df["Aging_Temp(°C)"] > 0,
        df["CAL_HT_f_HCP_Mg"] - (1.0 - df["CAL_Aging_f_precip"]),
        0.0,
    )
    df["CAL_Undiss_to_Precip"] = df["CAL_HT_f_undissolved"] / (df["CAL_Aging_f_precip"] + 0.02)
    df["Phys_Solute_total(wt%)"] = df[SOLUTE_11].fillna(0.0).sum(axis=1)
    df["Mech_Labusch_SS"] = (
        np.power(df["Phys_Solute_total(wt%)"].clip(lower=0.0), 2.0 / 3.0) * df["Phys_delta(%)"]
    )
    df["Mech_Weighted_Solute"] = (
        2.5 * df["Phys_RE_total(wt%)"]
        + 1.0 * df["Zn"].fillna(0.0)
        + 0.6 * df["Al"].fillna(0.0)
    )
    df["Mech_Orowan_Precip"] = np.sqrt(df["CAL_Aging_f_precip"].clip(lower=0.0))
    df["Proc_ln_ER"] = np.log1p(df["Extrusion_Ratio"].clip(lower=0.0))
    return df


def assign_alloy_system(df: pd.DataFrame) -> pd.Series:
    """Assign each alloy record to a mutually exclusive chemical family."""
    labels = []
    for _, r in df.iterrows():
        if r.get("Gd", 0) > 0.5 and r.get("Y", 0) > 0.2 and r.get("Zn", 0) > 0.1:
            labels.append("Mg-Gd-Y-Zn")
        elif r.get("Nd", 0) > 0.5:
            labels.append("Mg-Nd-RE")
        elif r.get("Al", 0) > 1.0 and r.get("Zn", 0) > 0.2:
            labels.append("Mg-Al-Zn")
        elif r.get("Sn", 0) > 0.5:
            labels.append("Mg-Sn-X")
        elif r.get("Ca", 0) > 0.3 and r.get("Zn", 0) > 0.3:
            labels.append("Mg-Zn-Ca")
        elif r.get("Zn", 0) > 1.0 and r.get("Zr", 0) > 0.1:
            labels.append("Mg-Zn-Zr")
        else:
            labels.append("Other-Mg")
    return pd.Series(labels, index=df.index)


def load_cleaned_a1_a2(data_dir: str):
    """Load, filter, sanitize, and enrich Subsets A1 and A2."""
    df_a1 = pd.read_csv(f"{data_dir}/Subset_A1_with_CALPHAD_final.csv")
    df_a2 = pd.read_csv(f"{data_dir}/Subset_A2_with_CALPHAD_final.csv")
    df_a1 = df_a1[df_a1["Homogenization_Temp(°C)"].fillna(0.0) < 600.0].reset_index(drop=True)

    elem_a1 = active_elements(df_a1)
    elem_a2 = active_elements(df_a2)
    df_a1 = sanitize_dataset(df_a1, elem_a1, PROC_A1, max_uts_spread=45.0)
    df_a2 = sanitize_dataset(df_a2, elem_a2, PROC_A2[:5], max_uts_spread=45.0)

    df_a1 = add_constitutive_features(df_a1, mode="A1")
    df_a2 = add_constitutive_features(df_a2, mode="A2")
    return df_a1, df_a2, elem_a1, elem_a2


def get_nested_feature_sets(elem_a1: List[str], elem_a2: List[str]):
    """Return nested M0-M3 feature dictionaries for Subsets A1 and A2."""
    fs_a1 = {
        "M0 (Comp+Proc)": elem_a1 + PROC_A1,
        "M1 (+Atomic)": elem_a1 + PROC_A1 + PHYS_COMMON + ["Proc_P_aging"],
        "M2 (+CALPHAD)": elem_a1 + PROC_A1 + CAL_A1,
        "M3 (Full PIML)": elem_a1 + PROC_A1 + PHYS_COMMON + ["Proc_P_aging"] + CAL_A1 + MECH_A1,
    }
    fs_a2 = {
        "M0 (Comp+Proc)": elem_a2 + PROC_A2,
        "M1 (+Atomic)": elem_a2 + PROC_A2 + PHYS_COMMON + ["Proc_Z_proxy"],
        "M2 (+CALPHAD)": elem_a2 + PROC_A2 + CAL_A2,
        "M3 (Full PIML)": elem_a2 + PROC_A2 + PHYS_COMMON + ["Proc_Z_proxy"] + CAL_A2 + MECH_A2,
    }
    return fs_a1, fs_a2
