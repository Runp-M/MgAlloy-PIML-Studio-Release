"""Analytical Nie-Orowan basal-slip model and 3D periodic basal-plane Monte Carlo simulations.

Units: length in nm, stress in MPa, number density in m^-3.

Usage:
    python nie_orowan_3d_mc.py --out-dir ./outputs/orowan_mc
"""

import argparse
import itertools
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, cKDTree

PI = np.pi
G_MPA = 16600.0
BURGERS_NM = 0.32
POISSON_NU = 0.32


def nie_orowan_models(f: float, nv_m3: float, ar_rod: float, ar_plate: float) -> Dict:
    """Volume- and density-matched analytical Nie-Orowan spacing and basal CRSS increment."""
    v_p = f * 1e27 / nv_m3
    d = (4.0 * v_p / (PI * ar_rod)) ** (1.0 / 3.0)
    length = d * ar_rod
    t = (4.0 * v_p / (PI * ar_plate ** 2)) ** (1.0 / 3.0)
    diam = t * ar_plate

    lambda_rod = (0.953 / np.sqrt(f) - 1.0) * d
    lambda_plate = 0.825 * np.sqrt(diam * t / f) - 0.393 * diam - 0.866 * t

    def crss(lam: float, d_eff: float) -> float:
        if lam <= 0.0 or d_eff <= BURGERS_NM:
            return np.nan
        return G_MPA * BURGERS_NM * np.log(d_eff / BURGERS_NM) / (2.0 * PI * np.sqrt(1.0 - POISSON_NU) * lam)

    tau_rod = crss(lambda_rod, d)
    tau_plate = crss(lambda_plate, 0.886 * np.sqrt(diam * t))
    assert np.isclose(d * d * length, diam * diam * t, rtol=1e-10)
    return dict(
        f=f,
        Nv_m3=nv_m3,
        ARrod=ar_rod,
        ARplate=ar_plate,
        d=d,
        L=length,
        D=diam,
        t=t,
        lambdaR=lambda_rod,
        lambdaP=lambda_plate,
        tauR=tau_rod,
        tauP=tau_plate,
        ratio=tau_plate / tau_rod,
        thin_flag=t < 1.0,
    )


def pack_periodic_rsa(model: Dict, is_plate: bool, n_particles: int, rng: np.random.Generator):
    """Non-overlapping random sequential adsorption inside a cubic periodic cell."""
    box = (n_particles * 1e27 / model["Nv_m3"]) ** (1.0 / 3.0)
    u, v, h = (model["D"], model["t"], model["D"]) if is_plate else (model["d"], model["d"], model["L"])
    assert 2.0 * max(h, np.hypot(u, v)) < box

    for mult in (1.6, 3.0, 6.0):
        size = int(n_particles * mult)
        pts = rng.uniform(0.0, box, (size, 3))
        angles = rng.integers(0, 3, size) * PI / 3.0
        pairs = cKDTree(pts, boxsize=box).query_pairs(np.linalg.norm([u, v, h]), output_type="ndarray")
        i, j = pairs.T
        dz = pts[j] - pts[i]
        dz -= box * np.rint(dz / box)

        mask = np.abs(dz[:, 2]) < h
        if not is_plate:
            mask &= np.hypot(dz[:, 0], dz[:, 1]) < u
        else:
            cs = np.abs(np.cos(angles[i] - angles[j]))
            ss = np.abs(np.sin(angles[i] - angles[j]))
            for ang in (angles[i], angles[j]):
                c_a, s_a = np.cos(ang), np.sin(ang)
                mask &= (np.abs(c_a * dz[:, 0] + s_a * dz[:, 1]) < (u * (1.0 + cs) + v * ss) / 2.0) & (
                    np.abs(-s_a * dz[:, 0] + c_a * dz[:, 1]) < (v * (1.0 + cs) + u * ss) / 2.0
                )

        banned = np.zeros(size, dtype=bool)
        ij = np.column_stack((i[mask], j[mask]))
        for left, right in ij[ij[:, 0].argsort()]:
            if not banned[left]:
                banned[right] = True
        ok = np.where(~banned)[0][:n_particles]
        if len(ok) == n_particles:
            assert not np.any(np.isin(i[mask], ok) & np.isin(j[mask], ok))
            return box, pts[ok], angles[ok]
    raise RuntimeError("Periodic RSA packing did not converge.")


def periodic_delaunay_edge_gaps(
    xy: np.ndarray,
    angles: np.ndarray,
    widths: np.ndarray,
    thickness: float,
    box: float,
    is_plate: bool,
) -> np.ndarray:
    """Minimum boundary-to-boundary periodic Delaunay neighbor distances on a (0001) slice."""
    n = len(xy)
    if n < 4:
        return np.array([])
    shifts = [(0, 0)] + [ij for ij in itertools.product((-1, 0, 1), repeat=2) if ij != (0, 0)]
    tiled = np.concatenate([xy + np.array(s) * box for s in shifts])
    indptr, indices = Delaunay(tiled).vertex_neighbor_vertices
    j = indices[: indptr[n]]
    i = np.repeat(np.arange(n), np.diff(indptr[: n + 1]))
    delta = tiled[j] - xy[i]
    if not is_plate:
        return np.linalg.norm(delta, axis=1) - widths[i]

    j_mod = j % n
    major = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    trans = np.stack([-np.sin(angles), np.cos(angles)], axis=1)
    corners = (
        major[:, None, :] * widths[:, None, None] * np.array([1, 1, -1, -1])[None, :, None]
        + trans[:, None, :] * thickness * np.array([1, -1, 1, -1])[None, :, None]
    ) / 2.0

    def rect_dist(idx_a, idx_b, r_vec):
        v = corners[idx_a] - r_vec[:, None, :]
        dx = np.maximum(0.0, np.abs((v * major[idx_b, None, :]).sum(-1)) - widths[idx_b, None] / 2.0)
        dy = np.maximum(0.0, np.abs((v * trans[idx_b, None, :]).sum(-1)) - thickness / 2.0)
        return np.hypot(dx, dy).min(axis=1)

    return np.minimum(rect_dist(i, j_mod, delta), rect_dist(j_mod, i, -delta))


def run_basal_section_mc(
    model: Dict, is_plate: bool, n_particles: int, rep: int, seed: int, n_slices: int = 12
) -> Dict:
    """Section a 3D periodic cell by random (0001) basal planes and compute obstacle statistics."""
    rng = np.random.default_rng(seed)
    box, pts, angles = pack_periodic_rsa(model, is_plate, n_particles, rng)
    d, length, diam, t = model["d"], model["L"], model["D"], model["t"]
    height = diam if is_plate else length

    count = 0
    area = 0.0
    widths, gaps = [], []
    cross = np.zeros(3)

    for z_plane in rng.random(n_slices) * box:
        dz = (pts[:, 2] - z_plane + box / 2.0) % box - box / 2.0
        hit = np.abs(dz) < height / 2.0
        xy = pts[hit, :2]
        ang = angles[hit]
        k = len(ang)
        count += k
        w = np.sqrt(diam ** 2 - 4.0 * dz[hit] ** 2) if is_plate else np.full(k, d)
        widths.extend(w)
        area += float(np.sum(w) * t) if is_plate else k * PI * d * d / 4.0
        theta = ang[:, None] - np.arange(3) * PI / 3.0
        cross += (np.abs(np.sin(theta)) * w[:, None] + t * np.abs(np.cos(theta))).sum(axis=0) if is_plate else k * d
        gaps.extend(periodic_delaunay_edge_gaps(xy, ang, w, t, box, is_plate))

    assert min(gaps) > -1e-7
    total_area = n_slices * box * box
    n_a = count / total_area
    avg_w = float(np.mean(widths))
    unprojected = 1.075 / np.sqrt(n_a) - (0.5 * avg_w + np.sqrt(3.0) * t / 2.0 if is_plate else avg_w)
    lambda_mc = (0.825 if is_plate else 0.953) * 2.0 / np.sqrt(PI * n_a) - (
        0.5 * avg_w + 0.866 * t if is_plate else avg_w
    )
    return dict(
        shape="plate" if is_plate else "rod",
        N=n_particles,
        rep=rep,
        seed=seed,
        nplanes=n_slices,
        box_nm=box,
        f_area=area / total_area,
        NA=n_a,
        NA_expected=height * model["Nv_m3"] / 1e27,
        width=avg_w,
        unprojected_nm=unprojected,
        lambda_moment=lambda_mc,
        edge_mean=float(np.mean(gaps)),
        edge_q10=float(np.percentile(gaps, 10)),
        edge_q50=float(np.percentile(gaps, 50)),
        edge_q90=float(np.percentile(gaps, 90)),
        **{f"freepath_{j * 60}": float((total_area - area) / cross[j]) for j in range(3)},
    )


def main():
    parser = argparse.ArgumentParser(description="Nie-Orowan sweep and 3D periodic basal-plane MC.")
    parser.add_argument("--out-dir", default="./outputs/orowan_mc", help="Output directory.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grid = [
        nie_orowan_models(f, nv, ar_r, ar_p)
        for f, nv, ar_r, ar_p in itertools.product(
            (0.005, 0.01, 0.02, 0.03, 0.05),
            (5e21, 1e22, 3e22, 7e22),
            (3, 5, 10, 20),
            (2, 3, 5, 8, 10, 15, 20, 30),
        )
    ]
    pd.DataFrame(grid).to_csv(out_dir / "nie_orowan_640_grid.csv", index=False)

    xu_rows = []
    for state, length, nv_22 in [
        ("FEA_DRX", 25, 7.2), ("FEA_unDRX", 25, 6.9),
        ("QEA_DRX", 26, 6.4), ("QEA_unDRX", 26, 6.1),
    ]:
        f_geom = PI * 49.0 * length / 4.0 * nv_22 * 1e-5
        q = nie_orowan_models(f_geom, nv_22 * 1e22, length / 7.0, 5.0)
        xu_rows.append([state, length, 7.0, nv_22, f_geom, q["lambdaR"], q["tauR"]])
    pd.DataFrame(
        xu_rows, columns=["state", "length_nm", "diam_nm", "Nv_1e22", "f_geom", "lambda_nm", "tau_MPa"]
    ).to_csv(out_dir / "xu_tem_recalculation.csv", index=False)

    cases = [
        ("core", 0.02, 5.0, 10.0, 512, 100),
        ("large", 0.02, 5.0, 10.0, 1024, 30),
        ("small", 0.02, 5.0, 10.0, 256, 30),
        ("thick", 0.02, 5.0, 3.0, 512, 30),
        ("slender", 0.02, 10.0, 20.0, 512, 30),
        ("dilute", 0.005, 5.0, 10.0, 512, 30),
        ("dense", 0.05, 5.0, 10.0, 512, 30),
        ("Xu_FE_DRX", PI * 49.0 * 25.0 / 4.0 * 7.2e-5, 25.0 / 7.0, 5.0, 512, 30),
        ("Xu_QE_DRX", PI * 49.0 * 26.0 / 4.0 * 6.4e-5, 26.0 / 7.0, 5.0, 512, 30),
        ("Liu_ZK60_dim", 0.02, 48.5 / 9.8, 10.0, 512, 30),
    ]
    nv_override = {
        "Xu_FE_DRX": 7.2e22,
        "Xu_QE_DRX": 6.4e22,
        "Liu_ZK60_dim": 0.02 * 1e27 / (PI * 9.8 ** 2 * 48.5 / 4.0),
    }

    raw = []
    for idx, (case, f, ar_r, ar_p, n_part, reps) in enumerate(cases):
        nv = nv_override.get(case, 1e22)
        mdl = nie_orowan_models(f, nv, ar_r, ar_p)
        habits = [False] if case.startswith("Xu") else [False, True]
        for is_plate in habits:
            for rep in range(reps):
                seed = 123456 + idx * 10000 + int(is_plate) * 1000 + rep
                raw.append(dict(case=case, **mdl, **run_basal_section_mc(mdl, is_plate, n_part, rep, seed)))

    df_mc = pd.DataFrame(raw)
    df_mc.to_csv(out_dir / "mc_raw_cells.csv", index=False)

    grp = df_mc.groupby(["case", "shape"], sort=False)
    summary = grp.mean(numeric_only=True)
    summary["runs"] = grp.size()
    for col in ("edge_mean", "lambda_moment", "f_area", "NA"):
        summary[f"{col}_sem"] = grp[col].sem()
    summary.to_csv(out_dir / "mc_summary.csv")

    check_rows = []
    for prestrain, d_nm, l_nm, obs_gap in ((0, 14, 440, 48), (3, 9, 102, 35), (5, 9, 60, 32)):
        for f_val in (0.035, 0.032):
            pred = d_nm * (0.953 / np.sqrt(f_val) - 1.0)
            check_rows.append([prestrain, d_nm, l_nm, obs_gap, f_val, pred, 100.0 * (pred / obs_gap - 1.0)])
    pd.DataFrame(
        check_rows,
        columns=["prestrain_pct", "d_nm", "L_nm", "measured_gap_nm", "assumed_f", "Nie_nm", "rel_err_pct"],
    ).to_csv(out_dir / "binary_mg_zn_check.csv", index=False)
    print(f"Saved Nie-Orowan and 3D Monte Carlo outputs to {out_dir}")


if __name__ == "__main__":
    main()
