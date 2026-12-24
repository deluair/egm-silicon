#!/usr/bin/env python3
"""Independent Python NumPy/SciPy reference oracle for Carroll (2006) EGM,
Young (2010) Non-Stochastic Lottery Wealth Distribution & Aiyagari (1994) GE.

Reads the exact binary input format (`EGMSIL01`) used by `dist/egm_arm64` and `baselines/c/egm_c`,
solves via SciPy Brent (`scipy.optimize.brentq`) + NumPy vectorized EGM & lottery iteration,
and prints 17-digit FP64 (`%.16e`) results plus monotonic compute-only timing.
"""

from __future__ import annotations

import pathlib
import struct
import sys
import time
from typing import Any

import numpy as np
from scipy.optimize import brentq

MAGIC = 0x31304C49534D4745  # "EGMSIL01"


def load_input_binary(path: pathlib.Path) -> dict[str, Any]:
    raw = path.read_bytes()
    off = 0
    magic, n_econ, n_a, n_z, max_egm, max_dist, max_ge, flags = struct.unpack_from("<8Q", raw, off)
    off += 64
    if magic != MAGIC:
        raise ValueError(f"Bad magic: {magic:#x} != {MAGIC:#x}")
    tol_egm, tol_dist, tol_ge, _ = struct.unpack_from("<4d", raw, off)
    off += 32

    z_grid = np.frombuffer(raw, dtype="<f8", count=n_z, offset=off).copy()
    off += n_z * 8
    pi_stat = np.frombuffer(raw, dtype="<f8", count=n_z, offset=off).copy()
    off += n_z * 8
    P = np.frombuffer(raw, dtype="<f8", count=n_z * n_z, offset=off).reshape(n_z, n_z).copy()
    off += n_z * n_z * 8

    economies = []
    for _ in range(n_econ):
        params = struct.unpack_from("<12d", raw, off)
        off += 96
        a_grid = np.frombuffer(raw, dtype="<f8", count=n_a, offset=off).copy()
        off += n_a * 8
        economies.append(
            {
                "beta": params[0],
                "gamma": params[1],
                "alpha": params[2],
                "delta": params[3],
                "a_min": params[4],
                "a_max": params[5],
                "r_lo": params[6],
                "r_hi": params[7],
                "L_agg": params[8],
                "a_grid": a_grid,
            }
        )
    if off != len(raw):
        raise ValueError(f"Trailing bytes in binary input: {len(raw) - off}")

    return {
        "n_econ": n_econ,
        "n_a": n_a,
        "n_z": n_z,
        "max_egm_iter": max_egm,
        "max_dist_iter": max_dist,
        "max_ge_iter": max_ge,
        "flags": flags,
        "tol_egm": tol_egm,
        "tol_dist": tol_dist,
        "tol_ge": tol_ge,
        "z_grid": z_grid,
        "pi_stat": pi_stat,
        "P": P,
        "economies": economies,
    }


def solve_egm(
    r: float,
    w: float,
    beta: float,
    gamma: float,
    a_grid: np.ndarray,
    z_grid: np.ndarray,
    P: np.ndarray,
    tol_egm: float,
    max_egm_iter: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Carroll (2006) Endogenous Grid Method in NumPy."""
    n_z = len(z_grid)
    a_min = float(a_grid[0])
    a_max = float(a_grid[-1])
    one_plus_r = 1.0 + r
    inv_one_plus_r = 1.0 / one_plus_r
    wz = w * z_grid[:, None]

    # Deterministic strictly positive initial consumption guess
    c = np.maximum(0.05 * wz, r * (a_grid[None, :] - a_min) + wz)
    neg_gamma = -gamma
    neg_inv_gamma = -1.0 / gamma
    beta_R = beta * one_plus_r

    iters = 0
    for it in range(1, max_egm_iter + 1):
        iters = it
        if gamma == 2.0:
            u_p = 1.0 / (c * c)
        elif gamma == 1.0:
            u_p = 1.0 / c
        else:
            u_p = c**neg_gamma

        B = beta_R * (P @ u_p)

        if gamma == 2.0:
            c_endo = 1.0 / np.sqrt(B)
        elif gamma == 1.0:
            c_endo = 1.0 / B
        else:
            c_endo = B**neg_inv_gamma

        a_endo = (c_endo + a_grid[None, :] - wz) * inv_one_plus_r
        c_new = np.empty_like(c)

        for j in range(n_z):
            ae = a_endo[j]
            ce = c_endo[j]
            constrained = a_grid <= ae[0]
            c_new[j, constrained] = one_plus_r * a_grid[constrained] + wz[j, 0] - a_min
            unc = ~constrained
            if np.any(unc):
                c_new[j, unc] = np.interp(a_grid[unc], ae, ce)
                above = a_grid > ae[-1]
                if np.any(above):
                    slope = (ce[-1] - ce[-2]) / (ae[-1] - ae[-2])
                    c_new[j, above] = ce[-1] + slope * (a_grid[above] - ae[-1])

        diff = float(np.max(np.abs(c_new - c)))
        c = c_new
        if diff < tol_egm:
            break

    ap = np.clip(one_plus_r * a_grid[None, :] + wz - c, a_min, a_max)
    return c, ap, iters


def solve_young_distribution(
    ap: np.ndarray,
    a_grid: np.ndarray,
    pi_stat: np.ndarray,
    P: np.ndarray,
    tol_dist: float,
    max_dist_iter: int,
) -> tuple[np.ndarray, int]:
    """Young (2010) non-stochastic lottery stationary wealth distribution."""
    n_z, n_a = ap.shape
    idx = np.clip(np.searchsorted(a_grid, ap, side="right") - 1, 0, n_a - 2)
    denom = a_grid[idx + 1] - a_grid[idx]
    w_hi = np.clip((ap - a_grid[idx]) / denom, 0.0, 1.0)
    w_lo = 1.0 - w_hi

    D = np.outer(pi_stat, np.full(n_a, 1.0 / n_a, dtype=np.float64))
    PT = np.ascontiguousarray(P.T)

    iters = 0
    for it in range(1, max_dist_iter + 1):
        iters = it
        M = np.zeros_like(D)
        for j in range(n_z):
            np.add.at(M[j], idx[j], w_lo[j] * D[j])
            np.add.at(M[j], idx[j] + 1, w_hi[j] * D[j])
        D_new = PT @ M
        diff = float(np.max(np.abs(D_new - D)))
        D = D_new
        if diff < tol_dist:
            break

    D /= float(np.sum(D))
    return D, iters


def compute_summary_stats(
    r: float,
    w: float,
    K: float,
    alpha: float,
    L_agg: float,
    a_grid: np.ndarray,
    c: np.ndarray,
    D: np.ndarray,
) -> tuple[dict[str, float], np.ndarray]:
    """Compute exact Gini, top 10%/1% shares, borrowing-constrained share, and MPC."""
    m = np.sum(D, axis=0)
    A = float(np.dot(m, a_grid))
    excess = A - K
    Y = (K**alpha) * (L_agg ** (1.0 - alpha))
    C = float(np.sum(D * c))

    # Exact discrete trapezoidal Lorenz Gini
    W = np.empty(len(a_grid) + 1, dtype=np.float64)
    W[0] = 0.0
    W[1:] = np.cumsum(m * a_grid)
    gini = 1.0 - float(np.sum(m * (W[:-1] + W[1:]))) / A

    # Exact top-q wealth shares via linear interpolation inside quantile bin
    def top_share(q: float) -> float:
        p = 1.0 - q
        F = 0.0
        W_cum = 0.0
        for i in range(len(a_grid)):
            F_next = F + m[i]
            if F_next >= p:
                W_p = W_cum + (p - F) * a_grid[i]
                return 1.0 - W_p / A
            F = F_next
            W_cum += m[i] * a_grid[i]
        return 0.0

    top10 = top_share(0.10)
    top1 = top_share(0.01)
    constr_frac = float(m[0])

    # Exact local MPC out of cash-on-hand
    inv_R = 1.0 / (1.0 + r)
    da = np.diff(a_grid)
    mpc = np.empty_like(c)
    mpc[:, :-1] = (c[:, 1:] - c[:, :-1]) * (inv_R / da[None, :])
    mpc[:, -1] = mpc[:, -2]
    mean_mpc = float(np.sum(D * mpc))

    return {
        "r_star": r,
        "w_star": w,
        "K_star": K,
        "A_star": A,
        "excess": excess,
        "Y_star": Y,
        "C_star": C,
        "gini": gini,
        "top10_share": top10,
        "top1_share": top1,
        "constrained_frac": constr_frac,
        "mean_mpc": mean_mpc,
    }, mpc


def solve_economy(
    econ: dict[str, Any],
    z_grid: np.ndarray,
    pi_stat: np.ndarray,
    P: np.ndarray,
    tol_egm: float,
    tol_dist: float,
    tol_ge: float,
    max_egm_iter: int,
    max_dist_iter: int,
    max_ge_iter: int,
) -> dict[str, Any]:
    beta = econ["beta"]
    gamma = econ["gamma"]
    alpha = econ["alpha"]
    delta = econ["delta"]
    a_grid = econ["a_grid"]
    L_agg = econ["L_agg"]
    r_lo = econ["r_lo"]
    r_hi = econ["r_hi"]

    counters = {"ge_evals": 0, "egm_iters": 0, "dist_iters": 0}
    last_state: dict[str, Any] = {}

    def excess_supply(r: float) -> float:
        K = L_agg * ((alpha / (r + delta)) ** (1.0 / (1.0 - alpha)))
        w = (1.0 - alpha) * ((K / L_agg) ** alpha)
        c, ap, e_it = solve_egm(r, w, beta, gamma, a_grid, z_grid, P, tol_egm, max_egm_iter)
        D, d_it = solve_young_distribution(ap, a_grid, pi_stat, P, tol_dist, max_dist_iter)
        A = float(np.sum(D * a_grid[None, :]))
        counters["ge_evals"] += 1
        counters["egm_iters"] += e_it
        counters["dist_iters"] += d_it
        last_state["r"] = r
        last_state["w"] = w
        last_state["K"] = K
        last_state["c"] = c
        last_state["ap"] = ap
        last_state["D"] = D
        return A - K

    r_star = float(brentq(excess_supply, r_lo, r_hi, xtol=tol_ge, maxiter=max_ge_iter))
    # Final evaluation at exact r_star if brentq ended on another point
    if abs(last_state.get("r", -999.0) - r_star) > 0.0:
        excess_supply(r_star)

    stats, mpc = compute_summary_stats(
        last_state["r"],
        last_state["w"],
        last_state["K"],
        alpha,
        L_agg,
        a_grid,
        last_state["c"],
        last_state["D"],
    )
    stats.update(
        {
            "gamma": gamma,
            "a_min": econ["a_min"],
            "ge_iters": counters["ge_evals"],
            "egm_iters_total": counters["egm_iters"],
            "dist_iters_total": counters["dist_iters"],
            "c": last_state["c"],
            "ap": last_state["ap"],
            "D": last_state["D"],
            "mpc": mpc,
        }
    )
    return stats


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: egm_oracle.py <input.bin> [output_policy.bin]", file=sys.stderr)
        sys.exit(1)

    in_path = pathlib.Path(sys.argv[1])
    out_path = pathlib.Path(sys.argv[2]) if len(sys.argv) >= 3 else None

    data = load_input_binary(in_path)
    t0 = time.perf_counter_ns()
    results = []
    for econ in data["economies"]:
        res = solve_economy(
            econ,
            data["z_grid"],
            data["pi_stat"],
            data["P"],
            data["tol_egm"],
            data["tol_dist"],
            data["tol_ge"],
            data["max_egm_iter"],
            data["max_dist_iter"],
            data["max_ge_iter"],
        )
        results.append(res)
    t1 = time.perf_counter_ns()
    compute_ns = t1 - t0
    compute_ms = compute_ns / 1e6

    if out_path is not None:
        r0 = results[0]
        blob = (
            np.ascontiguousarray(r0["c"], dtype="<f8").tobytes()
            + np.ascontiguousarray(r0["ap"], dtype="<f8").tobytes()
            + np.ascontiguousarray(r0["D"], dtype="<f8").tobytes()
            + np.ascontiguousarray(r0["mpc"], dtype="<f8").tobytes()
        )
        out_path.write_bytes(blob)

    for idx, res in enumerate(results):
        print(
            f"ECON {idx} "
            f"gamma={res['gamma']:.16e} "
            f"a_min={res['a_min']:.16e} "
            f"r_star={res['r_star']:.16e} "
            f"w_star={res['w_star']:.16e} "
            f"K_star={res['K_star']:.16e} "
            f"A_star={res['A_star']:.16e} "
            f"excess={res['excess']:.16e} "
            f"Y_star={res['Y_star']:.16e} "
            f"C_star={res['C_star']:.16e} "
            f"gini={res['gini']:.16e} "
            f"top10={res['top10_share']:.16e} "
            f"top1={res['top1_share']:.16e} "
            f"constr={res['constrained_frac']:.16e} "
            f"mean_mpc={res['mean_mpc']:.16e} "
            f"ge_iters={res['ge_iters']} "
            f"egm_iters={res['egm_iters_total']} "
            f"dist_iters={res['dist_iters_total']}"
        )
    print(f"TIMING compute_ms={compute_ms:.16e} compute_ns={compute_ns}")


if __name__ == "__main__":
    main()
