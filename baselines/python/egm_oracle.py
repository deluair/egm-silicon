#!/usr/bin/env python3
"""Independent Python NumPy/SciPy reference oracle for Carroll (2006) EGM,
Young (2010) Non-Stochastic Lottery Wealth Distribution & Aiyagari (1994) GE.

Reads the exact binary input format (`EGMSIL01`) used by `dist/egm_arm64`,
`baselines/c/egm_c_simd`, and `baselines/c/egm_c`, solves via SciPy Brent
(`scipy.optimize.brentq`) + NumPy vectorized EGM & lottery iteration,
enforces exact household budget reconciliation and convergence/NaN guards,
and prints 17-digit FP64 (`%.16e`) results plus monotonic compute-only timing.
"""

from __future__ import annotations

import math
import pathlib
import struct
import sys
import time
from typing import Any

import numpy as np
from scipy.optimize import brentq

MAGIC = 0x31304C49534D4745  # "EGMSIL01"


class InputValidationError(ValueError):
    """Raised on malformed, truncated, or invalid binary inputs (exit code 2)."""


class NonFiniteError(RuntimeError):
    """Raised on NaN or Inf during solving (exit code 6)."""


class BracketError(RuntimeError):
    """Raised when Brent initial bracket does not straddle zero (exit code 7)."""


class ConvergenceError(RuntimeError):
    """Raised when final equilibrium fails EGM, Young, or Brent convergence (exit code 8)."""


def load_input_binary(path: pathlib.Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if len(raw) < 96:
        raise InputValidationError(f"File too short ({len(raw)} < 96 bytes)")
    off = 0
    magic, n_econ, n_a, n_z, max_egm, max_dist, max_ge, flags = struct.unpack_from("<8Q", raw, off)
    off += 64
    if magic != MAGIC:
        raise InputValidationError(f"Bad magic: {magic:#x} != {MAGIC:#x}")
    if (
        n_econ < 1
        or n_econ > 1_000_000
        or n_a < 4
        or (n_a % 2) != 0
        or n_a > 1_000_000
        or n_z < 2
        or n_z > 65_536
        or max_egm < 1
        or max_dist < 1
        or max_ge < 1
    ):
        raise InputValidationError("Invalid header dimensions or iteration caps")

    tol_egm, tol_dist, tol_ge, _ = struct.unpack_from("<4d", raw, off)
    off += 32
    for tol in (tol_egm, tol_dist, tol_ge):
        if not math.isfinite(tol) or tol <= 0.0:
            raise InputValidationError(f"Invalid tolerance: {tol}")

    expected_bytes = 96 + (2 * n_z + n_z * n_z) * 8 + n_econ * (96 + n_a * 8)
    if len(raw) != expected_bytes:
        raise InputValidationError(f"Payload length {len(raw)} != expected {expected_bytes}")

    z_grid = np.frombuffer(raw, dtype="<f8", count=n_z, offset=off).copy()
    off += n_z * 8
    pi_stat = np.frombuffer(raw, dtype="<f8", count=n_z, offset=off).copy()
    off += n_z * 8
    P = np.frombuffer(raw, dtype="<f8", count=n_z * n_z, offset=off).reshape(n_z, n_z).copy()
    off += n_z * n_z * 8

    if not (np.all(np.isfinite(z_grid)) and np.all(z_grid > 0.0)):
        raise InputValidationError("Invalid z_grid")
    if not (np.all(np.isfinite(pi_stat)) and np.all(pi_stat >= 0.0)):
        raise InputValidationError("Invalid pi_stat")
    if not (np.all(np.isfinite(P)) and np.all(P >= 0.0)):
        raise InputValidationError("Invalid transition matrix P")

    economies = []
    for _ in range(n_econ):
        params = struct.unpack_from("<12d", raw, off)
        off += 96
        a_grid = np.frombuffer(raw, dtype="<f8", count=n_a, offset=off).copy()
        off += n_a * 8
        beta, gamma, alpha, delta, a_min, a_max, r_lo, r_hi, L_agg = params[:9]
        if not all(math.isfinite(v) for v in params[:9]):
            raise InputValidationError("Non-finite economy parameter")
        if not (
            0.0 < beta < 1.0
            and gamma > 0.0
            and 0.0 < alpha < 1.0
            and delta >= 0.0
            and a_max > a_min
            and r_hi > r_lo
            and math.isfinite(r_lo + delta)
            and (r_lo + delta) > 0.0
            and L_agg > 0.0
        ):
            raise InputValidationError("Out-of-range economy parameter")
        if not (
            np.all(np.isfinite(a_grid))
            and a_grid[0] == a_min
            and a_grid[-1] == a_max
            and np.all(np.diff(a_grid) > 0.0)
        ):
            raise InputValidationError("Invalid a_grid")

        economies.append(
            {
                "beta": beta,
                "gamma": gamma,
                "alpha": alpha,
                "delta": delta,
                "a_min": a_min,
                "a_max": a_max,
                "r_lo": r_lo,
                "r_hi": r_hi,
                "L_agg": L_agg,
                "a_grid": a_grid,
            }
        )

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
) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Carroll (2006) Endogenous Grid Method in NumPy with exact budget reconciliation."""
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
    converged = False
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
        if not math.isfinite(diff):
            raise NonFiniteError("Non-finite EGM residual")
        c = c_new
        if diff < tol_egm:
            converged = True
            break

    # Clip savings to [a_min, a_max] and reconcile consumption so c + a' == (1+r)*a + w*z identically
    cash = one_plus_r * a_grid[None, :] + wz
    ap = np.clip(cash - c, a_min, a_max)
    c = cash - ap
    return c, ap, iters, converged


def solve_young_distribution(
    ap: np.ndarray,
    a_grid: np.ndarray,
    pi_stat: np.ndarray,
    P: np.ndarray,
    tol_dist: float,
    max_dist_iter: int,
) -> tuple[np.ndarray, int, bool]:
    """Young (2010) non-stochastic lottery stationary wealth distribution."""
    n_z, n_a = ap.shape
    idx = np.clip(np.searchsorted(a_grid, ap, side="right") - 1, 0, n_a - 2)
    denom = a_grid[idx + 1] - a_grid[idx]
    w_hi = np.clip((ap - a_grid[idx]) / denom, 0.0, 1.0)
    w_lo = 1.0 - w_hi

    D = np.outer(pi_stat, np.full(n_a, 1.0 / n_a, dtype=np.float64))
    PT = np.ascontiguousarray(P.T)

    iters = 0
    converged = False
    for it in range(1, max_dist_iter + 1):
        iters = it
        M = np.zeros_like(D)
        for j in range(n_z):
            np.add.at(M[j], idx[j], w_lo[j] * D[j])
            np.add.at(M[j], idx[j] + 1, w_hi[j] * D[j])
        D_new = PT @ M
        diff = float(np.max(np.abs(D_new - D)))
        if not math.isfinite(diff):
            raise NonFiniteError("Non-finite Young distribution residual")
        D = D_new
        if diff < tol_dist:
            converged = True
            break

    sum_d = float(np.sum(D))
    if not math.isfinite(sum_d) or sum_d <= 0.0:
        raise NonFiniteError("Invalid distribution total mass")
    D /= sum_d
    return D, iters, converged


def compute_summary_stats(
    r: float,
    w: float,
    K: float,
    alpha: float,
    L_agg: float,
    a_min: float,
    a_grid: np.ndarray,
    c: np.ndarray,
    ap: np.ndarray,
    D: np.ndarray,
) -> tuple[dict[str, float], np.ndarray]:
    """Compute exact Gini, top 10%/1% shares, P(a'==a_min), P(a==a_min), and MPC."""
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
    constr_frac = float(np.sum(D[ap <= a_min + 1e-12]))  # True binding borrowing constraint P(a' == a_min)
    mass_amin = float(m[0])  # Current wealth mass at lowest grid node P(a == a_min)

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
        "mass_amin": mass_amin,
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
    a_min = econ["a_min"]
    a_grid = econ["a_grid"]
    L_agg = econ["L_agg"]
    r_lo = econ["r_lo"]
    r_hi = econ["r_hi"]

    counters = {"ge_evals": 0, "egm_iters": 0, "dist_iters": 0, "inter_nonconv": 0}
    last_state: dict[str, Any] = {}

    def excess_supply(r: float) -> float:
        K = L_agg * ((alpha / (r + delta)) ** (1.0 / (1.0 - alpha)))
        w = (1.0 - alpha) * ((K / L_agg) ** alpha)
        c, ap, e_it, e_conv = solve_egm(r, w, beta, gamma, a_grid, z_grid, P, tol_egm, max_egm_iter)
        D, d_it, d_conv = solve_young_distribution(ap, a_grid, pi_stat, P, tol_dist, max_dist_iter)
        A = float(np.sum(D * a_grid[None, :]))
        ex = A - K
        if not math.isfinite(ex):
            raise NonFiniteError("Non-finite excess supply")
        counters["ge_evals"] += 1
        counters["egm_iters"] += e_it
        counters["dist_iters"] += d_it
        if not e_conv:
            counters["inter_nonconv"] += 1
        if not d_conv:
            counters["inter_nonconv"] += 1
        last_state["r"] = r
        last_state["w"] = w
        last_state["K"] = K
        last_state["c"] = c
        last_state["ap"] = ap
        last_state["D"] = D
        last_state["egm_conv"] = e_conv
        last_state["dist_conv"] = d_conv
        return ex

    try:
        r_star, r_res = brentq(excess_supply, r_lo, r_hi, xtol=tol_ge, maxiter=max_ge_iter, full_output=True)
    except ValueError as exc:
        raise BracketError(f"Invalid Brent bracket [{r_lo}, {r_hi}]: {exc}") from exc
    except RuntimeError as exc:
        raise ConvergenceError(f"Brent failed to converge: {exc}") from exc

    if not r_res.converged:
        raise ConvergenceError("Brent did not converge")

    r_star = float(r_star)
    if abs(last_state.get("r", -999.0) - r_star) > 0.0:
        excess_supply(r_star)

    if not (last_state.get("egm_conv") and last_state.get("dist_conv")):
        raise ConvergenceError("Final equilibrium EGM or Young distribution did not converge")

    stats, mpc = compute_summary_stats(
        last_state["r"],
        last_state["w"],
        last_state["K"],
        alpha,
        L_agg,
        a_min,
        a_grid,
        last_state["c"],
        last_state["ap"],
        last_state["D"],
    )
    stats.update(
        {
            "gamma": gamma,
            "a_min": a_min,
            "ge_iters": counters["ge_evals"],
            "egm_iters_total": counters["egm_iters"],
            "dist_iters_total": counters["dist_iters"],
            "inter_nonconv": counters["inter_nonconv"],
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

    try:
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
    except InputValidationError as exc:
        print(f"Input validation error: {exc}", file=sys.stderr)
        sys.exit(2)
    except NonFiniteError as exc:
        print(f"Non-finite error: {exc}", file=sys.stderr)
        sys.exit(6)
    except BracketError as exc:
        print(f"Bracket error: {exc}", file=sys.stderr)
        sys.exit(7)
    except ConvergenceError as exc:
        print(f"Convergence error: {exc}", file=sys.stderr)
        sys.exit(8)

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
            f"mass_amin={res['mass_amin']:.16e} "
            f"mean_mpc={res['mean_mpc']:.16e} "
            f"ge_iters={res['ge_iters']} "
            f"egm_iters={res['egm_iters_total']} "
            f"dist_iters={res['dist_iters_total']} "
            f"inter_nonconv={res['inter_nonconv']}"
        )
    print(f"TIMING compute_ms={compute_ms:.16e} compute_ns={compute_ns}")


if __name__ == "__main__":
    main()
