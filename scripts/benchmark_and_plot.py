#!/usr/bin/env python3
"""Run matched parity verification, compute + wall-clock benchmarks, and generate assets/egm_benchmark.png."""

from __future__ import annotations

import json
import os
import pathlib
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

# Ensure writable matplotlib cache dir inside sandbox/headless runs
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM64_BIN = ROOT / "dist" / "egm_arm64"
C_BIN = ROOT / "baselines" / "c" / "egm_c"
PY_ORACLE = ROOT / "baselines" / "python" / "egm_oracle.py"
BASE_INPUT = ROOT / "data" / "egm_baseline.bin"
SWEEP_INPUT = ROOT / "data" / "egm_sweep25.bin"
OUT_JSON = ROOT / "data" / "benchmark_results.json"
OUT_PNG = ROOT / "assets" / "egm_benchmark.png"

ECON_RE = re.compile(r"^ECON\s+(\d+)\s+(.*)$")
KV_RE = re.compile(r"([A-Za-z0-9_]+)=([^\s]+)")


def parse_output(stdout: str) -> tuple[list[dict[str, float]], dict[str, float]]:
    econs: list[dict[str, float]] = []
    timing: dict[str, float] = {}
    for line in stdout.splitlines():
        line = line.strip()
        m = ECON_RE.match(line)
        if m:
            rec: dict[str, float] = {"econ_idx": int(m.group(1))}
            for k, v in KV_RE.findall(m.group(2)):
                rec[k] = int(v) if k.endswith("_iters") else float(v)
            econs.append(rec)
        elif line.startswith("TIMING "):
            for k, v in KV_RE.findall(line[7:]):
                timing[k] = float(v)
    return econs, timing


def run_cmd(cmd: list[str], runs: int) -> dict[str, Any]:
    compute_ms_list: list[float] = []
    wall_ms_list: list[float] = []
    last_econs: list[dict[str, float]] = []
    last_timing: dict[str, float] = {}

    for _ in range(runs):
        t0 = time.perf_counter_ns()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        t1 = time.perf_counter_ns()
        econs, timing = parse_output(proc.stdout)
        compute_ms_list.append(timing["compute_ms"])
        wall_ms_list.append((t1 - t0) / 1e6)
        last_econs = econs
        last_timing = timing

    return {
        "runs": runs,
        "compute_ms_median": statistics.median(compute_ms_list),
        "compute_ms_min": min(compute_ms_list),
        "compute_ms_all": compute_ms_list,
        "wall_ms_median": statistics.median(wall_ms_list),
        "wall_ms_min": min(wall_ms_list),
        "wall_ms_all": wall_ms_list,
        "econs": last_econs,
        "timing": last_timing,
    }


def load_policy_dump(path: pathlib.Path, n_z: int, n_a: int) -> dict[str, np.ndarray]:
    arr = np.fromfile(path, dtype="<f8")
    n = n_z * n_a
    assert arr.size == 4 * n, f"Expected {4*n} doubles, got {arr.size}"
    return {
        "c": arr[0:n].reshape(n_z, n_a),
        "ap": arr[n : 2 * n].reshape(n_z, n_a),
        "D": arr[2 * n : 3 * n].reshape(n_z, n_a),
        "mpc": arr[3 * n : 4 * n].reshape(n_z, n_a),
    }


def compare_scalars(ref: list[dict[str, float]], cand: list[dict[str, float]]) -> dict[str, Any]:
    keys = [
        "r_star",
        "w_star",
        "K_star",
        "A_star",
        "Y_star",
        "C_star",
        "gini",
        "top10",
        "top1",
        "constr",
        "mean_mpc",
    ]
    assert len(ref) == len(cand)
    max_abs = 0.0
    max_rel = 0.0
    per_key: dict[str, dict[str, float]] = {}
    for k in keys:
        k_abs = 0.0
        k_rel = 0.0
        for r, c in zip(ref, cand):
            ae = abs(c[k] - r[k])
            re_ = ae / max(abs(r[k]), 1e-30)
            k_abs = max(k_abs, ae)
            k_rel = max(k_rel, re_)
        per_key[k] = {"max_abs": k_abs, "max_rel": k_rel}
        max_abs = max(max_abs, k_abs)
        max_rel = max(max_rel, k_rel)
    return {"max_abs": max_abs, "max_rel": max_rel, "per_key": per_key}


def compare_arrays(ref: dict[str, np.ndarray], cand: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for k in ("c", "ap", "D", "mpc"):
        diff = np.abs(cand[k] - ref[k])
        max_abs = float(np.max(diff))
        denom = np.maximum(np.abs(ref[k]), 1e-12)
        max_rel = float(np.max(diff / denom))
        out[k] = {"max_abs": max_abs, "max_rel": max_rel}
    return out


def make_figure(
    a_grid: np.ndarray,
    z_grid: np.ndarray,
    pol: dict[str, np.ndarray],
    base_econ: dict[str, float],
    bench: dict[str, Any],
) -> None:
    """Render publication-grade 2-panel dark editorial figure matching assets/header.jpg."""
    bg = "#0f141a"
    panel_bg = "#151c24"
    grid_col = "#24303e"
    text_col = "#e6edf3"
    muted_col = "#8b98a9"
    ice_blue = "#7ec8e3"
    amber = "#f0b45a"
    coral = "#e07a5f"

    plt.rcParams.update(
        {
            "figure.facecolor": bg,
            "axes.facecolor": panel_bg,
            "axes.edgecolor": grid_col,
            "axes.labelcolor": text_col,
            "xtick.color": muted_col,
            "ytick.color": muted_col,
            "text.color": text_col,
            "font.family": "DejaVu Sans",
            "font.size": 10,
        }
    )

    fig = plt.figure(figsize=(15.2, 7.2), dpi=220)
    gs = gridspec.GridSpec(
        2,
        2,
        width_ratios=[1.08, 1.0],
        height_ratios=[1.0, 1.0],
        hspace=0.36,
        wspace=0.26,
        left=0.065,
        right=0.97,
        top=0.87,
        bottom=0.10,
    )

    # Global editorial title
    fig.suptitle(
        "EGM-SILICON: Carroll (2006) EGM, Young (2010) Distribution & Aiyagari (1994) GE on Apple Silicon",
        fontsize=13.5,
        fontweight="bold",
        color=text_col,
        x=0.065,
        y=0.962,
        ha="left",
    )
    p_cls = bench["parity"]["class"]
    w_abs = bench["parity"]["worst_abs_vs_python"]
    fig.text(
        0.065,
        0.922,
        f"Published Aiyagari (1994) / Carroll (2006) calibration (n_a=400 double-exp, n_z=7 Rouwenhorst, \u03b3=2, \u03b2=0.96, \u03b1=0.36, \u03b4=0.08)  |  Parity Class {p_cls} (max abs err = {w_abs:.2e})",
        fontsize=9.3,
        color=muted_col,
        ha="left",
    )

    # ---- Left-Top: Optimal Consumption Policy c(a, z) ----
    ax_c = fig.add_subplot(gs[0, 0])
    mask = a_grid <= 15.0
    ag = a_grid[mask]
    c_mat = pol["c"]
    ap_mat = pol["ap"]

    # Shade borrowing-constrained zone for lowest income state z_0
    constr_idx = np.where(ap_mat[0, mask] <= 1e-9)[0]
    if constr_idx.size > 0:
        a_kink = float(ag[constr_idx[-1]])
        ax_c.axvspan(0.0, a_kink, color=amber, alpha=0.12, zorder=1)
        ax_c.axvline(a_kink, color=amber, linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)

    ax_c.plot(ag, c_mat[0, mask], color=coral, lw=2.1, label=f"Low income  z\u2081 = {z_grid[0]:.2f}")
    ax_c.plot(ag, c_mat[3, mask], color=ice_blue, lw=2.2, label=f"Median      z\u2084 = {z_grid[3]:.2f}")
    ax_c.plot(ag, c_mat[6, mask], color=amber, lw=2.1, label=f"High income z\u2087 = {z_grid[6]:.2f}")
    ax_c.set_title("A. Optimal Consumption Policy c(a, z) & Liquidity Constraint", loc="left", fontsize=11, fontweight="bold", pad=8)
    ax_c.set_xlabel("Current Assets (a)", fontsize=9.5)
    ax_c.set_ylabel("Consumption c(a, z)", fontsize=9.5)
    ax_c.grid(True, color=grid_col, linewidth=0.6, alpha=0.7)
    ax_c.legend(loc="lower right", frameon=True, facecolor="#10161d", edgecolor=grid_col, fontsize=8.5)
    ax_c.text(
        0.025,
        0.92,
        f"r* = {base_econ['r_star']*100:.3f}%  (CM = 4.167%, \u0394r = {(base_econ['r_star']-1/0.96+1)*1e4:+.1f} bps)\n"
        f"Constrained = {base_econ['constr']*100:.2f}%   |   Mean MPC = {base_econ['mean_mpc']*100:.2f}%",
        transform=ax_c.transAxes,
        va="top",
        fontsize=8.4,
        color=text_col,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#10161d", "edgecolor": grid_col, "alpha": 0.92},
    )

    # ---- Left-Bottom: Stationary Wealth Lorenz Curve ----
    ax_l = fig.add_subplot(gs[1, 0])
    m = np.sum(pol["D"], axis=0)
    F = np.concatenate([[0.0], np.cumsum(m)])
    W = np.concatenate([[0.0], np.cumsum(m * a_grid)]) / float(np.dot(m, a_grid))

    ax_l.plot([0, 1], [0, 1], color=muted_col, linestyle=":", linewidth=1.3, label="Perfect Equality (45\u00b0)")
    ax_l.plot(F, W, color=amber, linewidth=2.4, label=f"Stationary Wealth Lorenz (Gini = {base_econ['gini']:.4f})")
    ax_l.fill_between(F, W, F, color=amber, alpha=0.14)
    ax_l.fill_between(F, 0, W, color=ice_blue, alpha=0.10)
    ax_l.set_title("B. Young (2010) Stationary Wealth Lorenz Curve", loc="left", fontsize=11, fontweight="bold", pad=8)
    ax_l.set_xlabel("Cumulative Population Share", fontsize=9.5)
    ax_l.set_ylabel("Cumulative Wealth Share", fontsize=9.5)
    ax_l.set_xlim(0.0, 1.0)
    ax_l.set_ylim(0.0, 1.0)
    ax_l.grid(True, color=grid_col, linewidth=0.6, alpha=0.7)
    ax_l.legend(loc="upper left", frameon=True, facecolor="#10161d", edgecolor=grid_col, fontsize=8.5)
    ax_l.text(
        0.975,
        0.08,
        f"K* = A* = {base_econ['K_star']:.4f}  (|A*-K*| = {abs(base_econ['excess']):.1e})\n"
        f"Top 10% share = {base_econ['top10']*100:.2f}%   |   Top 1% share = {base_econ['top1']*100:.2f}%",
        transform=ax_l.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.4,
        color=text_col,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#10161d", "edgecolor": grid_col, "alpha": 0.92},
    )

    # ---- Right-Top: Single-Economy GE Solve Throughput (econ/sec) ----
    ax_b1 = fig.add_subplot(gs[0, 1])
    b_arm = bench["baseline"]["arm64"]["compute_ms_median"]
    b_c = bench["baseline"]["c"]["compute_ms_median"]
    b_py = bench["baseline"]["python"]["compute_ms_median"]

    labels = ["Raw ARM64 NEON\n(16.6 KB, 0 libc)", "clang -O3 -mcpu=native\n(matched C)", "Python NumPy/SciPy\n(reference oracle)"]
    tputs_1 = [1000.0 / b_arm, 1000.0 / b_c, 1000.0 / b_py]
    ms_1 = [b_arm, b_c, b_py]
    colors = [amber, ice_blue, "#63748a"]

    y_pos = np.arange(len(labels))
    bars1 = ax_b1.barh(y_pos, tputs_1, height=0.54, color=colors, edgecolor="#0b0f14", linewidth=0.8)
    ax_b1.set_yticks(y_pos)
    ax_b1.set_yticklabels(labels, fontsize=9.0, color=text_col)
    ax_b1.invert_yaxis()
    ax_b1.set_xlabel("Throughput (Full Aiyagari GE Economies / sec, Compute-Only)", fontsize=9.2)
    ax_b1.set_title("C. Canonical Single-Economy GE Throughput (Higher is Better)", loc="left", fontsize=11, fontweight="bold", pad=8)
    ax_b1.set_xlim(0, max(tputs_1) * 1.78)
    ax_b1.grid(True, axis="x", color=grid_col, linewidth=0.6, alpha=0.7)

    for idx, (bar, tp, ms) in enumerate(zip(bars1, tputs_1, ms_1)):
        spd_c = b_c / ms
        spd_py = b_py / ms
        tag = (
            f"  {tp:.2f} eq/s  ({ms:.1f} ms | {spd_c:.2f}x C, {spd_py:.1f}x Py)"
            if idx == 0
            else f"  {tp:.2f} eq/s  ({ms:.1f} ms | {spd_py:.1f}x vs Py)"
        )
        ax_b1.text(bar.get_width(), bar.get_y() + bar.get_height() / 2.0, tag, va="center", ha="left", fontsize=8.4, fontweight="bold" if idx == 0 else "normal", color=amber if idx == 0 else text_col)

    # ---- Right-Bottom: 25-Economy Parameter Sweep Throughput ----
    ax_b2 = fig.add_subplot(gs[1, 1])
    s_arm = bench["sweep25"]["arm64"]["compute_ms_median"]
    s_c = bench["sweep25"]["c"]["compute_ms_median"]
    s_py = bench["sweep25"]["python"]["compute_ms_median"]

    tputs_25 = [25000.0 / s_arm, 25000.0 / s_c, 25000.0 / s_py]
    ms_25 = [s_arm, s_c, s_py]
    bars2 = ax_b2.barh(y_pos, tputs_25, height=0.54, color=colors, edgecolor="#0b0f14", linewidth=0.8)
    ax_b2.set_yticks(y_pos)
    ax_b2.set_yticklabels(labels, fontsize=9.0, color=text_col)
    ax_b2.invert_yaxis()
    ax_b2.set_xlabel("Throughput (GE Economies / sec across 25 (\u03b3, a_min) Economies)", fontsize=9.2)
    ax_b2.set_title("D. 25-Economy Sweep Throughput (Incl. General-\u03b3 NEON pow_2d)", loc="left", fontsize=11, fontweight="bold", pad=8)
    ax_b2.set_xlim(0, max(tputs_25) * 1.85)
    ax_b2.grid(True, axis="x", color=grid_col, linewidth=0.6, alpha=0.7)

    for idx, (bar, tp, ms) in enumerate(zip(bars2, tputs_25, ms_25)):
        spd_c = s_c / ms
        spd_py = s_py / ms
        extra = f"{spd_c:.2f}x C, {spd_py:.1f}x Py" if idx == 0 else (f"1.00x C, {spd_py:.1f}x Py" if idx == 1 else "1.0x baseline")
        tag = f"  {tp:.2f} eq/s  ({ms/1000:.2f}s | {extra})"
        ax_b2.text(bar.get_width(), bar.get_y() + bar.get_height() / 2.0, tag, va="center", ha="left", fontsize=8.4, fontweight="bold" if idx == 0 else "normal", color=amber if idx == 0 else text_col)

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220, facecolor=bg)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        p_arm = tdp / "arm64_pol.bin"
        p_c = tdp / "c_pol.bin"
        p_py = tdp / "py_pol.bin"

        # 1. Baseline benchmark + policy dump
        print("Running baseline benchmarks (ARM64 x5, C x5, Python x3)...")
        b_arm = run_cmd([str(ARM64_BIN), str(BASE_INPUT), str(p_arm)], runs=5)
        b_c = run_cmd([str(C_BIN), str(BASE_INPUT), str(p_c)], runs=5)
        b_py = run_cmd([sys.executable, str(PY_ORACLE), str(BASE_INPUT), str(p_py)], runs=3)

        pol_arm = load_policy_dump(p_arm, 7, 400)
        pol_c = load_policy_dump(p_c, 7, 400)
        pol_py = load_policy_dump(p_py, 7, 400)

        # 2. 25-economy sweep benchmark
        print("Running 25-economy sweep benchmarks (ARM64 x3, C x3, Python x1)...")
        s_arm = run_cmd([str(ARM64_BIN), str(SWEEP_INPUT)], runs=3)
        s_c = run_cmd([str(C_BIN), str(SWEEP_INPUT)], runs=3)
        s_py = run_cmd([sys.executable, str(PY_ORACLE), str(SWEEP_INPUT)], runs=1)

    # Parity comparisons
    base_arm_vs_py_scalar = compare_scalars(b_py["econs"], b_arm["econs"])
    base_arm_vs_c_scalar = compare_scalars(b_c["econs"], b_arm["econs"])
    base_arm_vs_py_arr = compare_arrays(pol_py, pol_arm)
    base_arm_vs_c_arr = compare_arrays(pol_c, pol_arm)
    sweep_arm_vs_py_scalar = compare_scalars(s_py["econs"], s_arm["econs"])
    sweep_arm_vs_c_scalar = compare_scalars(s_c["econs"], s_arm["econs"])

    worst_abs = max(
        base_arm_vs_py_scalar["max_abs"],
        sweep_arm_vs_py_scalar["max_abs"],
        max(v["max_abs"] for v in base_arm_vs_py_arr.values()),
    )
    worst_rel = max(
        base_arm_vs_py_scalar["max_rel"],
        sweep_arm_vs_py_scalar["max_rel"],
        max(v["max_rel"] for v in base_arm_vs_py_arr.values()),
    )
    parity_class = "A" if (worst_abs < 1e-11 and worst_rel < 1e-11) else ("B" if worst_abs < 1e-8 else "C")

    # Hardware metadata
    cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    ncpu = int(subprocess.check_output(["sysctl", "-n", "hw.ncpu"], text=True).strip())
    mem_gb = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) // (1024**3)
    clang_ver = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()

    report = {
        "hardware": {
            "cpu": cpu,
            "cores": ncpu,
            "ram_gb": mem_gb,
            "os": platform.platform(),
            "clang": clang_ver,
            "binary_bytes": ARM64_BIN.stat().st_size,
        },
        "parity": {
            "class": parity_class,
            "worst_abs_vs_python": worst_abs,
            "worst_rel_vs_python": worst_rel,
            "baseline_scalar_vs_python": base_arm_vs_py_scalar,
            "baseline_scalar_vs_c": base_arm_vs_c_scalar,
            "baseline_arrays_vs_python": base_arm_vs_py_arr,
            "baseline_arrays_vs_c": base_arm_vs_c_arr,
            "sweep25_scalar_vs_python": sweep_arm_vs_py_scalar,
            "sweep25_scalar_vs_c": sweep_arm_vs_c_scalar,
        },
        "baseline": {
            "arm64": {k: v for k, v in b_arm.items() if k != "econs"},
            "c": {k: v for k, v in b_c.items() if k != "econs"},
            "python": {k: v for k, v in b_py.items() if k != "econs"},
            "economy": b_arm["econs"][0],
            "speedup_compute_vs_c": b_c["compute_ms_median"] / b_arm["compute_ms_median"],
            "speedup_compute_vs_python": b_py["compute_ms_median"] / b_arm["compute_ms_median"],
            "speedup_wall_vs_c": b_c["wall_ms_median"] / b_arm["wall_ms_median"],
            "speedup_wall_vs_python": b_py["wall_ms_median"] / b_arm["wall_ms_median"],
        },
        "sweep25": {
            "arm64": {k: v for k, v in s_arm.items() if k != "econs"},
            "c": {k: v for k, v in s_c.items() if k != "econs"},
            "python": {k: v for k, v in s_py.items() if k != "econs"},
            "economies": s_arm["econs"],
            "speedup_compute_vs_c": s_c["compute_ms_median"] / s_arm["compute_ms_median"],
            "speedup_compute_vs_python": s_py["compute_ms_median"] / s_arm["compute_ms_median"],
            "speedup_wall_vs_c": s_c["wall_ms_median"] / s_arm["wall_ms_median"],
            "speedup_wall_vs_python": s_py["wall_ms_median"] / s_arm["wall_ms_median"],
        },
    }

    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUT_JSON}")
    print(
        f"Parity Class {parity_class}: worst_abs={worst_abs:.3e}, worst_rel={worst_rel:.3e}\n"
        f"Baseline (1 econ):  ARM64={b_arm['compute_ms_median']:.2f}ms (wall {b_arm['wall_ms_median']:.2f}ms) | "
        f"C={b_c['compute_ms_median']:.2f}ms (wall {b_c['wall_ms_median']:.2f}ms) | "
        f"Py={b_py['compute_ms_median']:.2f}ms (wall {b_py['wall_ms_median']:.2f}ms) -> "
        f"{report['baseline']['speedup_compute_vs_c']:.2f}x vs C, {report['baseline']['speedup_compute_vs_python']:.2f}x vs Py\n"
        f"Sweep25 (25 econs): ARM64={s_arm['compute_ms_median']:.1f}ms (wall {s_arm['wall_ms_median']:.1f}ms) | "
        f"C={s_c['compute_ms_median']:.1f}ms (wall {s_c['wall_ms_median']:.1f}ms) | "
        f"Py={s_py['compute_ms_median']:.1f}ms (wall {s_py['wall_ms_median']:.1f}ms) -> "
        f"{report['sweep25']['speedup_compute_vs_c']:.2f}x vs C, {report['sweep25']['speedup_compute_vs_python']:.2f}x vs Py"
    )

    # Load a_grid & z_grid from baseline binary to plot
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "baselines" / "python"))
    from egm_oracle import load_input_binary

    in_data = load_input_binary(BASE_INPUT)
    make_figure(
        in_data["economies"][0]["a_grid"],
        in_data["z_grid"],
        pol_arm,
        b_arm["econs"][0],
        report,
    )


if __name__ == "__main__":
    main()
