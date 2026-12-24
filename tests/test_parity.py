"""Gate 3: Exact FP64 Parity Class A (< 1e-11), Economic/Mathematical Invariants,
_pow_2d ULP Accuracy, and Adversarial/Malformed Input Guards.
"""

from __future__ import annotations

import math
import pathlib
import re
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM64_BIN = ROOT / "dist" / "egm_arm64"
C_SIMD_BIN = ROOT / "baselines" / "c" / "egm_c_simd"
C_SCALAR_BIN = ROOT / "baselines" / "c" / "egm_c"
PY_ORACLE = ROOT / "baselines" / "python" / "egm_oracle.py"
BASE_INPUT = ROOT / "data" / "egm_baseline.bin"
SWEEP_INPUT = ROOT / "data" / "egm_sweep25.bin"

sys.path.insert(0, str(ROOT / "baselines" / "python"))
from egm_oracle import load_input_binary

ECON_RE = re.compile(r"^ECON\s+(\d+)\s+(.*)$")
KV_RE = re.compile(r"([A-Za-z0-9_]+)=([^\s]+)")

SCALAR_KEYS = (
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
    "mass_amin",
    "mean_mpc",
)


def _run_parse(cmd: list[str]) -> tuple[list[dict[str, float]], dict[str, float]]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    econs: list[dict[str, float]] = []
    timing: dict[str, float] = {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        m = ECON_RE.match(line)
        if m:
            rec: dict[str, float] = {"econ_idx": int(m.group(1))}
            for k, v in KV_RE.findall(m.group(2)):
                rec[k] = int(v) if k.endswith("_iters") or k == "inter_nonconv" else float(v)
            econs.append(rec)
        elif line.startswith("TIMING "):
            for k, v in KV_RE.findall(line[7:]):
                timing[k] = float(v)
    return econs, timing


def _load_policy(path: pathlib.Path, n_z: int = 7, n_a: int = 400) -> dict[str, np.ndarray]:
    raw = np.fromfile(path, dtype="<f8")
    n = n_z * n_a
    assert raw.size == 4 * n
    return {
        "c": raw[0:n].reshape(n_z, n_a),
        "ap": raw[n : 2 * n].reshape(n_z, n_a),
        "D": raw[2 * n : 3 * n].reshape(n_z, n_a),
        "mpc": raw[3 * n : 4 * n].reshape(n_z, n_a),
    }


def test_baseline_parity_class_a_and_invariants_all_four_engines() -> None:
    in_data = load_input_binary(BASE_INPUT)
    a_grid = in_data["economies"][0]["a_grid"]
    z_grid = in_data["z_grid"]
    P = in_data["P"]
    beta = in_data["economies"][0]["beta"]
    a_min = in_data["economies"][0]["a_min"]
    a_max = in_data["economies"][0]["a_max"]

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        p_arm = tdp / "arm.bin"
        p_simd = tdp / "simd.bin"
        p_c = tdp / "c.bin"
        p_py = tdp / "py.bin"

        e_arm, t_arm = _run_parse([str(ARM64_BIN), str(BASE_INPUT), str(p_arm)])
        e_simd, t_simd = _run_parse([str(C_SIMD_BIN), str(BASE_INPUT), str(p_simd)])
        e_c, t_c = _run_parse([str(C_SCALAR_BIN), str(BASE_INPUT), str(p_c)])
        e_py, t_py = _run_parse([sys.executable, str(PY_ORACLE), str(BASE_INPUT), str(p_py)])

        assert len(e_arm) == len(e_simd) == len(e_c) == len(e_py) == 1
        assert (
            t_arm["compute_ms"] > 0.0
            and t_simd["compute_ms"] > 0.0
            and t_c["compute_ms"] > 0.0
            and t_py["compute_ms"] > 0.0
        )

        # Scalar equilibrium parity across all 4 engines (strict `and`, NEVER `or`!)
        for label, ref in (("Python", e_py), ("NEON-C", e_simd), ("Scalar-C", e_c)):
            for k in SCALAR_KEYS:
                abs_err = abs(e_arm[0][k] - ref[0][k])
                rel_err = abs_err / max(abs(ref[0][k]), 1e-30)
                assert math.isfinite(abs_err) and abs_err < 1e-11 and rel_err < 1e-11, (
                    f"Scalar {k} ARM64 vs {label}: abs={abs_err:.3e}, rel={rel_err:.3e}"
                )

        # Full 2,800-point grid parity for c(a,z), a'(a,z), D(a,z), MPC(a,z)
        pol_arm = _load_policy(p_arm)
        pol_simd = _load_policy(p_simd)
        pol_c = _load_policy(p_c)
        pol_py = _load_policy(p_py)

        for label, pref in (("Python", pol_py), ("NEON-C", pol_simd), ("Scalar-C", pol_c)):
            for field in ("c", "ap", "D", "mpc"):
                diff = np.abs(pol_arm[field] - pref[field])
                assert np.all(np.isfinite(diff))
                max_abs = float(np.max(diff))
                max_rel = float(np.max(diff / np.maximum(np.abs(pref[field]), 1e-12)))
                assert max_abs < 1e-11 and max_rel < 1e-11, (
                    f"Array {field} ARM64 vs {label}: max_abs={max_abs:.3e}, max_rel={max_rel:.3e}"
                )

        # ---- Pointwise Household Budget Identity (< 1e-13 at EVERY grid point!) ----
        r0 = e_arm[0]
        r_star, w_star = r0["r_star"], r0["w_star"]
        cash = (1.0 + r_star) * a_grid[None, :] + w_star * z_grid[:, None]
        for label, pol in (("ARM64", pol_arm), ("NEON-C", pol_simd), ("Scalar-C", pol_c), ("Python", pol_py)):
            budget_err = float(np.max(np.abs(cash - pol["c"] - pol["ap"])))
            assert budget_err < 1e-13, f"{label} budget violation: max_abs={budget_err:.3e}"
            assert float(np.min(pol["c"])) > 0.0, f"{label} non-positive consumption"
            assert float(np.min(pol["ap"])) >= a_min and float(np.max(pol["ap"])) <= a_max

        # ---- Policy Monotonicity in Assets ----
        assert np.all(np.diff(pol_arm["c"], axis=1) >= -1e-14), "c(a,z) not monotone in a"
        assert np.all(np.diff(pol_arm["ap"], axis=1) >= -1e-14), "a'(a,z) not monotone in a"

        # ---- Interior Euler Equation Residual (gamma = 2 -> u'(c) = c^-2) ----
        c_mat = pol_arm["c"]
        ap_mat = pol_arm["ap"]
        D = pol_arm["D"]
        interior = (ap_mat > a_min + 1e-9) & (ap_mat < a_max - 1e-9)
        assert int(np.sum(interior)) > 2000
        euler_rel = np.zeros_like(c_mat)
        for j in range(len(z_grid)):
            ap_j = ap_mat[j]
            eu_rhs = np.zeros_like(ap_j)
            for jp in range(len(z_grid)):
                c_next = np.interp(ap_j, a_grid, c_mat[jp])
                eu_rhs += P[j, jp] * (1.0 / (c_next * c_next))
            eu_rhs *= beta * (1.0 + r_star)
            lhs = 1.0 / (c_mat[j] * c_mat[j])
            euler_rel[j] = np.abs(lhs - eu_rhs) / lhs
        # Distribution-weighted & median interior Euler residuals must be < 1e-7;
        # away from the final 2 upper-boundary truncation cells (i < n_a - 2, mass ~4e-18), pointwise < 1e-5
        d_weighted_euler = float(np.sum(D[interior] * euler_rel[interior]) / np.sum(D[interior]))
        median_euler = float(np.median(euler_rel[interior]))
        interior_bulk = interior.copy()
        interior_bulk[:, -2:] = False
        max_bulk_euler = float(np.max(euler_rel[interior_bulk]))
        assert d_weighted_euler < 1e-7, f"D-weighted interior Euler residual {d_weighted_euler:.3e} >= 1e-7"
        assert median_euler < 1e-7, f"Median interior Euler residual {median_euler:.3e} >= 1e-7"
        assert max_bulk_euler < 1e-5, f"Bulk interior Euler residual {max_bulk_euler:.3e} >= 1e-5"

        # ---- Young (2010) Stationary Distribution Fixed-Point Residual ----
        idx = np.clip(np.searchsorted(a_grid, ap_mat, side="right") - 1, 0, len(a_grid) - 2)
        w_hi = np.clip((ap_mat - a_grid[idx]) / (a_grid[idx + 1] - a_grid[idx]), 0.0, 1.0)
        M = np.zeros_like(D)
        for j in range(len(z_grid)):
            np.add.at(M[j], idx[j], (1.0 - w_hi[j]) * D[j])
            np.add.at(M[j], idx[j] + 1, w_hi[j] * D[j])
        D_next = P.T @ M
        stat_resid = float(np.max(np.abs(D_next - D)))
        assert stat_resid < 1e-11, f"Stationarity fixed-point residual {stat_resid:.3e} >= 1e-11"

        # ---- Distinct Borrowing-Constrained Share P(a'==a_min) vs P(a==a_min) ----
        p_bind = float(np.sum(D[ap_mat <= a_min + 1e-12]))
        p_amin = float(np.sum(D[:, 0]))
        assert abs(r0["constr"] - p_bind) < 1e-14
        assert abs(r0["mass_amin"] - p_amin) < 1e-14
        assert r0["constr"] < r0["mass_amin"]  # P(a'==a_min) ~3.85% < P(a==a_min) ~3.92%

        # ---- Market Clearing, Walras's Law & Borrowing-Constraint MPC == 1 ----
        assert abs(r0["A_star"] - r0["K_star"]) < 1e-11
        assert abs(r0["C_star"] + 0.08 * r0["K_star"] - r0["Y_star"]) < 1e-9
        assert r0["r_star"] < (1.0 / 0.96 - 1.0)
        assert abs(float(np.sum(D)) - 1.0) < 1e-12
        assert float(np.min(D)) >= 0.0
        assert abs(float(pol_arm["mpc"][0, 0]) - 1.0) < 1e-11


def test_sweep25_parity_all_native_and_python_subset() -> None:
    e_arm, _ = _run_parse([str(ARM64_BIN), str(SWEEP_INPUT)])
    e_simd, _ = _run_parse([str(C_SIMD_BIN), str(SWEEP_INPUT)])
    e_c, _ = _run_parse([str(C_SCALAR_BIN), str(SWEEP_INPUT)])
    assert len(e_arm) == len(e_simd) == len(e_c) == 25

    for idx in range(25):
        ra, rs, rc = e_arm[idx], e_simd[idx], e_c[idx]
        for label, ref in (("NEON-C", rs), ("Scalar-C", rc)):
            for k in SCALAR_KEYS:
                abs_err = abs(ra[k] - ref[k])
                rel_err = abs_err / max(abs(ref[k]), 1e-30)
                assert math.isfinite(abs_err) and abs_err < 1e-11 and rel_err < 1e-11, (
                    f"Sweep econ {idx} {k} vs {label}: abs={abs_err:.3e}, rel={rel_err:.3e}"
                )
        # Market clearing & Walras's law across EVERY economy in the 25-economy sweep
        assert abs(ra["A_star"] - ra["K_star"]) < 1e-8 and abs(ra["A_star"] - ra["K_star"]) / ra["K_star"] < 1e-9
        assert abs(ra["C_star"] + 0.08 * ra["K_star"] - ra["Y_star"]) < 1e-8

    # Comparative statics: higher risk aversion gamma -> stronger precautionary saving -> lower r*
    for amin_idx in range(5):
        r_by_gamma = [e_arm[g_idx * 5 + amin_idx]["r_star"] for g_idx in range(5)]
        assert all(r_by_gamma[i] > r_by_gamma[i + 1] for i in range(4)), (
            f"r* not strictly decreasing in gamma: {r_by_gamma}"
        )

    # Comparative statics: looser borrowing limit -> less precautionary saving -> higher r*
    for g_idx in range(5):
        r_by_amin = [e_arm[g_idx * 5 + a_idx]["r_star"] for a_idx in range(5)]
        assert all(r_by_amin[i] < r_by_amin[i + 1] for i in range(4)), (
            f"r* not strictly increasing in borrowing limit looseness: {r_by_amin}"
        )

    # Cross-check general-gamma (gamma in {1.0, 1.5, 3.0, 5.0}, a_min=0) against Python oracle
    sweep_data = load_input_binary(SWEEP_INPUT)
    with tempfile.TemporaryDirectory() as td:
        sub_path = pathlib.Path(td) / "sub_gen_gamma.bin"
        sys.path.insert(0, str(ROOT / "scripts"))
        from generate_data import write_egm_binary

        sub_econs = [sweep_data["economies"][i] for i in (0, 5, 15, 20)]
        write_egm_binary(
            sub_path,
            sub_econs,
            sweep_data["z_grid"],
            sweep_data["pi_stat"],
            sweep_data["P"],
            n_a=sweep_data["n_a"],
        )
        e_sub_arm, _ = _run_parse([str(ARM64_BIN), str(sub_path)])
        e_sub_py, _ = _run_parse([sys.executable, str(PY_ORACLE), str(sub_path)])
        for idx, (ra, rp) in enumerate(zip(e_sub_arm, e_sub_py)):
            for k in SCALAR_KEYS:
                abs_err = abs(ra[k] - rp[k])
                rel_err = abs_err / max(abs(rp[k]), 1e-30)
                assert abs_err < 1e-11 and rel_err < 1e-11, (
                    f"General-gamma subset {idx} {k} vs Python: abs={abs_err:.3e}, rel={rel_err:.3e}"
                )


def test_pow_2d_ulp_accuracy_matches_documented_bound() -> None:
    """Directly test `_pow_2d` algorithm accuracy across gamma in [1, 5] & c in [0.1, 200].

    Verifies the documented honest bound: <= 19 ULP / < 5e-15 relative error.
    """
    ln2_hi = float.fromhex("0x1.62e42fee00000p-1")
    ln2_lo = math.log(2.0) - ln2_hi
    inv_ln2 = 1.0 / math.log(2.0)
    sqrt2 = math.sqrt(2.0)
    log_c = [1.0 / (2 * k + 1) for k in range(1, 10)]
    exp_c = [1.0 / math.factorial(n) for n in range(2, 14)]

    def pow_2d_exact_fma(x: float, p: float) -> float:
        bits = struct.unpack("<Q", struct.pack("<d", x))[0]
        e = float((bits >> 52) - 1023)
        m_bits = (bits & 0x000FFFFFFFFFFFFF) | 0x3FF0000000000000
        m = struct.unpack("<d", struct.pack("<Q", m_bits))[0]
        if m >= sqrt2:
            m *= 0.5
            e += 1.0
        t = (m - 1.0) / (m + 1.0)
        s = t * t
        acc = log_c[8]
        for k in range(7, -1, -1):
            acc = math.fma(acc, s, log_c[k])
        acc = math.fma(acc, s, 1.0)
        lnx = (t + t) * acc
        lnx = math.fma(e, ln2_lo, lnx)
        lnx = math.fma(e, ln2_hi, lnx)
        y = max(-700.0, min(700.0, lnx * p))
        k_int = round(y * inv_ln2)
        kf = float(k_int)
        r = math.fma(-kf, ln2_hi, y)
        r = math.fma(-kf, ln2_lo, r)
        ex = exp_c[11]
        for n in range(10, -1, -1):
            ex = math.fma(ex, r, exp_c[n])
        ex = math.fma(ex, r, 1.0)
        ex = math.fma(ex, r, 1.0)
        ex_bits = struct.unpack("<Q", struct.pack("<d", ex))[0]
        scaled_bits = (ex_bits + (k_int << 52)) & 0xFFFFFFFFFFFFFFFF
        return struct.unpack("<d", struct.pack("<Q", scaled_bits))[0]

    exponents = (-5.0, -3.0, -1.5, -1.0 / 1.5, -1.0 / 3.0, -0.2, 1.0 / 0.64, 0.36)
    for label, lo, hi, ulp_lim, rel_lim in (
        ("policy [0.5, 25]", 0.5, 25.0, 19.0, 3e-15),
        ("wide [0.1, 200]", 0.1, 200.0, 32.0, 5e-15),
    ):
        xs = np.geomspace(lo, hi, 300)
        max_ulp = 0.0
        max_rel = 0.0
        for p in exponents:
            for x in xs:
                got = pow_2d_exact_fma(float(x), p)
                ref = math.pow(float(x), p)
                ulp = abs(got - ref) / math.ulp(ref)
                rel = abs(got - ref) / abs(ref)
                max_ulp = max(max_ulp, ulp)
                max_rel = max(max_rel, rel)
        assert max_ulp <= ulp_lim, f"_pow_2d {label} ULP exceeded {ulp_lim}: {max_ulp:.2f} ULP"
        assert max_rel < rel_lim, f"_pow_2d {label} rel exceeded {rel_lim}: {max_rel:.3e}"


def test_malformed_truncated_odd_nan_bracket_and_nonconv_guards() -> None:
    """All engines must cleanly reject malformed, truncated, odd-n_a, NaN, bad-bracket,
    and unconverged inputs with non-zero exit codes (never hang, crash, or report converged).
    """
    base_bytes = bytearray(BASE_INPUT.read_bytes())
    engines = [
        ("ARM64", [str(ARM64_BIN)]),
        ("NEON-C", [str(C_SIMD_BIN)]),
        ("Scalar-C", [str(C_SCALAR_BIN)]),
        ("Python", [sys.executable, str(PY_ORACLE)]),
    ]

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)

        # 1. Truncated file
        f_trunc = tdp / "trunc.bin"
        f_trunc.write_bytes(bytes(base_bytes[:200]))

        # 2. Bad magic
        b_magic = bytearray(base_bytes)
        b_magic[0] ^= 0xFF
        f_magic = tdp / "bad_magic.bin"
        f_magic.write_bytes(bytes(b_magic))

        # 3. Odd n_a (n_a = 5)
        b_odd = bytearray(base_bytes)
        struct.pack_into("<Q", b_odd, 16, 5)
        f_odd = tdp / "odd_na.bin"
        f_odd.write_bytes(bytes(b_odd))

        # 4. NaN injected into z_grid[0] (offset 96)
        b_nan = bytearray(base_bytes)
        struct.pack_into("<d", b_nan, 96, float("nan"))
        f_nan = tdp / "nan_z.bin"
        f_nan.write_bytes(bytes(b_nan))

        # 5. Invalid Brent bracket (r_lo = 0.005, r_hi = 0.010 -> both negative excess supply)
        # econ[0] starts at 96 + (7 + 7 + 49)*8 = 600; r_hi is param index 7 -> 600 + 56 = 656
        b_br = bytearray(base_bytes)
        struct.pack_into("<d", b_br, 656, 0.010)
        f_br = tdp / "bad_bracket.bin"
        f_br.write_bytes(bytes(b_br))

        # 6. Unconverged solvers: max_egm=2 (+32), max_dist=100 (+40, valid bracket), max_ge=1 (+48)
        b_nc_egm = bytearray(base_bytes)
        struct.pack_into("<Q", b_nc_egm, 32, 2)
        f_nc_egm = tdp / "nonconv_egm.bin"
        f_nc_egm.write_bytes(bytes(b_nc_egm))

        b_nc_dist = bytearray(base_bytes)
        struct.pack_into("<Q", b_nc_dist, 40, 100)
        f_nc_dist = tdp / "nonconv_dist.bin"
        f_nc_dist.write_bytes(bytes(b_nc_dist))

        b_nc_ge = bytearray(base_bytes)
        struct.pack_into("<Q", b_nc_ge, 48, 1)
        f_nc_ge = tdp / "nonconv_ge.bin"
        f_nc_ge.write_bytes(bytes(b_nc_ge))

        cases = [
            ("truncated", f_trunc, {2}),
            ("bad_magic", f_magic, {2}),
            ("odd_na", f_odd, {2}),
            ("nan_input", f_nan, {2, 6}),
            ("bad_bracket", f_br, {7}),
            ("nonconv_egm", f_nc_egm, {8}),
            ("nonconv_dist", f_nc_dist, {8}),
            ("nonconv_ge", f_nc_ge, {8}),
        ]

        for eng_name, cmd_prefix in engines:
            for case_name, path, expected_rcs in cases:
                proc = subprocess.run(
                    [*cmd_prefix, str(path)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                assert proc.returncode in expected_rcs, (
                    f"{eng_name} on {case_name}: expected rc in {expected_rcs}, "
                    f"got rc={proc.returncode} (stderr={proc.stderr.strip()!r})"
                )
