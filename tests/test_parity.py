"""Gate 3: Exact FP64 Parity Class A (< 1e-11) & Economic Invariant Tests."""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM64_BIN = ROOT / "dist" / "egm_arm64"
C_BIN = ROOT / "baselines" / "c" / "egm_c"
PY_ORACLE = ROOT / "baselines" / "python" / "egm_oracle.py"
BASE_INPUT = ROOT / "data" / "egm_baseline.bin"
SWEEP_INPUT = ROOT / "data" / "egm_sweep25.bin"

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
                rec[k] = int(v) if k.endswith("_iters") else float(v)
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


def test_baseline_parity_class_a_vs_python_and_c() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        p_arm = tdp / "arm.bin"
        p_c = tdp / "c.bin"
        p_py = tdp / "py.bin"

        e_arm, t_arm = _run_parse([str(ARM64_BIN), str(BASE_INPUT), str(p_arm)])
        e_c, t_c = _run_parse([str(C_BIN), str(BASE_INPUT), str(p_c)])
        e_py, t_py = _run_parse([sys.executable, str(PY_ORACLE), str(BASE_INPUT), str(p_py)])

        assert len(e_arm) == len(e_c) == len(e_py) == 1
        assert t_arm["compute_ms"] > 0.0 and t_c["compute_ms"] > 0.0 and t_py["compute_ms"] > 0.0

        # Scalar equilibrium parity (strict `and`, NEVER `or`!)
        for k in SCALAR_KEYS:
            abs_py = abs(e_arm[0][k] - e_py[0][k])
            rel_py = abs_py / max(abs(e_py[0][k]), 1e-30)
            assert abs_py < 1e-11 and rel_py < 1e-11, f"Scalar {k} vs Python: abs={abs_py:.3e}, rel={rel_py:.3e}"

            abs_c = abs(e_arm[0][k] - e_c[0][k])
            rel_c = abs_c / max(abs(e_c[0][k]), 1e-30)
            assert abs_c < 1e-11 and rel_c < 1e-11, f"Scalar {k} vs C: abs={abs_c:.3e}, rel={rel_c:.3e}"

        # Full 2,800-point grid parity for c(a,z), a'(a,z), D(a,z), MPC(a,z)
        pol_arm = _load_policy(p_arm)
        pol_c = _load_policy(p_c)
        pol_py = _load_policy(p_py)

        for field in ("c", "ap", "D", "mpc"):
            diff_py = np.abs(pol_arm[field] - pol_py[field])
            max_abs_py = float(np.max(diff_py))
            max_rel_py = float(np.max(diff_py / np.maximum(np.abs(pol_py[field]), 1e-12)))
            assert max_abs_py < 1e-11 and max_rel_py < 1e-11, (
                f"Array {field} vs Python: max_abs={max_abs_py:.3e}, max_rel={max_rel_py:.3e}"
            )

            diff_c = np.abs(pol_arm[field] - pol_c[field])
            max_abs_c = float(np.max(diff_c))
            max_rel_c = float(np.max(diff_c / np.maximum(np.abs(pol_c[field]), 1e-12)))
            assert max_abs_c < 1e-11 and max_rel_c < 1e-11, (
                f"Array {field} vs C: max_abs={max_abs_c:.3e}, max_rel={max_rel_c:.3e}"
            )

        # Economic invariants on baseline equilibrium
        r0 = e_arm[0]
        assert abs(r0["A_star"] - r0["K_star"]) < 1e-11
        assert abs(r0["C_star"] + 0.08 * r0["K_star"] - r0["Y_star"]) < 1e-9  # Walras's law (bounded by tol_dist * a_max)
        assert r0["r_star"] < (1.0 / 0.96 - 1.0)  # Precautionary savings depresses r* below 1/beta - 1
        assert abs(float(np.sum(pol_arm["D"])) - 1.0) < 1e-12
        assert float(np.min(pol_arm["D"])) >= 0.0
        # Binding borrowing constraint implies MPC == 1.0 at constrained node (z_0, a_0)
        assert abs(float(pol_arm["mpc"][0, 0]) - 1.0) < 1e-11


def test_sweep25_parity_and_comparative_statics() -> None:
    e_arm, _ = _run_parse([str(ARM64_BIN), str(SWEEP_INPUT)])
    e_c, _ = _run_parse([str(C_BIN), str(SWEEP_INPUT)])
    assert len(e_arm) == 25 and len(e_c) == 25

    for idx, (ra, rc) in enumerate(zip(e_arm, e_c)):
        for k in SCALAR_KEYS:
            abs_err = abs(ra[k] - rc[k])
            rel_err = abs_err / max(abs(rc[k]), 1e-30)
            assert abs_err < 1e-11 and rel_err < 1e-11, (
                f"Sweep econ {idx} {k}: abs={abs_err:.3e}, rel={rel_err:.3e}"
            )
        assert abs(ra["A_star"] - ra["K_star"]) < 1e-8 and abs(ra["A_star"] - ra["K_star"]) / ra["K_star"] < 1e-9

    # Comparative statics: higher risk aversion gamma -> stronger precautionary saving -> lower r*
    # Sweep layout: 5 gammas (1, 1.5, 2, 3, 5) x 5 a_mins (0, -0.5, -1, -1.5, -2)
    for amin_idx in range(5):
        r_by_gamma = [e_arm[g_idx * 5 + amin_idx]["r_star"] for g_idx in range(5)]
        assert all(r_by_gamma[i] > r_by_gamma[i + 1] for i in range(4)), (
            f"r* not strictly decreasing in gamma: {r_by_gamma}"
        )

    # Comparative statics: looser borrowing limit (more negative a_min) -> less precautionary saving -> higher r*
    for g_idx in range(5):
        r_by_amin = [e_arm[g_idx * 5 + a_idx]["r_star"] for a_idx in range(5)]
        assert all(r_by_amin[i] < r_by_amin[i + 1] for i in range(4)), (
            f"r* not strictly increasing in borrowing limit looseness: {r_by_amin}"
        )
