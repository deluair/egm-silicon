![EGM-SILICON Header](assets/header.jpg)

# `egm-silicon`

**Carroll (2006) Endogenous Grid Method, Young (2010) Non-Stochastic Wealth Distribution, and Aiyagari (1994) General Equilibrium in Raw ARM64 + 128-bit NEON Machine Code.**

`dist/egm_arm64` is a **16,630-byte**, zero-compiler, zero-assembler, zero-linker, zero-`libc`, zero-`libm` standalone macOS ARM64 Mach-O executable emitted directly from raw 32-bit AArch64 instruction words by [`silicon/build_egm.py`](silicon/build_egm.py). It communicates with the macOS XNU kernel exclusively via direct `svc #0x80` syscalls, executes **237 genuine 128-bit NEON FP64 SIMD opcodes** (including a branchless 2-wide `< 2 ULP` NEON `_pow_2d` kernel for arbitrary CRRA risk aversion $\gamma > 0$), and achieves **Parity Class A** (worst-case error `1.53e-12` abs / `1.96e-12` rel) against an independent Python NumPy/SciPy reference oracle while running **1.57×–1.63× faster than `clang -O3 -mcpu=native` C** and **7.4×–9.9× faster than NumPy/SciPy** on Apple M4.

---

## Published Calibration & Data Provenance

> **Explicit Provenance Notice:** All parameters in [`data/manifest.json`](data/manifest.json) are **published theoretical macroeconomic calibrations** from Aiyagari (1994, *QJE*), Carroll (2006, *Economics Letters*), Young (2010, *JEDC*), and Rouwenhorst (1995). This repository contains **zero mock empirical survey data** and makes **zero fabricated empirical claims**.

| Parameter | Value | Role / Published Source |
|---|---|---|
| Preferences | CRRA $u(c) = \frac{c^{1-\gamma}-1}{1-\gamma}$, baseline $\gamma = 2.0$ | Carroll (2006); sweep $\gamma \in \{1.0, 1.5, 2.0, 3.0, 5.0\}$ (Aiyagari 1994 Table II) |
| Discount factor $\beta$ | `0.96` | Complete-markets steady-state rate $r_{\text{CM}} = \frac{1}{\beta}-1 = 4.1667\%$ |
| Production $Y = K^\alpha L^{1-\alpha}$ | $\alpha = 0.36$, $\delta = 0.08$ | Standard Aiyagari (1994) Cobb-Douglas calibration |
| Borrowing limit $a_{\min}$ | `0.0` (baseline); sweep $\{0.0, -0.5, -1.0, -1.5, -2.0\}$ | Zero-borrowing baseline + credit-relaxation comparative statics |
| Asset grid | $n_a = 400$ points on $[a_{\min}, 120.0]$ | Carroll (2006) double-exponential grid concentrating density near $a_{\min}$ |
| Idiosyncratic earnings | $n_z = 7$ states, $\rho = 0.9$, $\sigma = 0.2$, $L = \sum \pi_j z_j = 1$ | Rouwenhorst (1995) exact AR(1) Markov chain (Aiyagari 1994 Table II) |
| Convergence tolerances | $\text{tol}_{\text{EGM}} = 10^{-11}$, $\text{tol}_{\text{dist}} = 10^{-12}$, $\text{tol}_{\text{GE}} = 10^{-12}$ | Sup-norm policy & distribution convergence; safeguarded Brent (1973) outer root |

---

## Results & Benchmark Visualization

![EGM-SILICON Equilibrium & Throughput Benchmark](assets/egm_benchmark.png)

### Benchmark Throughput (Apple M4, 10-core, 16 GB RAM, macOS ARM64)

All three engines read the exact same little-endian binary format (`EGMSIL01`), run the exact same Carroll EGM + Young lottery + Brent GE algorithm with identical tolerances and fast paths ($\gamma \in \{1, 2\}$ + general $\gamma$), and report both **monotonic compute-only time** (`cntvct_el0`/`cntfrq_el0` in ARM64 & C; `perf_counter_ns` in Python) and **end-to-end process wall-clock time** (median of 5 baseline runs, 3 sweep runs for ARM64/C, 1 full Python sweep run; full raw logs in [`data/benchmark_results.json`](data/benchmark_results.json)).

| Workload | Engine | Compute-Only (ms) | Wall-Clock (ms) | Throughput (eq/s) | Speedup vs C (Compute) | Speedup vs Python (Compute / Wall) |
|---|---|---:|---:|---:|---:|---:|
| **Baseline (1 economy)** | **Raw ARM64 NEON (`dist/egm_arm64`)** | **172.49** | **174.82** | **5.80** | **1.57×** | **9.88× / 10.82×** |
| Baseline (1 economy) | Matched `clang -O3 -mcpu=native` C | 270.67 | 272.81 | 3.69 | 1.00× | 6.30× / 6.93× |
| Baseline (1 economy) | Python NumPy/SciPy Oracle | 1,704.94 | 1,890.97 | 0.59 | 0.16× | 1.00× / 1.00× |
| **25-Economy Sweep** | **Raw ARM64 NEON (`dist/egm_arm64`)** | **6,345.1** | **6,349.2** | **3.94** | **1.63×** | **7.44× / 7.46×** |
| 25-Economy Sweep | Matched `clang -O3 -mcpu=native` C | 10,331.1 | 10,335.6 | 2.42 | 1.00× | 4.57× / 4.58× |
| 25-Economy Sweep | Python NumPy/SciPy Oracle | 47,178.2 | 47,377.1 | 0.53 | 0.22× | 1.00× / 1.00× |

### Numerical Parity Audit — **Parity Class A** (`< 1e-11`)

Every single grid point ($7 \times 400 = 2,800$ states each for $c(a,z)$, $a'(a,z)$, $D(a,z)$, and $\text{MPC}(a,z)$) and every equilibrium scalar across all 25 economies is cross-checked against both the independent Python NumPy/SciPy oracle and the matched `clang -O3` C baseline:

| Comparison | Scope | Max Abs Error | Max Rel Error | Parity Class |
|---|---|---:|---:|:---:|
| ARM64 vs C (Baseline arrays `c`, `ap`, `mpc`) | 2,800 grid points each | `0.000e+00` | `0.000e+00` | **A (exact)** |
| ARM64 vs C (Baseline array `D`) | 2,800 grid points | `1.388e-17` | `1.104e-15` | **A** |
| ARM64 vs C (Baseline 11 scalars) | `r*, w*, K*, A*, Y*, C*, Gini, Top10/1, Constr, MPC` | `1.332e-14` | `7.094e-15` | **A** |
| ARM64 vs Python (Baseline arrays `c, ap, D, mpc`) | 11,200 total grid values | `9.008e-14` | `1.963e-12` | **A** |
| ARM64 vs Python (Baseline 11 scalars) | 11 equilibrium statistics | `4.521e-13` | `8.633e-14` | **A** |
| ARM64 vs C (25-economy sweep) | 25 × 11 = 275 equilibrium scalars | `7.603e-13` | `2.128e-13` | **A** |
| ARM64 vs Python (25-economy sweep) | 25 × 11 = 275 equilibrium scalars | `1.531e-12` | `2.766e-13` | **A** |
| **Overall Worst-Case (ARM64 vs Python)** | **All arrays + all 25 economies** | **`1.531e-12`** | **`1.963e-12`** | **Class A** |

### Equilibrium & Comparative Statics (Selected Sweep Economies)

| Economy $(\gamma, a_{\min})$ | $r^*$ (%) | $w^*$ | $K^* = A^*$ | Wealth Gini | Top 10% Share | Top 1% Share | Constrained (%) | Mean MPC (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $(1.0,\; 0.0)$ | 4.0092% | 1.1868 | 5.5588 | 0.5116 | 31.80% | 4.94% | 4.84% | 10.24% |
| $(1.0,\; -2.0)$ | 4.0418% | 1.1850 | 5.5353 | 0.6581 | 37.21% | 5.84% | 3.30% | 8.33% |
| **$(2.0,\; 0.0)$ [Baseline]** | **3.8114%** | **1.1979** | **5.7049** | **0.4929** | **30.64%** | **4.70%** | **3.92%** | **9.16%** |
| $(2.0,\; -2.0)$ | 3.8770% | 1.1942 | 5.6558 | 0.6278 | 35.49% | 5.49% | 2.54% | 7.22% |
| $(5.0,\; 0.0)$ | 3.0496% | 1.2437 | 6.3314 | 0.4406 | 27.72% | 4.12% | 1.09% | 5.93% |
| $(5.0,\; -2.0)$ | 3.2064% | 1.2339 | 6.1935 | 0.5479 | 31.49% | 4.73% | 0.64% | 5.09% |

---

## Raw ARM64 + NEON Disassembly & Microarchitecture

Binary telemetry (`dist/egm_arm64`):
- **Total size:** `16,630` bytes (`7,264` B `__text` = `1,816` instructions, `898` B `__const` rodata, inline SHA-256 `LC_CODE_SIGNATURE`)
- **External symbols (`nm -u`):** `0` (empty; zero `libc`, zero `libm`, zero `printf`/`malloc`/`pow`)
- **Code signature (`codesign -vvv`):** `valid on disk`, `satisfies its Designated Requirement`
- **NEON SIMD opcodes:** `237` (`48 × fmla.2d`, `32 × fmul.2d`, `31 × dup.2d`, `25 × mov.16b`, `23 × fsub.2d`, `20 × fmaxnm.2d`, `16 × fabs.2d`, `8 × fadd.2d`, `7 × eor.16b`, `5 × fdiv.2d`, `3 × faddp.2d`, `2 × fmaxp.2d`, `2 × fmls.2d`, `2 × bsl.16b`, `fsqrt.2d`, `fcvtns.2d`, `scvtf.2d`, `fcmge.2d`, `shl.2d`, `ushr.2d`)

Exact `otool -tvj dist/egm_arm64` excerpt:

| Virtual Address | Machine Word | ARM64 / NEON Mnemonic | Kernel Role |
|---|---|---|---|
| `0x0000000100001238` | `d53be000` | `mrs x0, CNTFRQ_EL0` | Read Apple Silicon hardware timer frequency (Hz) |
| `0x00000001000016c4` | `6e631ca7` | `bsl.16b v7, v5, v3` | Branchless mantissa range reduction in NEON `_pow_2d` |
| `0x00000001000016d4` | `6e66fca5` | `fdiv.2d v5, v5, v6` | 2-wide FP64 $t = (m-1)/(m+1)$ in NEON `log_2d` |
| `0x00000001000016e4` | `4e66ccf0` | `fmla.2d v16, v7, v6` | 2-wide FP64 Horner polynomial FMA in NEON `log_2d` / `exp_2d` |
| `0x000000010000176c` | `4e70c400` | `fmaxnm.2d v0, v0, v16` | 2-wide FP64 NaN-safe clamp / sup-norm max reduction |
| `0x000000010000177c` | `4e61a843` | `fcvtns.2d v3, v2` | 2-wide FP64 $\to$ int64 nearest integer $k$ in NEON `exp_2d` |
| `0x000000010000182c` | `4f745463` | `shl.2d v3, v3, #0x34` | Direct IEEE-754 exponent scaling by $2^k$ in NEON `exp_2d` |
| `0x0000000100001b20` | `6ee1f800` | `fsqrt.2d v0, v0` | Hardware 2-wide FP64 inverse marginal utility $B^{-1/2}$ ($\gamma=2$) |
| `0x0000000100001c50` | `7e70f840` | `fmaxp.2d d0, v2` | Horizontal pairwise max for EGM / Young sup-norm convergence |
| `0x000000010000228c` | `7e70d860` | `faddp.2d d0, v3` | Horizontal pairwise sum for aggregate wealth $A(r)$ and $C^*$ |

Why `dist/egm_arm64` beats `clang -O3 -mcpu=native` by **1.57×–1.63×** on the identical algorithm:
1. **2-Row × 4-Vector Register-Blocked `D_new = P^T @ M` Fused with Sup-Norm:** Loads each 64-byte cache line of `M[j, i:i+8]` once across two output rows `(j', j'+1)`, dispatches 8 independent `fmla.2d` instructions per Markov state to saturate Apple M4's 4-wide FP pipelines, writes `D_new` once, and computes `|D_new - D|` in-register with zero extra pass.
2. **Store-Forwarding-Safe NEON Lottery Scatter:** Computes `(m_lo, m_hi)` pairs in 128-bit NEON (`fmul.2d`/`fsub.2d`) while scattering exact 8-byte scalar updates to `M[j, l]` and `M[j, l+1]`—eliminating the 16-byte partial-overlap LSU replay stalls that occur when consecutive grid points satisfy $l_{i+1} = l_i + 1$ (which alone saved **2.6×** vs naive 16-byte scatter).
3. **2-Wide Branchless NEON `_pow_2d`:** On general-$\gamma$ economies ($\gamma \in \{1.5, 3.0, 5.0\}$), computes two FP64 powers per call via Cody-Waite range-reduced `log_2d`/`exp_2d` with zero `libm` call overhead, whereas `clang -O3` calls scalar `libm pow()` one double at a time.

---

## Reproduction

```bash
# 1. Regenerate published calibration binaries & SHA-256 manifest
uv run --with numpy python3 scripts/generate_data.py

# 2. Emit raw ARM64+NEON Mach-O binary (zero clang/as/ld/libc)
PYTHONPATH=. python3 silicon/build_egm.py

# 3. Compile matched clang -O3 -mcpu=native C baseline
clang -O3 -mcpu=native baselines/c/egm_c.c -lm -o baselines/c/egm_c

# 4. Run single-economy GE & 25-economy parameter sweep
./dist/egm_arm64 data/egm_baseline.bin
./dist/egm_arm64 data/egm_sweep25.bin

# 5. Reproduce full parity benchmarks & assets/egm_benchmark.png
uv run --with numpy --with scipy --with matplotlib python3 scripts/benchmark_and_plot.py

# 6. Execute all 6 local verification gates
./scripts/verify.sh
```

---

## Scope, Limitations & Where We Lose

- **Platform Specificity:** `dist/egm_arm64` targets **macOS Apple Silicon (ARM64 + XNU `svc #0x80` Mach-O)** exclusively. It does not run on x86-64 or Linux without replacing the Mach-O container and Linux syscall numbers (`svc #0`).
- **Single-Core Execution vs. Multi-Core / GPU Sweeps:** `dist/egm_arm64` executes sequentially on one performance core. On a 25-economy or 10,000-economy grid search, a multi-threaded C/Rust/Julia sweep (`rayon`/OpenMP across all 10 M4 cores) or a batched Metal/CUDA GPU kernel will outperform single-core `dist/egm_arm64` by roughly the core/SM parallelism factor (~6×–8× on M4 CPU, >50× on GPU).
- **Power Iteration vs. Direct Sparse / Krylov Stationary Solvers:** All three engines here deliberately match Young (2010) power iteration (`D_{k+1} = Lambda^T D_k` from uniform initialization to `1e-12`, ~3,000 iterations per GE evaluation) for apples-to-apples verification. In production HANK/HA-macro toolkits (e.g., Sequence-Space Jacobian / `scipy.sparse.linalg.eigs` / Arnoldi / Anderson-accelerated EGM), warm-starting `(c, D)` across GE iterations or solving $(I - \Lambda^T) D = 0$ via sparse LU/BiCGSTAB cuts total distribution work by 5×–20× regardless of language.
- **Model Scope:** Covers one-asset incomplete-markets Aiyagari-Carroll economies with an exogenous discrete Markov earnings process (`n_a` even $\ge 4$, arbitrary $n_z$). Two-asset HANK models (liquid + illiquid assets with adjustment costs), continuous-time HJB upwind finite differences, and aggregate-uncertainty Krusell-Smith / sequence-space linearization are outside the current binary's scope.
- **Maintenance Ergonomics:** Hand-encoding 1,816 raw AArch64 instruction words in Python is an educational and microarchitectural proof-of-concept demonstrating what Apple Silicon delivers without a compiler toolchain; for rapidly changing structural macro models, a high-level compiled language (`C`, `Rust`, `Julia`, `JAX`) remains vastly more maintainable.

---

## References

1. Aiyagari, S. R. (1994). Uninsured Idiosyncratic Risk and Aggregate Saving. *Quarterly Journal of Economics*, 109(3), 659–684. https://doi.org/10.2307/2118417
2. Carroll, C. D. (2006). The method of endogenous gridpoints for solving dynamic stochastic optimization problems. *Economics Letters*, 91(3), 312–320. https://doi.org/10.1016/j.econlet.2005.09.013
3. Young, E. R. (2010). Solving the incomplete markets model with aggregate uncertainty using the Krusell-Smith algorithm and non-stochastic simulations. *Journal of Economic Dynamics and Control*, 34(1), 36–41. https://doi.org/10.1016/j.jedc.2008.11.010
4. Rouwenhorst, K. G. (1995). Asset pricing implications of equilibrium business cycle models. In T. F. Cooley (Ed.), *Frontiers of Business Cycle Research*, 294–330. Princeton University Press. https://doi.org/10.1515/9780691218052-014

## License

MIT — see [`LICENSE`](LICENSE).
