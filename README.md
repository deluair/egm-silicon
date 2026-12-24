![EGM-SILICON Header](assets/header.jpg)

# `egm-silicon`

**Carroll (2006) Endogenous Grid Method, Young (2010) Non-Stochastic Wealth Distribution, and Aiyagari (1994) General Equilibrium in Raw ARM64 + 128-bit NEON Machine Code.**

`dist/egm_arm64` is a **16,630-byte**, zero-compiler, zero-assembler, zero-linker standalone macOS ARM64 Mach-O executable emitted directly from raw 32-bit AArch64 instruction words by [`silicon/build_egm.py`](silicon/build_egm.py). It imports **zero external symbols** (`nm -u` empty; zero `libc`/`libm` function calls, communicating with the macOS XNU kernel via direct `svc #0x80` syscalls while carrying the minimal `/usr/lib/dyld` and `/usr/lib/libSystem.B.dylib` Mach-O load commands required by macOS ARM64), executes **244 128-bit NEON vector instructions** (including a branchless 2-wide `<= 19 ULP` / `< 3e-15` rel on policy range `[0.5, 25]` and `< 5e-15` rel on `[0.1, 200]` NEON `_pow_2d` kernel for general CRRA risk aversion $\gamma > 0$), enforces exact pointwise household budget reconciliation (`< 1e-13`), NaN-propagating convergence (`fmax.2d`), and full input/solver bounds guards, and achieves **Parity Class A** (`1.53e-12` max abs / `1.96e-12` max rel) against an independent Python NumPy/SciPy reference oracle.

On Apple M5 (interleaved benchmarks), `dist/egm_arm64` achieves **91%–94% of an optimization-matched 2×4 NEON-intrinsics C baseline** (`clang -O3 -mcpu=native baselines/c/egm_c_simd.c`), runs **1.53×–1.66× faster than Scalar-Loop C + `libm`** (`baselines/c/egm_c.c`), and runs **7.18×–9.15× faster than NumPy/SciPy**.

---

## Published Calibration, Attribution & Data Provenance

> **Explicit Provenance Notice:** All parameters in [`data/manifest.json`](data/manifest.json) are **published theoretical macroeconomic calibrations** anchored in Aiyagari (1994, *QJE*), Carroll (2006, *Economics Letters*), Young (2010, *JEDC*), and Rouwenhorst (1995), combined with explicitly labeled repository extensions. This repository contains **zero empirical survey microdata** and makes **zero fabricated empirical claims**.

| Parameter | Value | Attribution: Published Core vs. Repository Choice |
|---|---|---|
| Preferences | CRRA $u(c) = \frac{c^{1-\gamma}-1}{1-\gamma}$ ($\gamma \ne 1$), logarithmic limit $u(c) = \ln(c)$ ($\gamma = 1$) | Aiyagari (1994) Table II uses $\gamma \in \{1, 3, 5\}$; this repo adds $\gamma \in \{1.5, 2.0\}$ (baseline $\gamma = 2.0$) |
| Discount factor $\beta$ | `0.96` | Aiyagari (1994) Table II; complete-markets rate $r_{\text{CM}} = \frac{1}{\beta}-1 = 4.1667\%$ |
| Production $Y = K^\alpha L^{1-\alpha}$ | $\alpha = 0.36$, $\delta = 0.08$ | Aiyagari (1994) Table II Cobb-Douglas calibration |
| Borrowing limit $a_{\min}$ | `0.0` (baseline); sweep $\{0.0, -0.5, -1.0, -1.5, -2.0\}$ | $a_{\min} = 0$ is Aiyagari (1994) Table II; negative $a_{\min}$ credit-relaxation sweep is a repository extension |
| Asset grid | $n_a = 400$ points on $[a_{\min}, 120.0]$ | Repository choice: double-exponential grid concentrating density near $a_{\min}$ (inspired by Carroll 2006) |
| Idiosyncratic earnings | $n_z = 7$ states, $\rho = 0.9$, $\sigma = 0.2$, $L = \sum \pi_j z_j = 1$ | $(\rho, \sigma) = (0.9, 0.2)$ from Aiyagari (1994) Table II; discretized via Rouwenhorst (1995) exact AR(1) chain rather than Aiyagari's 7-state Tauchen chain |
| Convergence tolerances | $\text{tol}_{\text{EGM}} = 10^{-11}$, $\text{tol}_{\text{dist}} = 10^{-12}$, $\text{tol}_{\text{GE}} = 10^{-12}$ | Sup-norm policy & distribution convergence; safeguarded Brent (1973) outer root |

### Comparison with Aiyagari (1994) Table II ($\rho = 0.9$, $\sigma = 0.2$, $a_{\min} = 0$)

Because this repository uses the exact **Rouwenhorst (1995)** 7-state Markov chain (which matches the exact unconditional variance and autocorrelation of highly persistent AR(1) processes at $\rho = 0.9$) rather than Aiyagari's (1994) 7-state Tauchen-type discretization, our equilibrium interest rates $r^*$ are systematically slightly higher (less extreme low-earnings tail mass, hence slightly less precautionary saving):

| Risk Aversion $\gamma$ | Aiyagari (1994) Table II Published $r^*$ (7-state Tauchen) | This Repo $r^*$ (7-state Rouwenhorst, $n_a=400$) | Gap (Repo − Published) |
|---:|---:|---:|---:|
| `1.0` ($\ln c$) | `3.9305%` | `4.0092%` | `+0.08 pp` |
| `3.0` | `3.2903%` | `3.5799%` | `+0.29 pp` |
| `5.0` | `2.5260%` | `3.0496%` | `+0.52 pp` |

---

## Results & Benchmark Visualization

![EGM-SILICON Equilibrium & Throughput Benchmark](assets/egm_benchmark.png)

### Four-Engine Benchmark Throughput (Apple M5, 10-core, 24 GB RAM, macOS ARM64)

All four engines read the exact same little-endian binary format (`EGMSIL01`), run the exact same Carroll EGM + Young lottery + Brent GE algorithm with identical tolerances, fast paths ($\gamma \in \{1, 2\}$ + general $\gamma$), upper-boundary budget reconciliation, and NaN/convergence guards, and report both **monotonic compute-only time** (`cntvct_el0`/`cntfrq_el0` in ARM64 & C; `perf_counter_ns` in Python) and **end-to-end wall-clock time**. Native engines are executed in **interleaved rounds** to cancel thermal drift:
- **Baseline (1 economy):** median of **5 interleaved rounds** for ARM64 / NEON-C / Scalar-C (after 1 warmup) and **3 runs** for Python.
- **25-Economy Sweep:** median of **3 interleaved rounds** for ARM64 / NEON-C / Scalar-C and **1 full run** for Python.
- Full raw timings, compiler version (`Apple clang version 21.0.0 (clang-2100.5.3.3)`), binary SHA-256 (`687be3d0...`), and C/Python source SHA-256 hashes are recorded in [`data/benchmark_results.json`](data/benchmark_results.json).

| Workload | Engine | Compute-Only (ms) | Wall-Clock (ms) | Throughput (eq/s) | Speedup vs 2×4 NEON-C | Speedup vs Scalar C | Speedup vs Python (Compute / Wall) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Baseline (1 econ)** | **Raw ARM64 NEON (`dist/egm_arm64`)** | **159.89** | **162.17** | **6.25** | **0.94×** | **1.53×** | **9.15× / 10.03×** |
| Baseline (1 econ) | Matched 2×4 NEON-Intrinsics C (`egm_c_simd`) | 150.55 | 152.89 | 6.64 | 1.00× | 1.63× | 9.72× / 10.64× |
| Baseline (1 econ) | Scalar-Loop C + `libm` (`egm_c`) | 244.96 | 247.18 | 4.08 | 0.61× | 1.00× | 5.98× / 6.58× |
| Baseline (1 econ) | Python NumPy/SciPy Oracle (3 runs) | 1,463.75 | 1,627.10 | 0.68 | 0.10× | 0.17× | 1.00× / 1.00× |
| **25-Econ Sweep** | **Raw ARM64 NEON (`dist/egm_arm64`)** | **5,773.2** | **5,776.4** | **4.33** | **0.91×** | **1.66×** | **7.18× / 7.21×** |
| 25-Econ Sweep | Matched 2×4 NEON-Intrinsics C (`egm_c_simd`) | 5,224.8 | 5,228.4 | 4.78 | 1.00× | 1.84× | 7.94× / 7.97× |
| 25-Econ Sweep | Scalar-Loop C + `libm` (`egm_c`) | 9,599.3 | 9,603.0 | 2.60 | 0.54× | 1.00× | 4.32× / 4.34× |
| 25-Econ Sweep | Python NumPy/SciPy Oracle (1 run) | 41,479.8 | 41,648.8 | 0.60 | 0.13× | 0.23× | 1.00× / 1.00× |

**Honest Performance Attribution:** Comparing against **both** C baselines isolates the source of the speedup cleanly. Hand-emitted `dist/egm_arm64` beats plain Scalar-Loop C + `libm` by **1.53×–1.66×** due to four kernel optimizations: (1) 2-row × 4-vector register-blocked `P^T @ M` fused with NaN-propagating sup-norm, (2) 4-vector register-blocked Euler expectation, (3) branch-free 2-element NEON lottery scatter with 8-byte forwarding updates, and (4) 2-wide NEON `_pow_2d` avoiding scalar `libm pow()` calls. When `clang -O3 -mcpu=native` is given those **exact same** kernels via `<arm_neon.h>` (`baselines/c/egm_c_simd.c`), the compiler achieves **1.06×–1.10×** higher throughput than our raw machine-code emitter (thanks to instruction scheduling, unrolling, and inlining `_pow_2d`), while `dist/egm_arm64` reaches **91%–94% of matched NEON-C** in **16.6 KB** with zero compiler, assembler, linker, or `libc`/`libm` symbols.

### Numerical Parity Audit — **Parity Class A** (`< 1e-11`)

Scope of parity verification:
- **Baseline policy & distribution arrays** (`c`, `ap`, `D`, `mpc`; $4 \times 7 \times 400 = 11{,}200$ grid values): verified across **all 4 engines** in both `scripts/benchmark_and_plot.py` and `tests/test_parity.py`, along with pointwise household budget reconciliation (`max |(1+r)a + wz - c - a'| = 1.42e-14 < 1e-13`), policy monotonicity, interior Euler residuals, and Young stationary fixed-point residuals (`< 1e-11`).
- **25-economy parameter sweep** ($25 \times 12 = 300$ equilibrium scalars): verified across **all 4 engines** in `scripts/benchmark_and_plot.py` (`data/benchmark_results.json`); `tests/test_parity.py` checks all 25 economies across ARM64, NEON-C, and Scalar-C plus a 4-economy general-$\gamma$ subset ($\gamma \in \{1.0, 1.5, 3.0, 5.0\}$) against Python.

| Comparison | Scope | Max Abs Error | Max Rel Error | Parity Class |
|---|---|---:|---:|:---:|
| ARM64 vs 2×4 NEON-C (Baseline arrays `c, ap, D, mpc`) | 11,200 grid values | `0.000e+00` | `0.000e+00` | **A (exact)** |
| ARM64 vs 2×4 NEON-C (Baseline 12 scalars) | 12 equilibrium statistics | `5.551e-17` | `1.821e-16` | **A** |
| ARM64 vs 2×4 NEON-C (25-economy sweep) | 25 × 12 = 300 scalars | `2.220e-16` | `2.711e-16` | **A** |
| ARM64 vs Scalar-C (Baseline arrays `c, ap, D, mpc`) | 11,200 grid values | `1.388e-17` | `1.104e-15` | **A** |
| ARM64 vs Scalar-C (25-economy sweep) | 25 × 12 = 300 scalars | `7.603e-13` | `2.128e-13` | **A** |
| ARM64 vs Python (Baseline arrays `c, ap, D, mpc`) | 11,200 grid values | `9.008e-14` | `1.963e-12` | **A** |
| ARM64 vs Python (Baseline 12 scalars) | 12 equilibrium statistics | `4.521e-13` | `8.636e-14` | **A** |
| ARM64 vs Python (25-economy sweep) | 25 × 12 = 300 scalars | `1.531e-12` | `2.766e-13` | **A** |
| **Overall Worst-Case (ARM64 vs Python)** | **Baseline arrays + all 25 economies** | **`1.531e-12`** | **`1.963e-12`** | **Class A** |

### Equilibrium & Comparative Statics (Selected Sweep Economies)

Both borrowing-constraint measures are reported distinctly: **Binding $P(a' = a_{\min})$** (agents actively constrained on next-period savings, measured as $a' \le a_{\min} + 10^{-12}$) vs. **Node Mass $P(a = a_{\min})$** (current stationary mass at the lowest asset grid node, which also includes Young lottery mass split from choices slightly above $a_{\min}$).

| Economy $(\gamma, a_{\min})$ | $r^*$ (%) | $w^*$ | $K^* = A^*$ | Wealth Gini | Top 10% Share | Top 1% Share | Binding $P(a'=a_{\min})$ | Node $P(a=a_{\min})$ | Mean MPC (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $(1.0,\; 0.0)$ | 4.0092% | 1.1868 | 5.5588 | 0.5116 | 31.80% | 4.94% | 4.72% | 4.84% | 10.24% |
| $(1.0,\; -2.0)$ | 4.0418% | 1.1850 | 5.5353 | 0.6581 | 37.21% | 5.84% | 3.24% | 3.30% | 8.33% |
| **$(2.0,\; 0.0)$ [Baseline]** | **3.8114%** | **1.1979** | **5.7049** | **0.4929** | **30.64%** | **4.70%** | **3.85%** | **3.92%** | **9.16%** |
| $(2.0,\; -2.0)$ | 3.8770% | 1.1942 | 5.6558 | 0.6278 | 35.49% | 5.49% | 2.46% | 2.54% | 7.22% |
| $(3.0,\; 0.0)$ | 3.5799% | 1.2113 | 5.8842 | 0.4748 | 29.58% | 4.48% | 2.97% | 3.05% | 7.59% |
| $(5.0,\; 0.0)$ | 3.0496% | 1.2437 | 6.3314 | 0.4406 | 27.72% | 4.12% | 1.06% | 1.09% | 5.93% |
| $(5.0,\; -2.0)$ | 3.2064% | 1.2339 | 6.1935 | 0.5479 | 31.49% | 4.73% | 0.61% | 0.64% | 5.09% |

---

## Raw ARM64 + NEON Disassembly & Microarchitecture

Binary telemetry (`dist/egm_arm64`):
- **Total size:** `16,630` bytes (`8,656` B `__text` = `2,164` instructions, `940` B `__const` rodata, inline SHA-256 `LC_CODE_SIGNATURE`)
- **External symbols (`nm -u`):** `0` (empty stdout, exit code 0; zero `libc`/`libm` imports; Mach-O container declares `/usr/lib/dyld` and `/usr/lib/libSystem.B.dylib` load commands required by macOS ARM64)
- **Code signature (`codesign -vvv`):** `valid on disk`, `satisfies its Designated Requirement`
- **NEON vector instructions (exact breakdown, total = `244`):** `48 × fmla.2d`, `32 × dup.2d`, `32 × fmul.2d`, `25 × mov.16b`, `24 × fsub.2d`, `20 × fmax.2d`, `16 × fabs.2d`, `9 × fadd.2d`, `8 × eor.16b`, `5 × fdiv.2d`, `4 × faddp.2d`, `2 × and.16b`, `2 × bsl.16b`, `2 × fcmge.2d`, `2 × fmaxp.2d`, `2 × fmin.2d`, `2 × fmls.2d`, `2 × scvtf.2d`, `1 × add.2d`, `1 × fcvtns.2d`, `1 × fsqrt.2d`, `1 × orr.16b`, `1 × shl.2d`, `1 × sub.2d`, `1 × ushr.2d` (includes FP64 SIMD arithmetic plus vector moves/bitwise ops; **zero** NaN-swallowing `fmaxnm`/`fminnm`)
- **Numeric & Runtime Guards:**
  - Full input validation (`n_econ >= 1`, even `n_a >= 4`, `n_z >= 2`, overflow-checked exact file length and exact arena allocation including quadratic $n_z^2$ `PT` storage, positive finite tolerances/parameters, strictly increasing `a_grid`) -> exit code `2`
  - Anonymous `mmap` carry-flag check -> exit code `3`
  - NaN-propagating `fmax.2d`/`fmin.2d`/`fmaxp.2d` + IEEE-754 exponent finiteness check -> exit code `6`; `_print_f64_17` explicitly guards `nan`, `inf`, `-inf`, and `±0.0` before decimal normalization (prints 17 significant digits, accurate to ~1–3 ULP on round-trip)
  - Brent initial bracket opposite-sign validation -> exit code `7`
  - Final equilibrium convergence enforcement (`ge_conv && egm_conv && dist_conv`) -> exit code `8`

Exact `otool -tvj dist/egm_arm64` excerpt:

| Virtual Address | Machine Word | ARM64 / NEON Mnemonic | Kernel Role |
|---|---|---|---|
| `0x00000001000015b0` | `d53be000` | `mrs x0, CNTFRQ_EL0` | Read Apple Silicon hardware timer frequency (Hz) |
| `0x0000000100001a98` | `6e631ca7` | `bsl.16b v7, v5, v3` | Branchless mantissa range reduction in NEON `_pow_2d` |
| `0x0000000100001aa8` | `6e66fca5` | `fdiv.2d v5, v5, v6` | 2-wide FP64 $t = (m-1)/(m+1)$ in NEON `log_2d` |
| `0x0000000100001ab8` | `4e66ccf0` | `fmla.2d v16, v7, v6` | 2-wide FP64 Horner polynomial FMA in NEON `log_2d` / `exp_2d` |
| `0x0000000100001b40` | `4e70f400` | `fmax.2d v0, v0, v16` | NaN-propagating 2-wide FP64 clamp / sup-norm max reduction |
| `0x0000000100001b50` | `4e61a843` | `fcvtns.2d v3, v2` | 2-wide FP64 $\to$ int64 nearest integer $k$ in NEON `exp_2d` |
| `0x0000000100001c00` | `4f745463` | `shl.2d v3, v3, #0x34` | Direct IEEE-754 exponent scaling by $2^k$ in NEON `exp_2d` |
| `0x0000000100001ef4` | `6ee1f800` | `fsqrt.2d v0, v0` | Hardware 2-wide FP64 inverse marginal utility $B^{-1/2}$ ($\gamma=2$) |
| `0x0000000100002024` | `7e70f840` | `fmaxp.2d d0, v2` | NaN-propagating horizontal max for EGM / Young sup-norm |
| `0x00000001000026b0` | `7e70d860` | `faddp.2d d0, v3` | Horizontal pairwise sum for aggregate wealth $A(r)$ and $C^*$ |

---

## Reproduction

```bash
# 1. Regenerate published calibration binaries & SHA-256 manifest
uv run --with numpy python3 scripts/generate_data.py

# 2. Emit raw ARM64+NEON Mach-O binary (zero clang/as/ld/libc)
PYTHONPATH=. python3 silicon/build_egm.py

# 3. Compile both C baselines (matched 2x4 NEON-intrinsics C + scalar-loop C)
clang -O3 -mcpu=native -Wall -Wextra baselines/c/egm_c.c -lm -o baselines/c/egm_c
clang -O3 -mcpu=native -Wall -Wextra baselines/c/egm_c_simd.c -lm -o baselines/c/egm_c_simd

# 4. Run single-economy GE & 25-economy parameter sweep
./dist/egm_arm64 data/egm_baseline.bin
./dist/egm_arm64 data/egm_sweep25.bin

# 5. Reproduce full 4-engine interleaved benchmarks & assets/egm_benchmark.png
uv run --with numpy --with scipy --with matplotlib python3 scripts/benchmark_and_plot.py

# 6. Execute all 6 local verification gates
./scripts/verify.sh
```

---

## Scope, Limitations & Where We Lose

- **Platform Specificity:** `dist/egm_arm64` targets **macOS Apple Silicon (ARM64 + XNU `svc #0x80` Mach-O)** exclusively. It does not run on x86-64 or Linux without replacing the Mach-O container and Linux syscall ABI.
- **Compiler-Scheduled NEON C & Parallelism:** On a single core, `clang -O3 -mcpu=native` with the exact same 2×4 NEON intrinsics (`baselines/c/egm_c_simd.c`) is **1.06×–1.10× faster** than our hand-emitted machine code due to compiler instruction scheduling and inlining. For large multi-economy sweeps, multi-threaded CPU execution (OpenMP/`rayon`) or batched GPU execution will also outscale single-core execution proportionally to available hardware parallelism.
- **Power Iteration vs. Direct Sparse / Krylov Stationary Solvers:** All four engines deliberately run Young (2010) power iteration ($D_{k+1} = \Lambda^T D_k$ from uniform initialization to `1e-12`) for apples-to-apples verification. Production HA-macro toolkits that warm-start $(c, D)$ across GE evaluations or solve the stationary linear system $(I - \Lambda^T) D = 0$ subject to the mass normalization constraint $\sum D = 1$ via sparse direct/Krylov solvers reduce iteration counts substantially regardless of implementation language.
- **Numerical Truncation, Bracket Mixing & `_pow_2d` Domain:**
  - The finite upper asset bound $a_{\max} = 120.0$ clips savings at the top two baseline grid points (holding stationary mass $\sim 4 \times 10^{-18}$); Step E reconciles $c = (1+r)a + wz - a'$ so the household budget identity holds to `< 1e-13` everywhere while accepting the finite-domain truncation at $a_{\max}$.
  - At the initial Brent upper bracket endpoint $r_{\text{hi}} = 0.04165$ (only $1.67$ bps below $1/\beta - 1$), wealth mixing is asymptotically slow so Young power iteration reaches `max_dist = 10,000` (residual $\approx 5.5 \times 10^{-7}$, excess supply $+74.6 \gg 0$), surfaced explicitly via `inter_nonconv=1`. Every final equilibrium across all 25 economies converges well below `max_egm` and `max_dist` (enforced by exit code `8`).
  - `_pow_2d` clamps $p \ln(x)$ to $[-700, 700]$ and achieves `<= 19 ULP` (`< 3e-15` rel) on the Aiyagari policy domain $c \in [0.5, 25]$, $\gamma \in [1, 5]$ (`<= 30 ULP` / `< 5e-15` rel on wide $c \in [0.1, 200]$, verified directly in `tests/test_parity.py`), rather than correctly-rounded 0.5 ULP `libm pow()`.
- **Model Scope & Maintainability:** Covers one-asset incomplete-markets Aiyagari-Carroll economies with an exogenous discrete Markov earnings process (`n_a` even $\ge 4$, `n_z` $\ge 2$). Two-asset HANK models, continuous-time HJB upwind finite differences, and aggregate-uncertainty Krusell-Smith / sequence-space linearization are outside scope. Hand-emitting 2,164 raw AArch64 instruction words is a microarchitectural proof-of-concept; for evolving structural models, C/Rust/Julia/JAX remains far more maintainable.

---

## References

1. Aiyagari, S. R. (1994). Uninsured Idiosyncratic Risk and Aggregate Saving. *Quarterly Journal of Economics*, 109(3), 659–684. https://doi.org/10.2307/2118417
2. Carroll, C. D. (2006). The method of endogenous gridpoints for solving dynamic stochastic optimization problems. *Economics Letters*, 91(3), 312–320. https://doi.org/10.1016/j.econlet.2005.09.013
3. Young, E. R. (2010). Solving the incomplete markets model with aggregate uncertainty using the Krusell-Smith algorithm and non-stochastic simulations. *Journal of Economic Dynamics and Control*, 34(1), 36–41. https://doi.org/10.1016/j.jedc.2008.11.010
4. Rouwenhorst, K. G. (1995). Asset pricing implications of equilibrium business cycle models. In T. F. Cooley (Ed.), *Frontiers of Business Cycle Research*, 294–330. Princeton University Press. https://doi.org/10.1515/9780691218052-014

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (egm-silicon):** **No — Rust / C (LLVM) with explicit NEON intrinsics is strictly better here (`0.94×` vs matched NEON-C / LLVM).** Matched 2×4 NEON-C leads by 6% on 1-economy (9% on 25-economy sweep) due to Clang loop software pipelining; both crush scalar C (1.5–1.8×) and Python (9–10×). Because Rust (`rustc -C opt-level=3 -C target-cpu=native` + `std::arch::aarch64`) shares the same LLVM AArch64 backend as Clang `-O3 -mcpu=native`, Rust/C delivers faster execution, compile-time safety, `x86_64`/Linux portability, and easy multi-core scaling without raw assembly maintenance.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`Carroll EGM + Young Wealth + Aiyagari GE (baseline / 25-econ)`) | **`159.89 ms`** (`1.00×`) | `150.55 ms` (**`0.94×`**) | `244.96 ms` (`1.53×`) | 1,463.75 ms (`9.2×` vs Python NumPy/SciPy (10.0× wall)) |
| **Binary Footprint & Imports** | **`16,630 B`**, `367` NEON/Q ops, **`0` libc/libm imports** | `34,536 B` (`clang`/LLVM; same backend as `rustc`) | ~`34–51 KiB` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

## License

MIT — see [`LICENSE`](LICENSE).
