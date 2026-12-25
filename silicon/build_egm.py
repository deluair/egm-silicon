#!/usr/bin/env python3
"""Raw ARM64 + 128-bit NEON machine-code builder for `dist/egm_arm64`.

Solves:
  1. Carroll (2006) Endogenous Grid Method (EGM) with exact borrowing-constraint handling
  2. Young (2010) Non-Stochastic Lottery Stationary Wealth Distribution
  3. Aiyagari (1994) General Equilibrium via Safeguarded Brent Root-Finding
  4. Native Wealth Gini, Top 10%/1% Shares, Constrained Share & MPC Distribution
  5. Single-economy and 25+ multi-economy parameter sweeps in one native call

Zero clang, zero assembler, zero linker, zero libc/libm (direct XNU `svc #0x80`).
"""

from __future__ import annotations

import math
import pathlib
import struct

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    SYS_WRITE,
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_u64_subroutine,
    emit_write_file_subroutine,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
DIST_BIN = ROOT / "dist" / "egm_arm64"

# Callee-saved State pointer register (invariant across all subroutines)
S = 28

# State struct byte offsets (all 8-byte aligned, relative to x28)
ST_IN_PTR = 0
ST_OUT_PATH = 8
ST_N_ECON = 16
ST_N_A = 24
ST_N_Z = 32
ST_MAX_EGM = 40
ST_MAX_DIST = 48
ST_MAX_GE = 56
ST_ROW_BYTES = 64
ST_GRID_BYTES = 72
ST_TOL_EGM = 80
ST_TOL_DIST = 88
ST_TOL_GE = 96
ST_Z_PTR = 104
ST_PI_PTR = 112
ST_P_PTR = 120

ST_PT_PTR = 128
ST_C_PTR = 136
ST_CNEW_PTR = 144
ST_UP_PTR = 152
ST_CENDO_PTR = 160
ST_AENDO_PTR = 168
ST_AP_PTR = 176
ST_D_PTR = 184
ST_DNEW_PTR = 192
ST_M_PTR = 200
ST_LIDX_PTR = 208
ST_LWHI_PTR = 216
ST_MARG_PTR = 224
ST_MPC_PTR = 232
ST_RES_PTR = 240
ST_INV_NA = 248

# Current economy parameters & running state
ST_BETA = 256
ST_GAMMA = 264
ST_ALPHA = 272
ST_DELTA = 280
ST_AMIN = 288
ST_AMAX = 296
ST_RLO = 304
ST_RHI = 312
ST_LAGG = 320
ST_AGRID_PTR = 328
ST_GMODE = 336
ST_NEGG = 344
ST_NEGINVG = 352
ST_INV1MA = 360
ST_CUR_R = 368
ST_CUR_W = 376
ST_CUR_K = 384
ST_CUR_A = 392
ST_CUR_EX = 400
ST_GE_EVALS = 408
ST_EGM_ITERS = 416
ST_DIST_ITERS = 424
ST_ECON_IDX = 432
ST_TSTART = 440
ST_TEND = 448
ST_CNTFRQ = 456

# Summary stats (economy result record = 20 * 8 = 160 bytes)
RES_STRIDE = 160

# Economy 0 policy snapshot pointers (for optional file dump after compute timing)
ST_SNAP_C = 464
ST_SNAP_AP = 472
ST_SNAP_D = 480
ST_SNAP_MPC = 488

# Convergence status flags & non-converged intermediate eval counter
ST_EGM_CONV = 496
ST_DIST_CONV = 504
ST_GE_CONV = 512
ST_NONCONV_EVALS = 520

MAGIC = 0x31304C49534D4745  # "EGMSIL01"


def _add_rodata_constants(asm: Arm64Asm) -> None:
    """Register all FP64 and 128-bit NEON constants in immutable __const section."""
    # Scalar constants
    asm.add_f64_const("k_zero", 0.0)
    asm.add_f64_const("k_one", 1.0)
    asm.add_f64_const("k_two", 2.0)
    asm.add_f64_const("k_three", 3.0)
    asm.add_f64_const("k_half", 0.5)
    asm.add_f64_const("k_005", 0.05)
    asm.add_f64_const("k_p90", 0.90)
    asm.add_f64_const("k_p99", 0.99)
    asm.add_f64_const("k_eps2", 2.0 * 2.220446049250313e-16)
    asm.add_f64_const("k_constr_eps", 1e-12)
    asm.add_f64_const("k_10", 10.0)
    asm.add_f64_const("k_1e8", 1e8)
    asm.add_f64_const("k_1e_8", 1e-8)
    asm.add_f64_const("k_1e16", 1e16)
    asm.add_f64_const("k_1e3", 1e3)
    asm.add_f64_const("k_1e9", 1e9)

    # NEON 2D constants (16-byte aligned)
    asm.add_f64x2_const("v_one", 1.0)
    asm.add_f64x2_const("v_half", 0.5)
    asm.add_f64x2_const("v_005", 0.05)
    asm.add_f64x2_const("v_sqrt2", math.sqrt(2.0))
    asm.add_f64x2_const("v_clamp_lo", -700.0)
    asm.add_f64x2_const("v_clamp_hi", 700.0)

    # Cody-Waite split of ln(2): ln2_hi has top 33 exact bits
    ln2_hi = float.fromhex("0x1.62e42fee00000p-1")
    ln2_lo = math.log(2.0) - ln2_hi
    asm.add_f64x2_const("v_ln2_hi", ln2_hi)
    asm.add_f64x2_const("v_ln2_lo", ln2_lo)
    asm.add_f64x2_const("v_inv_ln2", 1.0 / math.log(2.0))

    # Bitmasks for IEEE-754 exponent/mantissa extraction in NEON 2D
    asm.add_rodata("v_u64_1023", struct.pack("<QQ", 1023, 1023), align=16)
    asm.add_rodata(
        "v_u64_mant_mask",
        struct.pack("<QQ", 0x000FFFFFFFFFFFFF, 0x000FFFFFFFFFFFFF),
        align=16,
    )
    asm.add_rodata(
        "v_u64_one_bits",
        struct.pack("<QQ", 0x3FF0000000000000, 0x3FF0000000000000),
        align=16,
    )

    # Log odd-term coefficients 1/(2k+1), k = 1..9
    for k in range(1, 10):
        asm.add_f64x2_const(f"v_log_c{k}", 1.0 / (2 * k + 1))

    # Exp Taylor coefficients 1/n!, n = 2..13
    for n in range(2, 14):
        asm.add_f64x2_const(f"v_exp_c{n}", 1.0 / math.factorial(n))

    # Contiguous 16B-aligned polynomial coefficient table for batch `_pow_2d_array`:
    # [0..127]: log_c8..log_c1 (8x 16B); [128..287]: exp_c12..exp_c3 (10x 16B)
    poly_tbl = bytearray()
    for k in range(8, 0, -1):
        c = 1.0 / (2 * k + 1)
        poly_tbl.extend(struct.pack("<dd", c, c))
    for n in range(12, 2, -1):
        c = 1.0 / math.factorial(n)
        poly_tbl.extend(struct.pack("<dd", c, c))
    asm.add_rodata("_pow_poly_tbl", bytes(poly_tbl), align=16)


def emit_assert_finite_d0_subroutine(asm: Arm64Asm) -> None:
    """Exit with code 6 if d0 is NaN or +/-Inf. Leaf routine; clobbers x16 only."""
    asm.label("_assert_finite_d0")
    asm.fmov_x_d(16, 0)
    asm.ubfx(16, 16, 52, 11)  # 11-bit IEEE-754 exponent [62:52]
    asm.cmp_imm(16, 0x7FF)
    asm.b_cond("ne", "_af_d0_ok")
    emit_exit(asm, 6)
    asm.label("_af_d0_ok")
    asm.ret()


def emit_pow_2d_subroutine(asm: Arm64Asm) -> None:
    """128-bit NEON 2D FP64 pow: v0.2d = v0.2d ** v1.2d (for finite x > 0).

    Accurate to <= 19 ULP (< 3e-15 rel) across Aiyagari policy range c in [0.5, 25], gamma in [1, 5]
    and <= 30 ULP (< 5e-15 rel) on wide range c in [0.1, 200]
    via branchless Cody-Waite range-reduced log_2d + exp_2d (exponent clamped to [-700, 700]).
    Preserves v1.2d, v8..v15, and ALL GP registers x0..x28. Clobbers v0, v2..v7, v16..v20.
    """
    asm.label("_pow_2d")
    # ---- Stage 1: v0 = log_2d(v0) ----
    # Extract biased exponent e = (bits >> 52) - 1023 -> float64x2 in v2
    asm.ushr_2d(2, 0, 52)
    asm.ldr_q_lit(16, "v_u64_1023")
    asm.sub_2d(2, 2, 16)
    asm.scvtf_2d(2, 2)  # v2 = e (float64x2)

    # Extract mantissa m in [1, 2) into v3
    asm.ldr_q_lit(16, "v_u64_mant_mask")
    asm.ldr_q_lit(17, "v_u64_one_bits")
    asm.and_v16b(3, 0, 16)
    asm.orr_v16b(3, 3, 17)  # v3 = m in [1, 2)

    # Branchless reduction to [sqrt(2)/2, sqrt(2)]:
    # if m >= sqrt(2): m *= 0.5, e += 1.0
    asm.ldr_q_lit(16, "v_sqrt2")
    asm.ldr_q_lit(17, "v_half")
    asm.ldr_q_lit(18, "v_one")
    asm.fcmge_2d(4, 3, 16)  # v4 = mask (m >= sqrt(2))
    asm.fmul_2d(5, 3, 17)  # v5 = m * 0.5
    asm.fadd_2d(6, 2, 18)  # v6 = e + 1.0
    asm.orr_v16b(7, 4, 4)
    asm.bsl_16b(7, 5, 3)  # v7 = reduced m
    asm.bsl_16b(4, 6, 2)  # v4 = adjusted e

    # t = (m - 1) / (m + 1), s = t * t
    asm.fsub_2d(5, 7, 18)
    asm.fadd_2d(6, 7, 18)
    asm.fdiv_2d(5, 5, 6)  # v5 = t
    asm.fmul_2d(6, 5, 5)  # v6 = s = t^2

    # Horner polynomial: acc = 1 + s*(1/3 + s*(1/5 + ... + s*(1/19)))
    asm.ldr_q_lit(7, "v_log_c9")
    for k in range(8, 0, -1):
        asm.ldr_q_lit(16, f"v_log_c{k}")
        asm.fmla_2d(16, 7, 6)
        asm.orr_v16b(7, 16, 16)
    asm.orr_v16b(16, 18, 18)  # v16 = 1.0
    asm.fmla_2d(16, 7, 6)  # v16 = 1 + s * (...)

    # ln(m) = 2 * t * v16
    asm.fadd_2d(5, 5, 5)
    asm.fmul_2d(5, 5, 16)

    # ln(x) = e * ln2_hi + (ln(m) + e * ln2_lo)
    asm.ldr_q_lit(16, "v_ln2_lo")
    asm.ldr_q_lit(17, "v_ln2_hi")
    asm.fmla_2d(5, 4, 16)
    asm.fmla_2d(5, 4, 17)

    # ---- Stage 2: y = p * ln(x), clamped to [-700, 700] (NaN-propagating) ----
    asm.fmul_2d(0, 5, 1)
    asm.ldr_q_lit(16, "v_clamp_lo")
    asm.ldr_q_lit(17, "v_clamp_hi")
    asm.fmax_2d(0, 0, 16)
    asm.fmin_2d(0, 0, 17)

    # ---- Stage 3: v0 = exp_2d(v0) ----
    asm.ldr_q_lit(16, "v_inv_ln2")
    asm.fmul_2d(2, 0, 16)
    asm.fcvtns_2d(3, 2)  # v3 = int64 k
    asm.scvtf_2d(4, 3)  # v4 = float64 k

    # r = y - k * ln2_hi - k * ln2_lo
    asm.ldr_q_lit(16, "v_ln2_hi")
    asm.ldr_q_lit(17, "v_ln2_lo")
    asm.fmls_2d(0, 4, 16)
    asm.fmls_2d(0, 4, 17)  # v0 = r in [-0.3466, +0.3466]

    # Horner polynomial for exp(r) = 1 + r*(1 + r*(1/2! + ... + r*(1/13!)))
    asm.ldr_q_lit(7, "v_exp_c13")
    for n in range(12, 1, -1):
        asm.ldr_q_lit(16, f"v_exp_c{n}")
        asm.fmla_2d(16, 7, 0)
        asm.orr_v16b(7, 16, 16)
    # n = 1: 1.0 + r * v7
    asm.orr_v16b(16, 18, 18)  # 1.0
    asm.fmla_2d(16, 7, 0)
    # n = 0: 1.0 + r * v16
    asm.orr_v16b(7, 18, 18)
    asm.fmla_2d(7, 16, 0)  # v7 = exp(r)

    # Scale by 2^k via direct IEEE-754 exponent addition
    asm.shl_2d(3, 3, 52)
    asm.add_2d(0, 7, 3)
    asm.ret()


def emit_pow_2d_array_subroutine(asm: Arm64Asm) -> None:
    """Hoisted batch 128-bit NEON 2D FP64 pow: dst[i:i+2] = src[i:i+2] ** p for vec_count vectors.

    Input: x0 = src_ptr, x1 = dst_ptr (may alias src_ptr), x2 = vec_count (>= 1), v1.2d = (p, p).
    Exact same IEEE-754 operation order as `_pow_2d` (bit-for-bit identical), but eliminates
    per-vector bl/ret overhead, hoists 13 invariant constants into V-registers once per array,
    and streams polynomial coefficients via paired 256-bit `ldp q` with zero redundant `mov.16b`.
    Preserves x19..x28, d8..d15, FP, LR.
    """
    asm.label("_pow_2d_array")
    asm.sub_imm(SP, SP, 64)
    asm.stp_d(8, 9, SP, 0)
    asm.stp_d(10, 11, SP, 16)
    asm.stp_d(12, 13, SP, 32)
    asm.stp_d(14, 15, SP, 48)

    # Hoist all loop-invariant constants once outside the vector loop
    asm.ldr_q_lit(8, "v_u64_1023")
    asm.ldr_q_lit(9, "v_u64_mant_mask")
    asm.ldr_q_lit(10, "v_one")  # also exact bit pattern v_u64_one_bits (0x3FF0000000000000)
    asm.ldr_q_lit(11, "v_sqrt2")
    asm.ldr_q_lit(12, "v_half")  # also exact v_exp_c2 (1/2!)
    asm.ldr_q_lit(13, "v_ln2_lo")
    asm.ldr_q_lit(14, "v_ln2_hi")
    asm.ldr_q_lit(15, "v_clamp_lo")
    asm.ldr_q_lit(16, "v_clamp_hi")
    asm.ldr_q_lit(17, "v_inv_ln2")
    asm.ldr_q_lit(18, "v_log_c9")
    asm.ldr_q_lit(19, "v_exp_c13")
    asm.adr(9, "_pow_poly_tbl")

    asm.label("_pow_arr_loop")
    asm.ldr_q_post(0, 0, 16)

    # Stage 1: log_2d(v0)
    asm.ushr_2d(2, 0, 52)
    asm.sub_2d(2, 2, 8)
    asm.scvtf_2d(2, 2)  # v2 = e

    asm.and_v16b(3, 0, 9)
    asm.orr_v16b(3, 3, 10)  # v3 = m in [1, 2)

    asm.fcmge_2d(4, 3, 11)  # mask = (m >= sqrt(2))
    asm.fmul_2d(5, 3, 12)  # m * 0.5
    asm.fadd_2d(6, 2, 10)  # e + 1.0
    asm.orr_v16b(7, 4, 4)
    asm.bsl_16b(7, 5, 3)  # reduced m
    asm.bsl_16b(4, 6, 2)  # adjusted e

    asm.fsub_2d(5, 7, 10)
    asm.fadd_2d(6, 7, 10)
    asm.fdiv_2d(5, 5, 6)  # t = (m - 1) / (m + 1)
    asm.fmul_2d(6, 5, 5)  # s = t^2

    # Log Horner: 1 + s*(c1 + s*(c2 + ... + s*(c8 + s*c9))) — zero redundant mov.16b!
    asm.ldp_q(20, 21, 9, 0)  # c8, c7
    asm.fmla_2d(20, 18, 6)
    asm.ldp_q(22, 23, 9, 32)  # c6, c5
    asm.fmla_2d(21, 20, 6)
    asm.fmla_2d(22, 21, 6)
    asm.ldp_q(24, 25, 9, 64)  # c4, c3
    asm.fmla_2d(23, 22, 6)
    asm.fmla_2d(24, 23, 6)
    asm.ldp_q(26, 27, 9, 96)  # c2, c1
    asm.fmla_2d(25, 24, 6)
    asm.fmla_2d(26, 25, 6)
    asm.fmla_2d(27, 26, 6)
    asm.orr_v16b(20, 10, 10)  # 1.0
    asm.fmla_2d(20, 27, 6)

    asm.fadd_2d(5, 5, 5)
    asm.fmul_2d(5, 5, 20)
    asm.fmla_2d(5, 4, 13)  # + e * ln2_lo
    asm.fmla_2d(5, 4, 14)  # + e * ln2_hi

    # Stage 2: y = clamp(p * ln(x), -700, 700)
    asm.fmul_2d(0, 5, 1)
    asm.fmax_2d(0, 0, 15)
    asm.fmin_2d(0, 0, 16)

    # Stage 3: exp_2d(v0)
    asm.fmul_2d(2, 0, 17)
    asm.fcvtns_2d(3, 2)  # k_int
    asm.scvtf_2d(4, 3)  # k_f64
    asm.fmls_2d(0, 4, 14)  # - k * ln2_hi
    asm.fmls_2d(0, 4, 13)  # - k * ln2_lo -> r

    # Exp Horner: 1 + r*(1 + r*(1/2! + ... + r*(1/12! + r/13!))) — zero redundant mov.16b!
    asm.ldp_q(20, 21, 9, 128)  # c12, c11
    asm.fmla_2d(20, 19, 0)
    asm.ldp_q(22, 23, 9, 160)  # c10, c9
    asm.fmla_2d(21, 20, 0)
    asm.fmla_2d(22, 21, 0)
    asm.ldp_q(24, 25, 9, 192)  # c8, c7
    asm.fmla_2d(23, 22, 0)
    asm.fmla_2d(24, 23, 0)
    asm.ldp_q(26, 27, 9, 224)  # c6, c5
    asm.fmla_2d(25, 24, 0)
    asm.fmla_2d(26, 25, 0)
    asm.ldp_q(20, 21, 9, 256)  # c4, c3 (preserves d29 = wz in _solve_egm!)
    asm.fmla_2d(27, 26, 0)
    asm.fmla_2d(20, 27, 0)
    asm.fmla_2d(21, 20, 0)
    asm.orr_v16b(22, 12, 12)  # c2 = 0.5
    asm.fmla_2d(22, 21, 0)
    asm.orr_v16b(23, 10, 10)  # 1.0
    asm.fmla_2d(23, 22, 0)
    asm.orr_v16b(7, 10, 10)  # 1.0
    asm.fmla_2d(7, 23, 0)

    asm.shl_2d(3, 3, 52)
    asm.add_2d(0, 7, 3)
    asm.str_q_post(0, 1, 16)

    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_pow_arr_loop")

    asm.ldp_d(8, 9, SP, 0)
    asm.ldp_d(10, 11, SP, 16)
    asm.ldp_d(12, 13, SP, 32)
    asm.ldp_d(14, 15, SP, 48)
    asm.add_imm(SP, SP, 64)
    asm.ret()


def emit_pow_f64_subroutine(asm: Arm64Asm) -> None:
    """Scalar FP64 pow: d0 = d0 ** d1 (for d0 > 0) via _pow_2d."""
    asm.label("_pow_f64")
    asm.stp_pre(FP, LR, SP, -16)
    asm.dup_2d_elem0(0, 0)
    asm.dup_2d_elem0(1, 1)
    asm.bl("_pow_2d")
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_print_f64_17_subroutine(asm: Arm64Asm) -> None:
    """Print scalar D0 in 17-significant-digit scientific format `[-]d.dddddddddddddddd e±dd`.

    Explicitly guards NaN, +Inf, and -Inf before decimal normalization so it ALWAYS terminates.
    Zero libc, zero snprintf. Direct XNU SYS_write.
    Preserves x19..x28, FP, LR. Clobbers x0..x16, d0..d5.
    """
    asm.add_rodata("_pf17_zero_str", b"0.0000000000000000e+00", align=4)
    asm.add_rodata("_pf17_nan_str", b"nan", align=4)
    asm.add_rodata("_pf17_inf_str", b"inf", align=4)
    asm.add_rodata("_pf17_ninf_str", b"-inf", align=4)

    asm.label("_print_f64_17")
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)

    # Guard NaN / +/-Inf / exact +/-0.0 directly on IEEE-754 bits before any fp scaling loop
    asm.fmov_x_d(9, 0)
    asm.ubfx(10, 9, 0, 63)  # abs_bits = bits & 0x7FFFFFFFFFFFFFFF
    asm.movz(11, 0x7FF0, shift=48)  # 0x7FF0_0000_0000_0000
    asm.cmp(10, 11)
    asm.b_cond("lo", "_pf17_finite")
    asm.b_cond("hi", "_pf17_is_nan")
    # abs_bits == 0x7FF0_0000_0000_0000 -> +/-Inf
    asm.tbnz(9, 63, "_pf17_is_ninf")
    asm.movz(0, 1)
    asm.adr(1, "_pf17_inf_str")
    asm.movz(2, 3)
    asm.b("_pf17_emit_special")

    asm.label("_pf17_is_ninf")
    asm.movz(0, 1)
    asm.adr(1, "_pf17_ninf_str")
    asm.movz(2, 4)
    asm.b("_pf17_emit_special")

    asm.label("_pf17_is_nan")
    asm.movz(0, 1)
    asm.adr(1, "_pf17_nan_str")
    asm.movz(2, 3)

    asm.label("_pf17_emit_special")
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_pf17_finite")
    # Exact zero check (+/-0.0)
    asm.cbnz(10, "_pf17_nonzero")
    asm.movz(0, 1)
    asm.adr(1, "_pf17_zero_str")
    asm.movz(2, 22)
    asm.b("_pf17_emit_special")

    asm.label("_pf17_nonzero")
    # Track sign in x9 (0 or 1), take |d0|
    asm.movz(9, 0)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_pf17_pos")
    asm.movz(9, 1)
    asm.fneg_d(0, 0)
    asm.label("_pf17_pos")

    # Normalize d0 into [1.0, 10.0), tracking decimal exponent in signed x10
    asm.movz(10, 0)
    asm.ldr_d_lit(1, "k_1e8")
    asm.ldr_d_lit(2, "k_1e_8")
    asm.ldr_d_lit(3, "k_10")
    asm.ldr_d_lit(4, "k_one")

    # Coarse down: while d0 >= 1e8 -> d0 /= 1e8, x10 += 8
    asm.label("_pf17_hi8")
    asm.fcmp_d(0, 1)
    asm.b_cond("lt", "_pf17_lo8")
    asm.fdiv_d(0, 0, 1)
    asm.add_imm(10, 10, 8)
    asm.b("_pf17_hi8")

    # Coarse up: while d0 < 1e-8 -> d0 *= 1e8, x10 -= 8
    asm.label("_pf17_lo8")
    asm.fcmp_d(0, 2)
    asm.b_cond("ge", "_pf17_hi1")
    asm.fmul_d(0, 0, 1)
    asm.sub_imm(10, 10, 8)
    asm.b("_pf17_lo8")

    # Fine down: while d0 >= 10.0 -> d0 /= 10.0, x10 += 1
    asm.label("_pf17_hi1")
    asm.fcmp_d(0, 3)
    asm.b_cond("lt", "_pf17_lo1")
    asm.fdiv_d(0, 0, 3)
    asm.add_imm(10, 10, 1)
    asm.b("_pf17_hi1")

    # Fine up: while d0 < 1.0 -> d0 *= 10.0, x10 -= 1
    asm.label("_pf17_lo1")
    asm.fcmp_d(0, 4)
    asm.b_cond("ge", "_pf17_norm_done")
    asm.fmul_d(0, 0, 3)
    asm.sub_imm(10, 10, 1)
    asm.b("_pf17_lo1")

    asm.label("_pf17_norm_done")
    # M = floor(d0 * 1e16 + 0.5) in x11
    asm.ldr_d_lit(1, "k_1e16")
    asm.ldr_d_lit(2, "k_half")
    asm.fmadd_d(0, 0, 1, 2)
    asm.fcvtzs_x_d(11, 0)

    # Check carry M >= 10^17
    asm.mov_imm64(12, 100_000_000_000_000_000)
    asm.cmp(11, 12)
    asm.b_cond("lo", "_pf17_no_carry")
    asm.movz(13, 10)
    asm.udiv(11, 11, 13)
    asm.add_imm(10, 10, 1)
    asm.label("_pf17_no_carry")

    # Build string forward into SP[0..31], cursor x14 = SP
    asm.add_imm(14, SP, 0)
    asm.cbz(9, "_pf17_no_sign")
    asm.movz(7, 45)  # '-'
    asm.strb_post(7, 14, 1)
    asm.label("_pf17_no_sign")

    # Reserve 18 bytes for "d.dddddddddddddddd": fill backwards from x14 + 18
    asm.add_imm(15, 14, 18)  # x15 = end of mantissa
    asm.mov(8, 15)  # write cursor backwards
    asm.movz(13, 10)  # divisor 10
    asm.movz(5, 16)  # 16 fractional digits
    asm.label("_pf17_frac")
    asm.udiv(6, 11, 13)
    asm.msub(7, 6, 13, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(8, 8, 1)
    asm.strb(7, 8, 0)
    asm.mov(11, 6)
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", "_pf17_frac")

    # Decimal point '.'
    asm.movz(7, 46)
    asm.sub_imm(8, 8, 1)
    asm.strb(7, 8, 0)

    # Leading integer digit (x11 is 1..9)
    asm.add_imm(7, 11, 48)
    asm.sub_imm(8, 8, 1)
    asm.strb(7, 8, 0)

    # Advance forward cursor x14 = x15
    asm.mov(14, 15)
    # Emit 'e'
    asm.movz(7, 101)
    asm.strb_post(7, 14, 1)

    # Exponent sign '+' or '-'
    asm.cmp_imm(10, 0)
    asm.b_cond("ge", "_pf17_exp_pos")
    asm.movz(7, 45)  # '-'
    asm.strb_post(7, 14, 1)
    asm.neg(10, 10)
    asm.b("_pf17_exp_digits")
    asm.label("_pf17_exp_pos")
    asm.movz(7, 43)  # '+'
    asm.strb_post(7, 14, 1)

    asm.label("_pf17_exp_digits")
    # If |exp| >= 100, emit hundreds digit
    asm.cmp_imm(10, 100)
    asm.b_cond("lt", "_pf17_exp2")
    asm.movz(12, 100)
    asm.udiv(6, 10, 12)
    asm.msub(10, 6, 12, 10)
    asm.add_imm(7, 6, 48)
    asm.strb_post(7, 14, 1)

    asm.label("_pf17_exp2")
    asm.udiv(6, 10, 13)  # tens
    asm.msub(7, 6, 13, 10)  # ones
    asm.add_imm(6, 6, 48)
    asm.add_imm(7, 7, 48)
    asm.strb_post(6, 14, 1)
    asm.strb_post(7, 14, 1)

    # SYS_write(1, SP, x14 - SP)
    asm.add_imm(1, SP, 0)
    asm.sub(2, 14, 1)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_solve_egm_subroutine(asm: Arm64Asm) -> None:
    """Carroll (2006) Endogenous Grid Method in 128-bit NEON 2D FP64.

    Reads ST_CUR_R, ST_CUR_W, ST_BETA, ST_GMODE, ST_NEGG, ST_NEGINVG, ST_AMIN, ST_AMAX,
    ST_AGRID_PTR, ST_Z_PTR, ST_P_PTR, ST_N_A, ST_N_Z, ST_TOL_EGM, ST_MAX_EGM.
    Writes converged consumption policy to *ST_C_PTR and savings policy to *ST_AP_PTR.
    Returns iteration count in x0.
    """
    asm.label("_solve_egm")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.sub_imm(SP, SP, 64)
    asm.stp_d(8, 9, SP, 0)
    asm.stp_d(10, 11, SP, 16)
    asm.stp_d(12, 13, SP, 32)
    asm.stp_d(14, 15, SP, 48)

    # Load key loop invariants
    asm.ldr(19, S, ST_N_A)  # x19 = n_a (even)
    asm.ldr(20, S, ST_N_Z)  # x20 = n_z
    asm.ldr(21, S, ST_ROW_BYTES)  # x21 = row_bytes
    asm.ldr(22, S, ST_AGRID_PTR)  # x22 = a_grid

    asm.ldr_d(8, S, ST_CUR_R)  # d8 = r
    asm.ldr_d(9, S, ST_CUR_W)  # d9 = w
    asm.ldr_d_lit(10, "k_one")
    asm.fadd_d(10, 8, 10)  # d10 = 1 + r = R
    asm.ldr_d_lit(11, "k_one")
    asm.fdiv_d(11, 11, 10)  # d11 = 1 / (1 + r)
    asm.ldr_d(12, S, ST_BETA)
    asm.fmul_d(12, 12, 10)  # d12 = beta * (1 + r)
    asm.ldr_d(13, S, ST_AMIN)  # d13 = a_min
    asm.ldr_d(14, S, ST_AMAX)  # d14 = a_max
    asm.ldr_d(15, S, ST_TOL_EGM)  # d15 = tol_egm

    # ---- Step 0: Initial guess c[j, i] = max(0.05 * w * z[j], r * (a[i] - a_min) + w * z[j]) ----
    asm.dup_2d_elem0(24, 8)  # v24 = (r, r)
    asm.dup_2d_elem0(25, 13)  # v25 = (a_min, a_min)
    asm.ldr_q_lit(26, "v_005")  # v26 = (0.05, 0.05)

    asm.ldr(23, S, ST_C_PTR)  # x23 = c row ptr
    asm.ldr(24, S, ST_Z_PTR)  # x24 = z_grid ptr
    asm.movz(25, 0)  # j = 0
    asm.label("_egm_init_j")
    asm.ldr_d_reg_lsl3(0, 24, 25)  # d0 = z[j]
    asm.fmul_d(0, 0, 9)  # d0 = w * z[j]
    asm.dup_2d_elem0(27, 0)  # v27 = (wz, wz)
    asm.fmul_2d(28, 27, 26)  # v28 = 0.05 * wz

    asm.mov(0, 22)  # a_grid ptr
    asm.mov(1, 23)  # c[j, :] ptr
    asm.lsr_imm(2, 19, 1)  # n_a / 2 pairs
    asm.label("_egm_init_i")
    asm.ldr_q_post(0, 0, 16)  # v0 = a[i:i+2]
    asm.fsub_2d(0, 0, 25)  # a - a_min
    asm.orr_v16b(1, 27, 27)  # wz
    asm.fmla_2d(1, 0, 24)  # wz + r * (a - a_min)
    asm.fmax_2d(1, 1, 28)  # max(0.05*wz, ...) (NaN-propagating)
    asm.str_q_post(1, 1, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_egm_init_i")

    asm.add(23, 23, 21)
    asm.add_imm(25, 25, 1)
    asm.cmp(25, 20)
    asm.b_cond("lo", "_egm_init_j")

    # ---- Main EGM Iteration Loop (x26 = iter = 1..max_egm) ----
    asm.movz(26, 0)
    asm.label("_egm_iter_loop")
    asm.add_imm(26, 26, 1)

    # ---- Step A: Marginal utility U[k] = c[k]^(-gamma) in NEON 2D ----
    asm.ldr(0, S, ST_C_PTR)
    asm.ldr(1, S, ST_UP_PTR)
    asm.mul(2, 19, 20)  # n_z * n_a
    asm.lsr_imm(2, 2, 1)  # vector count
    asm.ldr(3, S, ST_GMODE)
    asm.ldr_q_lit(24, "v_one")

    asm.cmp_imm(3, 2)
    asm.b_cond("eq", "_egm_up_g2")
    asm.cmp_imm(3, 1)
    asm.b_cond("eq", "_egm_up_g1")

    # General gamma via hoisted batch NEON 2D `_pow_2d_array`
    asm.ldr_d(1, S, ST_NEGG)
    asm.dup_2d_elem0(1, 1)  # v1 = (-gamma, -gamma)
    asm.bl("_pow_2d_array")
    asm.b("_egm_up_done")

    # Fast path gamma == 2.0: 1 / (c * c)
    asm.label("_egm_up_g2")
    asm.ldr_q_post(0, 0, 16)
    asm.fmul_2d(0, 0, 0)
    asm.fdiv_2d(0, 24, 0)
    asm.str_q_post(0, 1, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_egm_up_g2")
    asm.b("_egm_up_done")

    # Fast path gamma == 1.0: 1 / c
    asm.label("_egm_up_g1")
    asm.ldr_q_post(0, 0, 16)
    asm.fdiv_2d(0, 24, 0)
    asm.str_q_post(0, 1, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_egm_up_g1")

    asm.label("_egm_up_done")

    # ---- Step B & C: For each current income state j = 0..n_z-1 ----
    asm.movz(25, 0)  # j = 0
    asm.label("_egm_j_loop")

    # B1: Register-blocked 4-vector (8 doubles = 64B cache line) B[i] = beta*R * sum_{j'} P[j, j']*U[j', i]
    # Keeps v0..v3 in registers across all j' = 0..n_z-1 -> 7x fewer stores & 4-way Apple Silicon FMA ILP!
    asm.ldr(4, S, ST_P_PTR)
    asm.mul(5, 25, 20)
    asm.add(4, 4, 5, shift_lsl=3)  # x4 = &P[j, 0]
    asm.ldr(10, S, ST_UP_PTR)  # x10 = U base ptr (hoisted outside i-block loop!)
    asm.sub_imm(11, 20, 1)  # x11 = n_z - 1 (>= 1)
    asm.add_imm(12, 4, 8)  # x12 = &P[j, 1]
    asm.ldr_d(24, 4, 0)
    asm.fmul_d(24, 24, 12)  # d24 = beta*R * P[j, 0] (hoisted!)

    asm.ldr(6, S, ST_CENDO_PTR)  # x6 = B write cursor
    asm.movz(8, 0)  # byte_off = 0
    asm.lsr_imm(9, 19, 3)  # x9 = n_a // 8 blocks of 4 vectors
    asm.cbz(9, "_egm_B_tail_chk")

    asm.label("_egm_B_blk")
    asm.add(5, 10, 8)  # &U[0, i]
    asm.ldp_q(16, 17, 5, 0)
    asm.ldp_q(18, 19, 5, 32)
    asm.fmul_2d_elem0(0, 16, 24)
    asm.fmul_2d_elem0(1, 17, 24)
    asm.fmul_2d_elem0(2, 18, 24)
    asm.fmul_2d_elem0(3, 19, 24)

    asm.mov(13, 12)  # &P[j, 1]
    asm.mov(7, 11)  # count = n_z - 1
    asm.label("_egm_B_blk_jp")
    asm.add(5, 5, 21)  # &U[j', i]
    asm.ldr_d_post(20, 13, 8)  # P[j, j']
    asm.fmul_d(20, 20, 12)
    asm.ldp_q(16, 17, 5, 0)
    asm.ldp_q(18, 19, 5, 32)
    asm.fmla_2d_elem0(0, 16, 20)
    asm.fmla_2d_elem0(1, 17, 20)
    asm.fmla_2d_elem0(2, 18, 20)
    asm.fmla_2d_elem0(3, 19, 20)
    asm.subs_imm(7, 7, 1)
    asm.b_cond("ne", "_egm_B_blk_jp")

    asm.stp_q(0, 1, 6, 0)
    asm.stp_q(2, 3, 6, 32)
    asm.add_imm(6, 6, 64)
    asm.add_imm(8, 8, 64)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_egm_B_blk")

    # Handle tail vectors when n_a % 8 != 0 (e.g. 2 or 4 or 6 extra doubles)
    asm.label("_egm_B_tail_chk")
    asm.cmp(8, 21)
    asm.b_cond("hs", "_egm_B_done")
    asm.label("_egm_B_tail")
    asm.add(5, 10, 8)
    asm.ldr_q(16, 5, 0)
    asm.fmul_2d_elem0(0, 16, 24)
    asm.mov(13, 12)
    asm.mov(7, 11)
    asm.label("_egm_B_tail_jp")
    asm.add(5, 5, 21)
    asm.ldr_d_post(20, 13, 8)
    asm.fmul_d(20, 20, 12)
    asm.ldr_q(16, 5, 0)
    asm.fmla_2d_elem0(0, 16, 20)
    asm.subs_imm(7, 7, 1)
    asm.b_cond("ne", "_egm_B_tail_jp")
    asm.str_q_post(0, 6, 16)
    asm.add_imm(8, 8, 16)
    asm.cmp(8, 21)
    asm.b_cond("lo", "_egm_B_tail")
    asm.label("_egm_B_done")

    # B2: Invert marginal utility -> c_endo[i] and compute a_endo[i] = (c_endo[i] + a[i] - w*z[j]) / (1+r)
    asm.ldr(4, S, ST_Z_PTR)
    asm.ldr_d_reg_lsl3(29, 4, 25)  # d29 = z[j]
    asm.fmul_d(29, 29, 9)  # d29 = wz = w * z[j]
    asm.dup_2d_elem0(25, 29)  # v25 = (wz, wz)
    asm.dup_2d_elem0(26, 11)  # v26 = (1/(1+r), 1/(1+r))
    asm.ldr_q_lit(24, "v_one")

    asm.ldr(23, S, ST_CENDO_PTR)  # read B / write c_endo in place
    asm.ldr(24, S, ST_AENDO_PTR)  # write a_endo
    asm.mov(0, 22)  # a_grid
    asm.lsr_imm(2, 19, 1)  # vec count
    asm.ldr(3, S, ST_GMODE)
    asm.cmp_imm(3, 2)
    asm.b_cond("eq", "_egm_inv_g2")
    asm.cmp_imm(3, 1)
    asm.b_cond("eq", "_egm_inv_g1")

    # General gamma inverse: B^(-1/gamma) via hoisted batch `_pow_2d_array`, then a_endo pass
    asm.ldr_d(1, S, ST_NEGINVG)
    asm.dup_2d_elem0(1, 1)  # v1 = (-1/gamma, -1/gamma)
    asm.mov(0, 23)  # src = c_endo
    asm.mov(1, 23)  # dst = c_endo (in-place)
    asm.bl("_pow_2d_array")
    # Re-broadcast v25 = wz, v26 = 1/(1+r) after _pow_2d_array and compute a_endo
    asm.dup_2d_elem0(25, 29)
    asm.dup_2d_elem0(26, 11)
    asm.mov(0, 22)  # a_grid
    asm.lsr_imm(2, 19, 1)
    asm.label("_egm_inv_gen_ae")
    asm.ldr_q_post(0, 23, 16)
    asm.ldr_q_post(2, 0, 16)
    asm.fadd_2d(0, 0, 2)
    asm.fsub_2d(0, 0, 25)
    asm.fmul_2d(0, 0, 26)
    asm.str_q_post(0, 24, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_egm_inv_gen_ae")
    asm.b("_egm_inv_done")

    # Fast path gamma == 2.0: c_endo = 1 / sqrt(B)
    asm.label("_egm_inv_g2")
    asm.ldr_q(0, 23, 0)
    asm.fsqrt_2d(0, 0)
    asm.fdiv_2d(0, 24, 0)
    asm.str_q_post(0, 23, 16)
    asm.ldr_q_post(2, 0, 16)
    asm.fadd_2d(0, 0, 2)
    asm.fsub_2d(0, 0, 25)
    asm.fmul_2d(0, 0, 26)
    asm.str_q_post(0, 24, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_egm_inv_g2")
    asm.b("_egm_inv_done")

    # Fast path gamma == 1.0: c_endo = 1 / B
    asm.label("_egm_inv_g1")
    asm.ldr_q(0, 23, 0)
    asm.fdiv_2d(0, 24, 0)
    asm.str_q_post(0, 23, 16)
    asm.ldr_q_post(2, 0, 16)
    asm.fadd_2d(0, 0, 2)
    asm.fsub_2d(0, 0, 25)
    asm.fmul_2d(0, 0, 26)
    asm.str_q_post(0, 24, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_egm_inv_g1")

    asm.label("_egm_inv_done")

    # Step C: Monotone two-pointer linear interpolation onto exogenous a_grid -> c_new[j, :]
    # Unconstrained (~96%) falls straight through; reuses loaded a_endo[p+1] directly in lerp;
    # single bottom-tested advance loop + paired `ldp d4, d5` for (c0, c1).
    asm.ldr(4, S, ST_CNEW_PTR)
    asm.mul(5, 25, 21)
    asm.add(4, 4, 5)  # x4 = &c_new[j, 0]
    asm.ldr(5, S, ST_AENDO_PTR)  # x5 = a_endo
    asm.ldr(6, S, ST_CENDO_PTR)  # x6 = c_endo
    asm.add_imm(8, 5, 8)  # x8 = &a_endo[1]
    asm.ldr_d(20, 5, 0)  # d20 = a_endo[0]
    asm.fsub_d(21, 29, 13)  # d21 = wz - a_min
    asm.sub_imm(7, 19, 2)  # x7 = n_a - 2 (max segment index p)

    asm.movz(0, 0)  # m = 0 (exogenous grid idx)
    asm.movz(1, 0)  # p = 0 (endogenous segment idx)
    asm.label("_egm_interp_m")
    asm.ldr_d_reg_lsl3(0, 22, 0)  # d0 = a_grid[m]
    asm.fcmp_d(0, 20)
    asm.b_cond("ls", "_egm_interp_con")  # constrained (~4%) out-of-line

    # Unconstrained (~96%): load a_endo[p + 1] once and advance p only while a_endo[p + 1] < am
    asm.ldr_d_reg_lsl3(3, 8, 1)  # d3 = a_endo[p + 1]
    asm.fcmp_d(3, 0)
    asm.b_cond("pl", "_egm_do_lerp")  # !(d3 < d0) -> reuse d3 directly!

    asm.label("_egm_adv_p")
    asm.cmp(1, 7)
    asm.b_cond("hs", "_egm_do_lerp")
    asm.add_imm(1, 1, 1)
    asm.ldr_d_reg_lsl3(3, 8, 1)  # d3 = a_endo[p + 1]
    asm.fcmp_d(3, 0)
    asm.b_cond("mi", "_egm_adv_p")  # strictly < (NaN exits immediately)

    asm.label("_egm_do_lerp")
    asm.ldr_d_reg_lsl3(2, 5, 1)  # a0 = a_endo[p]
    asm.add(2, 6, 1, shift_lsl=3)  # &c_endo[p]
    asm.ldp_d(4, 5, 2, 0)  # c0 = c_endo[p], c1 = c_endo[p + 1]
    asm.fsub_d(6, 0, 2)  # a_m - a0
    asm.fsub_d(3, 3, 2)  # a1 - a0 (reusing d3)
    asm.fdiv_d(6, 6, 3)  # t = (a_m - a0) / (a1 - a0)
    asm.fsub_d(5, 5, 4)  # c1 - c0
    asm.fmadd_d(4, 6, 5, 4)  # c0 + t * (c1 - c0)
    asm.str_d_reg_lsl3(4, 4, 0)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_egm_interp_m")
    asm.b("_egm_interp_done")

    # Constrained: c_new[j, m] = (1 + r) * a_grid[m] + (wz - a_min)
    asm.label("_egm_interp_con")
    asm.fmadd_d(1, 10, 0, 21)
    asm.str_d_reg_lsl3(1, 4, 0)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_egm_interp_m")
    asm.label("_egm_interp_done")

    # Next j
    asm.add_imm(25, 25, 1)
    asm.cmp(25, 20)
    asm.b_cond("lo", "_egm_j_loop")

    # ---- Step D: Sup-norm diff = max |c_new - c| in NEON 2D (IEEE-754 fabd.2d) + O(1) swap ----
    asm.ldr(0, S, ST_C_PTR)
    asm.ldr(1, S, ST_CNEW_PTR)
    # Swap pointers in State struct
    asm.str(1, S, ST_C_PTR)
    asm.str(0, S, ST_CNEW_PTR)

    asm.eor_v16b(2, 2, 2)  # v2 = (0.0, 0.0) running max
    asm.mul(2, 19, 20)
    asm.lsr_imm(2, 2, 1)
    asm.label("_egm_diff_loop")
    asm.ldr_q_post(0, 0, 16)
    asm.ldr_q_post(1, 1, 16)
    asm.fabd_2d(0, 1, 0)
    asm.fmax_2d(2, 2, 0)  # NaN-propagating sup-norm!
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_egm_diff_loop")

    asm.fmaxp_d(0, 2)  # d0 = sup_norm(c_new - c) (NaN-propagating)
    asm.bl("_assert_finite_d0")  # exit(6) immediately if NaN or +/-Inf!
    asm.fcmp_d(0, 15)  # compare finite diff against tol_egm
    asm.b_cond("mi", "_egm_converged")
    asm.ldr(3, S, ST_MAX_EGM)
    asm.cmp(26, 3)
    asm.b_cond("lo", "_egm_iter_loop")

    # Iteration cap exhausted without convergence: record flag + increment counter
    asm.movz(3, 0)
    asm.str(3, S, ST_EGM_CONV)
    asm.ldr(3, S, ST_NONCONV_EVALS)
    asm.add_imm(3, 3, 1)
    asm.str(3, S, ST_NONCONV_EVALS)
    asm.b("_egm_step_e")

    asm.label("_egm_converged")
    asm.movz(3, 1)
    asm.str(3, S, ST_EGM_CONV)

    asm.label("_egm_step_e")
    # ---- Step E: Clipped savings a' = clip(cash - c, a_min, a_max) & budget reconciliation c = cash - a' ----
    asm.dup_2d_elem0(24, 10)  # v24 = (1+r, 1+r)
    asm.dup_2d_elem0(25, 13)  # v25 = (a_min, a_min)
    asm.dup_2d_elem0(26, 14)  # v26 = (a_max, a_max)

    asm.ldr(23, S, ST_C_PTR)
    asm.ldr(24, S, ST_AP_PTR)
    asm.ldr(4, S, ST_Z_PTR)
    asm.movz(25, 0)  # j = 0
    asm.label("_egm_ap_j")
    asm.ldr_d_reg_lsl3(0, 4, 25)
    asm.fmul_d(0, 0, 9)  # wz
    asm.dup_2d_elem0(27, 0)

    asm.mov(0, 22)  # a_grid
    asm.mov(1, 23)  # c[j, :]
    asm.mov(3, 24)  # ap[j, :]
    asm.lsr_imm(2, 19, 1)
    asm.label("_egm_ap_i")
    asm.ldr_q_post(0, 0, 16)  # a
    asm.ldr_q(1, 1, 0)  # c
    asm.orr_v16b(4, 27, 27)  # wz
    asm.fmla_2d(4, 0, 24)  # v4 = cash = (1+r)*a + wz
    asm.fsub_2d(2, 4, 1)  # cash - c
    asm.fmax_2d(2, 2, 25)  # max(a_min, ...) (NaN-propagating)
    asm.fmin_2d(2, 2, 26)  # min(a_max, ...) -> ap
    asm.fsub_2d(1, 4, 2)  # reconciled c = cash - ap (exact household budget identity!)
    asm.str_q_post(1, 1, 16)
    asm.str_q_post(2, 3, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_egm_ap_i")

    asm.add(23, 23, 21)
    asm.add(24, 24, 21)
    asm.add_imm(25, 25, 1)
    asm.cmp(25, 20)
    asm.b_cond("lo", "_egm_ap_j")

    # Return iteration count in x0
    asm.mov(0, 26)

    asm.ldp_d(8, 9, SP, 0)
    asm.ldp_d(10, 11, SP, 16)
    asm.ldp_d(12, 13, SP, 32)
    asm.ldp_d(14, 15, SP, 48)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_solve_young_dist_subroutine(asm: Arm64Asm) -> None:
    """Young (2010) Non-Stochastic Lottery Stationary Wealth Distribution.

    Precomputes (lot_idx, lot_whi) via safeguarded O(1)-amortized two-pointer search,
    then iterates D_{k+1} = P^T (Lottery(D_k)) with 128-bit NEON 2D FMLA + sup-norm.
    Returns iteration count in x0.
    """
    asm.label("_solve_young_dist")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.sub_imm(SP, SP, 32)
    asm.stp_d(8, 9, SP, 0)
    asm.stp_d(10, 11, SP, 16)

    asm.ldr(19, S, ST_N_A)  # x19 = n_a
    asm.ldr(20, S, ST_N_Z)  # x20 = n_z
    asm.ldr(21, S, ST_ROW_BYTES)  # x21 = row_bytes
    asm.ldr(22, S, ST_AGRID_PTR)  # x22 = a_grid
    asm.ldr_d(8, S, ST_TOL_DIST)  # d8 = tol_dist
    asm.ldr_d_lit(9, "k_zero")  # d9 = 0.0
    asm.ldr_d_lit(10, "k_one")  # d10 = 1.0

    # ---- Step 1: Precompute lottery bracket idx (uint32) and upper weight w_hi (f64) ----
    asm.ldr(23, S, ST_AP_PTR)  # x23 = ap row ptr
    asm.ldr(24, S, ST_LIDX_PTR)  # x24 = lot_idx row ptr (uint32, stride = n_a * 4)
    asm.ldr(25, S, ST_LWHI_PTR)  # x25 = lot_whi row ptr (f64)
    asm.sub_imm(7, 19, 2)  # x7 = n_a - 2
    asm.movz(26, 0)  # j = 0
    asm.label("_yd_pre_j")
    asm.movz(0, 0)  # i = 0
    asm.movz(1, 0)  # p = 0 (running bracket index)
    asm.label("_yd_pre_i")
    asm.ldr_d_reg_lsl3(0, 23, 0)  # d0 = ap[j, i]

    # Advance p forward while p < n_a - 2 and a_grid[p + 1] <= ap
    asm.label("_yd_adv_fwd")
    asm.cmp(1, 7)
    asm.b_cond("hs", "_yd_adv_bwd")
    asm.add_imm(2, 1, 1)
    asm.ldr_d_reg_lsl3(1, 22, 2)
    asm.fcmp_d(1, 0)
    asm.b_cond("gt", "_yd_adv_bwd")
    asm.mov(1, 2)
    asm.b("_yd_adv_fwd")

    # Retreat p backward while p > 0 and a_grid[p] > ap (safeguard for non-monotone jitter)
    asm.label("_yd_adv_bwd")
    asm.cbz(1, "_yd_calc_w")
    asm.ldr_d_reg_lsl3(1, 22, 1)
    asm.fcmp_d(1, 0)
    asm.b_cond("le", "_yd_calc_w")
    asm.sub_imm(1, 1, 1)
    asm.b("_yd_adv_bwd")

    asm.label("_yd_calc_w")
    asm.add_imm(2, 1, 1)
    asm.ldr_d_reg_lsl3(1, 22, 1)  # a[p]
    asm.ldr_d_reg_lsl3(2, 22, 2)  # a[p + 1]
    asm.fsub_d(3, 0, 1)  # ap - a[p]
    asm.fsub_d(2, 2, 1)  # a[p + 1] - a[p]
    asm.fdiv_d(3, 3, 2)  # w_hi
    asm.fmax_d(3, 3, 9)  # clamp >= 0 (NaN-propagating)
    asm.fmin_d(3, 3, 10)  # clamp <= 1 (NaN-propagating)
    asm.str_w_reg_lsl2(1, 24, 0)
    asm.str_d_reg_lsl3(3, 25, 0)

    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_yd_pre_i")

    asm.add(23, 23, 21)
    asm.add(24, 24, 19, shift_lsl=2)
    asm.add(25, 25, 21)
    asm.add_imm(26, 26, 1)
    asm.cmp(26, 20)
    asm.b_cond("lo", "_yd_pre_j")

    # ---- Step 2: Initialize D[j, i] = pi_stat[j] / n_a (NEON 2D) ----
    asm.ldr(23, S, ST_D_PTR)
    asm.ldr(4, S, ST_PI_PTR)
    asm.ldr_d(11, S, ST_INV_NA)
    asm.movz(26, 0)
    asm.label("_yd_init_j")
    asm.ldr_d_reg_lsl3(0, 4, 26)
    asm.fmul_d(0, 0, 11)
    asm.dup_2d_elem0(0, 0)
    asm.mov(1, 23)
    asm.lsr_imm(2, 19, 1)
    asm.label("_yd_init_i")
    asm.str_q_post(0, 1, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_yd_init_i")
    asm.add(23, 23, 21)
    asm.add_imm(26, 26, 1)
    asm.cmp(26, 20)
    asm.b_cond("lo", "_yd_init_j")

    # ---- Step 3: Stationary Distribution Power Iteration (x26 = iter) ----
    asm.movz(26, 0)
    asm.label("_yd_iter_loop")
    asm.add_imm(26, 26, 1)

    # 3A: Zero M[0 .. n_z*n_a - 1] in 64-byte cache-line chunks (with 32B & 16B tails)
    asm.ldr(0, S, ST_M_PTR)
    asm.mul(1, 19, 20)  # N = n_a * n_z (even)
    asm.lsr_imm(2, 1, 3)  # N // 8 = 64B cache-line chunks
    asm.eor_v16b(0, 0, 0)
    asm.cbz(2, "_yd_zero_t32")
    asm.label("_yd_zero_m64")
    asm.stp_q_post(0, 0, 0, 64)
    asm.stp_q(0, 0, 0, -32)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_yd_zero_m64")
    asm.label("_yd_zero_t32")
    asm.tbz(1, 2, "_yd_zero_t16")
    asm.stp_q_post(0, 0, 0, 32)
    asm.label("_yd_zero_t16")
    asm.tbz(1, 1, "_yd_zero_done")  # if (N & 2) != 0, store 1 trailing 16B vector
    asm.str_q_post(0, 0, 16)
    asm.label("_yd_zero_done")

    # 3B: Branchless 2-element NEON-computed + exact-8B-forwarding Asset Lottery Scatter
    # Uses NEON 2D fmul.2d/fsub.2d for (m_lo, m_hi) pairs and exact 8-byte scalar updates
    # to M[j, l] and M[j, l+1] so adjacent l1 == l0 + 1 hits 1-cycle store-to-load forwarding
    # instead of 16-byte partial-overlap LSU replay stalls!
    asm.ldr(23, S, ST_D_PTR)  # D cursor
    asm.ldr(24, S, ST_M_PTR)  # M row base
    asm.ldr(25, S, ST_LIDX_PTR)  # lot_idx cursor (uint32)
    asm.ldr(4, S, ST_LWHI_PTR)  # lot_whi cursor (f64)
    asm.movz(5, 0)  # j = 0
    asm.label("_yd_scat_j")
    asm.lsr_imm(6, 19, 1)  # n_a // 2 pairs
    asm.label("_yd_scat_pair")
    asm.ldr_q_post(0, 23, 16)  # v0 = (d0, d1)
    asm.ldr_q_post(1, 4, 16)  # v1 = (w0, w1)
    asm.ldr_post(1, 25, 8)  # x1 = (l1 << 32) | l0
    asm.fmul_2d(2, 0, 1)  # v2 = (mhi0, mhi1)
    asm.fsub_2d(3, 0, 2)  # v3 = (mlo0, mlo1)
    asm.mov_d_elem1(4, 3)  # d4 = mlo1
    asm.mov_d_elem1(5, 2)  # d5 = mhi1
    asm.ubfx(2, 1, 0, 32)  # x2 = l0
    asm.lsr_imm(3, 1, 32)  # x3 = l1
    asm.add(2, 24, 2, shift_lsl=3)  # &M[j, l0]
    asm.add(3, 24, 3, shift_lsl=3)  # &M[j, l1]
    # Element 0: exact 8B loads/stores (zero partial-overlap replay!)
    asm.ldr_d(6, 2, 0)
    asm.ldr_d(7, 2, 8)
    asm.fadd_d(6, 6, 3)  # M[l0] += mlo0
    asm.fadd_d(7, 7, 2)  # M[l0+1] += mhi0
    asm.str_d(6, 2, 0)
    asm.str_d(7, 2, 8)
    # Element 1: exact 8B loads/stores
    asm.ldr_d(6, 3, 0)
    asm.ldr_d(7, 3, 8)
    asm.fadd_d(6, 6, 4)  # M[l1] += mlo1
    asm.fadd_d(7, 7, 5)  # M[l1+1] += mhi1
    asm.str_d(6, 3, 0)
    asm.str_d(7, 3, 8)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_yd_scat_pair")

    asm.add(24, 24, 21)  # next M row (x23, x25, x4 already advanced to next row!)
    asm.add_imm(5, 5, 1)
    asm.cmp(5, 20)
    asm.b_cond("lo", "_yd_scat_j")

    # 3C + 3D FUSED: 2-row x 4-vector (128B) Register-Blocked D_new = P^T @ M + Fused Sup-Norm
    # Loads M[j, i:i+8] ONCE for 2 output rows (j', j'+1) -> 8x independent indexed NEON FMLA per j,
    # single bottom-tested inner loop, hoisted M_ptr & PT[:,0], and IEEE-754 `fabd.2d` sup-norm!
    asm.eor_v16b(22, 22, 22)  # running sup-norm max accumulator A
    asm.eor_v16b(23, 23, 23)  # running sup-norm max accumulator B
    asm.ldr(23, S, ST_DNEW_PTR)  # D_new[j', 0]
    asm.ldr(24, S, ST_PT_PTR)  # PT[j', 0]
    asm.ldr(25, S, ST_D_PTR)  # D[j', 0]
    asm.ldr(10, S, ST_M_PTR)  # x10 = M_ptr (hoisted across all blocks & rows!)
    asm.sub_imm(11, 20, 1)  # x11 = n_z - 1 (>= 1 guaranteed by input validation)
    asm.movz(5, 0)  # j' = 0

    asm.label("_yd_mk2_loop")
    asm.add_imm(0, 5, 1)
    asm.cmp(0, 20)
    asm.b_cond("hs", "_yd_mk1_chk")  # if j'+1 >= n_z, handle remaining single row

    asm.add(12, 23, 21)  # x12 = &D_new[j'+1, 0]
    asm.add(13, 24, 20, shift_lsl=3)  # x13 = &PT[j'+1, 0]
    asm.add(14, 25, 21)  # x14 = &D[j'+1, 0]
    asm.add_imm(4, 24, 8)  # x4 = &PT[j', 1] (hoisted!)
    asm.add_imm(17, 13, 8)  # x17 = &PT[j'+1, 1] (hoisted!)
    asm.ldr_d(24, 24, 0)  # d24 = PT[j', 0] (hoisted!)
    asm.ldr_d(25, 13, 0)  # d25 = PT[j'+1, 0] (hoisted!)
    asm.mov(0, 23)  # cursor D_new[j']
    asm.mov(1, 12)  # cursor D_new[j'+1]
    asm.mov(2, 25)  # cursor D[j']
    asm.mov(3, 14)  # cursor D[j'+1]
    asm.movz(8, 0)  # byte_off = 0
    asm.lsr_imm(9, 19, 3)  # n_a // 8 blocks
    asm.cbz(9, "_yd_mk2_tail_chk")

    asm.label("_yd_mk2_blk")
    asm.add(6, 10, 8)  # &M[0, i]
    asm.ldp_q(16, 17, 6, 0)
    asm.ldp_q(18, 19, 6, 32)
    asm.fmul_2d_elem0(0, 16, 24)
    asm.fmul_2d_elem0(1, 17, 24)
    asm.fmul_2d_elem0(2, 18, 24)
    asm.fmul_2d_elem0(3, 19, 24)
    asm.fmul_2d_elem0(4, 16, 25)
    asm.fmul_2d_elem0(5, 17, 25)
    asm.fmul_2d_elem0(6, 18, 25)
    asm.fmul_2d_elem0(7, 19, 25)

    asm.mov(15, 4)  # &PT[j', 1]
    asm.mov(16, 17)  # &PT[j'+1, 1]
    asm.mov(7, 11)  # count = n_z - 1
    asm.label("_yd_mk2_j")
    asm.add(6, 6, 21)
    asm.ldr_d_post(20, 15, 8)
    asm.ldr_d_post(21, 16, 8)
    asm.ldp_q(16, 17, 6, 0)
    asm.ldp_q(18, 19, 6, 32)
    asm.fmla_2d_elem0(0, 16, 20)
    asm.fmla_2d_elem0(1, 17, 20)
    asm.fmla_2d_elem0(2, 18, 20)
    asm.fmla_2d_elem0(3, 19, 20)
    asm.fmla_2d_elem0(4, 16, 21)
    asm.fmla_2d_elem0(5, 17, 21)
    asm.fmla_2d_elem0(6, 18, 21)
    asm.fmla_2d_elem0(7, 19, 21)
    asm.subs_imm(7, 7, 1)
    asm.b_cond("ne", "_yd_mk2_j")

    # Store D_new[j', i:i+8] and D_new[j'+1, i:i+8] ONCE
    asm.stp_q(0, 1, 0, 0)
    asm.stp_q(2, 3, 0, 32)
    asm.stp_q(4, 5, 1, 0)
    asm.stp_q(6, 7, 1, 32)
    # Fused NaN-propagating sup-norm via IEEE-754 fabd.2d + fmax.2d
    asm.ldp_q(16, 17, 2, 0)
    asm.ldp_q(18, 19, 2, 32)
    asm.fabd_2d(0, 0, 16)
    asm.fabd_2d(1, 1, 17)
    asm.fabd_2d(2, 2, 18)
    asm.fabd_2d(3, 3, 19)
    asm.fmax_2d(22, 22, 0)
    asm.fmax_2d(23, 23, 1)
    asm.fmax_2d(22, 22, 2)
    asm.fmax_2d(23, 23, 3)

    asm.ldp_q(16, 17, 3, 0)
    asm.ldp_q(18, 19, 3, 32)
    asm.fabd_2d(4, 4, 16)
    asm.fabd_2d(5, 5, 17)
    asm.fabd_2d(6, 6, 18)
    asm.fabd_2d(7, 7, 19)
    asm.fmax_2d(22, 22, 4)
    asm.fmax_2d(23, 23, 5)
    asm.fmax_2d(22, 22, 6)
    asm.fmax_2d(23, 23, 7)

    asm.add_imm(0, 0, 64)
    asm.add_imm(1, 1, 64)
    asm.add_imm(2, 2, 64)
    asm.add_imm(3, 3, 64)
    asm.add_imm(8, 8, 64)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_yd_mk2_blk")

    # 2-row 16-byte vector tail (when n_a % 8 != 0)
    asm.label("_yd_mk2_tail_chk")
    asm.cmp(8, 21)
    asm.b_cond("hs", "_yd_mk2_next")
    asm.label("_yd_mk2_tail")
    asm.add(6, 10, 8)
    asm.ldr_q(16, 6, 0)
    asm.fmul_2d_elem0(0, 16, 24)
    asm.fmul_2d_elem0(4, 16, 25)
    asm.mov(15, 4)
    asm.mov(16, 17)
    asm.mov(7, 11)
    asm.label("_yd_mk2_tj")
    asm.add(6, 6, 21)
    asm.ldr_d_post(20, 15, 8)
    asm.ldr_d_post(21, 16, 8)
    asm.ldr_q(16, 6, 0)
    asm.fmla_2d_elem0(0, 16, 20)
    asm.fmla_2d_elem0(4, 16, 21)
    asm.subs_imm(7, 7, 1)
    asm.b_cond("ne", "_yd_mk2_tj")
    asm.str_q_post(0, 0, 16)
    asm.str_q_post(4, 1, 16)
    asm.ldr_q_post(16, 2, 16)
    asm.ldr_q_post(17, 3, 16)
    asm.fabd_2d(0, 0, 16)
    asm.fabd_2d(4, 4, 17)
    asm.fmax_2d(22, 22, 0)
    asm.fmax_2d(23, 23, 4)
    asm.add_imm(8, 8, 16)
    asm.cmp(8, 21)
    asm.b_cond("lo", "_yd_mk2_tail")

    asm.label("_yd_mk2_next")
    asm.add(23, 23, 21, shift_lsl=1)  # advance D_new by 2 rows
    asm.add(25, 25, 21, shift_lsl=1)  # advance D by 2 rows
    asm.add(24, 24, 20, shift_lsl=4)  # advance PT by 2 * n_z * 8
    asm.add_imm(5, 5, 2)
    asm.b("_yd_mk2_loop")

    # Remaining odd final row j' = n_z - 1 (1-row x 4-vector register-blocked + fused sup-norm)
    asm.label("_yd_mk1_chk")
    asm.cmp(5, 20)
    asm.b_cond("hs", "_yd_mk_all_done")

    asm.add_imm(4, 24, 8)  # &PT[j', 1]
    asm.ldr_d(24, 24, 0)  # PT[j', 0]
    asm.mov(0, 23)
    asm.mov(2, 25)
    asm.movz(8, 0)
    asm.lsr_imm(9, 19, 3)
    asm.cbz(9, "_yd_mk1_tail_chk")
    asm.label("_yd_mk1_blk")
    asm.add(6, 10, 8)
    asm.ldp_q(16, 17, 6, 0)
    asm.ldp_q(18, 19, 6, 32)
    asm.fmul_2d_elem0(0, 16, 24)
    asm.fmul_2d_elem0(1, 17, 24)
    asm.fmul_2d_elem0(2, 18, 24)
    asm.fmul_2d_elem0(3, 19, 24)
    asm.mov(15, 4)
    asm.mov(7, 11)
    asm.label("_yd_mk1_j")
    asm.add(6, 6, 21)
    asm.ldr_d_post(20, 15, 8)
    asm.ldp_q(16, 17, 6, 0)
    asm.ldp_q(18, 19, 6, 32)
    asm.fmla_2d_elem0(0, 16, 20)
    asm.fmla_2d_elem0(1, 17, 20)
    asm.fmla_2d_elem0(2, 18, 20)
    asm.fmla_2d_elem0(3, 19, 20)
    asm.subs_imm(7, 7, 1)
    asm.b_cond("ne", "_yd_mk1_j")
    asm.stp_q(0, 1, 0, 0)
    asm.stp_q(2, 3, 0, 32)
    asm.ldp_q(16, 17, 2, 0)
    asm.ldp_q(18, 19, 2, 32)
    asm.fabd_2d(0, 0, 16)
    asm.fabd_2d(1, 1, 17)
    asm.fabd_2d(2, 2, 18)
    asm.fabd_2d(3, 3, 19)
    asm.fmax_2d(22, 22, 0)
    asm.fmax_2d(23, 23, 1)
    asm.fmax_2d(22, 22, 2)
    asm.fmax_2d(23, 23, 3)
    asm.add_imm(0, 0, 64)
    asm.add_imm(2, 2, 64)
    asm.add_imm(8, 8, 64)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_yd_mk1_blk")

    asm.label("_yd_mk1_tail_chk")
    asm.cmp(8, 21)
    asm.b_cond("hs", "_yd_mk_all_done")
    asm.label("_yd_mk1_tail")
    asm.add(6, 10, 8)
    asm.ldr_q(16, 6, 0)
    asm.fmul_2d_elem0(0, 16, 24)
    asm.mov(15, 4)
    asm.mov(7, 11)
    asm.label("_yd_mk1_tj")
    asm.add(6, 6, 21)
    asm.ldr_d_post(20, 15, 8)
    asm.ldr_q(16, 6, 0)
    asm.fmla_2d_elem0(0, 16, 20)
    asm.subs_imm(7, 7, 1)
    asm.b_cond("ne", "_yd_mk1_tj")
    asm.str_q_post(0, 0, 16)
    asm.ldr_q_post(16, 2, 16)
    asm.fabd_2d(0, 0, 16)
    asm.fmax_2d(22, 22, 0)
    asm.add_imm(8, 8, 16)
    asm.cmp(8, 21)
    asm.b_cond("lo", "_yd_mk1_tail")

    asm.label("_yd_mk_all_done")
    # O(1) swap D_ptr <-> D_new_ptr and check fused NaN-propagating sup-norm
    asm.ldr(0, S, ST_D_PTR)
    asm.ldr(1, S, ST_DNEW_PTR)
    asm.str(1, S, ST_D_PTR)
    asm.str(0, S, ST_DNEW_PTR)

    asm.fmax_2d(22, 22, 23)
    asm.fmaxp_d(0, 22)
    asm.bl("_assert_finite_d0")  # exit(6) immediately if NaN or +/-Inf!
    asm.fcmp_d(0, 8)  # compare finite diff against tol_dist
    asm.b_cond("mi", "_yd_converged")
    asm.ldr(3, S, ST_MAX_DIST)
    asm.cmp(26, 3)
    asm.b_cond("lo", "_yd_iter_loop")

    # Iteration cap hit without convergence: record flag + increment counter
    asm.movz(3, 0)
    asm.str(3, S, ST_DIST_CONV)
    asm.ldr(3, S, ST_NONCONV_EVALS)
    asm.add_imm(3, 3, 1)
    asm.str(3, S, ST_NONCONV_EVALS)
    asm.b("_yd_norm_stage")

    asm.label("_yd_converged")
    asm.movz(3, 1)
    asm.str(3, S, ST_DIST_CONV)

    asm.label("_yd_norm_stage")
    # ---- Step 4: Normalize D by sum(D) in NEON 2D (assert finite & > 0) ----
    asm.ldr(0, S, ST_D_PTR)
    asm.mul(2, 19, 20)
    asm.lsr_imm(2, 2, 1)
    asm.eor_v16b(3, 3, 3)
    asm.label("_yd_sum_loop")
    asm.ldr_q_post(0, 0, 16)
    asm.fadd_2d(3, 3, 0)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_yd_sum_loop")
    asm.faddp_d(0, 3)  # d0 = sum(D)
    asm.bl("_assert_finite_d0")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_yd_sum_pos")
    emit_exit(asm, 6)
    asm.label("_yd_sum_pos")
    asm.fdiv_d(0, 10, 0)  # d0 = 1.0 / sum(D)
    asm.dup_2d_elem0(3, 0)

    asm.ldr(0, S, ST_D_PTR)
    asm.mul(2, 19, 20)
    asm.lsr_imm(2, 2, 1)
    asm.label("_yd_norm_loop")
    asm.ldr_q(0, 0, 0)
    asm.fmul_2d(0, 0, 3)
    asm.str_q_post(0, 0, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_yd_norm_loop")

    asm.mov(0, 26)  # return dist_iters

    asm.ldp_d(8, 9, SP, 0)
    asm.ldp_d(10, 11, SP, 16)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_eval_excess_subroutine(asm: Arm64Asm) -> None:
    """Evaluate Aiyagari excess capital supply E(r) = A(r) - K(r) for input d0 = r.

    Updates ST_CUR_{R,W,K,A,EX} and cumulative GE/EGM/dist counters. Returns d0 = E(r).
    """
    asm.label("_eval_excess")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)

    # Save r
    asm.str_d(0, S, ST_CUR_R)

    # K = L_agg * (alpha / (r + delta))^(1 / (1 - alpha))
    asm.ldr_d(1, S, ST_DELTA)
    asm.fadd_d(1, 0, 1)  # r + delta
    asm.ldr_d(0, S, ST_ALPHA)
    asm.fdiv_d(0, 0, 1)  # alpha / (r + delta)
    asm.ldr_d(1, S, ST_INV1MA)  # 1 / (1 - alpha)
    asm.bl("_pow_f64")  # d0 = K / L_agg
    asm.ldr_d(2, S, ST_LAGG)
    asm.fmul_d(2, 0, 2)  # K = (K/L) * L
    asm.str_d(2, S, ST_CUR_K)

    # w = (1 - alpha) * (K / L_agg)^alpha
    asm.ldr_d(1, S, ST_ALPHA)
    asm.bl("_pow_f64")  # d0 = (K/L)^alpha
    asm.ldr_d_lit(1, "k_one")
    asm.ldr_d(2, S, ST_ALPHA)
    asm.fsub_d(1, 1, 2)  # 1 - alpha
    asm.fmul_d(0, 0, 1)
    asm.str_d(0, S, ST_CUR_W)

    # Solve EGM
    asm.bl("_solve_egm")
    asm.ldr(1, S, ST_EGM_ITERS)
    asm.add(1, 1, 0)
    asm.str(1, S, ST_EGM_ITERS)

    # Solve Young distribution
    asm.bl("_solve_young_dist")
    asm.ldr(1, S, ST_DIST_ITERS)
    asm.add(1, 1, 0)
    asm.str(1, S, ST_DIST_ITERS)

    # Increment GE eval count
    asm.ldr(1, S, ST_GE_EVALS)
    asm.add_imm(1, 1, 1)
    asm.str(1, S, ST_GE_EVALS)

    # Aggregate household wealth A = sum_{j, i} D[j, i] * a_grid[i] in NEON 2D FMLA
    asm.ldr(19, S, ST_N_A)
    asm.ldr(20, S, ST_N_Z)
    asm.ldr(3, S, ST_D_PTR)
    asm.ldr(4, S, ST_AGRID_PTR)
    asm.eor_v16b(3, 3, 3)  # accumulator v3.2d = 0
    asm.movz(5, 0)  # j = 0
    asm.label("_ev_A_j")
    asm.mov(0, 4)  # a_grid
    asm.lsr_imm(2, 19, 1)
    asm.label("_ev_A_i")
    asm.ldr_q_post(0, 3, 16)  # D[j, i:i+2]
    asm.ldr_q_post(1, 0, 16)  # a_grid[i:i+2]
    asm.fmla_2d(3, 0, 1)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_ev_A_i")
    asm.add_imm(5, 5, 1)
    asm.cmp(5, 20)
    asm.b_cond("lo", "_ev_A_j")

    asm.faddp_d(0, 3)  # d0 = A
    asm.str_d(0, S, ST_CUR_A)
    asm.ldr_d(1, S, ST_CUR_K)
    asm.fsub_d(0, 0, 1)  # E(r) = A - K
    asm.bl("_assert_finite_d0")  # exit(6) if A, K, or E(r) is NaN/Inf!
    asm.str_d(0, S, ST_CUR_EX)

    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_brent_ge_subroutine(asm: Arm64Asm) -> None:
    """Safeguarded Brent-Dekker (1973) root finder for Aiyagari GE: E(r*) = 0.

    Matches `scipy.optimize.brentq` convergence to `tol_ge`.
    Uses stack slots at SP[0..127] for Brent locals (a, b, c, d, e, fa, fb, fc, tol1, xm).
    """
    # Stack offsets for Brent locals (all 8-byte aligned)
    B_A = 0
    B_B = 8
    B_C = 16
    B_D = 24
    B_E = 32
    B_FA = 40
    B_FB = 48
    B_FC = 56
    B_TOL1 = 64
    B_XM = 72

    asm.label("_brent_ge")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.sub_imm(SP, SP, 96)

    # Evaluate endpoints a = r_lo, b = r_hi
    asm.movz(0, 0)
    asm.str(0, S, ST_GE_CONV)

    asm.ldr_d(0, S, ST_RLO)
    asm.str_d(0, SP, B_A)
    asm.bl("_eval_excess")
    asm.str_d(0, SP, B_FA)

    # If fa == 0.0, exact root at a
    asm.fcmp_d_zero(0)
    asm.b_cond("ne", "_br_eval_hi")
    asm.ldr_d(1, SP, B_A)
    asm.str_d(1, SP, B_B)
    asm.str_d(0, SP, B_FB)
    asm.movz(0, 1)
    asm.str(0, S, ST_GE_CONV)
    asm.b("_br_done")

    asm.label("_br_eval_hi")
    asm.ldr_d(0, S, ST_RHI)
    asm.str_d(0, SP, B_B)
    asm.str_d(0, SP, B_C)
    asm.bl("_eval_excess")
    asm.str_d(0, SP, B_FB)
    asm.str_d(0, SP, B_FC)

    # If fb == 0.0, exact root at b
    asm.fcmp_d_zero(0)
    asm.b_cond("ne", "_br_chk_bracket")
    asm.movz(0, 1)
    asm.str(0, S, ST_GE_CONV)
    asm.b("_br_done")

    # Validate initial bracket sign: fa and fb (both finite & nonzero) MUST have opposite signs!
    asm.label("_br_chk_bracket")
    asm.ldr_d(1, SP, B_FA)
    asm.fmov_x_d(0, 0)
    asm.fmov_x_d(1, 1)
    asm.eor_reg(0, 0, 1)
    asm.tbnz(0, 63, "_br_bracket_ok")
    emit_exit(asm, 7)  # Invalid Brent bracket (fa and fb share the same sign)
    asm.label("_br_bracket_ok")

    # d = e = b - a
    asm.ldr_d(0, SP, B_B)
    asm.ldr_d(1, SP, B_A)
    asm.fsub_d(0, 0, 1)
    asm.str_d(0, SP, B_D)
    asm.str_d(0, SP, B_E)

    asm.movz(19, 0)  # iter = 0
    asm.ldr(20, S, ST_MAX_GE)

    asm.label("_br_loop")
    asm.cmp(19, 20)
    asm.b_cond("hs", "_br_done")
    asm.add_imm(19, 19, 1)

    # 1. If (fb > 0 && fc > 0) || (fb < 0 && fc < 0): c = a; fc = fa; d = e = b - a
    asm.ldr_d(0, SP, B_FB)
    asm.ldr_d(1, SP, B_FC)
    asm.fmul_d(2, 0, 1)
    asm.fcmp_d_zero(2)
    asm.b_cond("le", "_br_s2")
    asm.ldr_d(0, SP, B_A)
    asm.ldr_d(1, SP, B_FA)
    asm.str_d(0, SP, B_C)
    asm.str_d(1, SP, B_FC)
    asm.ldr_d(2, SP, B_B)
    asm.fsub_d(2, 2, 0)
    asm.str_d(2, SP, B_D)
    asm.str_d(2, SP, B_E)

    # 2. If |fc| < |fb|: swap b <-> c, a = old_b
    asm.label("_br_s2")
    asm.ldr_d(0, SP, B_FB)
    asm.ldr_d(1, SP, B_FC)
    asm.fabs_d(2, 0)
    asm.fabs_d(3, 1)
    asm.fcmp_d(3, 2)
    asm.b_cond("ge", "_br_s3")
    asm.ldr_d(4, SP, B_B)
    asm.ldr_d(5, SP, B_C)
    asm.str_d(4, SP, B_A)
    asm.str_d(5, SP, B_B)
    asm.str_d(4, SP, B_C)
    asm.str_d(0, SP, B_FA)
    asm.str_d(1, SP, B_FB)
    asm.str_d(0, SP, B_FC)

    # 3. Convergence check: tol1 = 2*eps*|b| + 0.5*tol_ge; xm = 0.5*(c - b)
    asm.label("_br_s3")
    asm.ldr_d(0, SP, B_B)
    asm.fabs_d(0, 0)
    asm.ldr_d_lit(1, "k_eps2")
    asm.ldr_d(2, S, ST_TOL_GE)
    asm.ldr_d_lit(3, "k_half")
    asm.fmul_d(2, 2, 3)  # 0.5 * tol_ge
    asm.fmadd_d(4, 0, 1, 2)  # tol1
    asm.str_d(4, SP, B_TOL1)

    asm.ldr_d(0, SP, B_C)
    asm.ldr_d(1, SP, B_B)
    asm.fsub_d(0, 0, 1)
    asm.fmul_d(5, 0, 3)  # xm = 0.5 * (c - b)
    asm.str_d(5, SP, B_XM)

    asm.fabs_d(6, 5)  # |xm|
    asm.fcmp_d(6, 4)
    asm.b_cond("le", "_br_converged")
    asm.ldr_d(0, SP, B_FB)
    asm.fcmp_d_zero(0)
    asm.b_cond("eq", "_br_converged")

    # 4. Try inverse quadratic interpolation / secant if |e| >= tol1 and |fa| > |fb|
    asm.ldr_d(0, SP, B_E)
    asm.fabs_d(0, 0)
    asm.fcmp_d(0, 4)  # |e| vs tol1
    asm.b_cond("lt", "_br_bisect")
    asm.ldr_d(0, SP, B_FA)
    asm.ldr_d(1, SP, B_FB)
    asm.fabs_d(2, 0)
    asm.fabs_d(3, 1)
    asm.fcmp_d(2, 3)  # |fa| vs |fb|
    asm.b_cond("le", "_br_bisect")

    # s = fb / fa in d6
    asm.fdiv_d(6, 1, 0)
    asm.ldr_d(0, SP, B_A)
    asm.ldr_d(1, SP, B_C)
    asm.fcmp_d(0, 1)
    asm.b_cond("ne", "_br_iqi")

    # Secant: p = 2*xm*s, q = 1 - s
    asm.ldr_d_lit(2, "k_two")
    asm.fmul_d(7, 2, 5)  # 2*xm
    asm.fmul_d(7, 7, 6)  # p
    asm.ldr_d_lit(2, "k_one")
    asm.fsub_d(16, 2, 6)  # q = 1 - s
    asm.b("_br_check_pq")

    # Inverse quadratic interpolation
    asm.label("_br_iqi")
    asm.ldr_d(0, SP, B_FA)
    asm.ldr_d(1, SP, B_FC)
    asm.ldr_d(2, SP, B_FB)
    asm.fdiv_d(16, 0, 1)  # q = fa / fc
    asm.fdiv_d(17, 2, 1)  # r = fb / fc
    asm.ldr_d_lit(3, "k_two")
    asm.fmul_d(7, 3, 5)  # 2*xm
    asm.fmul_d(7, 7, 16)  # 2*xm*q
    asm.fsub_d(18, 16, 17)  # q - r
    asm.fmul_d(7, 7, 18)  # 2*xm*q*(q - r)

    asm.ldr_d(0, SP, B_B)
    asm.ldr_d(1, SP, B_A)
    asm.fsub_d(0, 0, 1)  # b - a
    asm.ldr_d_lit(2, "k_one")
    asm.fsub_d(19, 17, 2)  # r - 1
    asm.fmsub_d(7, 0, 19, 7)  # 2*xm*q*(q-r) - (b-a)*(r-1)
    asm.fmul_d(7, 6, 7)  # p = s * (...)

    asm.fsub_d(16, 16, 2)  # q - 1
    asm.fsub_d(18, 6, 2)  # s - 1
    asm.fmul_d(16, 16, 19)  # (q - 1)*(r - 1)
    asm.fmul_d(16, 16, 18)  # q = (q - 1)*(r - 1)*(s - 1)

    asm.label("_br_check_pq")
    # If p > 0: q = -q; p = |p|
    asm.fcmp_d_zero(7)
    asm.b_cond("le", "_br_p_nonpos")
    asm.fneg_d(16, 16)
    asm.label("_br_p_nonpos")
    asm.fabs_d(7, 7)

    # min1 = 3*xm*q - |tol1*q|, min2 = |e*q|
    asm.ldr_d_lit(0, "k_three")
    asm.fmul_d(0, 0, 5)
    asm.fmul_d(0, 0, 16)  # 3*xm*q
    asm.fmul_d(1, 4, 16)  # tol1*q
    asm.fabs_d(1, 1)
    asm.fsub_d(0, 0, 1)  # min1
    asm.ldr_d(2, SP, B_E)
    asm.fmul_d(2, 2, 16)
    asm.fabs_d(2, 2)  # min2
    asm.fmin_d(0, 0, 2)  # min(min1, min2) (NaN-propagating)

    asm.fadd_d(1, 7, 7)  # 2*p
    asm.fcmp_d(1, 0)
    asm.b_cond("ge", "_br_bisect")

    # Accept interpolation: e = d; d = p / q
    asm.ldr_d(0, SP, B_D)
    asm.str_d(0, SP, B_E)
    asm.fdiv_d(1, 7, 16)
    asm.str_d(1, SP, B_D)
    asm.b("_br_step_b")

    # Bisection fallback: d = xm; e = xm
    asm.label("_br_bisect")
    asm.str_d(5, SP, B_D)
    asm.str_d(5, SP, B_E)

    # 6. a = b; fa = fb; update b
    asm.label("_br_step_b")
    asm.ldr_d(0, SP, B_B)
    asm.ldr_d(1, SP, B_FB)
    asm.str_d(0, SP, B_A)
    asm.str_d(1, SP, B_FA)

    asm.ldr_d(2, SP, B_D)
    asm.fabs_d(3, 2)
    asm.fcmp_d(3, 4)  # |d| vs tol1
    asm.b_cond("le", "_br_small_step")
    asm.fadd_d(0, 0, 2)
    asm.b("_br_eval_new_b")

    asm.label("_br_small_step")
    asm.fcmp_d_zero(5)  # xm >= 0 ? +tol1 : -tol1
    asm.fneg_d(3, 4)
    asm.fcsel_d(3, 4, 3, "ge")
    asm.fadd_d(0, 0, 3)

    asm.label("_br_eval_new_b")
    asm.str_d(0, SP, B_B)
    asm.bl("_eval_excess")
    asm.str_d(0, SP, B_FB)
    asm.b("_br_loop")

    asm.label("_br_converged")
    asm.movz(0, 1)
    asm.str(0, S, ST_GE_CONV)

    asm.label("_br_done")
    # Require Brent convergence
    asm.ldr(0, S, ST_GE_CONV)
    asm.cbnz(0, "_br_ge_conv_ok")
    emit_exit(asm, 8)
    asm.label("_br_ge_conv_ok")

    # Ensure State holds exact evaluation at final b
    asm.ldr_d(0, SP, B_B)
    asm.ldr_d(1, S, ST_CUR_R)
    asm.fcmp_d(0, 1)
    asm.b_cond("eq", "_br_chk_inner_conv")
    asm.bl("_eval_excess")

    # Require final equilibrium EGM and Young distribution convergence
    asm.label("_br_chk_inner_conv")
    asm.ldr(0, S, ST_EGM_CONV)
    asm.cbz(0, "_br_inner_fail")
    asm.ldr(0, S, ST_DIST_CONV)
    asm.cbnz(0, "_br_ret")
    asm.label("_br_inner_fail")
    emit_exit(asm, 8)

    asm.label("_br_ret")
    asm.add_imm(SP, SP, 96)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_compute_stats_subroutine(asm: Arm64Asm) -> None:
    """Compute exact Gini, top 10%/1% shares, constrained share, MPC distribution, Y*, C*
    and store all 18 fields into the current economy's result slot at x0.
    """
    asm.label("_compute_stats")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.mov(23, 0)  # x23 = result record ptr (144 bytes)

    asm.ldr(19, S, ST_N_A)
    asm.ldr(20, S, ST_N_Z)
    asm.ldr(21, S, ST_ROW_BYTES)
    asm.ldr(22, S, ST_AGRID_PTR)

    # 1. Marginal wealth distribution marg[i] = sum_j D[j, i] in NEON 2D
    asm.ldr(0, S, ST_D_PTR)
    asm.ldr(1, S, ST_MARG_PTR)
    asm.lsr_imm(2, 19, 1)
    asm.label("_st_m_init")
    asm.ldr_q_post(0, 0, 16)
    asm.str_q_post(0, 1, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_st_m_init")

    asm.movz(3, 1)  # j = 1
    asm.label("_st_m_j")
    asm.cmp(3, 20)
    asm.b_cond("hs", "_st_m_done")
    asm.ldr(1, S, ST_MARG_PTR)
    asm.lsr_imm(2, 19, 1)
    asm.label("_st_m_acc")
    asm.ldr_q_post(0, 0, 16)
    asm.ldr_q(1, 1, 0)
    asm.fadd_2d(1, 1, 0)
    asm.str_q_post(1, 1, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_st_m_acc")
    asm.add_imm(3, 3, 1)
    asm.b("_st_m_j")
    asm.label("_st_m_done")

    # 2. Exact Wealth Gini + Top 10% & Top 1% shares in one linear pass over marg[i]
    # Gini = 1 - (1 / A) * sum_i m[i] * (W_prev + W_next)
    asm.ldr(0, S, ST_MARG_PTR)
    asm.ldr_d(10, S, ST_CUR_A)  # d10 = A
    asm.ldr_d_lit(1, "k_zero")  # d1 = W_cum
    asm.ldr_d_lit(2, "k_zero")  # d2 = gini_sum
    asm.ldr_d_lit(3, "k_zero")  # d3 = F_cum
    asm.ldr_d_lit(11, "k_p90")  # d11 = 0.90
    asm.ldr_d_lit(12, "k_p99")  # d12 = 0.99
    asm.ldr_d_lit(13, "k_zero")  # d13 = top10
    asm.ldr_d_lit(14, "k_zero")  # d14 = top1
    asm.movz(4, 0)  # found_90 = 0
    asm.movz(5, 0)  # found_99 = 0
    asm.movz(6, 0)  # i = 0
    asm.label("_st_gini_loop")
    asm.ldr_d_reg_lsl3(4, 0, 6)  # m_i
    asm.ldr_d_reg_lsl3(5, 22, 6)  # a_i
    asm.fadd_d(6, 3, 4)  # F_next = F_cum + m_i
    asm.fmadd_d(7, 4, 5, 1)  # W_next = W_cum + m_i * a_i
    asm.fadd_d(16, 1, 7)  # W_cum + W_next
    asm.fmadd_d(2, 4, 16, 2)  # gini_sum += m_i * (W_cum + W_next)

    # Check 90th quantile
    asm.cbnz(4, "_st_chk99")
    asm.fcmp_d(6, 11)
    asm.b_cond("lt", "_st_chk99")
    asm.movz(4, 1)
    asm.fsub_d(16, 11, 3)  # 0.90 - F_cum
    asm.fmadd_d(16, 16, 5, 1)  # W(0.90) = W_cum + (0.90 - F_cum) * a_i
    asm.fdiv_d(16, 16, 10)
    asm.ldr_d_lit(17, "k_one")
    asm.fsub_d(13, 17, 16)  # top10 = 1 - W(0.90) / A

    # Check 99th quantile
    asm.label("_st_chk99")
    asm.cbnz(5, "_st_gini_next")
    asm.fcmp_d(6, 12)
    asm.b_cond("lt", "_st_gini_next")
    asm.movz(5, 1)
    asm.fsub_d(16, 12, 3)  # 0.99 - F_cum
    asm.fmadd_d(16, 16, 5, 1)  # W(0.99)
    asm.fdiv_d(16, 16, 10)
    asm.ldr_d_lit(17, "k_one")
    asm.fsub_d(14, 17, 16)  # top1 = 1 - W(0.99) / A

    asm.label("_st_gini_next")
    asm.fmov_d(3, 6)  # F_cum = F_next
    asm.fmov_d(1, 7)  # W_cum = W_next
    asm.add_imm(6, 6, 1)
    asm.cmp(6, 19)
    asm.b_cond("lo", "_st_gini_loop")

    asm.fdiv_d(2, 2, 10)
    asm.ldr_d_lit(17, "k_one")
    asm.fsub_d(2, 17, 2)  # d2 = gini
    asm.str_d(2, 23, 80)  # slot 10: gini
    asm.str_d(13, 23, 88)  # slot 11: top10
    asm.str_d(14, 23, 96)  # slot 12: top1

    # Mass at lowest asset grid node P(a == a_min) = marg[0]
    asm.ldr_d(15, 0, 0)
    asm.str_d(15, 23, 112)  # slot 14: mass_amin

    # True binding borrowing-constrained share P(a' <= a_min + 1e-12) = sum_{ap <= a_min+1e-12} D (NEON 2D)
    asm.ldr(0, S, ST_D_PTR)
    asm.ldr(1, S, ST_AP_PTR)
    asm.ldr_d(15, S, ST_AMIN)
    asm.ldr_d_lit(16, "k_constr_eps")
    asm.fadd_d(15, 15, 16)  # a_min + 1e-12 (immune to 1-ULP rounding on negative a_min)
    asm.dup_2d_elem0(15, 15)  # v15 = (a_min + 1e-12, a_min + 1e-12)
    asm.mul(2, 19, 20)
    asm.lsr_imm(2, 2, 1)
    asm.eor_v16b(5, 5, 5)
    asm.label("_st_constr_loop")
    asm.ldr_q_post(0, 0, 16)  # D
    asm.ldr_q_post(1, 1, 16)  # ap
    asm.fcmge_2d(4, 15, 1)  # mask: all-1s where (a_min + 1e-12) >= ap
    asm.and_v16b(4, 4, 0)  # D where binding, else 0.0
    asm.fadd_2d(5, 5, 4)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_st_constr_loop")
    asm.faddp_d(0, 5)
    asm.str_d(0, 23, 104)  # slot 13: constr = P(a' == a_min)

    # 3. Aggregate consumption C* = sum_{j, i} D[j, i] * c[j, i] in NEON 2D FMLA
    asm.ldr(0, S, ST_D_PTR)
    asm.ldr(1, S, ST_C_PTR)
    asm.mul(2, 19, 20)
    asm.lsr_imm(2, 2, 1)
    asm.eor_v16b(3, 3, 3)
    asm.label("_st_C_loop")
    asm.ldr_q_post(0, 0, 16)
    asm.ldr_q_post(1, 1, 16)
    asm.fmla_2d(3, 0, 1)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_st_C_loop")
    asm.faddp_d(0, 3)
    asm.str_d(0, 23, 72)  # slot 9: C_star

    # 4. Aggregate output Y* = K^alpha * L^(1 - alpha)
    asm.ldr_d(0, S, ST_CUR_K)
    asm.ldr_d(1, S, ST_ALPHA)
    asm.bl("_pow_f64")  # K^alpha
    asm.str_d(0, 23, 64)  # spill K^alpha to slot 8 across second _pow_f64 call
    asm.ldr_d(0, S, ST_LAGG)
    asm.ldr_d_lit(1, "k_one")
    asm.ldr_d(2, S, ST_ALPHA)
    asm.fsub_d(1, 1, 2)
    asm.bl("_pow_f64")  # L^(1-alpha)
    asm.ldr_d(1, 23, 64)
    asm.fmul_d(0, 0, 1)
    asm.str_d(0, 23, 64)  # slot 8: Y_star

    # 5. Exact MPC distribution mpc[j, i] = (c[j, i+1] - c[j, i]) / ((1+r)*(a[i+1] - a[i]))
    #    and mean_mpc = sum_{j, i} D[j, i] * mpc[j, i]
    asm.ldr_d(0, S, ST_CUR_R)
    asm.ldr_d_lit(1, "k_one")
    asm.fadd_d(0, 0, 1)
    asm.fdiv_d(10, 1, 0)  # d10 = 1 / (1 + r)

    asm.ldr(0, S, ST_C_PTR)  # c row
    asm.ldr(1, S, ST_MPC_PTR)  # mpc row
    asm.ldr(2, S, ST_D_PTR)  # D row
    asm.ldr_d_lit(11, "k_zero")  # d11 = mean_mpc sum
    asm.sub_imm(3, 19, 1)  # x3 = n_a - 1
    asm.movz(4, 0)  # j = 0
    asm.label("_st_mpc_j")
    asm.movz(5, 0)  # i = 0
    asm.label("_st_mpc_i")
    asm.add_imm(6, 5, 1)
    asm.ldr_d_reg_lsl3(0, 0, 5)  # c[i]
    asm.ldr_d_reg_lsl3(1, 0, 6)  # c[i+1]
    asm.ldr_d_reg_lsl3(2, 22, 5)  # a[i]
    asm.ldr_d_reg_lsl3(3, 22, 6)  # a[i+1]
    asm.fsub_d(1, 1, 0)  # dc
    asm.fsub_d(3, 3, 2)  # da
    asm.fdiv_d(1, 1, 3)  # dc / da
    asm.fmul_d(1, 1, 10)  # mpc[j, i]
    asm.str_d_reg_lsl3(1, 1, 5)
    asm.ldr_d_reg_lsl3(4, 2, 5)  # D[j, i]
    asm.fmadd_d(11, 4, 1, 11)
    asm.add_imm(5, 5, 1)
    asm.cmp(5, 3)
    asm.b_cond("lo", "_st_mpc_i")

    # Last point i = n_a - 1: copy mpc[j, n_a - 2] (still in d1!)
    asm.str_d_reg_lsl3(1, 1, 3)
    asm.ldr_d_reg_lsl3(4, 2, 3)
    asm.fmadd_d(11, 4, 1, 11)

    asm.add(0, 0, 21)
    asm.add(1, 1, 21)
    asm.add(2, 2, 21)
    asm.add_imm(4, 4, 1)
    asm.cmp(4, 20)
    asm.b_cond("lo", "_st_mpc_j")

    asm.str_d(11, 23, 120)  # slot 15: mean_mpc

    # 6. Populate remaining result record slots
    asm.ldr(0, S, ST_ECON_IDX)
    asm.str(0, 23, 0)  # slot 0: econ_idx (u64)
    asm.ldr_d(0, S, ST_GAMMA)
    asm.str_d(0, 23, 8)  # slot 1: gamma
    asm.ldr_d(0, S, ST_AMIN)
    asm.str_d(0, 23, 16)  # slot 2: a_min
    asm.ldr_d(0, S, ST_CUR_R)
    asm.str_d(0, 23, 24)  # slot 3: r_star
    asm.ldr_d(0, S, ST_CUR_W)
    asm.str_d(0, 23, 32)  # slot 4: w_star
    asm.ldr_d(0, S, ST_CUR_K)
    asm.str_d(0, 23, 40)  # slot 5: K_star
    asm.ldr_d(0, S, ST_CUR_A)
    asm.str_d(0, 23, 48)  # slot 6: A_star
    asm.ldr_d(0, S, ST_CUR_EX)
    asm.str_d(0, 23, 56)  # slot 7: excess
    asm.ldr(0, S, ST_GE_EVALS)
    asm.str(0, 23, 128)  # slot 16: ge_iters (u64)
    asm.ldr(0, S, ST_EGM_ITERS)
    asm.str(0, 23, 136)  # slot 17: egm_iters (u64)
    asm.ldr(0, S, ST_DIST_ITERS)
    asm.str(0, 23, 144)  # slot 18: dist_iters (u64)
    asm.ldr(0, S, ST_NONCONV_EVALS)
    asm.str(0, 23, 152)  # slot 19: inter_nonconv (u64)

    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_lit_write(asm: Arm64Asm, lbl: str, text: bytes) -> None:
    asm.add_rodata(lbl, text, align=4)
    asm.movz(0, 1)
    asm.adr(1, lbl)
    asm.mov_imm64(2, len(text))
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)


def emit_memcpy_neons_subroutine(asm: Arm64Asm) -> None:
    """Copy x2 bytes (multiple of 16) from x1 to x0 using 128-bit NEON loads/stores."""
    asm.label("_memcpy_16")
    asm.lsr_imm(2, 2, 4)
    asm.cbz(2, "_mc16_done")
    asm.label("_mc16_loop")
    asm.ldr_q_post(0, 1, 16)
    asm.str_q_post(0, 0, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_mc16_loop")
    asm.label("_mc16_done")
    asm.ret()


def _emit_chk_finite(asm: Arm64Asm, dreg: int, fail_lbl: str) -> None:
    """Jump to fail_lbl if scalar FP64 register dreg is NaN or +/-Inf (clobbers x16)."""
    asm.fmov_x_d(16, dreg)
    asm.ubfx(16, 16, 52, 11)
    asm.cmp_imm(16, 0x7FF)
    asm.b_cond("eq", fail_lbl)


def emit_main(asm: Arm64Asm) -> None:
    """Entry point _start (LC_MAIN: x0 = argc, x1 = argv). Zero mov x*, sp in prologue!"""
    asm.label("_start")
    # Save argc/argv into callee-saved x19/x20 immediately (NO mov x*, sp!)
    asm.mov(19, 0)  # argc
    asm.mov(20, 1)  # argv

    # Require argc >= 2
    asm.cmp_imm(19, 2)
    asm.b_cond("ge", "_args_ok")
    emit_exit(asm, 1)
    asm.label("_args_ok")

    # Open & mmap input file argv[1] (min size = 96 bytes); returns x0 = in_ptr, x1 = file_size
    asm.ldr(0, 20, 8)  # argv[1]
    asm.movz(1, 96)
    asm.bl("_open_mmap_ro")
    asm.mov(21, 0)  # x21 = in_ptr
    asm.mov(27, 1)  # x27 = file_size

    # Verify magic == EGMSIL01
    asm.ldr(2, 21, 0)
    asm.mov_imm64(3, MAGIC)
    asm.cmp(2, 3)
    asm.b_cond("ne", "_bad_input")

    # Read & validate header dimensions: n_econ >= 1, n_a >= 4 even, n_z >= 2, max_iters >= 1
    asm.ldr(22, 21, 8)  # n_econ
    asm.ldr(23, 21, 16)  # n_a
    asm.ldr(24, 21, 24)  # n_z

    asm.cbz(22, "_bad_input")
    asm.mov_imm64(3, 1_000_000)
    asm.cmp(22, 3)
    asm.b_cond("hi", "_bad_input")

    asm.cmp_imm(23, 4)
    asm.b_cond("lo", "_bad_input")
    asm.tbnz(23, 0, "_bad_input")  # require n_a even for 128-bit NEON 2D
    asm.cmp(23, 3)
    asm.b_cond("hi", "_bad_input")

    asm.cmp_imm(24, 2)
    asm.b_cond("lo", "_bad_input")
    asm.mov_imm64(3, 65_536)
    asm.cmp(24, 3)
    asm.b_cond("hi", "_bad_input")

    # max_egm, max_dist, max_ge must all be >= 1
    for hdr_off in (32, 40, 48):
        asm.ldr(0, 21, hdr_off)
        asm.cbz(0, "_bad_input")

    # Tolerances at +64, +72, +80 must all be finite and > 0.0
    for tol_off in (64, 72, 80):
        asm.ldr_d(0, 21, tol_off)
        _emit_chk_finite(asm, 0, "_bad_input")
        asm.fcmp_d_zero(0)
        asm.b_cond("le", "_bad_input")

    # Overflow-checked exact payload size check:
    # expected = 96 + (2*n_z + n_z*n_z)*8 + n_econ * (96 + n_a*8)
    asm.umulh(1, 24, 24)
    asm.cbnz(1, "_bad_input")
    asm.mul(0, 24, 24)  # n_z * n_z
    asm.lsl_imm(1, 24, 1)  # 2 * n_z
    asm.adds(0, 0, 1)
    asm.b_cond("cs", "_bad_input")
    asm.movz(2, 8)
    asm.umulh(1, 0, 2)
    asm.cbnz(1, "_bad_input")
    asm.mul(0, 0, 2)  # (n_z^2 + 2*n_z) * 8
    asm.movz(2, 96)
    asm.adds(0, 0, 2)
    asm.b_cond("cs", "_bad_input")  # 96 + markov_bytes
    asm.lsl_imm(3, 23, 3)  # n_a * 8
    asm.add_imm(3, 3, 96)  # 96 + n_a * 8
    asm.umulh(1, 22, 3)
    asm.cbnz(1, "_bad_input")
    asm.mul(3, 22, 3)  # n_econ * (96 + n_a * 8)
    asm.adds(0, 0, 3)
    asm.b_cond("cs", "_bad_input")  # exact expected byte length
    asm.cmp(27, 0)
    asm.b_cond("ne", "_bad_input")

    # Validate shared Markov arrays (z_grid > 0, pi_stat >= 0, P >= 0; all finite)
    asm.add_imm(8, 21, 96)  # x8 = z_grid
    asm.mov(9, 24)
    asm.label("_val_z_loop")
    asm.ldr_d_post(0, 8, 8)
    _emit_chk_finite(asm, 0, "_bad_input")
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_bad_input")
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_val_z_loop")

    # pi_stat[n_z] and P[n_z * n_z] are contiguous right after z_grid: all finite & >= 0
    asm.mul(9, 24, 24)
    asm.add(9, 9, 24)  # n_z + n_z^2
    asm.label("_val_piP_loop")
    asm.ldr_d_post(0, 8, 8)
    _emit_chk_finite(asm, 0, "_bad_input")
    asm.fcmp_d_zero(0)
    asm.b_cond("lt", "_bad_input")
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_val_piP_loop")

    # Validate all per-economy parameters & strictly increasing a_grid BEFORE allocation/timing
    # x8 now points to econ[0]
    asm.ldr_d_lit(10, "k_one")
    asm.movz(9, 0)
    asm.label("_val_econ_loop")
    # Check 9 parameters finite: beta, gamma, alpha, delta, a_min, a_max, r_lo, r_hi, L_agg
    for k in range(9):
        asm.ldr_d(k, 8, k * 8)
        _emit_chk_finite(asm, k, "_bad_input")
    # 0 < beta < 1
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_bad_input")
    asm.fcmp_d(0, 10)
    asm.b_cond("ge", "_bad_input")
    # gamma > 0
    asm.fcmp_d_zero(1)
    asm.b_cond("le", "_bad_input")
    # 0 < alpha < 1
    asm.fcmp_d_zero(2)
    asm.b_cond("le", "_bad_input")
    asm.fcmp_d(2, 10)
    asm.b_cond("ge", "_bad_input")
    # delta >= 0
    asm.fcmp_d_zero(3)
    asm.b_cond("lt", "_bad_input")
    # a_max > a_min
    asm.fcmp_d(5, 4)
    asm.b_cond("le", "_bad_input")
    # r_lo < r_hi and r_lo + delta > 0
    asm.fcmp_d(7, 6)
    asm.b_cond("le", "_bad_input")
    asm.fadd_d(11, 6, 3)
    _emit_chk_finite(asm, 11, "_bad_input")
    asm.fcmp_d_zero(11)
    asm.b_cond("le", "_bad_input")
    # L_agg > 0
    asm.fcmp_d_zero(8)
    asm.b_cond("le", "_bad_input")

    # Validate a_grid[0..n_a-1]: finite, a_grid[0] == a_min, strictly increasing, a_grid[-1] == a_max
    asm.add_imm(10, 8, 96)  # x10 = a_grid
    asm.ldr_d_post(11, 10, 8)  # d11 = prev = a_grid[0]
    _emit_chk_finite(asm, 11, "_bad_input")
    asm.fcmp_d(11, 4)  # a_grid[0] == a_min
    asm.b_cond("ne", "_bad_input")
    asm.sub_imm(11, 23, 1)  # n_a - 1 remaining elements
    asm.label("_val_agrid_loop")
    asm.ldr_d_post(12, 10, 8)  # d12 = curr
    _emit_chk_finite(asm, 12, "_bad_input")
    asm.fcmp_d(12, 11)  # curr > prev
    asm.b_cond("le", "_bad_input")
    asm.fmov_d(11, 12)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", "_val_agrid_loop")
    asm.fcmp_d(11, 5)  # a_grid[n_a - 1] == a_max
    asm.b_cond("ne", "_bad_input")

    asm.mov(8, 10)  # x8 advances to next economy record
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 22)
    asm.b_cond("lo", "_val_econ_loop")

    # Overflow-checked EXACT arena size accounting for quadratic n_z^2 PT storage:
    # 1024 + align16(n_z^2*8) + 13*grid_bytes + align16(grid_bytes/2) + 3*row_bytes + n_econ*RES_STRIDE
    asm.umulh(1, 23, 24)
    asm.cbnz(1, "_bad_input")
    asm.mul(25, 23, 24)  # n_a * n_z
    asm.movz(2, 8)
    asm.umulh(1, 25, 2)
    asm.cbnz(1, "_bad_input")
    asm.mul(25, 25, 2)  # x25 = grid_bytes = n_a * n_z * 8

    asm.movz(1, 1024)  # header
    # + align16(n_z * n_z * 8)
    asm.mul(2, 24, 24)
    asm.lsl_imm(2, 2, 3)
    asm.add_imm(2, 2, 15)
    asm.lsr_imm(2, 2, 4)
    asm.lsl_imm(2, 2, 4)
    asm.adds(1, 1, 2)
    asm.b_cond("cs", "_bad_input")
    # + 13 * grid_bytes
    asm.movz(3, 13)
    asm.umulh(4, 25, 3)
    asm.cbnz(4, "_bad_input")
    asm.mul(2, 25, 3)
    asm.adds(1, 1, 2)
    asm.b_cond("cs", "_bad_input")
    # + align16(grid_bytes // 2)
    asm.lsr_imm(2, 25, 1)
    asm.add_imm(2, 2, 15)
    asm.lsr_imm(2, 2, 4)
    asm.lsl_imm(2, 2, 4)
    asm.adds(1, 1, 2)
    asm.b_cond("cs", "_bad_input")
    # + 3 * row_bytes
    asm.lsl_imm(2, 23, 3)
    asm.movz(3, 3)
    asm.mul(2, 2, 3)
    asm.adds(1, 1, 2)
    asm.b_cond("cs", "_bad_input")
    # + n_econ * RES_STRIDE
    asm.movz(3, RES_STRIDE)
    asm.umulh(4, 22, 3)
    asm.cbnz(4, "_bad_input")
    asm.mul(2, 22, 3)
    asm.adds(1, 1, 2)
    asm.b_cond("cs", "_bad_input")
    # Round up to 16 KiB page boundary
    asm.mov_imm64(2, 16383)
    asm.adds(1, 1, 2)
    asm.b_cond("cs", "_bad_input")
    asm.lsr_imm(1, 1, 14)
    asm.lsl_imm(1, 1, 14)  # page-aligned exact arena size in x1

    # Allocate anonymous RW arena -> x28 (S); exits 3 on mmap error
    emit_mmap_anon(asm, 1, S)
    asm.b("_arena_ready")

    asm.label("_bad_input")
    emit_exit(asm, 2)

    asm.label("_arena_ready")

    # Populate State header fields
    asm.str(21, S, ST_IN_PTR)
    # Optional argv[2] output path
    asm.movz(0, 0)
    asm.cmp_imm(19, 3)
    asm.b_cond("lt", "_no_out_arg")
    asm.ldr(0, 20, 16)
    asm.label("_no_out_arg")
    asm.str(0, S, ST_OUT_PATH)

    asm.str(22, S, ST_N_ECON)
    asm.str(23, S, ST_N_A)
    asm.str(24, S, ST_N_Z)
    asm.ldr(0, 21, 32)
    asm.str(0, S, ST_MAX_EGM)
    asm.ldr(0, 21, 40)
    asm.str(0, S, ST_MAX_DIST)
    asm.ldr(0, 21, 48)
    asm.str(0, S, ST_MAX_GE)

    asm.lsl_imm(0, 23, 3)  # row_bytes = n_a * 8
    asm.str(0, S, ST_ROW_BYTES)
    asm.str(25, S, ST_GRID_BYTES)

    # inv_n_a = 1.0 / float(n_a)
    asm.ucvtf_d_x(0, 23)
    asm.ldr_d_lit(1, "k_one")
    asm.fdiv_d(0, 1, 0)
    asm.str_d(0, S, ST_INV_NA)

    # Tolerances at in_ptr + 64
    asm.ldr_d(0, 21, 64)
    asm.str_d(0, S, ST_TOL_EGM)
    asm.ldr_d(0, 21, 72)
    asm.str_d(0, S, ST_TOL_DIST)
    asm.ldr_d(0, 21, 80)
    asm.str_d(0, S, ST_TOL_GE)

    # Input pointers: z_ptr, pi_ptr, P_ptr, econ0_ptr
    asm.add_imm(0, 21, 96)  # z_ptr
    asm.str(0, S, ST_Z_PTR)
    asm.add(0, 0, 24, shift_lsl=3)  # pi_ptr
    asm.str(0, S, ST_PI_PTR)
    asm.add(0, 0, 24, shift_lsl=3)  # P_ptr
    asm.str(0, S, ST_P_PTR)
    asm.mul(1, 24, 24)
    asm.add(26, 0, 1, shift_lsl=3)  # x26 = cursor to econ[0] record in input file!

    # Carve 16-byte-aligned scratch buffers inside arena starting at S + 1024
    asm.add_imm(10, S, 1024)
    # PT_ptr (n_z * n_z * 8, rounded up to 16)
    asm.str(10, S, ST_PT_PTR)
    asm.mul(11, 24, 24)
    asm.lsl_imm(11, 11, 3)
    asm.add_imm(11, 11, 15)
    asm.lsr_imm(11, 11, 4)
    asm.lsl_imm(11, 11, 4)
    asm.add(10, 10, 11)

    # Grid-sized buffers (all multiples of 16 since n_a is even!)
    for st_off in (
        ST_C_PTR,
        ST_CNEW_PTR,
        ST_UP_PTR,
        ST_AP_PTR,
        ST_D_PTR,
        ST_DNEW_PTR,
        ST_M_PTR,
        ST_LWHI_PTR,
        ST_MPC_PTR,
        ST_SNAP_C,
        ST_SNAP_AP,
        ST_SNAP_D,
        ST_SNAP_MPC,
    ):
        asm.str(10, S, st_off)
        asm.add(10, 10, 25)

    # lot_idx (uint32[n_z * n_a], bytes = grid_bytes / 2, rounded up to 16)
    asm.str(10, S, ST_LIDX_PTR)
    asm.lsr_imm(11, 25, 1)
    asm.add_imm(11, 11, 15)
    asm.lsr_imm(11, 11, 4)
    asm.lsl_imm(11, 11, 4)
    asm.add(10, 10, 11)

    # Row-sized buffers (c_endo, a_endo, marg)
    asm.lsl_imm(12, 23, 3)  # row_bytes
    for st_off in (ST_CENDO_PTR, ST_AENDO_PTR, ST_MARG_PTR):
        asm.str(10, S, st_off)
        asm.add(10, 10, 12)

    # Results array (n_econ * RES_STRIDE)
    asm.str(10, S, ST_RES_PTR)

    # Precompute PT[j', j] = P[j, j']
    asm.ldr(0, S, ST_P_PTR)
    asm.ldr(1, S, ST_PT_PTR)
    asm.movz(2, 0)  # j = 0
    asm.label("_tr_j")
    asm.movz(3, 0)  # j' = 0
    asm.label("_tr_jp")
    asm.mul(4, 2, 24)
    asm.add(4, 4, 3)  # j * n_z + j'
    asm.ldr_d_reg_lsl3(0, 0, 4)
    asm.mul(5, 3, 24)
    asm.add(5, 5, 2)  # j' * n_z + j
    asm.str_d_reg_lsl3(0, 1, 5)
    asm.add_imm(3, 3, 1)
    asm.cmp(3, 24)
    asm.b_cond("lo", "_tr_jp")
    asm.add_imm(2, 2, 1)
    asm.cmp(2, 24)
    asm.b_cond("lo", "_tr_j")

    # ---- Start Monotonic Hardware Compute Timer (cntfrq_el0 + isb + cntvct_el0) ----
    asm.mrs_cntfrq(0)
    asm.str(0, S, ST_CNTFRQ)
    asm.isb()
    asm.mrs_cntvct(0)
    asm.str(0, S, ST_TSTART)

    # ---- Solve All Economies (x19 = econ_idx = 0 .. n_econ - 1) ----
    asm.movz(19, 0)
    asm.label("_econ_loop")
    asm.str(19, S, ST_ECON_IDX)

    # Load per-economy parameters from x26 (96 bytes = 12 x f64)
    for k, st_off in enumerate(
        (ST_BETA, ST_GAMMA, ST_ALPHA, ST_DELTA, ST_AMIN, ST_AMAX, ST_RLO, ST_RHI, ST_LAGG)
    ):
        asm.ldr_d(0, 26, k * 8)
        asm.str_d(0, S, st_off)

    # a_grid_ptr = x26 + 96
    asm.add_imm(0, 26, 96)
    asm.str(0, S, ST_AGRID_PTR)
    # Advance x26 to next economy record: x26 += 96 + row_bytes
    asm.ldr(1, S, ST_ROW_BYTES)
    asm.add(26, 0, 1)

    # Derived economy constants: gamma_mode, neg_gamma, neg_inv_gamma, inv_one_minus_alpha
    asm.ldr_d(0, S, ST_GAMMA)
    asm.fneg_d(1, 0)
    asm.str_d(1, S, ST_NEGG)
    asm.ldr_d_lit(2, "k_one")
    asm.fdiv_d(3, 2, 1)  # -1 / gamma
    asm.str_d(3, S, ST_NEGINVG)

    asm.movz(2, 0)  # default general gamma_mode = 0
    asm.ldr_d_lit(3, "k_two")
    asm.fcmp_d(0, 3)
    asm.b_cond("ne", "_chk_g1")
    asm.movz(2, 2)
    asm.b("_gmode_set")
    asm.label("_chk_g1")
    asm.ldr_d_lit(3, "k_one")
    asm.fcmp_d(0, 3)
    asm.b_cond("ne", "_gmode_set")
    asm.movz(2, 1)
    asm.label("_gmode_set")
    asm.str(2, S, ST_GMODE)

    asm.ldr_d_lit(2, "k_one")
    asm.ldr_d(3, S, ST_ALPHA)
    asm.fsub_d(3, 2, 3)
    asm.fdiv_d(3, 2, 3)  # 1 / (1 - alpha)
    asm.str_d(3, S, ST_INV1MA)

    # Reset per-economy counters
    asm.movz(0, 0)
    asm.str(0, S, ST_GE_EVALS)
    asm.str(0, S, ST_EGM_ITERS)
    asm.str(0, S, ST_DIST_ITERS)
    asm.str(0, S, ST_NONCONV_EVALS)

    # Solve full Aiyagari GE via safeguarded Brent
    asm.bl("_brent_ge")

    # Compute exact distributional stats into res_ptr + econ_idx * RES_STRIDE
    asm.ldr(0, S, ST_RES_PTR)
    asm.movz(1, RES_STRIDE)
    asm.madd(0, 19, 1, 0)
    asm.bl("_compute_stats")

    # If econ_idx == 0 and out_path != 0, snapshot c, ap, D, mpc for post-timer dump
    asm.cbnz(19, "_econ_next")
    asm.ldr(0, S, ST_OUT_PATH)
    asm.cbz(0, "_econ_next")
    for dst_off, src_off in (
        (ST_SNAP_C, ST_C_PTR),
        (ST_SNAP_AP, ST_AP_PTR),
        (ST_SNAP_D, ST_D_PTR),
        (ST_SNAP_MPC, ST_MPC_PTR),
    ):
        asm.ldr(0, S, dst_off)
        asm.ldr(1, S, src_off)
        asm.ldr(2, S, ST_GRID_BYTES)
        asm.bl("_memcpy_16")

    asm.label("_econ_next")
    asm.add_imm(19, 19, 1)
    asm.cmp(19, 22)
    asm.b_cond("lo", "_econ_loop")

    # ---- Stop Monotonic Hardware Compute Timer (PURE COMPUTE-ONLY) ----
    asm.isb()
    asm.mrs_cntvct(0)
    asm.str(0, S, ST_TEND)

    # ---- Optional Policy Binary Dump (economy 0: c, ap, D, mpc contiguous) ----
    asm.ldr(0, S, ST_OUT_PATH)
    asm.cbz(0, "_skip_dump")
    asm.ldr(1, S, ST_SNAP_C)  # snap_c, snap_ap, snap_d, snap_mpc are contiguous!
    asm.ldr(2, S, ST_GRID_BYTES)
    asm.lsl_imm(2, 2, 2)  # 4 * grid_bytes
    asm.bl("_write_file")
    asm.label("_skip_dump")

    # ---- Print 17-Digit FP64 Results to stdout (zero libc) ----
    asm.ldr(20, S, ST_RES_PTR)  # x20 = current result record
    asm.movz(19, 0)
    asm.label("_print_loop")
    _emit_lit_write(asm, "_s_econ", b"ECON ")
    asm.ldr(0, 20, 0)
    asm.bl("_print_u64")

    f64_fields = [
        ("_s_gamma", b" gamma=", 8),
        ("_s_amin", b" a_min=", 16),
        ("_s_rstar", b" r_star=", 24),
        ("_s_wstar", b" w_star=", 32),
        ("_s_Kstar", b" K_star=", 40),
        ("_s_Astar", b" A_star=", 48),
        ("_s_ex", b" excess=", 56),
        ("_s_Ystar", b" Y_star=", 64),
        ("_s_Cstar", b" C_star=", 72),
        ("_s_gini", b" gini=", 80),
        ("_s_top10", b" top10=", 88),
        ("_s_top1", b" top1=", 96),
        ("_s_constr", b" constr=", 104),
        ("_s_mass_amin", b" mass_amin=", 112),
        ("_s_mpc", b" mean_mpc=", 120),
    ]
    for lbl, txt, off in f64_fields:
        _emit_lit_write(asm, lbl, txt)
        asm.ldr_d(0, 20, off)
        asm.bl("_print_f64_17")

    u64_fields = [
        ("_s_geit", b" ge_iters=", 128),
        ("_s_egmit", b" egm_iters=", 136),
        ("_s_distit", b" dist_iters=", 144),
        ("_s_nonconv", b" inter_nonconv=", 152),
    ]
    for lbl, txt, off in u64_fields:
        _emit_lit_write(asm, lbl, txt)
        asm.ldr(0, 20, off)
        asm.bl("_print_u64")

    _emit_lit_write(asm, "_s_nl1", b"\n")
    asm.add_imm(20, 20, RES_STRIDE)
    asm.add_imm(19, 19, 1)
    asm.cmp(19, 22)
    asm.b_cond("lo", "_print_loop")

    # ---- Print Monotonic Hardware Compute Timing ----
    asm.ldr(21, S, ST_TEND)
    asm.ldr(22, S, ST_TSTART)
    asm.sub(21, 21, 22)  # x21 = ticks
    asm.ldr(22, S, ST_CNTFRQ)  # x22 = freq_hz

    asm.ucvtf_d_x(0, 21)  # ticks
    asm.ucvtf_d_x(1, 22)  # freq_hz
    asm.fdiv_d(2, 0, 1)  # seconds
    asm.ldr_d_lit(3, "k_1e3")
    asm.fmul_d(8, 2, 3)  # d8 = compute_ms
    asm.ldr_d_lit(3, "k_1e9")
    asm.fmul_d(9, 2, 3)
    asm.fcvtzs_x_d(23, 9)  # x23 = compute_ns

    _emit_lit_write(asm, "_s_tim_ms", b"TIMING compute_ms=")
    asm.fmov_d(0, 8)
    asm.bl("_print_f64_17")
    _emit_lit_write(asm, "_s_tim_ns", b" compute_ns=")
    asm.mov(0, 23)
    asm.bl("_print_u64")
    _emit_lit_write(asm, "_s_tim_tk", b" ticks=")
    asm.mov(0, 21)
    asm.bl("_print_u64")
    _emit_lit_write(asm, "_s_tim_fq", b" freq_hz=")
    asm.mov(0, 22)
    asm.bl("_print_u64")
    _emit_lit_write(asm, "_s_nl2", b"\n")

    emit_exit(asm, 0)


def build() -> dict:
    asm = Arm64Asm()
    _add_rodata_constants(asm)
    emit_main(asm)
    emit_assert_finite_d0_subroutine(asm)
    emit_pow_2d_subroutine(asm)
    emit_pow_2d_array_subroutine(asm)
    emit_pow_f64_subroutine(asm)
    emit_solve_egm_subroutine(asm)
    emit_solve_young_dist_subroutine(asm)
    emit_eval_excess_subroutine(asm)
    emit_brent_ge_subroutine(asm)
    emit_compute_stats_subroutine(asm)
    emit_memcpy_neons_subroutine(asm)
    emit_print_f64_17_subroutine(asm)
    emit_print_u64_subroutine(asm)
    emit_open_lseek_mmap_ro_subroutine(asm)
    emit_write_file_subroutine(asm)

    raw_bytes, code_len = asm.assemble()
    info = emit_macho_arm64(raw_bytes, code_len, DIST_BIN, identifier="egm_arm64")
    print(
        f"Built {info['binary']}: {info['total_bytes']} bytes "
        f"({info['code_bytes']} B code = {info['instruction_count']} insns, "
        f"{info['rodata_bytes']} B rodata, sha256={info['sha256'][:16]}...)"
    )
    return info


if __name__ == "__main__":
    build()
