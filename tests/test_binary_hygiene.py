"""Gate 2: Binary hygiene, codesign, full-disassembly NEON/reg31 audit, and zero-leak scan."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM64_BIN = ROOT / "dist" / "egm_arm64"
MANIFEST = ROOT / "data" / "manifest.json"

PRIVATE_PATH_RE = re.compile(r"/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
ALLOWED_EMAIL_DOMAINS = {"users.noreply.github.com"}

NEON_OP_RE = re.compile(
    r"\b(fmla|fmls|fmul|fadd|fsub|fdiv|fsqrt|fabs|fmax|fmin|fmaxp|faddp|"
    r"dup|fcmge|fcmeq|bsl|fcvtns|scvtf|shl|ushr|add|sub|and|orr|eor|mov)\.(2d|16b)\b"
)
SP_MOV_RE = re.compile(r"\bmov\s+x\d+,\s*sp\b")
XZR_MOV_RE = re.compile(r"\bmov\s+x\d+,\s*xzr\b")
UNSAFE_FMAXNM_RE = re.compile(r"\bf(max|min)nm\b")

TEXT_SUFFIXES = {".py", ".c", ".h", ".sh", ".md", ".json", ".toml", ".txt", ".yml", ".yaml"}


def test_binary_exists_and_size_under_64kib() -> None:
    assert ARM64_BIN.exists(), f"Missing binary: {ARM64_BIN}"
    size = ARM64_BIN.stat().st_size
    assert 4096 < size <= 65536, f"Binary size {size} B exceeds 65,536 B ceiling"


def test_zero_undefined_symbols() -> None:
    proc = subprocess.run(["nm", "-u", str(ARM64_BIN)], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, f"nm -u failed with rc={proc.returncode}: {proc.stderr}"
    assert proc.stdout.strip() == "", f"Found undefined symbols:\n{proc.stdout}"


def test_codesign_valid() -> None:
    proc = subprocess.run(["codesign", "-vvv", str(ARM64_BIN)], capture_output=True, text=True, check=True)
    combined = proc.stdout + proc.stderr
    assert "valid on disk" in combined
    assert "satisfies its Designated Requirement" in combined


def test_full_disassembly_neon_reg31_and_nan_safety() -> None:
    disasm = subprocess.check_output(["otool", "-tvj", str(ARM64_BIN)], text=True)
    neon_matches = NEON_OP_RE.findall(disasm)
    assert len(neon_matches) >= 200, f"Expected >= 200 NEON vector ops, found {len(neon_matches)}"

    # Verify NaN-propagating fmax/fmin are used everywhere (zero silent NaN-swallowing fmaxnm/fminnm)
    assert not UNSAFE_FMAXNM_RE.search(disasm), "Unsafe fmaxnm/fminnm found in disassembly"

    # Scan the ENTIRE disassembly for register-31 misuse
    insn_lines = [ln for ln in disasm.splitlines() if re.match(r"^[0-9a-f]{16}\s+[0-9a-f]{8}\s+", ln)]
    assert len(insn_lines) >= 1500
    full_insns = "\n".join(insn_lines)

    # Zero `mov x*, xzr` anywhere in the entire binary
    assert not XZR_MOV_RE.search(full_insns), "Unexpected `mov x*, xzr` found in disassembly"

    # Zero `mov x*, sp` in entry prologue (first 25 instructions)
    prologue = "\n".join(insn_lines[:25])
    assert not SP_MOV_RE.search(prologue), f"Forbidden `mov x*, sp` in entry prologue:\n{prologue}"

    # Across the entire binary, only the 2 intentional stack-buffer ADD #0 (`mov x*, sp`) in _print_f64_17
    sp_mov_lines = [ln for ln in insn_lines if SP_MOV_RE.search(ln)]
    assert len(sp_mov_lines) == 2, (
        f"Expected exactly 2 stack-buffer `mov x*, sp` instructions in _print_f64_17, found {len(sp_mov_lines)}:\n"
        + "\n".join(sp_mov_lines)
    )
    for ln in sp_mov_lines:
        # Must be encoded as ADD Xd, SP, #0 (0x910003e0 | rd), never ORR Xd, XZR, X31
        word = int(ln.split()[1], 16)
        assert (word & 0xFFFFFFE0) == 0x910003E0, f"Non-ADD encoding for mov x*, sp: {ln}"

    assert "CNTVCT_EL0" in disasm and "CNTFRQ_EL0" in disasm, "Missing monotonic hardware timer reads"


def test_no_private_paths_emails_or_github_workflows() -> None:
    workflows_dir = ROOT / ".github" / "workflows"
    assert not workflows_dir.exists(), "Forbidden .github/workflows directory present"

    leaks: list[str] = []
    for path in ROOT.rglob("*"):
        if ".git" in path.parts or "__pycache__" in path.parts or ".pytest_cache" in path.parts:
            continue
        if path.is_file() and (path.suffix in TEXT_SUFFIXES or path.name == ".gitattributes"):
            text = path.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), 1):
                if path.resolve() == pathlib.Path(__file__).resolve() and (
                    "PRIVATE_PATH_RE" in line or "EMAIL_RE" in line or "ALLOWED_EMAIL_DOMAINS" in line
                ):
                    continue
                if PRIVATE_PATH_RE.search(line):
                    leaks.append(f"PATH {path.relative_to(ROOT)}:{lineno}: {line.strip()}")
                for em in EMAIL_RE.findall(line):
                    domain = em.rsplit("@", 1)[-1].lower()
                    if domain not in ALLOWED_EMAIL_DOMAINS:
                        leaks.append(f"EMAIL {path.relative_to(ROOT)}:{lineno}: {em}")
    assert not leaks, "Private path or personal email leak detected:\n" + "\n".join(leaks)


def test_data_manifest_checksums_and_provenance() -> None:
    meta = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert meta["data_provenance"] == "PUBLISHED_THEORETICAL_CALIBRATION"
    assert len(meta["citations"]) >= 4
    for name, art in meta["artifacts"].items():
        p = ROOT / art["file"]
        assert p.exists(), f"Missing artifact {name}: {p}"
        raw = p.read_bytes()
        assert len(raw) == art["bytes"]
        assert hashlib.sha256(raw).hexdigest() == art["sha256"]
