"""Gate 2: Binary hygiene, codesign, NEON opcode audit, and zero-private-path leak scan."""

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
NEON_OP_RE = re.compile(
    r"\b(fmla|fmls|fmul|fadd|fsub|fdiv|fsqrt|fabs|fmaxnm|fminnm|fmaxp|faddp|dup|fcmge|bsl|fcvtns|scvtf|shl|ushr)\.(2d|16b)\b"
)
PROLOGUE_SP_MOV_RE = re.compile(r"\bmov\s+x\d+,\s*sp\b")

TEXT_SUFFIXES = {".py", ".c", ".h", ".sh", ".md", ".json", ".toml", ".txt", ".yml", ".yaml"}


def test_binary_exists_and_size_under_64kib() -> None:
    assert ARM64_BIN.exists(), f"Missing binary: {ARM64_BIN}"
    size = ARM64_BIN.stat().st_size
    assert 4096 < size <= 65536, f"Binary size {size} B exceeds 65,536 B ceiling"


def test_zero_undefined_symbols() -> None:
    proc = subprocess.run(["nm", "-u", str(ARM64_BIN)], check=False, capture_output=True, text=True)
    # nm -u prints nothing on stdout for zero undefined symbols (and "no symbols" on stderr)
    assert proc.stdout.strip() == "", f"Found undefined symbols:\n{proc.stdout}"


def test_codesign_valid() -> None:
    proc = subprocess.run(["codesign", "-vvv", str(ARM64_BIN)], capture_output=True, text=True, check=True)
    combined = proc.stdout + proc.stderr
    assert "valid on disk" in combined
    assert "satisfies its Designated Requirement" in combined


def test_neon_opcodes_present_and_clean_prologue() -> None:
    disasm = subprocess.check_output(["otool", "-tvj", str(ARM64_BIN)], text=True)
    neon_matches = NEON_OP_RE.findall(disasm)
    assert len(neon_matches) >= 50, f"Expected >= 50 NEON 2D opcodes, found {len(neon_matches)}"

    # Check entry prologue (first 25 instructions) has ZERO `mov x*, sp`
    insn_lines = [ln for ln in disasm.splitlines() if re.match(r"^[0-9a-f]{16}\s+[0-9a-f]{8}\s+", ln)]
    assert len(insn_lines) >= 25
    prologue = "\n".join(insn_lines[:25])
    assert not PROLOGUE_SP_MOV_RE.search(prologue), f"Forbidden `mov x*, sp` in entry prologue:\n{prologue}"
    assert "CNTVCT_EL0" in disasm and "CNTFRQ_EL0" in disasm, "Missing monotonic hardware timer reads"


def test_no_private_paths_or_github_workflows() -> None:
    workflows_dir = ROOT / ".github" / "workflows"
    assert not workflows_dir.exists(), "Forbidden .github/workflows directory present"

    leaks: list[str] = []
    for path in ROOT.rglob("*"):
        if ".git" in path.parts or "__pycache__" in path.parts:
            continue
        if path.is_file() and path.suffix in TEXT_SUFFIXES:
            # Skip this test file's own regex pattern literal line
            text = path.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), 1):
                if path.resolve() == pathlib.Path(__file__).resolve() and "PRIVATE_PATH_RE" in line:
                    continue
                if PRIVATE_PATH_RE.search(line):
                    leaks.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}")
    assert not leaks, "Private local path leak detected:\n" + "\n".join(leaks)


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
