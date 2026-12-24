#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== Gate 1/6: Build raw ARM64+NEON binary, matched NEON-C & scalar C baselines ==="
PYTHONPATH="$ROOT" python3 silicon/build_egm.py
clang -O3 -mcpu=native -Wall -Wextra baselines/c/egm_c.c -lm -o baselines/c/egm_c
clang -O3 -mcpu=native -Wall -Wextra baselines/c/egm_c_simd.c -lm -o baselines/c/egm_c_simd

echo "=== Gate 2/6: Binary hygiene, codesign, full disassembly & zero-leak audit ==="
uv run --with numpy --with scipy --with pytest pytest -v tests/test_binary_hygiene.py

echo "=== Gate 3/6: Exact FP64 Parity Class A (< 1e-11), invariants & adversarial input guards ==="
uv run --with numpy --with scipy --with pytest pytest -v tests/test_parity.py

echo "=== Gate 4/6: Publication assets & manifest presence ==="
test -f .gitattributes
test -f data/manifest.json
test -f data/egm_baseline.bin
test -f data/egm_sweep25.bin
test -f data/benchmark_results.json
test -f assets/header.jpg
test -f assets/egm_benchmark.png
echo "All data, benchmark, and figure artifacts verified."

echo "=== Gate 5/6: Zero-workflow / zero-billable-CI guard ==="
if [ -d ".github/workflows" ]; then
    echo "ERROR: .github/workflows must not exist" >&2
    exit 1
fi
if [ -x "$HOME/dotfiles/bin/gh-actions-cost-guard" ]; then
    "$HOME/dotfiles/bin/gh-actions-cost-guard" .
else
    echo "NOTE: optional gh-actions-cost-guard not installed; verified zero .github/workflows."
fi

echo "=== Gate 6/6: Python lint hygiene ==="
if command -v ruff >/dev/null 2>&1; then
    ruff check silicon scripts baselines/python tests
elif command -v uv >/dev/null 2>&1; then
    uv run --with ruff ruff check silicon scripts baselines/python tests
fi

echo "=== ALL 6 GATES PASSED ==="
