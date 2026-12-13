#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-outputs}"

firmrisk numerical   --out "${OUT}"
firmrisk comparative --out "${OUT}"
firmrisk cve         --out "${OUT}" --descriptors data/cve
firmrisk proxy       --out "${OUT}" --offline

echo "Reports:"
find "${OUT}" -name REPORT.md -print
