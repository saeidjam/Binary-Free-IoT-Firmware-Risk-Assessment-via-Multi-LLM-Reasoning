#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-outputs}"
DESCRIPTOR="${2:-data/openwrt/openwrt25.json}"

firmrisk check-llm

firmrisk perturbation --out "${OUT}"
firmrisk proxy        --out "${OUT}"

if [[ -f "${DESCRIPTOR}" ]]; then
  firmrisk repeatability "${DESCRIPTOR}" --runs 60 --out "${OUT}"
else
  echo "skip repeatability: ${DESCRIPTOR} not found" >&2
fi

if [[ -f data/llm_scores/single_llm_scores.csv ]]; then
  firmrisk comparative --out "${OUT}" --single-llm-scores data/llm_scores/single_llm_scores.csv
else
  firmrisk comparative --out "${OUT}" --single-llm-api
fi
