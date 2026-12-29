#!/usr/bin/env bash
set -euo pipefail
mkdir -p data

if [[ -f data/cst_kientvepu.csv ]]; then
  echo "data/cst_kientvepu.csv already present (1,041 real CST MWS patches, KientvEPU, Sci. Reports 2026)."
else
  echo "Missing data/cst_kientvepu.csv — retrieve from https://github.com/KientvEPU/Design-Patch-Antena-with-Machine-Learning"
  exit 1
fi

echo "Downloading real openEMS FDTD patch dataset (LaBash et al., arXiv:2505.18188, 2,051 samples)..."
curl -sSL -o data/hf_becklabash.parquet \
  "https://huggingface.co/datasets/becklabash/rectangular-patch-antenna-freq-response/resolve/main/data/train-00000-of-00001.parquet"

ls -lh data/
