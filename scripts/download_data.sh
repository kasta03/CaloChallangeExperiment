#!/usr/bin/env bash
# Downloads CaloChallenge 2022 dataset 1 from Zenodo (record 8099322) into data/.
# Usage: bash scripts/download_data.sh [photons|pions|all]
set -euo pipefail
cd "$(dirname "$0")/.."
which="${1:-photons}"
base="https://zenodo.org/records/8099322/files"
case "$which" in
  photons) files=(dataset_1_photons_1.hdf5 dataset_1_photons_2.hdf5) ;;
  pions)   files=(dataset_1_pions_1.hdf5 dataset_1_pions_2.hdf5) ;;
  all)     files=(dataset_1_photons_1.hdf5 dataset_1_photons_2.hdf5 dataset_1_pions_1.hdf5 dataset_1_pions_2.hdf5) ;;
  *) echo "photons | pions | all" >&2; exit 2 ;;
esac
mkdir -p data
for f in "${files[@]}"; do
  if [ -f "data/$f" ]; then echo "exists: data/$f"; continue; fi
  curl -L --fail -o "data/$f" "$base/$f?download=1"
done
