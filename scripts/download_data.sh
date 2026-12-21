#!/usr/bin/env bash
# Downloads the photon files of CaloChallenge 2022 dataset 1 from Zenodo into data/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
for f in dataset_1_photons_1.hdf5 dataset_1_photons_2.hdf5; do
  [ -f "data/$f" ] || curl -L --fail -o "data/$f" "https://zenodo.org/records/8099322/files/$f?download=1"
done
