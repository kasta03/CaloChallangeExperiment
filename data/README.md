# data/

Data files are not in git (`.gitignore`). Download: `bash scripts/download_data.sh photons` (or `pions`, `all`).

| File | Contents |
|---|---|
| `dataset_1_photons_1.hdf5`, `dataset_1_photons_2.hdf5` | `incident_energies` (N, 1) [MeV], `showers` (N, 368) [MeV] |
| `dataset_1_pions_1.hdf5`, `dataset_1_pions_2.hdf5` | `incident_energies` (N, 1) [MeV], `showers` (N, 533) [MeV] |
| `binning_dataset_1_{photons,pions}.xml` | voxel geometry (copies in `external/CaloGraph/configs/`) |
