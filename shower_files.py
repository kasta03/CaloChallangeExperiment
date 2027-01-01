"""Paths of the dataset and result files; reading and writing of shower files."""

from pathlib import Path

import h5py

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TRAIN_FILE = ROOT / "data" / "dataset_1_photons_1.hdf5"
REFERENCE_FILE = ROOT / "data" / "dataset_1_photons_2.hdf5"


def read_showers(path):
    with h5py.File(path, "r") as f:
        return f["incident_energies"][:], f["showers"][:]


def write_showers(path, e_inc, showers):
    with h5py.File(path, "w") as f:
        f.create_dataset("incident_energies", data=e_inc, compression="gzip")
        f.create_dataset("showers", data=showers, compression="gzip")
