"""Summary tables of the training data and of the samples -> results/*.csv."""

import argparse
import csv

import numpy as np

from shower_files import REFERENCE_FILE, RESULTS, TRAIN_FILE, read_showers

SAMPLES = ["geant4", "official", "mpnn", "gat", "gan"]


def write_table(name, rows):
    with open(RESULTS / name, "w", newline="") as f:
        csv.writer(f).writerows(rows)


def training_data_by_incident_energy():
    e_inc, showers = read_showers(TRAIN_FILE)
    e_inc = e_inc[:, 0]
    ratio = showers.sum(1) / e_inc
    rows = [
        ["incident_energy_mev", "share_below_1mev", "etot_einc_mean", "etot_einc_std"]
    ]
    for value in np.unique(e_inc):
        chosen = e_inc == value
        rows.append(
            [
                int(value),
                (showers[chosen] < 1).mean(),
                ratio[chosen].mean(),
                ratio[chosen].std(),
            ]
        )
    rows.append(["all", (showers < 1).mean(), ratio.mean(), ratio.std()])
    return rows


def sample_energy():
    rows = [
        [
            "sample",
            "etot_einc_mean",
            "etot_einc_std",
            "etot_einc_mean_65536mev",
            "etot_einc_std_65536mev",
            "share_below_1mev",
        ]
    ]
    for name in SAMPLES:
        path = REFERENCE_FILE if name == "geant4" else RESULTS / f"{name}.hdf5"
        e_inc, showers = read_showers(path)
        # The official evaluation applies this 1 MeV readout threshold.
        showers = np.where(showers < 1, 0, showers)
        ratio = showers.sum(1) / e_inc[:, 0]
        at_65536 = ratio[e_inc[:, 0] == 65536]
        rows.append(
            [
                name,
                ratio.mean(),
                ratio.std(),
                at_65536.mean(),
                at_65536.std(),
                (showers == 0).mean(),
            ]
        )
    return rows


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    write_table("training_data.csv", training_data_by_incident_energy())
    write_table("sample_energy.csv", sample_energy())
