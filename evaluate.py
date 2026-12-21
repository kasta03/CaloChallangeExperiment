"""Official CaloChallenge evaluation of every sample; summary in results/metrics.csv.

The official script is run against the reference file: a classifier on voxels
(cls-low) and on high-level features (cls-high), repeated because it is stochastic,
and the separation power of the feature histograms (hist-chi).
"""

import argparse
import csv
import re
import subprocess
import sys

import numpy as np
from loguru import logger

from external_code import CALOCHALLENGE
from shower_files import REFERENCE_FILE, RESULTS, TRAIN_FILE

MODELS = ["geant4", "official", "mpnn", "gat", "gan"]
REPEATS = 3
# shortcut: width of the CaloGraph paper, not the script default 2048 (over 10 min per
# run here); use 2048 for official numbers
HIDDEN = 512


def run_official_script(name, mode):
    # Geant4 against Geant4 (the training file) is the best achievable result.
    source = TRAIN_FILE if name == "geant4" else RESULTS / f"{name}.hdf5"
    out = RESULTS / "eval" / name
    out.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "evaluate.py", "-i", str(source)]
    command += ["-r", str(REFERENCE_FILE), "-d", "1-photons", "-m", mode]
    command += ["--cls_n_hidden", str(HIDDEN), "--output_dir", str(out)]
    with open(out / f"log_{mode}.txt", "a") as log:
        subprocess.run(command, cwd=CALOCHALLENGE, check=True, stdout=log, stderr=log)
    return out


def evaluate_model(name):
    row = {"model": name}
    for mode in ("cls-low", "cls-high"):
        for _ in range(REPEATS):
            out = run_official_script(name, mode)
        text = (out / f"classifier_{mode}_1-photons.txt").read_text()
        auc = [float(a) for a in re.findall(r"\n([\d.]+) / -?[\d.]+", text)]
        assert len(auc) >= REPEATS, auc
        row[f"auc_{mode[4:]}"] = np.mean(auc[-REPEATS:])
        row[f"auc_{mode[4:]}_std"] = np.std(auc[-REPEATS:])
    out = run_official_script(name, "hist-chi")
    text = (out / "histogram_chi2_1-photons.txt").read_text()
    sep = {k: float(v) for k, v in re.findall(r"(.+?): \n([\d.e-]+)", text)}
    row["sep_etot"] = sep["Etot / Einc"]
    row["sep_layers"] = np.mean([v for k, v in sep.items() if k.startswith("E layer")])
    row["sep_shapes"] = np.mean(
        [v for k, v in sep.items() if k.startswith(("EC ", "Width "))]
    )
    row["sep_voxels"] = sep["Voxel distribution"]
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the official CaloChallenge evaluation, about 45 minutes."
    )
    parser.add_argument(
        "models", nargs="*", choices=MODELS, help="samples to evaluate (default: all)"
    )
    args = parser.parse_args()
    path = RESULTS / "metrics.csv"
    rows = {}
    if path.exists():
        rows = {r["model"]: r for r in csv.DictReader(path.read_text().splitlines())}
    for name in args.models or MODELS:
        rows[name] = evaluate_model(name)
        logger.info(f"{rows[name]}")
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[name]))
            writer.writeheader()
            writer.writerows(rows[m] for m in MODELS if m in rows)
