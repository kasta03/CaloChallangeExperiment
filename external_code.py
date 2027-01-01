"""CaloGraph and CaloChallenge code, imported from the clones in external/."""

import contextlib
import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np

EXTERNAL = Path(__file__).resolve().parent / "external"
CALOGRAPH = EXTERNAL / "CaloGraph"
CALOCHALLENGE = EXTERNAL / "CaloChallenge" / "code"

sys.path.insert(0, str(CALOGRAPH))
sys.path.insert(0, str(CALOCHALLENGE))
# CaloGraph imports dgl, which is not installed; its cell graph is built without it.
sys.modules.setdefault("dgl", types.ModuleType("dgl"))

MLP = importlib.import_module("models.mlp").MLP
HighLevelFeatures = importlib.import_module("HighLevelFeatures").HighLevelFeatures
CaloChallengeDataset = importlib.import_module(
    "datasets.submission_ds"
).CaloChallengeDataset
CONFIG = json.loads((CALOGRAPH / "configs" / "ddim_photons.json").read_text())


def calograph_dataset():
    # CaloGraph opens its binning XML with a relative path.
    with contextlib.chdir(CALOGRAPH):
        return CaloChallengeDataset(np.zeros((1, 1)), CONFIG, ds_type="photon")
