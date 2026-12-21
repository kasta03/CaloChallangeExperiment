"""Figures and summary tables for the report -> results/figures/ and results/*.csv."""

import argparse
import contextlib
import csv

import matplotlib.pyplot as plt
import numpy as np

import agh_style as agh
from external_code import CALOCHALLENGE, HighLevelFeatures, calograph_dataset
from shower_files import REFERENCE_FILE, RESULTS, TRAIN_FILE, read_showers

FIGURES = RESULTS / "figures"
LABEL = {
    "official": "CaloGraph (official weights)",
    "mpnn": "CaloGraph MPNN (ours)",
    "gat": "GAT (ours)",
    "gan": "WGAN-GP",
}
COLOR = {
    "official": agh.GREY,
    "mpnn": agh.RED,
    "gat": agh.LIGHT_GREEN,
    "gan": agh.PURPLE,
}
STYLE = {"official": "--", "mpnn": "-", "gat": "-", "gan": "-"}


def read_training_log(name):
    text = (RESULTS / f"{name}_log.csv").read_text()
    rows = list(csv.DictReader(text.splitlines()))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def plot_cell_graph():
    """Cells of layers 1 and 2 as rings, with the edges inside each layer."""
    ds = calograph_dataset()
    src, dst = ds.cell_to_cell_start.numpy(), ds.cell_to_cell_end.numpy()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), subplot_kw={"projection": "polar"})
    for ax, layer in zip(axes, (1, 2), strict=True):
        cells = ds.layer_cells[layer].numpy()
        n_r, n_a = int(ds.n_r_bins[layer]), int(ds.n_a_bins[layer])
        local = np.arange(len(cells))
        angle, ring = (local // n_r + 0.5) * 2 * np.pi / n_a, local % n_r + 1
        inside = np.isin(src, cells) & np.isin(dst, cells)
        edges = zip(src[inside] - cells[0], dst[inside] - cells[0], strict=True)
        for s, d in edges:
            ax.plot(
                [angle[s], angle[d]],
                [ring[s], ring[d]],
                color=agh.GREY,
                lw=0.7,
                zorder=1,
            )
        outside = np.isin(cells, np.concatenate([src[~inside], dst[~inside]]))
        ax.scatter(
            angle[~outside],
            ring[~outside],
            s=5,
            color=agh.GREEN,
            zorder=2,
            label="cell",
        )
        ax.scatter(
            angle[outside],
            ring[outside],
            s=9,
            color=agh.RED,
            zorder=3,
            label="cell linked to another layer",
        )
        ax.set_title(
            f"layer {layer}: {n_r} radial x {n_a} angular bins = {len(cells)} cells",
            fontsize=9,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines["polar"].set_visible(False)
    axes[0].legend(loc="lower center", bbox_to_anchor=(1.1, -0.12), ncol=2, fontsize=8)
    fig.savefig(FIGURES / "graph.png", bbox_inches="tight")


def plot_training_curves():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    curves = [
        ("mpnn", LABEL["mpnn"], agh.RED),
        ("gat", LABEL["gat"], agh.LIGHT_GREEN),
        ("gat_standard", "GAT without degree scaling (stopped)", agh.GREEN),
    ]
    for name, label, color in curves:
        log = read_training_log(name)
        axes[0].plot(
            log["epoch"],
            log["train_loss"],
            color=color,
            lw=1.6,
            label=f"{label}, training",
        )
        axes[0].plot(
            log["epoch"],
            log["val_loss"],
            color=color,
            lw=1.2,
            ls=":",
            label=f"{label}, validation",
        )
    axes[0].axhline(
        float((RESULTS / "official_val_loss.txt").read_text()),
        color=agh.GREY,
        lw=1.2,
        ls="--",
        label="official weights, validation",
    )
    axes[0].set(
        xlabel="epoch",
        ylabel="MSE of the predicted noise",
        title="Diffusion models",
        ylim=(0.17, 0.32),
    )
    log = read_training_log("gan")
    axes[1].plot(
        log["epoch"],
        log["wasserstein"],
        color=agh.PURPLE,
        lw=1.6,
        label="Wasserstein estimate (critic)",
    )
    axes[1].plot(
        log["epoch"],
        log["generator_loss"],
        color=agh.RUST,
        lw=1.6,
        label="generator loss",
    )
    axes[1].set(xlabel="epoch", ylabel="loss", title="WGAN-GP")
    for ax in axes:
        ax.grid(True)
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "training.png")


def plot_shower_features():
    """Feature distributions of Geant4 (filled) and each model (lines); energy.csv."""
    panels = [
        (
            r"$E_{\mathrm{tot}} / E_{\mathrm{inc}}$",
            np.linspace(0.5, 1.5, 101),
            "linear",
            "log",
        ),
        ("energy in layer 1 [MeV]", np.logspace(0, 6.5, 66), "log", "log"),
        ("energy in layer 2 [MeV]", np.logspace(0, 6.7, 68), "log", "log"),
        (
            r"shower width in $\eta$, layer 2 [mm]",
            np.linspace(0, 150, 76),
            "linear",
            "log",
        ),
        (
            "fraction of empty voxels (below 1 MeV), layer 2",
            np.linspace(0, 1, 41),
            "linear",
            "linear",
        ),
        ("voxel energy [MeV]", np.logspace(0, 6.5, 66), "log", "log"),
    ]
    features = {}
    energy = [
        [
            "sample",
            "etot_einc_mean",
            "etot_einc_std",
            "etot_einc_mean_65536mev",
            "etot_einc_std_65536mev",
            "zero_voxel_share",
        ]
    ]
    for name in ("geant4", *LABEL):
        path = REFERENCE_FILE if name == "geant4" else RESULTS / f"{name}.hdf5"
        e_inc, showers = read_showers(path)
        # The official evaluation applies this 1 MeV readout threshold.
        showers = np.where(showers < 1, 0, showers)
        with contextlib.chdir(CALOCHALLENGE):
            hlf = HighLevelFeatures("photon", filename="binning_dataset_1_photons.xml")
        hlf.CalculateFeatures(showers)
        ratio = hlf.GetEtot() / e_inc[:, 0]
        features[name] = [
            ratio,
            hlf.GetElayers()[1],
            hlf.GetElayers()[2],
            hlf.GetWidthEtas()[2],
            hlf.GetSparsity()[2],
            showers[showers > 0],
        ]
        at_65536 = ratio[e_inc[:, 0] == 65536]
        energy.append(
            [
                name,
                ratio.mean(),
                ratio.std(),
                at_65536.mean(),
                at_65536.std(),
                (showers == 0).mean(),
            ]
        )
    with open(RESULTS / "energy.csv", "w", newline="") as f:
        csv.writer(f).writerows(energy)

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6))
    for i, (ax, (label, bins, xscale, yscale)) in enumerate(
        zip(axes.flat, panels, strict=True)
    ):
        for name, values in features.items():
            style = (
                dict(color=agh.NEUTRAL, label="Geant4")
                if name == "geant4"
                else dict(
                    histtype="step",
                    color=COLOR[name],
                    ls=STYLE[name],
                    lw=1.5,
                    label=LABEL[name],
                )
            )
            ax.hist(
                values[i],
                bins=bins,
                weights=np.full(len(values[i]), 1 / len(values[i])),
                **style,
            )
        ax.set(xlabel=label, ylabel="fraction per bin", xscale=xscale, yscale=yscale)
        ax.grid(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9)
    fig.savefig(FIGURES / "features.png")


def write_training_data_table():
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
    with open(RESULTS / "data.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    agh.apply()
    FIGURES.mkdir(exist_ok=True)
    plot_cell_graph()
    plot_training_curves()
    plot_shower_features()
    write_training_data_table()
