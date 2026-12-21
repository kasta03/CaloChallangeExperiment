# CaloChallenge with graph neural networks

This project generates calorimeter showers for photons from CaloChallenge 2022 dataset 1 with three
models: a GAN, the graph diffusion model CaloGraph, and CaloGraph with a graph attention network (GAT)
in place of its message passing network (MPNN). The generated showers are compared with the Geant4 showers of
the dataset by the official CaloChallenge evaluation script. It is the team project "Project 07" of the
course Machine Learning – advanced at AGH, supervised by Dr Maciej Majewski.

## Setup

An NVIDIA GPU, git and [uv](https://docs.astral.sh/uv/) are needed. The commands are for bash (Git Bash
on Windows).

```sh
bash scripts/clone_external.sh           # CaloGraph and the CaloChallenge evaluation code
bash scripts/download_data.sh            # two files of 174 MB each from Zenodo
uv sync                                  # creates .venv with the locked dependencies
```

## Running

```sh
uv run pytest -q                         # quick checks of the graph and the models
uv run python diffusion.py official      # generate showers with the published CaloGraph weights
uv run python diffusion.py mpnn          # train CaloGraph for 100 epochs, then generate showers
uv run python diffusion.py gat           # the same with the graph attention network
uv run python gan.py                     # train the GAN for 300 epochs, then generate showers
uv run python evaluate.py                # official evaluation of all generated showers
uv run python speed.py                   # generation and training time
uv run python plots.py                   # figures
uv run python tables.py                  # summary tables
```

`bash run.sh` runs these steps in this order and takes about 3 hours on an RTX 5080. `--epochs N`
changes the number of training epochs, and every script lists its arguments with `--help`. The
generated showers, the trained weights, the tables (`*.csv`) and the figures are written to `results/`.

## Results

Every model generated 121,000 showers for the incident energies of the second dataset file. The official
script compares them with the Geant4 showers of that file in two ways:

- **AUC**: a classifier is trained to tell generated showers from Geant4 showers. 0.5 means that it cannot
  tell them apart, 1.0 that it always can. "Low-level" uses the energies of the 368 voxels, "high-level"
  uses features of the whole shower. The classifier has two hidden layers of 512 units; the values are
  the mean ± standard deviation of 3 runs.
- **S** (separation power): the difference between the histograms of one feature for generated and for
  Geant4 showers; 0 means identical histograms. "Layers" is the mean over the 5 layer energies, "shapes"
  the mean over 8 shape features (centre of energy and width in η and φ, layers 1 and 2).

| Sample | AUC low-level | AUC high-level | S E_tot/E_inc | S layers | S shapes | S voxels | ms / shower | Parameters |
|---|---|---|---|---|---|---|---|---|
| Geant4 (first file) | 0.500 ± 0.000 | 0.496 ± 0.001 | 0.0004 | 0.0002 | 0.0004 | < 0.0001 | — | — |
| CaloGraph, published weights | 0.812 ± 0.004 | 0.665 ± 0.006 | 0.0528 | 0.0032 | 0.0040 | 0.0002 | 5.3 | 823,617 |
| CaloGraph MPNN, own training (100 epochs) | 0.849 ± 0.002 | 0.662 ± 0.003 | 0.1187 | 0.0019 | 0.0013 | 0.0001 | 5.3 | 823,617 |
| **GAT** (100 epochs) | **0.800 ± 0.001** | **0.650 ± 0.003** | 0.1154 | 0.0017 | 0.0014 | 0.0001 | 6.9 | 914,817 |
| WGAN-GP (300 epochs) | 0.998 ± 0.000 | 0.985 ± 0.001 | 0.2880 | 0.0309 | 0.0581 | 0.0064 | 0.00014 | 259,768 |

The first row compares the two Geant4 files with each other, so it shows the best values a model can
reach. The time is measured on an RTX 5080 in batches of 1000 showers. The numbers are in
`results/metrics.csv` and `results/speed.csv`, the figures in `results/figures/`.

- The published CaloGraph weights, loaded into our version of the model, give a low-level AUC of 0.812;
  the paper reports 0.81. The graph (1478 edges) and the number of parameters (823,617) also equal the
  values of the paper.
- A standard GAT layer averages the neighbours of a cell, while CaloGraph sums them. With the average,
  training stopped improving at a loss of 0.223 (CaloGraph: 0.184 at the same epoch), because the average
  is about 7 times smaller than the sum and the rest of the network ignored it. Multiplying the average
  by the number of neighbours fixed this.
- The GAN gave usable showers only after two changes to the team notebook: the voxel energies are
  transformed in the same way as for the diffusion models, and the critic (the network that judges the
  showers) also receives the total energy of the shower.

![Training curves of the diffusion models and of the GAN](results/figures/training.png)

![Distributions of shower features for Geant4 and the generated showers](results/figures/features.png)

## Ours and third-party code

Third-party code is cloned into `external/` at fixed commits and is not changed:

- [CaloGraph at a976b69](https://github.com/dkobylianskii/CaloGraph/tree/a976b69511a0f4b5d5550bd343e2ef1b50d0d449):
  we import its cell graph, its `MLP` class, its normalisation constants and its published weights.
- [CaloChallenge at 3073d13](https://github.com/CaloChallenge/homepage/tree/3073d13897f7ccc7a30ff7b419a27a9020626d56/code):
  we run its `evaluate.py` and use its `HighLevelFeatures.py`.

Everything outside `external/` is ours. The diffusion model and its sampler follow CaloGraph, but are
rewritten for plain PyTorch tensors because the original needs the DGL library; the attention layer is
new. `gan_baseline.ipynb` is the first outline of the GAN and is not used by the scripts. The layer
sizes in `gan.py` come from a later version of that notebook; its loss and the transformation of the
energies are new.

## Limitations

- Only photons are covered.
- The diffusion models are trained for 100 epochs; the CaloGraph paper trains for 700.
- The classifier of the evaluation has 512 units per hidden layer, as in the CaloGraph paper. The default
  of the official script is 2048, which takes over 10 minutes per run here.
- The metrics FPD and KPD of the official script are not computed, because they need the `jetnet` package.
- The validation loss in the training curves is computed on 10,000 showers of the second file, which is
  also the reference of the evaluation.
- GATv2 was not tried.

## References

- CaloGraph: Kobylianskii, Soybelman, Dreyer, Gross, *Graph-based diffusion model for fast shower
  generation in calorimeters with irregular geometry*,
  [Phys. Rev. D 110, 072003](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.110.072003),
  [arXiv:2402.11575](https://arxiv.org/abs/2402.11575); code: <https://github.com/dkobylianskii/CaloGraph>
- CaloChallenge 2022: dataset 1 at <https://zenodo.org/records/8099322>, evaluation code at
  <https://github.com/CaloChallenge/homepage>
- GAT: Veličković et al., ICLR 2018, <https://arxiv.org/abs/1710.10903>
- GATv2: Brody, Alon, Yahav, <https://arxiv.org/abs/2105.14491>
- WGAN-GP: Gulrajani et al., 2017, <https://arxiv.org/abs/1704.00028>
