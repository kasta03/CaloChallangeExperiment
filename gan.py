"""Conditional WGAN-GP on the 368 voxels, the GAN of the comparison.

The generator and critic layers follow the team notebook. The loss is Wasserstein with
gradient penalty (Gulrajani et al. 2017) on the normalised logit used by the graph
models, so the generator ends with a linear layer.
"""

import argparse
import csv
import time
from itertools import pairwise

import numpy as np
import torch
import torch.nn as nn
from loguru import logger

from diffusion import DATASET, LOGIT_MEAN, LOGIT_STD, from_latent, to_latent
from shower_files import (
    REFERENCE_FILE,
    RESULTS,
    TRAIN_FILE,
    read_showers,
    write_showers,
)

NOISE_SIZE, VOXELS, N_CRITIC, LAMBDA, BATCH = 100, 368, 5, 10, 256
# The GAN is small enough for the CPU, which leaves the GPU to the graph models.
DEVICE = "cpu"


def build_generator():
    sizes = [NOISE_SIZE + 1, 100, 200, 400]
    hidden = [
        module
        for a, b in pairwise(sizes)
        for module in (nn.Linear(a, b), nn.BatchNorm1d(b), nn.SiLU())
    ]
    return nn.Sequential(*hidden, nn.Linear(400, VOXELS))


def build_critic():
    return nn.Sequential(
        nn.Linear(VOXELS + 2, 368),
        nn.ReLU(),
        nn.Linear(368, 368),
        nn.ReLU(),
        nn.Linear(368, 368),
        nn.ReLU(),
        nn.Linear(368, 1),
    )


def critic_score(critic, x, cond):
    # Without the total energy as an input the generated total energy is far too wide.
    fraction = (torch.sigmoid(x * LOGIT_STD + LOGIT_MEAN) - DATASET.alpha) / (
        1 - 2 * DATASET.alpha
    )
    total = DATASET.max_deposit * fraction.clamp(min=0).sum(1, keepdim=True)
    return critic(torch.cat([x, total, cond], 1))


def condition(e_inc):
    # log10 of the incident energy runs from 2.4 to 6.6.
    return (np.log10(e_inc) - 4.5) / 1.2


def train(generator, critic, epochs):
    e_inc, showers = read_showers(TRAIN_FILE)
    real_all = torch.tensor(
        to_latent(showers, e_inc), dtype=torch.float32, device=DEVICE
    )
    cond_all = torch.tensor(condition(e_inc), dtype=torch.float32, device=DEVICE)
    opt_g = torch.optim.Adam(generator.parameters(), lr=1e-4, betas=(0.0, 0.9))
    opt_d = torch.optim.Adam(critic.parameters(), lr=1e-4, betas=(0.0, 0.9))
    start = time.time()
    with open(RESULTS / "gan_log.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(
            ["epoch", "critic_loss", "wasserstein", "generator_loss", "seconds"]
        )
        for epoch in range(1, epochs + 1):
            sums = np.zeros(3)
            # The noise below is drawn for full batches, so the last one is left out.
            batches = torch.randperm(len(real_all), device=DEVICE).split(BATCH)[:-1]
            for i, idx in enumerate(batches):
                real, cond = real_all[idx], cond_all[idx]
                noise = torch.randn(BATCH, NOISE_SIZE, device=DEVICE)
                fake = generator(torch.cat([noise, cond], 1))
                mix = torch.rand(BATCH, 1, device=DEVICE)
                mix = (mix * real + (1 - mix) * fake.detach()).requires_grad_()
                grad = torch.autograd.grad(
                    critic_score(critic, mix, cond).sum(), mix, create_graph=True
                )[0]
                wasserstein = (
                    critic_score(critic, real, cond).mean()
                    - critic_score(critic, fake.detach(), cond).mean()
                )
                loss_d = -wasserstein + LAMBDA * ((grad.norm(dim=1) - 1) ** 2).mean()
                opt_d.zero_grad()
                loss_d.backward()
                opt_d.step()
                sums[:2] += loss_d.item(), wasserstein.item()
                if i % N_CRITIC == N_CRITIC - 1:
                    loss_g = -critic_score(critic, fake, cond).mean()
                    opt_g.zero_grad()
                    loss_g.backward()
                    opt_g.step()
                    sums[2] += loss_g.item() * N_CRITIC
            row = [epoch, *(sums / len(batches)), time.time() - start]
            log.writerow(row)
            if epoch % 10 == 0:
                f.flush()
                logger.info(
                    f"epoch {epoch}  critic {row[1]:.4f}  wasserstein {row[2]:.4f}  "
                    f"generator {row[3]:.4f}  {row[4]:.0f} s"
                )
    torch.save(generator.state_dict(), RESULTS / "gan.pt")


def generate(generator):
    e_inc = read_showers(REFERENCE_FILE)[0]
    cond = torch.tensor(condition(e_inc), dtype=torch.float32, device=DEVICE)
    generator.eval()
    torch.manual_seed(0)
    with torch.no_grad():
        noise = torch.randn(len(cond), NOISE_SIZE, device=DEVICE)
        latent = generator(torch.cat([noise, cond], 1))
    showers = from_latent(latent.double().cpu().numpy(), e_inc)
    write_showers(RESULTS / "gan.hdf5", e_inc, showers)
    logger.info(f"gan: generated {len(e_inc)} showers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the WGAN-GP on the CPU and generate showers with it.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--epochs", type=int, default=300, metavar="N", help="training epochs"
    )
    args = parser.parse_args()
    torch.manual_seed(0)
    generator, critic = build_generator().to(DEVICE), build_critic().to(DEVICE)
    train(generator, critic, args.epochs)
    generate(generator)
