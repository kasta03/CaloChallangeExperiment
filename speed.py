"""Generation time, training step time and size of every model -> results/speed.csv.

Run with nothing else on the GPU.
"""

import argparse
import csv
import time

import torch
from loguru import logger

import diffusion
import gan
from diffusion import DEVICE
from external_code import CONFIG
from shower_files import REFERENCE_FILE, RESULTS, read_showers

SHOWERS = 2000
TRAINING_STEPS = 100
GAN_REPEATS = 100


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def milliseconds(run, *args, repeats=1):
    # The first call pays for CUDA start-up, so it is not timed.
    run(*args)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        run(*args)
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - start) / repeats


@torch.no_grad()
def gan_showers(generator, cond):
    noise = torch.randn(len(cond), gan.NOISE_SIZE, device=DEVICE)
    return generator(torch.cat([noise, cond], 1))


def diffusion_showers(net, cond):
    return [diffusion.sample(net, c) for c in cond.split(1000)]


def training_step(net, opt, x0, cond):
    loss = diffusion.loss_fn(net, x0, cond)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss.item()


def ms_per_training_step(net, x0, cond):
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    net.train()
    return milliseconds(training_step, net, opt, x0, cond, repeats=TRAINING_STEPS)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    e_inc, showers = (a[:SHOWERS] for a in read_showers(REFERENCE_FILE))
    rows = [["model", "ms_per_shower", "parameters", "ms_per_training_step"]]

    generator = gan.build_generator().to(DEVICE).eval()
    generator.load_state_dict(torch.load(RESULTS / "gan.pt"))
    cond = torch.tensor(gan.condition(e_inc), dtype=torch.float32, device=DEVICE)
    generation = milliseconds(gan_showers, generator, cond, repeats=GAN_REPEATS)
    rows.append(["gan", generation / SHOWERS, parameter_count(generator), ""])

    x0, cond = diffusion.latent_and_condition(e_inc, showers)
    batch = CONFIG["batchsize"]
    for name in ("official", "mpnn", "gat"):
        net = diffusion.Denoiser(diffusion.HEADS if name == "gat" else 0).to(DEVICE)
        if name == "official":
            diffusion.load_official_weights(net)
        else:
            net.load_state_dict(torch.load(RESULTS / f"{name}.pt"))
        net.eval()
        generation = milliseconds(diffusion_showers, net, cond) / SHOWERS
        step = ""
        if name != "official":
            step = ms_per_training_step(net, x0[:batch], cond[:batch])
        rows.append([name, generation, parameter_count(net), step])

    with open(RESULTS / "speed.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)
    for row in rows[1:]:
        logger.info(f"{row}")
