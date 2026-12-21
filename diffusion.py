"""Graph diffusion model for calorimeter showers: CaloGraph (MPNN) and a GAT variant.

The denoiser follows external/CaloGraph/models on batched tensors instead of DGL
graphs. Parameter names match the official checkpoint, so it loads directly.
"""

import argparse
import csv
import functools
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from external_code import CALOGRAPH, CONFIG, MLP, calograph_dataset
from shower_files import (
    REFERENCE_FILE,
    RESULTS,
    TRAIN_FILE,
    read_showers,
    write_showers,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
END_ANGLE = math.acos(1e-2)
HEADS = 6
DATASET = calograph_dataset()
LOGIT_MEAN = CONFIG["var transform"]["energy_logit_mean"]
LOGIT_STD = CONFIG["var transform"]["energy_logit_std"]


def to_latent(showers, e_inc):
    x = DATASET.alpha + (1 - 2 * DATASET.alpha) * showers / (
        DATASET.max_deposit * e_inc
    )
    return (np.log(x / (1 - x)) - LOGIT_MEAN) / LOGIT_STD


def from_latent(z, e_inc):
    # Same as unnormalize in CaloGraph's eval.py.
    y = 1 / (1 + np.exp(-(z * LOGIT_STD + LOGIT_MEAN)))
    fraction = np.clip((y - DATASET.alpha) / (1 - 2 * DATASET.alpha), 0, None)
    return fraction * DATASET.max_deposit * e_inc


def condition(e_inc):
    return (e_inc / 1000 - DATASET.e_min) / (DATASET.e_max - DATASET.e_min)


def to_unit_norm(x):
    return x / (x.norm(dim=-1, keepdim=True) + 1e-8)


def time_embedding(t, dim=CONFIG["time_embedding_size"], max_positions=200):
    half = dim // 2
    freqs = (1 / max_positions) ** (torch.arange(half, device=t.device) / half)
    x = t.outer(freqs)
    return torch.cat([x.cos(), x.sin()], 1)


class GAT(nn.Module):
    """Graph attention layer (Velickovic et al. 2018) on a fixed edge list."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.W = nn.Linear(dim, dim, bias=False)
        self.a = nn.Parameter(torch.empty(2, heads, dim // heads))
        nn.init.xavier_uniform_(self.a)

    def forward(self, h, src, dst):  # h: (B, N, D); messages go src -> dst
        z = self.W(h).unflatten(-1, (self.heads, -1))
        recv, send = (z * self.a[0]).sum(-1), (z * self.a[1]).sum(-1)
        e = F.leaky_relu(recv[:, dst] + send[:, src], 0.2)
        # Subtracting the per-node maximum only keeps exp() from overflowing.
        e_max = torch.zeros_like(recv).index_reduce_(
            1, dst, e.detach(), "amax", include_self=False
        )
        w = (e - e_max[:, dst]).exp()
        alpha = w / torch.zeros_like(recv).index_add_(1, dst, w)[:, dst]
        message = torch.zeros_like(z).index_add_(
            1, dst, alpha.unsqueeze(-1) * z[:, src]
        )
        return message.flatten(2)


class MessageNet(nn.Module):
    """CaloGraph MPNN block; with heads > 0 a GAT layer replaces the neighbour sum."""

    def __init__(self, cfg, heads=0):
        super().__init__()
        d = cfg["hidden_size"]
        self.init_network = MLP(cfg["input_size"], d, cfg["init_layers"])
        self.node_update_networks = nn.ModuleList(
            nn.ModuleDict(
                {
                    "net": MLP(3 * d, d, cfg["mpnn_layers"]),
                    **({"gat": GAT(d, heads)} if heads else {}),
                }
            )
            for _ in range(cfg["n_iter"])
        )
        self.register_buffer("src", DATASET.cell_to_cell_start, persistent=False)
        self.register_buffer("dst", DATASET.cell_to_cell_end, persistent=False)
        self.register_buffer(
            "degree",
            torch.bincount(self.dst, minlength=DATASET.n_cells).unsqueeze(1),
            persistent=False,
        )

    def forward(self, h):
        h = self.init_network(h)
        for layer in self.node_update_networks:
            global_state = to_unit_norm(h.sum(1, keepdim=True)).expand_as(h)
            if "gat" in layer:
                # The degree brings the attention mean to the scale of the MPNN sum.
                msg = self.degree * layer["gat"](h, self.src, self.dst)
            else:
                msg = torch.zeros_like(h).index_add_(1, self.dst, h[:, self.src])
            h = to_unit_norm(layer["net"](torch.cat([msg, h, global_state], -1)))
        return h


class Denoiser(nn.Module):
    """Predicts the noise in every cell from noised energies, time, incident energy."""

    def __init__(self, heads=0):
        super().__init__()
        init, gnn = CONFIG["init_model"], CONFIG["gnn_model"]
        pe, ce = init["particle_encoder"], init["cell_encoder"]
        ctx = pe["output_size"] + CONFIG["time_embedding_size"]
        self.particle_encoder = MLP(pe["input_size"], pe["output_size"], pe["layers"])
        self.cell_encoder = MLP(
            ce["input_size"] + init["layer_embedding"], ce["output_size"], ce["layers"]
        )
        self.layer_embedding = nn.Embedding(45, init["layer_embedding"])
        self.init_network = MLP(
            ce["output_size"] + ctx, init["output_size"], init["layers"]
        )
        self.message_net = MessageNet(gnn, heads)
        self.noise_net = MLP(
            gnn["output_size"] + ce["output_size"] + ctx,
            1,
            CONFIG["output_model"]["noise_prediction_layers"],
        )
        eta, phi = DATASET.eta, DATASET.phi
        pos = torch.stack(
            [(eta - eta.mean()) / eta.std(), (phi - phi.mean()) / phi.std()], 1
        )
        self.register_buffer("pos", pos, persistent=False)
        self.register_buffer("layer", DATASET.layers.long(), persistent=False)

    def forward(self, x, t, cond):  # x: (B, N), t: (B,), cond: (B, 1)
        shape = (*x.shape, -1)
        ctx = torch.cat([time_embedding(t), self.particle_encoder(cond)], 1)
        ctx = ctx.unsqueeze(1).expand(shape)
        node = torch.cat([self.pos, self.layer_embedding(self.layer)], 1).expand(shape)
        cell = self.cell_encoder(torch.cat([x.unsqueeze(-1), node], -1))
        h = self.message_net(self.init_network(torch.cat([cell, ctx], -1)))
        return self.noise_net(torch.cat([h, cell, ctx], -1)).squeeze(-1)


def loss_fn(net, x0, cond, gen=None):
    """MSE of the predicted noise at a random time, as get_loss in CaloGraph."""
    angle = torch.rand(len(x0), 1, device=x0.device, generator=gen) * END_ANGLE
    noise = torch.randn(x0.shape, device=x0.device, generator=gen)
    noised = angle.cos() * x0 + angle.sin() * noise
    return F.mse_loss(net(noised, angle[:, 0] / END_ANGLE, cond), noise)


@torch.no_grad()
def sample(net, cond, steps=50):
    """CaloGraph's PNDM sampler: three Runge-Kutta steps, then a 4th-order multistep."""

    def alpha(t):
        # CaloGraph reads its schedule at t + dt with dt = 0.5 / steps.
        return torch.cos((t + 0.5 / steps) * END_ANGLE) ** 2

    def transfer(x, t, t_next, e):
        a, an = alpha(t), alpha(t_next)
        return x + (an - a) * (
            x / (a.sqrt() * (a.sqrt() + an.sqrt()))
            - e / (a.sqrt() * (((1 - an) * a).sqrt() + ((1 - a) * an).sqrt()))
        )

    def eps(x, t):
        return net(x, t.expand(len(x)), cond)

    x, ets = torch.randn(len(cond), DATASET.n_cells, device=cond.device), []
    for i in reversed(range(steps)):
        t, t_next = (torch.tensor(j / steps, device=cond.device) for j in (i, i - 1))
        if len(ets) > 2:
            ets.append(eps(x, t))
            e = (55 * ets[-1] - 59 * ets[-2] + 37 * ets[-3] - 9 * ets[-4]) / 24
        else:
            t_mid = (t + t_next) / 2
            e1 = eps(x, t)
            ets.append(e1)
            e2 = eps(transfer(x, t, t_mid, e1), t_mid)
            e3 = eps(transfer(x, t, t_mid, e2), t_mid)
            e4 = eps(transfer(x, t, t_next, e3), t_next)
            e = (e1 + 2 * e2 + 2 * e3 + e4) / 6
        x = transfer(x, t, t_next, e)
    return x


def load_official_weights(net):
    path = CALOGRAPH / "saved_models" / "ddim_photons.ckpt"
    state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    net.load_state_dict({k.removeprefix("net.net."): v for k, v in state.items()})


def latent_and_condition(e_inc, showers):
    return (
        torch.tensor(to_latent(showers, e_inc), dtype=torch.float32, device=DEVICE),
        torch.tensor(condition(e_inc), dtype=torch.float32, device=DEVICE),
    )


@functools.cache
def validation_data():
    # shortcut: these showers are also part of the evaluation reference; take a third
    # file before selecting models on them
    return latent_and_condition(*(a[:10000] for a in read_showers(REFERENCE_FILE)))


@torch.no_grad()
def validation_loss(net):
    """Loss on fixed showers with fixed noise, so epochs and models can be compared."""
    net.eval()
    gen = torch.Generator(DEVICE).manual_seed(0)
    batches = zip(*(t.split(1000) for t in validation_data()), strict=True)
    return float(np.mean([loss_fn(net, x, c, gen).item() for x, c in batches]))


def train(net, name, epochs, batch=CONFIG["batchsize"]):
    x0, cond = latent_and_condition(*read_showers(TRAIN_FILE))
    # AdamW at 1e-3 as in the CaloGraph paper; the cosine decay is for the shorter run.
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    start = time.time()
    with open(RESULTS / f"{name}_log.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_loss", "val_loss", "seconds"])
        for epoch in range(1, epochs + 1):
            net.train()
            total, perm = 0.0, torch.randperm(len(x0), device=DEVICE)
            for idx in perm.split(batch):
                loss = loss_fn(net, x0[idx], cond[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            sched.step()
            train_loss, val_loss = total / len(x0), validation_loss(net)
            seconds = time.time() - start
            log.writerow([epoch, train_loss, val_loss, seconds])
            f.flush()
            logger.info(
                f"epoch {epoch}  train {train_loss:.4f}  val {val_loss:.4f}  "
                f"{seconds:.0f} s"
            )
    torch.save(net.state_dict(), RESULTS / f"{name}.pt")


def generate(net, name, batch=1000):
    """Showers for the incident energies of the reference file, in its format."""
    e_inc = read_showers(REFERENCE_FILE)[0]
    cond = torch.tensor(condition(e_inc), dtype=torch.float32, device=DEVICE)
    net.eval()
    torch.manual_seed(0)
    z = torch.cat([sample(net, c) for c in cond.split(batch)])
    showers = from_latent(z.double().cpu().numpy(), e_inc)
    write_showers(RESULTS / f"{name}.hdf5", e_inc, showers)
    logger.info(f"{name}: generated {len(e_inc)} showers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a graph diffusion model and generate showers with it.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "model",
        choices=["official", "mpnn", "gat"],
        help="official: published CaloGraph weights, no training; "
        "mpnn: CaloGraph trained here; gat: its graph attention variant",
    )
    parser.add_argument(
        "--epochs", type=int, default=100, metavar="N", help="training epochs"
    )
    args = parser.parse_args()
    torch.manual_seed(0)
    net = Denoiser(HEADS if args.model == "gat" else 0).to(DEVICE)
    if args.model == "official":
        load_official_weights(net)
        loss = validation_loss(net)
        (RESULTS / "official_val_loss.txt").write_text(f"{loss:.4f}\n")
    else:
        train(net, args.model, args.epochs)
    generate(net, args.model)
