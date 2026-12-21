import pytest
import torch
import torch.nn.functional as F

from diffusion import (
    DATASET,
    GAT,
    HEADS,
    Denoiser,
    from_latent,
    load_official_weights,
    to_latent,
    to_unit_norm,
)
from shower_files import TRAIN_FILE, read_showers

CELLS, FEATURES = 368, 150
SRC, DST = DATASET.cell_to_cell_start, DATASET.cell_to_cell_end
CUDA = pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def test_cell_graph():
    edges = set(zip(SRC.tolist(), DST.tolist(), strict=True))
    assert DATASET.n_cells == CELLS
    assert len(SRC) == len(edges) == 1478
    assert all((dst, src) in edges for src, dst in edges)
    assert torch.bincount(DST, minlength=CELLS).min() >= 1


def test_energy_transformation_is_invertible():
    e_inc, showers = (a[:2000] for a in read_showers(TRAIN_FILE))
    restored = from_latent(to_latent(showers, e_inc), e_inc)
    assert abs(restored - showers).max() < 1e-6 * e_inc.max()


@pytest.mark.parametrize("device", ["cpu", CUDA])
def test_gat_layer_equals_dense_masked_attention(device):
    torch.manual_seed(0)
    gat = GAT(FEATURES, HEADS).to(device)
    h = torch.randn(2, CELLS, FEATURES, device=device)
    src, dst = SRC.to(device), DST.to(device)
    receives_from = torch.zeros(CELLS, CELLS, dtype=torch.bool, device=device)
    receives_from[dst, src] = True

    z = gat.W(h).unflatten(-1, (HEADS, -1))
    received, sent = (z * gat.a[0]).sum(-1), (z * gat.a[1]).sum(-1)
    score = F.leaky_relu(received[:, :, None] + sent[:, None, :], 0.2)
    score = score.masked_fill(~receives_from[None, :, :, None], -torch.inf)
    dense = torch.einsum("bijk,bjkf->bikf", score.softmax(2), z).flatten(2)

    assert (gat(h, src, dst) - dense).abs().max() < 1e-6


def test_gat_message_is_smaller_than_mpnn_sum():
    torch.manual_seed(0)
    h = to_unit_norm(torch.randn(4, CELLS, FEATURES))
    gat_message = GAT(FEATURES, HEADS)(h, SRC, DST)
    mpnn_sum = torch.zeros_like(h).index_add_(1, DST, h[:, SRC])
    assert abs(gat_message.norm(dim=-1).mean() - 0.29) < 0.02
    assert abs(mpnn_sum.norm(dim=-1).mean() - 1.98) < 0.05


def test_official_checkpoint_loads_strictly():
    load_official_weights(Denoiser())


def test_parameter_counts():
    assert parameter_count(Denoiser()) == 823617
    assert parameter_count(Denoiser(HEADS)) == 914817
