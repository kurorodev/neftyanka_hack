"""Conditional VAE for circle parameters from partially observed cross sections."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

WEIGHTS = Path(__file__).with_name("section.pt")
SAMPLES = 64
LATENT = 4


class SectionVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.points = nn.Sequential(nn.Linear(2, 48), nn.SiLU(), nn.Linear(48, 64), nn.SiLU())
        self.encoder = nn.Sequential(nn.Linear(131, 96), nn.SiLU(), nn.Linear(96, 2 * LATENT))
        self.decoder = nn.Sequential(nn.Linear(128 + LATENT, 128), nn.SiLU(),
                                     nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 3))

    def condition(self, x):
        features = self.points(x)
        return torch.cat((features.mean(1), features.amax(1)), dim=1)

    def decode(self, context, z):
        output = self.decoder(torch.cat((context, z), dim=1))
        return torch.cat((output[:, :2], nn.functional.softplus(output[:, 2:])), dim=1)

    def forward(self, x, target):
        context = self.condition(x)
        mu, logvar = self.encoder(torch.cat((context, target), dim=1)).chunk(2, dim=1)
        logvar = logvar.clamp(-10, 5)
        z = mu + torch.exp(.5 * logvar) * torch.randn_like(mu)
        kl = .5 * (mu.square() + logvar.exp() - 1 - logvar).sum(1).mean()
        return self.decode(context, z), kl


def normalize(x):
    origin = x.mean(1, keepdim=True)
    scale = ((x - origin).square().sum(2).mean(1)).sqrt().clamp_min(1e-6)
    return (x - origin) / scale[:, None, None], origin[:, 0], scale


def synthetic(batch, device):
    start = torch.rand(batch, 1, device=device) * (2 * torch.pi)
    arc = (0.42 + torch.rand(batch, 1, device=device) * 1.4) * torch.pi
    theta = start + arc * torch.rand(batch, SAMPLES, device=device)
    x = torch.stack((theta.cos(), theta.sin()), dim=2)
    x += torch.randn_like(x) * torch.rand(batch, 1, 1, device=device) * .055
    normalized, origin, scale = normalize(x)
    target = torch.cat((-origin, torch.ones_like(scale[:, None])), dim=1) / scale[:, None]
    return normalized, target


@torch.no_grad()
def proposals(model, x, count=24):
    context = model.condition(x).repeat_interleave(count, dim=0)
    rng = torch.Generator(device=x.device).manual_seed(17)
    z = torch.randn(len(context), LATENT, generator=rng, device=x.device)
    return model.decode(context, z).reshape(len(x), count, 3)


def load_model():
    model = SectionVAE()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model.eval()


def refine(model, obj, section, basis):
    # Compare sampled hypotheses to all observed points, retaining the geometric
    # estimate when it agrees better with the scan.
    indices = np.random.default_rng(42).integers(len(section), size=(4, SAMPLES))
    x, origin, scale = normalize(torch.tensor(section[indices], dtype=torch.float32))
    candidates = proposals(model, x) * scale[:, None, None]
    candidates[:, :, :2] += origin[:, None, :]
    candidates = candidates.numpy().reshape(-1, 3)
    initial = obj["center"] @ basis
    valid = (np.linalg.norm(candidates[:, :2] - initial, axis=1) < .25 * obj["radius"])
    valid &= abs(candidates[:, 2] - obj["radius"]) < .25 * obj["radius"]
    valid &= (candidates[:, 2] >= .025) & (candidates[:, 2] <= .5)
    obj["generated"] = len(candidates)
    if not valid.any():
        return
    candidates = candidates[valid]
    error = np.linalg.norm(section[:, None] - candidates[None, :, :2], axis=2)
    residuals = np.median(abs(error - candidates[:, 2]), axis=0)
    best = residuals.argmin()
    if residuals[best] < obj["residual"]:
        obj["center"] += basis @ (candidates[best, :2] - initial)
        obj.update(radius=float(candidates[best, 2]), residual=residuals[best], method="cvae")
