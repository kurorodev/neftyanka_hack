"""Large CUDA fine-tuning run. Only NumPy, Torch and local model code on the PC."""
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from generator import LATENT, SAMPLES, WEIGHTS, SectionVAE, normalize, proposals, synthetic
from training import real_batch

STEPS = 24000
BATCH = 1024
SEED = 26017


def difficult(batch, device):
    # Partial arcs, varying angular density, a missing sector, sensor noise
    # and occasional off-surface measurements. The true radius is one.
    rand = lambda n: torch.rand(batch, n, device=device)
    t = rand(SAMPLES).pow(.65 + rand(1) * 1.15)
    t = t * .84 + (t > .5) * .16
    theta = rand(1) * (2 * torch.pi) + (.36 + 1.1 * rand(1)) * torch.pi * t
    radius = 1 + (rand(SAMPLES) < .045) * (rand(SAMPLES) - .5) * .38
    raw = torch.stack((theta.cos(), theta.sin()), dim=2) * radius[..., None]
    raw += torch.randn_like(raw) * (.006 + rand(1)[..., None] * .052)
    x, origin, scale = normalize(raw)
    target = torch.cat((-origin, torch.ones_like(scale[:, None])), 1) / scale[:, None]
    return x, target


@torch.no_grad()
def metrics(model, x, truth):
    candidates = proposals(model, x)
    dist = (x[:, None] - candidates[:, :, None, :2]).norm(dim=-1)
    scores = (dist - candidates[:, :, 2:]).abs().median(2).values
    best = candidates[torch.arange(len(x), device=x.device), scores.argmin(1)]
    radius = (best[:, 2] / truth[:, 2] - 1).abs()
    center = (best[:, :2] - truth[:, :2]).norm(dim=1) / truth[:, 2]
    return torch.stack((radius.median(), torch.quantile(radius, .9), center.median()))


@torch.no_grad()
def evaluate(model, validation, step):
    normal, hard = [metrics(model, *pair).cpu().tolist() for pair in validation]
    score = sum(w * (a + .65 * b) for a, b, w in zip(normal, hard, (1., .25, .4)))
    print(f"step={step} radius50/90/center50 (%) " +
          " | ".join(" ".join(f"{e*100:.3f}" for e in row) for row in (normal, hard)) +
          f" score={score:.6f}", flush=True)
    return score


def run(dataset, output, steps=STEPS, batch=BATCH, device="cuda"):
    torch.manual_seed(SEED)
    model = SectionVAE().to(device)
    model.load_state_dict(torch.load(WEIGHTS, map_location=device, weights_only=True))
    with np.load(dataset, allow_pickle=False) as data:
        if np.intersect1d(data["station"], data["excluded"]).size:
            raise ValueError("Held-out station in training data")
        examples = tuple(torch.as_tensor(data[k], device=device) for k in ("x", "y"))
        print("sections",len(examples[0]),"stations",len(np.unique(data["station"])),
              "steps",steps,"batch",batch,flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00028, fused=device == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.000025)
    validation = [fn(2048, device) for fn in (synthetic, difficult)]
    best = evaluate(model, validation, 0)
    best_step = 0
    torch.save(model.state_dict(), output)
    start = time.monotonic()
    for step in range(1, steps + 1):
        n = batch // 4
        parts = (synthetic(batch - 2*n, device), difficult(n, device), real_batch(examples, n, device))
        x, target = (torch.cat(t) for t in zip(*parts))
        context = model.condition(x)
        mu, logvar = model.encoder(torch.cat((context, target), dim=1)).chunk(2, dim=1)
        logvar = logvar.clamp(-10, 5)
        z = mu + (.5 * logvar).exp() * torch.randn_like(mu)
        posterior = model.decode(context, z)
        # At inference the target is unknown. Also train draws from the prior.
        prior = model.decode(context, torch.randn(batch, LATENT, device=device))
        kl = .5 * (mu.square() + logvar.exp() - 1 - logvar).sum(1).mean()
        def error(prediction):
            return F.smooth_l1_loss(prediction / target[:, 2:], target / target[:, 2:], beta=.06)
        loss = error(posterior) + .4 * error(prior) + .0007 * kl
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        schedule.step()
        if step % 1000 == 0 or step == steps:
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            score = evaluate(model, validation, step)
            if score < best:
                best = score
                best_step = step
                temp = output.with_suffix(".tmp")
                torch.save(model.state_dict(), temp)
                temp.replace(output)
            print(f"best={best_step} loss={loss.item():.6f} seconds={time.monotonic()-start:.1f}",flush=True)
    print("Selected step", best_step, flush=True)
