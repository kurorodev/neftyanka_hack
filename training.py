"""Training and evaluation shared with the notebook."""
import json
from pathlib import Path

import numpy as np
import torch
from generator import WEIGHTS, SAMPLES, SectionVAE, normalize, proposals, synthetic


def site_examples(stations, exclude=("S008",)):
    from assembly import prepare, cache_path
    prepare(stations)
    rng = np.random.default_rng(16)
    sections, radii, sources = [], [], []
    for name, station in stations.items():
        if name in exclude:
            continue
        with np.load(cache_path(station)) as data:
            for idx, obj in enumerate(json.loads(data["objects"].item())):
                if obj["type"] != "pipe" or obj["support"] < 100 or obj["residual"] > .003:
                    continue
                center = np.array(obj["center"]) @ obj["basis"]
                radial = data[str(idx)] - center
                sections.append(rng.choice(radial, size=512, replace=True))
                radii.append(obj["radius"])
                sources.append(name)
    return np.asarray(sections, dtype="f4"), np.asarray(radii, dtype="f4"), sources


def scan_examples(names, device):
    """Bootstrap weak targets from well-supported geometrical fits."""
    from geometry import frame, pipes
    from recap import catalog, read_cloud
    stations, _ = catalog(Path(__file__).resolve().parent)
    rng = np.random.default_rng(16)
    sections, targets = [], []
    for name in names:
        if name not in stations:
            print(f"{name} отсутствует в ZIP")
            continue
        cloud, _ = read_cloud(stations[name], 200000)
        local = cloud[np.linalg.norm(cloud, axis=1) < 10]
        if len(local) < 100:
            continue
        xyz, normals, rotation = frame(local)
        for axis in range(3):
            for obj in pipes(xyz, normals, axis, rotation, rng):
                if obj["support"] < 100 or obj["residual"] > .003:
                    continue
                center = obj["center"] @ obj["basis"]
                radial = obj["section"] - center
                sections.append(rng.choice(radial, size=512, replace=True))
                targets.append(obj["radius"])
        print(name, "накоплено сечений:", len(sections))
    if not sections:
        return None
    return (torch.tensor(np.stack(sections), device=device, dtype=torch.float32),
            torch.tensor(targets, device=device, dtype=torch.float32))


def real_batch(examples, batch, device):
    sections, radii = examples
    ids = torch.randint(len(sections), (batch,), device=device)
    indices = torch.randint(sections.size(1), (batch, SAMPLES), device=device)
    observed = sections[ids[:, None], indices]
    theta = torch.rand(batch, 1, device=device) * (2 * torch.pi)
    x, y = observed.unbind(2)
    rotated = torch.stack((x * theta.cos() - y * theta.sin(), x * theta.sin() + y * theta.cos()), 2)
    normalized, origin, scale = normalize(rotated)
    return normalized, torch.cat((-origin, radii[ids, None]), 1) / scale[:, None]


@torch.no_grad()
def validation_error(model, validation, truth):
    samples = proposals(model, validation)
    distances = (validation[:, None] - samples[:, :, None, :2]).norm(dim=-1)
    score = (distances - samples[:, :, 2:]).abs().median(2).values
    selected = samples[torch.arange(len(samples), device=validation.device), score.argmin(1)]
    return (selected[:, 2] / truth[:, 2] - 1).abs().median().item()


def train(steps=3000, batch=256, device="cuda", output=WEIGHTS, examples=None, initial=None):
    torch.manual_seed(2026)
    model = SectionVAE().to(device)
    if initial is not None:
        model.load_state_dict(torch.load(initial, map_location=device, weights_only=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00035 if initial is not None else .002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00012)
    validation, truth = synthetic(512, device)
    best = validation_error(model, validation, truth) if initial is not None else float("inf")
    if initial is not None:
        print(f"До обучения: {best:.2%}", flush=True)
        if initial != output:
            torch.save(model.state_dict(), output)
    for step in range(1, steps + 1):
        x, target = synthetic(batch, device)
        if examples is not None:
            count = batch // 4
            x[:count], target[:count] = real_batch(examples, count, device)
        prediction, kl = model(x, target)
        loss = (prediction - target).square().mean() + .001 * kl
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        schedule.step()
        if step % 250 == 0 or step == steps:
            error = validation_error(model, validation, truth)
            print(f"{step}/{steps}  loss {loss.item():.5f}  медианная ошибка радиуса {error:.2%}", flush=True)
            if error < best:
                best = error
                temporary = output.with_suffix(".tmp")
                torch.save(model.state_dict(), temporary)
                temporary.replace(output)
    return best
