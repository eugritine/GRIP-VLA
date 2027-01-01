"""Construct the five clean action estimates used to fit the spectral readout."""

import json
from pathlib import Path

import numpy as np

from wave_read.model import fit

WINDOWS = 10 * 45 * 5
TARGET_SHAPE = (WINDOWS, 10, 7)
TAPE_SHAPE = (5, *TARGET_SHAPE)


def training_windows():
    """Select five evenly spaced valid windows from each training demonstration."""
    import torch

    images, goals, targets, offsets = [], [], [], []
    stream_size = 0
    for task in range(10):
        path = Path(f"data/features/{task:02}.pt")
        d = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        if not {"episode", "goal", "features", "actions"}.issubset(d):
            raise ValueError(
                f"Full demonstration cache required at {path}. Run scripts/cache.py first."
            )
        ids = d["episode"]
        if ids.ndim != 1 or torch.unique_consecutive(ids).tolist() != list(range(50)):
            raise ValueError(f"Expected 50 ordered demonstrations in {path}")
        selected = []
        for demo in range(50):
            rows = (ids == demo).nonzero().flatten()
            uniform = torch.linspace(0, len(rows) - 1, 5).round().long()
            # The noise stream indexes uniform and transition windows together.
            # Only uniform windows from demonstrations 0-44 enter the fit.
            grip = d["actions"][rows, :, 6]
            transitions = (grip[:, 4] != grip[:, 5]).nonzero().flatten()
            index = torch.cat((uniform, transitions)).unique(sorted=True)
            if demo < 45:
                if len(uniform.unique()) != 5:
                    raise ValueError(f"Too few valid windows in {path}, demonstration {demo}")
                offsets.append(stream_size + torch.searchsorted(index, uniform))
                selected.append(rows[uniform])
            stream_size += len(index)
        keep = torch.cat(selected)
        images.append(d["features"][keep])
        goals.append(d["goal"].expand(len(keep), -1, -1))
        targets.append(d["actions"][keep])
    generator = torch.Generator().manual_seed(51001)
    noise = torch.randn(stream_size, 10, 7, generator=generator)[torch.cat(offsets)]
    x, g, y = map(torch.cat, (images, goals, targets))
    if x.shape != (WINDOWS, 2, 2048) or g.shape != (WINDOWS, 1, 512) or y.shape != TARGET_SHAPE:
        raise ValueError("Invalid shape in the training cache")
    if not all(torch.isfinite(t).all() for t in (x, g, y)) or not (y[..., 6].abs() == 1).all():
        raise ValueError("Expected finite observations and targets with binary gripper signs")
    return x, g, y, noise


def phase_network(seed, device):
    """Load the action network without instantiating the frozen image and text encoders."""
    import torch
    from mode.models.edm_diffusion.gc_sampling import get_sigmas_exponential
    from mode.models.edm_diffusion.score_wrappers import GCDenoiser
    from omegaconf import OmegaConf

    from phase.model import attach

    folder = Path("runs/phase") / str(seed)
    meta = json.loads((folder / "done.json").read_text())
    if (meta["tag"], meta["seed"], meta["steps"]) != ("phase", seed, 2000):
        raise ValueError(f"Expected a 2,000-step phase checkpoint at {folder}")
    cfg = OmegaConf.load("config.yaml").model
    if (cfg.num_sampling_steps, cfg.sigma_min, cfg.sigma_max, cfg.sigma_data) != (
        5,
        0.001,
        80,
        0.5,
    ):
        raise ValueError("Expected the five-step LIBERO-10 noise schedule")
    cfg.model.inner_model.obs_dim = 2048
    cfg.model.inner_model.device = "cpu"
    net = GCDenoiser(cfg.model.inner_model, cfg.sigma_data)
    attach(net)
    names = {"keys", "views", "means", "motions", "log_prior", "goals"}
    bank = {k: v.clone() for k, v in net.named_buffers() if k.rsplit(".", 1)[-1] in names}
    state = torch.load(folder / "action_2000.pt", weights_only=True, map_location="cpu", mmap=True)
    net.load_state_dict(state, strict=True)
    buffers = dict(net.named_buffers())
    for k, v in bank.items():
        # CPU implementations of log(count) may differ by a single rounding step.
        atol = 2e-7 if k.endswith(".log_prior") else 0.0
        if not torch.allclose(buffers[k], v, rtol=0, atol=atol):
            raise ValueError(f"Checkpoint and phase memory disagree on {k}")
    sigmas = get_sigmas_exponential(cfg.num_sampling_steps, cfg.sigma_min, cfg.sigma_max, device)
    return net.eval().requires_grad_(False).to(device), sigmas


def replay(seed, device="cpu", batch_size=64):
    """Replay training windows once and capture the five estimates of each chunk."""
    import torch
    from mode.models.edm_diffusion.gc_sampling import sample_ddim

    with torch.inference_mode():
        x, goals, targets, noise = training_windows()
        net, sigmas = phase_network(seed, device)
        tasks = torch.arange(10).repeat_interleave(45 * 5)
        if not torch.equal(net.inner_model.retrieve(goals.to(device)).cpu(), tasks):
            raise ValueError("The stored goals do not match the phase checkpoint")
        batches = []
        for i in range(0, WINDOWS, batch_size):
            features, goal, z = (a[i : i + batch_size].to(device) for a in (x, goals, noise))
            estimates = []

            def record(row, estimates=estimates):
                if row["i"] != len(estimates):
                    raise RuntimeError("Out-of-order denoising estimates")
                estimates.append(row["denoised"].clone())

            last = sample_ddim(
                net,
                {"state_images": features},
                z * 80,
                goal,
                sigmas,
                disable=True,
                callback=record,
            )
            if len(estimates) != 5 or not torch.equal(last, estimates[-1]):
                raise RuntimeError("DDIM replay did not finish at the fifth estimate")
            batches.append(torch.stack(estimates).cpu())
            print(f"Replayed {min(i + batch_size, WINDOWS)}/{WINDOWS} training windows", flush=True)
        return torch.cat(batches, dim=1).numpy(), targets.numpy()


def train(tape, targets):
    if tape.shape != TAPE_SHAPE or targets.shape != TARGET_SHAPE:
        raise ValueError(f"Expected arrays with shapes {TAPE_SHAPE} and {TARGET_SHAPE}")
    if not np.isfinite(tape).all() or not np.isfinite(targets).all():
        raise ValueError("Non-finite training data")
    if not (np.abs(targets[..., 6]) == 1).all():
        raise ValueError("Expected target gripper signs in {-1, 1}")
    return fit(tape, targets)
