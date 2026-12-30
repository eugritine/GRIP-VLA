"""Continue public MoDE on LIBERO-10 with or without demonstration phase memory."""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from scripts.cache import tasks, validate

STEPS = 2000
BATCH = 192


def load_data():
    images, actions, labels, goals, held_out = [], [], [], [], []
    for i, (_, text) in enumerate(tasks()):
        path = Path(f"data/features/{i:02}.pt")
        row = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        validate(row, text)
        images.append(row["features"])
        actions.append(row["actions"])
        labels.append(torch.full((len(row["episode"]),), i))
        goals.append(row["goal"])
        held_out.append(row["episode"] >= 45)
    mask = torch.cat(held_out)
    train = (~mask).nonzero().flatten()
    dev = mask.nonzero().flatten()
    if len(goals) != 10 or len(train) != 120379 or not len(dev):
        raise ValueError(f"Unexpected LIBERO-10 split: {len(train)} train, {len(dev)} dev windows")
    print("Windows", len(train), "training,", len(dev), "development")
    return [torch.cat(items) for items in (images, actions, labels, goals)], train, dev


def loss(model, data, idx):
    from mode.models.edm_diffusion.utils import rand_log_logistic

    x, a, t, g = data
    device = next(model.parameters()).device
    y = a[idx].to(device)
    goal = g[t[idx]].to(device)
    state = {"state_images": x[idx].to(device)}
    sigma = rand_log_logistic(
        (len(y),), loc=math.log(0.5), scale=0.5, min_value=0.001, max_value=80.0, device=device
    )
    noise = torch.randn_like(y)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model.loss(state, y, goal, noise, sigma)[0]


@torch.no_grad()
def score(model, data, dev, batch_size=BATCH):
    """Use the same fixed validation subset and noise at each evaluation."""
    device = next(model.parameters()).device
    model.eval()
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        torch.manual_seed(51001)
        indices = dev[torch.randperm(len(dev))[:1536]]
        result = (
            torch.stack([loss(model, data, idx) for idx in indices.split(batch_size)]).mean().item()
        )
    model.train()
    if not math.isfinite(result):
        raise FloatingPointError("Non-finite development loss")
    return result


def train(tag, seed=243, steps=STEPS, batch_size=BATCH, output_root=Path("runs")):
    from scripts.policy import Policy

    if tag not in ("base", "phase") or steps <= 0 or batch_size <= 0:
        raise ValueError("Expected base or phase and positive steps and batch size.")
    out = Path(output_root) / tag / str(seed)
    if out.is_dir() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty. Choose a different --output-root.")
    torch.manual_seed(seed)
    policy = Policy()
    model = policy.model
    # The cache contains frozen CLIP and FiLM outputs. Only the action network trains.
    policy.static_resnet.cpu()
    policy.gripper_resnet.cpu()
    policy.language_goal.cpu()
    data, tr, dev = load_data()
    if tag == "phase":
        from phase.model import gradients, install

        install(model, data)
    model.requires_grad_(True).train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-5, betas=(0.9, 0.95), weight_decay=0.05, fused=True
    )
    print("Training", tag, seed, "parameters", sum(p.numel() for p in model.parameters()))
    # Match minibatches and diffusion noise across the two initializations.
    torch.manual_seed(seed)
    batches = torch.Generator().manual_seed(seed)
    torch.cuda.empty_cache()
    initial = score(model, data, dev, batch_size)
    print("Initial development loss", initial)
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with (out / "metrics.jsonl").open("x") as metrics:
        for step in range(1, steps + 1):
            idx = tr[torch.randint(len(tr), (batch_size,), generator=batches)]
            optimizer.zero_grad(set_to_none=True)
            value = loss(model, data, idx)
            value.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            if step == 1 and tag == "phase":
                gradients(model)
            optimizer.step()
            if step in (1, 2, 5, 10, steps) or step % 25 == 0:
                rec = {
                    "step": step,
                    "train_loss": value.item(),
                    "grad": norm.item(),
                    "seconds": round(time.monotonic() - start, 2),
                    "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                }
                if step % 250 == 0 or step == steps:
                    rec["dev_loss"] = score(model, data, dev, batch_size)
                line = json.dumps(rec, allow_nan=False)
                print(line, flush=True)
                print(line, file=metrics, flush=True)
            if step in (1000, steps):
                tmp = out / "action.tmp"
                torch.save(model.state_dict(), tmp)
                tmp.replace(out / f"action_{step}.pt")
    meta = {
        "tag": tag,
        "seed": seed,
        "steps": steps,
        "batch": batch_size,
        "initial_dev": initial,
        "final_dev": rec["dev_loss"],
    }
    (out / "done.json").write_text(json.dumps(meta) + "\n")
    print("Completed", meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=("base", "phase"))
    parser.add_argument("seed", type=int, nargs="?", default=243)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--batch-size", type=int, default=BATCH)
    parser.add_argument("--output-root", type=Path, default=Path("runs"))
    args = parser.parse_args()
    train(args.tag, args.seed, args.steps, args.batch_size, args.output_root)
