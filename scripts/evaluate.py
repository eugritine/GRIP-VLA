"""Run matched LIBERO-10 episodes from the command and reset manifests."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from confirmation.design_pro import TASKS, load, plan_all
from language.design import plan

CONTROLS = (
    "full",
    "no_memory",
    "raw_camera",
    "raw_value",
    "raw_both",
    "no_projection",
    "dct",
    "last",
)
VIEWS = ("agentview_image", "robot0_eye_in_hand_image")


def requests(split):
    if split == "heldout":
        return list(plan_all().values())
    tasks = load("tasks.json", TASKS)
    rows = [r for i, t in enumerate(tasks) for r in plan(t["name"], i, t["canonical"])]
    if len(rows) != 603 or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Incomplete development manifest")
    return rows


def load_actor(name, seed, control, checkpoint=None):
    import torch

    from phase.export import checked_specialize
    from scripts.policy import Policy

    store = None
    if checkpoint is not None:
        from grip_vla.checkpoint import load_reference

        if name not in ("grip", "phase") or seed is not None:
            raise ValueError("Select a reference checkpoint or a local training run")
        weights, store = load_reference(checkpoint)
    p = Policy()
    tag = "phase" if name == "grip" else name
    if tag != "published":
        from phase.model import attach

        if tag == "phase":
            attach(p.model, store)
        if checkpoint is None:
            path = Path("runs") / tag / str(seed) / "action_2000.pt"
            weights = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        p.model.load_state_dict(weights, strict=True)
    p.eval().requires_grad_(False)
    actor = None
    if name == "grip":
        from grip_vla import interventions
        from grip_vla.online import Online

        actor = Online(seed)
        actor.prepare(p)
        if control in ("last", "dct"):
            actor.policy.readout.mode = control
        elif control != "full":
            actor.intervention = interventions.install(p, control)
    checked_specialize(p, store)
    return p, actor


def rollout(env, initial_state, row, p, actor):
    import numpy as np
    import torch

    text = row["text"]
    g = actor.encode_instruction(p, text) if actor else p.text([text])
    rng = torch.Generator(device="cuda").manual_seed(row["seed"])
    random.seed(row["seed"])
    np.random.seed(row["seed"])
    env.seed(row["seed"])
    env.reset()
    obs = env.set_init_state(np.asarray(initial_state))
    for _ in range(5):
        obs, _, done, _ = env.step(np.zeros(7))
    if done:
        raise ValueError(f"Goal already satisfied at {row['key']}")

    digest = hashlib.sha256(np.asarray(initial_state).tobytes())
    for value in (env.get_sim_state(), env.sim.model.body_pos, env.sim.model.body_quat):
        digest.update(np.round(value, 10).tobytes())
    physical = digest.hexdigest()
    for key in VIEWS:
        digest.update(obs[key].tobytes())

    def views(frame):
        return [torch.from_numpy(np.ascontiguousarray(frame[key]))[None] for key in VIEWS]

    route = {}
    if actor:
        x, w = views(obs)
        g, route = actor.resolve(x.cuda(), w.cuda(), g)
    for step in range(600):
        if step % 10 == 0:
            features = p.encode(*views(obs), g)
            noise = torch.randn(1, 10, 7, generator=rng, device="cuda")
            chunk = p.denoise(features, g, noise)[0].cpu().numpy()
            if chunk.shape != (10, 7) or not np.isfinite(chunk).all():
                raise ValueError("Expected ten finite seven-dimensional actions")
        obs, _, done, _ = env.step(chunk[step % 10])
        if done:
            break
    predicates = env.env.parsed_problem["goal_state"]
    status = [bool(env.env._eval_predicate(term)) for term in predicates]
    if not status or all(status) != bool(done):
        raise RuntimeError("Goal predicates and environment termination disagree")
    return dict(
        **row,
        noise_seed=row["seed"],
        physical=physical,
        first_views=digest.hexdigest(),
        route=route,
        steps=step + 1,
        success=int(done),
        predicates=status,
    )


def run(args, rows):
    import numpy as np
    import torch
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    from scripts.policy import suite

    run_name = "reference" if args.checkpoint is not None else str(args.seed)
    root = args.output / args.split / args.policy / run_name / args.control
    root.mkdir(parents=True, exist_ok=True)
    bench = suite()
    tasks = load("tasks.json", TASKS)
    with torch.inference_mode():
        p, actor = load_actor(args.policy, args.seed, args.control, args.checkpoint)
        starts = {s: bench.get_task_init_states(s) for s in sorted({r["source"] for r in rows})}
        for row in rows:
            dest = root / (row["key"] + ".json")
            if dest.exists():
                record = json.loads(dest.read_text())
                if any(record[k] != v for k, v in row.items()):
                    raise ValueError(f"Manifest changed for {dest}")
                continue
            task = bench.get_task(row["task"])
            if tasks[row["task"]] != {"name": task.name, "canonical": task.language}:
                raise ValueError(f"Task order mismatch for {task.name}")
            path = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
            random.seed(row["seed"])
            np.random.seed(row["seed"])
            env = OffScreenRenderEnv(
                bddl_file_name=str(path), camera_heights=224, camera_widths=224
            )
            try:
                rec = rollout(env, starts[row["source"]][row["state"]], row, p, actor)
            finally:
                env.close()
            rec.update(policy=args.policy, training_seed=args.seed, control=args.control)
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec, allow_nan=False) + "\n")
            tmp.replace(dest)
            print(rec["key"], rec["success"], rec["steps"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("grip", "base", "phase", "published"), default="grip")
    parser.add_argument("--split", choices=("heldout", "development"), default="heldout")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--seed", type=int, help="Select a locally trained run (default: 0)")
    weights.add_argument(
        "--checkpoint",
        type=Path,
        help="Use the local reference action network and packaged readout",
    )
    parser.add_argument("--control", choices=CONTROLS, default="full")
    parser.add_argument("--output", type=Path, default=Path("runs/evaluation"))
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--plan", action="store_true", help="Count requests without loading a model"
    )
    args = parser.parse_args()
    if args.checkpoint is None and args.seed is None:
        args.seed = 0
    if args.checkpoint is not None and args.policy not in ("grip", "phase"):
        parser.error("--checkpoint requires --policy grip or phase")
    if args.policy != "grip" and args.control != "full":
        parser.error("Select --policy grip for component controls")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    rows = requests(args.split)[: args.limit]
    print(args.split, len(rows), dict(Counter(r["kind"] for r in rows)))
    if not args.plan:
        run(args, rows)


if __name__ == "__main__":
    main()
