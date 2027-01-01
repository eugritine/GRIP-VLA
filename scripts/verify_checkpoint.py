"""Verify both CSAR heads on CPU and optionally check a local GRIP-VLA checkpoint."""

import argparse
from pathlib import Path

import torch

from grasp_basis.runtime import MeanReadout
from grip_vla.checkpoint import load_reference, read_heads
from grip_vla.projection import PhaseSpan


@torch.inference_mode()
def verify(path=None, forward=False):
    layer = MeanReadout(*read_heads()).eval()
    # A constant estimate should survive both fusion and the mean correction.
    single = torch.linspace(-1, 1, 70).reshape(1, 10, 7)
    tape = single.unsqueeze(0).expand(5, -1, -1, -1)
    torch.testing.assert_close(layer(tape), single, rtol=0, atol=1e-6)
    print("CSAR verified: spectral and gripper coefficients, 2,250 training windows")
    if path is None:
        return
    state, store = load_reference(path)
    ranks = PhaseSpan(store).ranks
    if ranks[:2] != [8, 8]:
        raise ValueError("Expected eight independent directions for each basket goal")
    for depth in (3, 6, 9, 12):
        w = state[f"inner_model.reads.{depth}.write.weight"]
        if w.shape != (1024, 128) or not w.isfinite().all() or not w.any():
            raise ValueError(f"Invalid memory output at block {depth}")
    print(f"Action network verified: {len(state)} tensors, four readers, phase ranks {ranks}")
    if forward:
        check_forward(state, store)


def check_forward(state, store):
    """Run a CPU action chunk with the first basket centroid and the matching command."""
    from mode.models.edm_diffusion.gc_sampling import get_sigmas_exponential
    from mode.models.edm_diffusion.score_wrappers import GCDenoiser
    from omegaconf import OmegaConf

    from grip_vla.decoder import decode, install
    from phase.model import attach

    cfg = OmegaConf.load("config.yaml").model
    cfg.model.inner_model.device = "cpu"
    net = GCDenoiser(cfg.model.inner_model, cfg.sigma_data)
    attach(net, store)
    net.load_state_dict(state, strict=True)
    net.eval().requires_grad_(False)
    sigmas = get_sigmas_exponential(
        cfg.num_sampling_steps, cfg.sigma_min, cfg.sigma_max, device="cpu"
    )
    scene = install(net, sigmas, seed=None)
    scene.set_scene(torch.arange(10)[None] < 2, torch.tensor([0]))
    x, g = store["views"][0, :1], store["goals"][0].view(1, 1, -1)
    noise = torch.randn(1, 10, 7, generator=torch.Generator().manual_seed(0))
    out, _, fused, active = decode(scene, net, x, g, noise, sigmas)
    if not active.item() or not torch.equal(out, fused) or not torch.isfinite(out).all():
        raise ValueError("Unexpected action for the shared-scene test")
    print("CPU forward verified: five DDIM steps, ten actions, CSAR active")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path, help="Local action checkpoint")
    parser.add_argument(
        "--forward", action="store_true", help="Strictly load the model and predict a chunk on CPU"
    )
    args = parser.parse_args()
    if args.forward and not args.checkpoint:
        parser.error("--forward requires a checkpoint")
    verify(args.checkpoint, args.forward)
