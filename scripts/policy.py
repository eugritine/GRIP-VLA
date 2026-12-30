"""Public MoDE policy for LIBERO-10, including both frozen FiLM encoders."""

from pathlib import Path
from unittest.mock import patch

import timm
import torch
from mode.models.edm_diffusion.gc_sampling import get_sigmas_exponential, sample_ddim
from mode.models.edm_diffusion.score_wrappers import GCDenoiser
from mode.models.networks.clip import build_model, tokenize
from mode.models.perceptual_encoders import pretrained_resnets as resnets
from omegaconf import OmegaConf
from safetensors.torch import load_file
from torch import nn
from torchvision.transforms import functional as TF


def suite():
    from libero.libero.benchmark import get_benchmark

    return get_benchmark("libero_10")()


def _resnet(name, pretrained, num_classes):
    """Load both encoders from the policy checkpoint."""
    return timm.create_model(name, pretrained=False, num_classes=num_classes)


class Policy(nn.Module):
    def __init__(self, checkpoint="data/model_cleaned.safetensors", config="config.yaml"):
        super().__init__()
        if not torch.cuda.is_available():
            raise RuntimeError("MoDE encoding and training require a CUDA GPU.")
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"Missing public MoDE LIBERO-10 checkpoint: {checkpoint}")
        cfg = OmegaConf.load(config)
        cfg.device = "cuda"
        model = cfg.model
        schedule = (model.num_sampling_steps, model.sigma_min, model.sigma_max)
        if schedule != (5, 0.001, 80):
            raise ValueError("Expected the five-step LIBERO-10 noise schedule.")
        model.model.inner_model.obs_dim = 2048  # ResNet-50 feature width per view
        self.model = GCDenoiser(model.model.inner_model, model.sigma_data)
        with patch.object(resnets, "create_model", _resnet):
            self.static_resnet = resnets.FiLMResNet50Policy(512)
            self.gripper_resnet = resnets.FiLMResNet50Policy(512)
        state = load_file(str(checkpoint))
        prefix = "language_goal.clip_rn50."
        clip = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        self.language_goal = nn.Module()
        self.language_goal.clip_rn50 = build_model(clip)
        self.load_state_dict(state, strict=True)
        self.eval().requires_grad_(False).cuda()
        self.sigmas = get_sigmas_exponential(*schedule, device="cuda")
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device="cuda").view(
            1, 3, 1, 1
        )
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device="cuda").view(
            1, 3, 1, 1
        )

    def text(self, strings):
        return self.language_goal.clip_rn50.encode_text(tokenize(strings).cuda()).float()[:, None]

    def image(self, x, size):
        x = x.cuda().permute(0, 3, 1, 2)
        pixels = TF.resize(x, [size, size], antialias=True).float() / 255
        return (pixels - self.mean) / self.std

    def encode(self, x, w, g):
        external = self.static_resnet(self.image(x, 224), g)
        wrist = self.gripper_resnet(self.image(w, 112), g)
        return torch.stack((external, wrist), 1)

    def denoise(self, features, g, noise):
        state = {"state_images": features}
        return sample_ddim(self.model, state, noise * 80, g, self.sigmas, disable=True)
