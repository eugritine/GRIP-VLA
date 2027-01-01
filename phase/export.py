"""Specialize the MoDE noise router for batch-one DDIM inference."""

import contextvars

import torch
from torch import nn

_STEP = contextvars.ContextVar("ddim_step")


class ScheduledBlock(nn.Module):
    def __init__(self, block, conditions):
        super().__init__()
        assert not block.training and not block.use_cross_attention and not block.use_shared_expert
        router = block.router
        assert router.router_context_cond_only and router.cond_router and router.top_k == 2
        self.ln_1 = block.ln_1
        self.ln_2 = block.ln_2
        self.attn = block.attn
        self.experts = nn.ModuleDict()
        self.routes = []
        weights = []
        for c in conditions:
            dummy = c.new_zeros((1, 14, c.shape[-1]))
            mask, _, probs, _ = router(dummy, c)
            assert torch.equal(mask, mask[:, :1].expand_as(mask))
            assert torch.equal(probs, probs[:, :1].expand_as(probs))
            # Match the summation order in the original expert block.
            active = mask[0, 0].nonzero().flatten().tolist()
            assert len(active) == 2
            labels = [f"expert_{i}" for i in active]
            self.routes.append(labels)
            for name in labels:
                self.experts[name] = block.experts[name]
            weights.append(probs[0, 0, active])
        self.register_buffer("weights", torch.stack(weights))
        self.logits = None
        self.probs = None

    def forward(self, x, c, context=None, custom_attn_mask=None):
        assert not self.training and x.shape[:2] == (1, 14)
        x = x + self.attn(self.ln_1(x) + c, custom_attn_mask=custom_attn_mask)
        x = self.ln_2(x)
        i = _STEP.get()
        a, b = self.routes[i]
        u = x.reshape(14, -1)
        h = self.weights[i, 0] * self.experts[a](u)
        h = h + self.weights[i, 1] * self.experts[b](u)
        return x + h.reshape_as(x)


class FixedSchedule(nn.Module):
    def __init__(self, network, sigmas):
        super().__init__()
        self.network = network
        self.steps = {float(v): i for i, v in enumerate(sigmas[:-1].tolist())}
        assert len(self.steps) == len(sigmas) - 1

    @property
    def blocks(self):
        return self.network.blocks

    def forward(self, state, actions, goals, sigma, **kwargs):
        if self.training or sigma.numel() != 1 or actions.dtype != torch.float32:
            raise ValueError("Fixed routing requires batch-one FP32 evaluation")
        step = self.steps.get(sigma.item())
        if step is None:
            raise ValueError("Unsupported noise level")
        token = _STEP.set(step)
        try:
            return self.network(state, actions, goals, sigma, **kwargs)
        finally:
            _STEP.reset(token)


@torch.no_grad()
def specialize(p):
    """Replace the loaded policy's routers with their five-step schedules."""
    assert not p.training and len(p.sigmas) == 6
    net = p.model.inner_model
    base = getattr(net, "base", net)
    assert not base.use_goal_in_routing and len(base.blocks) == 12
    assert all(getattr(b.router, "router_context_cond_only", False) for b in base.blocks)
    conditions = [base.process_sigma_embeddings(v.reshape(1)) for v in p.sigmas[:-1]]
    blocks = nn.ModuleList([ScheduledBlock(b, conditions) for b in base.blocks])
    base.blocks = blocks
    p.model.inner_model = FixedSchedule(net, p.sigmas)
    p.eval()
    return {
        "active_modules": sum(len(b.experts) for b in blocks),
        "routes": [b.routes for b in blocks],
        "parameters": sum(q.numel() for q in p.parameters()),
    }


@torch.no_grad()
def checked_specialize(p, store=None):
    """Compare ten fixed action chunks before and after router specialization."""
    device = next(p.parameters()).device
    rng = torch.Generator(device=device).manual_seed(416)
    probes = []
    for task in range(10):
        if store is None:
            path = f"data/features/{task:02}.pt"
            data = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            x, g = data["features"][:1], data["goal"]
        else:
            x, g = store["views"][task, :1], store["goals"][task].view(1, 1, -1)
        noise = torch.randn(1, 10, 7, device=device, generator=rng)
        probes.append((x.to(device), g.to(device), noise))

    def run():
        return torch.cat([p.denoise(*args) for args in probes])

    reference = run()
    details = specialize(p)
    if not torch.equal(run(), reference):
        raise RuntimeError("Fixed schedule disagrees with full inference")
    print("Verified fixed routing for ten tasks. Active expert modules", details["active_modules"])
    return details
