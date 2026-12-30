"""Keep the raw language token causal, split its outgoing key and value."""

from contextvars import ContextVar

import torch
from torch import nn
from torch.nn import functional as F

from .reference import GroundedPhase

_READ = ContextVar("grounded_language_value", default=None)


def _heads(layer, x):
    b, t, d = x.shape
    return x.view(b, t, layer.n_head, d // layer.n_head).transpose(1, 2)


@torch.no_grad()
def _tables(phase, levels):
    """Run the original blocks once per noise level using training text alone.

    Each block computes the language row from the noise and text tokens.
    Padding preserves the original sequence length.
    """
    base = phase.base
    goals = base.preprocess_goals(phase.goals, 1, uncond=False)
    gx = base.drop(base.goal_emb(goals) + base.pos_emb[:, :1])
    pad = gx.new_zeros(len(gx), 12, gx.shape[-1])
    tables = [([], []) for _ in base.blocks]
    for level in levels:
        c = base.process_sigma_embeddings(level.expand(len(gx)))
        x = torch.cat((c, gx, pad), dim=1)
        for block, (keys, values) in zip(base.blocks, tables):
            layer = block.attn
            u = block.ln_1(x) + c
            keys.append(layer.k_norm(_heads(layer, layer.key(u)))[:, :, 1:2].clone())
            values.append(_heads(layer, layer.value(u))[:, :, 1:2].clone())
            x = block(x, c, c, custom_attn_mask=None)
    return [(torch.stack(k), torch.stack(v)) for k, v in tables]


def read_value(q, k, v, reference, active):
    """Use the reference value for camera and action rows of the causal attention map."""
    if (
        q.shape != k.shape
        or k.shape != v.shape
        or q.shape[2] != 14
        or reference.shape != v[:, :, 1:2].shape
        or active.shape != (len(q),)
        or active.dtype != torch.bool
    ):
        raise ValueError("Expected noise, instruction, two cameras and ten actions")
    raw = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    mixed = torch.cat((v[:, :, :1], reference, v[:, :, 2:]), dim=2)
    other = F.scaled_dot_product_attention(q, k, mixed, is_causal=True)
    suffix = torch.where(active[:, None, None, None], other[:, :, 2:], raw[:, :, 2:])
    return torch.cat((raw[:, :, :2], suffix), dim=2)


class ValueAttention(nn.Module):
    def __init__(self, layer, values):
        super().__init__()
        self.layer = layer
        self.n_head = layer.n_head
        self.register_buffer("values", values, persistent=False)

    def forward(self, x, context=None, custom_attn_mask=None):
        a, read = self.layer, _READ.get()
        if read is None:
            return a(x, context=context, custom_attn_mask=custom_attn_mask)
        if self.training or context is not None or custom_attn_mask is not None:
            raise ValueError("Only frozen self-attention can use cached values")
        step, key, active = read
        q = a.q_norm(_heads(a, a.query(x)))
        k = a.k_norm(_heads(a, a.key(x)))
        v = _heads(a, a.value(x))
        out = read_value(q, k, v, self.values[step, key], active)
        return a.resid_dropout(a.c_proj(out.transpose(1, 2).contiguous().view_as(x)))


class ValuePolicy(nn.Module):
    def __init__(self, phase, scene, levels):
        super().__init__()
        self.phase = phase
        self.scene = scene
        self.enabled = True
        self.register_buffer("levels", levels, persistent=False)

    @property
    def base(self):
        return self.phase.base

    @property
    def blocks(self):
        return self.phase.blocks

    def forward(self, states, actions, goals, sigma, uncond=False):
        p = self.phase
        if self.training:
            raise RuntimeError("Expected evaluation mode")
        if uncond or not p.use_memory or not self.enabled:
            return p(states, actions, goals, sigma, uncond=uncond)
        match = sigma.reshape(-1, 1) == self.levels[None]
        valid = match.any(1).all()
        if sigma.is_cuda:
            torch._assert_async(valid, "Unknown DDIM step")
        elif not valid:
            raise ValueError("Unknown DDIM step")
        key, allowed, multi = self.scene.keys(goals)
        different = goals.flatten(1).ne(p.goals[key]).any(1)
        token = _READ.set((match.long().argmax(1), key, allowed & ~multi & different))
        try:
            return p(states, actions, goals, sigma, uncond=False)
        finally:
            _READ.reset(token)


class GroundedValues(GroundedPhase):
    """One episode decision shared by the visual encoder, memory, and all blocks."""

    @torch.no_grad()
    def __init__(self, net, sigmas, batch=1, *, seed):
        p = net.inner_model
        if (
            sigmas.shape != (6,)
            or sigmas[-1] != 0
            or not sigmas.isfinite().all()
            or not (sigmas[:-1] > sigmas[1:]).all()
        ):
            raise ValueError("Expected the original five-step DDIM schedule")
        if not all(
            b.attn.causal and b.attn.flash and b.attn.qk_norm and b.router.router_context_cond_only
            for b in p.blocks
        ):
            raise ValueError("Require causal attention and noise-only experts")
        super().__init__(net, seed, batch)
        original = tuple(map(id, net.parameters()))
        levels = sigmas[:-1].detach().to(p.goals).clone()
        tables = _tables(p, levels)
        for b, (_, v) in zip(p.blocks, tables, strict=True):
            b.attn = ValueAttention(b.attn, v)
        net.inner_model = ValuePolicy(p, self, levels).eval()
        assert tuple(map(id, net.parameters())) == original

    def views(self, raw, alternate, g):
        _, allowed, multi = self.keys(g)
        projected = self.project(raw, alternate, g)
        return torch.where((allowed & ~multi)[:, None, None], alternate, projected)

    def attach_camera(self, p):
        assert not p.training and p.model.inner_model.scene is self
        native = p.encode

        def encode(x, w, g):
            return self.views(native(x, w, g), native(x, w, self.condition(g)), g)

        p.encode = encode
        return p
