"""MoDE action denoiser with phase memory and separate arm and gripper corrections."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from phase.memory import BANK, CHECKSUM, digest

BANK_SHA = "d8532fe568b641bf00b0fc6e599994467c2179648b9e1da6c38a01e0de4f302c"


def bank():
    """Verify a locally generated memory or the original reference bank."""
    expected = CHECKSUM.read_text().strip() if CHECKSUM.exists() else BANK_SHA
    if digest(BANK) != expected:
        raise ValueError("Phase memory checksum mismatch. Verify with python -m phase.memory.")
    return torch.load(BANK, weights_only=True, map_location="cpu")


class PhaseRead(nn.Module):
    """Read a visual and motion descriptor for each of the ten action tokens."""

    def __init__(self, d, w):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, w, bias=False))
        self.kv = nn.Linear(w, 2 * w, bias=False)
        self.write = nn.Linear(w, d, bias=False)
        nn.init.zeros_(self.write.weight)

    def forward(self, x, slots, prior):
        k, v = self.kv(slots).chunk(2, -1)
        q = self.query(x[:, 4:])
        score = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        weights = (score.float() + prior[:, None]).softmax(-1)
        hint = weights.to(v.dtype) @ v
        return torch.cat((x[:, :4], x[:, 4:] + self.write(hint)), 1), hint


class PhasePolicy(nn.Module):
    def __init__(self, base, store):
        super().__init__()
        self.base = base
        assert len(base.blocks) == 12 and base.goal_seq_len == 1 and base.action_seq_len == 10
        assert (
            not base.use_proprio and not base.use_custom_attn_mask and not base.use_goal_in_routing
        )
        assert base.goal_conditioned and base.use_noise_token_as_input
        d = base.embed_dim
        w = d // base.blocks[0].attn.n_head
        self.reads = nn.ModuleDict({str(j): PhaseRead(d, w) for j in (3, 6, 9, 12)})
        self.visual = nn.Sequential(nn.LayerNorm(4096), nn.Linear(4096, w, bias=False))
        self.motion = nn.Linear(73, w)
        self.scene = nn.Sequential(nn.LayerNorm(3 * d), nn.Linear(3 * d, w, bias=False))
        self.mix = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w), nn.GELU(), nn.Linear(w, w))
        self.arm = nn.Sequential(nn.Linear(d + w, w), nn.GELU(), nn.Linear(w, 6, bias=False))
        self.grasp = nn.Sequential(nn.Linear(d + w, w), nn.SiLU(), nn.Linear(w, 1, bias=False))
        for head in (self.arm, self.grasp):
            nn.init.zeros_(head[-1].weight)

        self.register_buffer("goals", store["goals"])
        self.register_buffer("keys", F.normalize(store["goals"], dim=-1))
        self.register_buffer("views", store["views"])
        self.register_buffer("motions", store["motion"])
        count = store["count"].float()
        self.register_buffer("log_prior", count.log().masked_fill(count == 0, -1e9))
        weights = count / count.sum(1, keepdim=True)
        self.register_buffer("means", (weights[:, :, None, None] * store["views"]).sum(1))
        self.use_memory = True

    @property
    def blocks(self):
        return self.base.blocks

    def retrieve(self, g):
        with torch.autocast(device_type=g.device.type, enabled=False):
            return (F.normalize(g.flatten(1).float(), dim=-1) @ self.keys.T).argmax(-1)

    def memory(self, images, g, prefix):
        idx = self.retrieve(g)
        centers = self.means[idx]
        ref = self.views[idx] - centers[:, None]
        obs = images - centers
        similarity = F.cosine_similarity(obs[:, None], ref, dim=-1).mean(-1)
        prior = self.log_prior[idx] + similarity
        visual = self.visual((ref - obs[:, None]).flatten(2))
        slots = visual + self.motion(self.motions[idx]) + self.scene(prefix.flatten(1))[:, None]
        return slots + self.mix(slots), prior

    def forward(self, states, actions, goals, sigma, uncond=False):
        b = self.base
        if not self.use_memory or uncond:
            return b(states, actions, goals, sigma, uncond=uncond)
        c = b.process_sigma_embeddings(sigma)
        g = b.preprocess_goals(goals, 1, uncond=False)
        images = states["state_images"]
        pos = b.pos_emb[:, :11]
        gx = b.drop(b.goal_emb(g) + pos[:, :1])
        sx = b.drop(b.tok_emb(images) + pos[:, 1:2])
        ax = b.drop(b.action_emb(actions) + pos[:, 1:11])
        x = b.build_input_seq(sx, ax, gx, c, None)
        slots, prior = self.memory(images, goals, x[:, 1:4])
        for i, block in enumerate(b.blocks, 1):
            x = block(x, c, c, custom_attn_mask=None)
            if str(i) in self.reads:
                x, hint = self.reads[str(i)](x, slots, prior)
        z = b.ln(x)[:, -10:]
        h = torch.cat([z, hint], -1)
        return b.out(z) + torch.cat([self.arm(h), self.grasp(h)], -1)


def attach(model, store=None):
    base = model.inner_model
    model.inner_model = PhasePolicy(base, bank() if store is None else store).to(next(base.parameters()).device)


@torch.no_grad()
def install(model, data):
    """Check that the zero-initialized residuals preserve the MoDE predictions."""
    model.eval()
    features, actions, tasks, goals = data
    device = next(model.parameters()).device
    ids = torch.stack([(tasks == t).nonzero().flatten()[0] for t in range(10)])
    args = (
        {"state_images": features[ids].to(device)},
        actions[ids].to(device),
        goals[tasks[ids]].to(device),
        torch.logspace(-2, 1, len(ids), device=device),
    )
    orig = sum(p.numel() for p in model.parameters())
    before = model(*args)
    attach(model)
    torch.testing.assert_close(model.inner_model.goals.cpu(), goals[:, 0].cpu(), atol=0, rtol=0)
    model.eval()
    after = model(*args)
    print("Phase parameters added", sum(p.numel() for p in model.parameters()) - orig)
    print("Maximum initial change", float((after - before).abs().max()))
    torch.testing.assert_close(after, before, atol=1e-6, rtol=1e-5)
    assert model.inner_model.retrieve(args[2]).tolist() == list(range(10))


def gradients(model):
    """Check the first update to the four memory reads and two residual heads."""
    m = model.inner_model
    layers = [r.write for r in m.reads.values()] + [m.arm[-1], m.grasp[-1]]
    norms = [layer.weight.grad.norm().item() for layer in layers]
    assert all(math.isfinite(x) and x > 0 for x in norms)
    print("Memory and decoder gradients", norms)
