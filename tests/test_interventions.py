"""CPU smoke tests with synthetic weights, real PhasePolicy, DDIM and GRIP-VLA decoder."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from grip_vla import interventions as iv
from grip_vla.projection import PhaseSpan
from phase.export import specialize
from phase.model import PhasePolicy


class Attention(nn.Module):
    causal = flash = qk_norm = True
    n_head = 2

    def __init__(self, d):
        super().__init__()
        self.key, self.query, self.value, self.c_proj = [nn.Linear(d, d) for _ in range(4)]
        self.k_norm = self.q_norm = nn.LayerNorm(d // self.n_head)
        self.resid_dropout = nn.Identity()

    def forward(self, x, **kwargs):
        def heads(f):
            return f(x).view(*x.shape[:2], self.n_head, -1).transpose(1, 2)

        z = F.scaled_dot_product_attention(
            self.q_norm(heads(self.query)),
            self.k_norm(heads(self.key)),
            heads(self.value),
            is_causal=True,
        )
        return self.c_proj(z.transpose(1, 2).reshape_as(x))


class Router(nn.Module):
    router_context_cond_only = cond_router = True
    top_k = 2

    def forward(self, x, condition):
        probabilities = x.new_full((*x.shape[:2], 2), 0.5)
        return probabilities > 0, None, probabilities, None


class Block(nn.Module):
    use_cross_attention = use_shared_expert = False

    def __init__(self, d):
        super().__init__()
        self.ln_1, self.ln_2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d)
        self.router = Router()
        self.experts = nn.ModuleDict({f"expert_{i}": nn.Linear(d, d) for i in range(2)})

    def forward(self, x, c, *args, **kwargs):
        x = self.ln_2(x + self.attn(self.ln_1(x) + c))
        a, b = self.experts.values()
        return x + (0.5 * a(x) + 0.5 * b(x))


class Base(nn.Module):
    goal_seq_len, action_seq_len = 1, 10
    use_proprio = use_custom_attn_mask = use_goal_in_routing = False
    goal_conditioned = use_noise_token_as_input = True
    embed_dim = 8

    def __init__(self):
        super().__init__()
        d = self.embed_dim
        self.blocks = nn.ModuleList(Block(d) for _ in range(12))
        self.goal_emb = nn.Linear(512, d)
        self.tok_emb = nn.Linear(2048, d)
        self.action_emb = nn.Linear(7, d)
        self.drop = nn.Identity()
        self.register_buffer("pos_emb", torch.zeros(1, 11, d))
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, 7)

    def process_sigma_embeddings(self, sigma):
        return sigma.log().view(-1, 1, 1).expand(-1, 1, self.embed_dim)

    def preprocess_goals(self, g, *args, **kwargs):
        return g.view(-1, 1, 512)

    def build_input_seq(self, sx, ax, gx, c, *args):
        return torch.cat((c, gx, sx, ax), dim=1)


class Net(nn.Module):
    def forward(self, *args, **kwargs):
        return self.inner_model(*args, **kwargs)


class Policy(nn.Module):
    def __init__(self, store):
        super().__init__()
        self.model = Net()
        phase = self.model.inner_model = PhasePolicy(Base(), store)
        for read in phase.reads.values():
            nn.init.normal_(read.write.weight)
        for head in (phase.arm, phase.grasp):
            nn.init.normal_(head[-1].weight)
        self.sigmas = torch.tensor([80.0, 10.0, 1.0, 0.1, 0.01, 0.0])

    def encode(self, x, w, g):
        return torch.stack((x, w), dim=1) + g.repeat(1, 1, 4)


def build(seed):
    from grasp_basis.runtime import MeanReadout
    from grip_vla.decoder import install
    from grip_vla.readout import SceneRead

    bank = {
        "goals": torch.randn(10, 512),
        "views": torch.randn(10, 3, 2, 2048),
        "motion": torch.randn(10, 3, 73),
        "count": torch.ones(10, 3),
    }

    def synthetic(self, actual, phase):
        self.mode = "csar"
        assert actual == seed
        self.span = PhaseSpan(bank)
        self.layer = MeanReadout(
            torch.full((5, 10, 7), 0.2, dtype=torch.float64).tolist(),
            torch.full((5, 20, 6), 0.2, dtype=torch.float64).tolist(),
        )

    p = Policy(bank).eval()
    with patch.object(SceneRead, "__init__", synthetic):
        scene = install(p.model, p.sigmas, seed)
    scene.set_scene(torch.arange(10)[None, :] < 2, torch.tensor([4]))
    p = scene.attach_camera(p)
    args = (
        torch.randn(1, 2048),
        torch.randn(1, 2048),
        bank["goals"][:1, None],
        torch.randn(1, 10, 7),
    )
    return p, scene, args


class Interventions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the DDIM sampler on CPU.
        source = Path("deps/MoDE").resolve()
        paths = patch.object(sys, "path", [str(source), *sys.path])
        stubs = patch.dict(
            sys.modules,
            {
                "torchsde": SimpleNamespace(),
                "torchdiffeq": SimpleNamespace(odeint=None),
                "matplotlib": SimpleNamespace(pyplot=None),
                "einops": SimpleNamespace(),
            },
        )
        for scope in (paths, stubs):
            scope.start()
            cls.addClassCleanup(scope.stop)
        num_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, num_threads)
        rng = torch.get_rng_state()
        cls.addClassCleanup(torch.set_rng_state, rng)
        torch.random.default_generator.manual_seed(1)

    @torch.inference_mode()
    def test_modes(self):
        for seed in (1, 2, 3):
            p, scene, args = build(seed)
            for index, mode in enumerate(iv.MODES):
                with self.subTest(seed=seed, mode=mode):
                    support, words = scene.support.clone(), scene.words.clone()
                    handle = iv.install(p, mode)
                    if index == 0:
                        specialize(p)
                    report = iv.precheck(handle, *args)
                    json.dumps(report, allow_nan=False)
                    probes = report["routes"]
                    self.assertEqual(tuple(probes), iv.ROUTES)
                    for name, row in probes.items():
                        self.assertEqual(row["reads"], 20)
                        self.assertEqual(row["language_reads"], 60)
                        self.assertEqual((row["arm"], row["grasp"]), (5, 5))
                        self.assertEqual(row["segmented"], name == "multi_exact")
                        self.assertEqual(
                            row["value_active"],
                            name == "single_diff" and mode not in ("raw_both", "raw_value"),
                        )
                        self.assertEqual(
                            row["changed"],
                            mode == "no_memory"
                            or (mode == "no_projection" and name == "multi_diff")
                            or (
                                mode in ("raw_both", "raw_value", "raw_camera")
                                and name == "single_diff"
                            ),
                        )
                    self.assertTrue(
                        torch.equal(scene.support, support) and torch.equal(scene.words, words)
                    )
                    self.assertIsNone(handle.context.get())
                    handle.restore()
                    self.assertNotIn("views", vars(scene))
                    self.assertNotIn("_grip_intervention", vars(scene))

    @torch.inference_mode()
    def test_install_before_specializing(self):
        for mode in ("no_memory", "raw_both"):
            p, _, args = build(1)
            handle = iv.install(p, mode)
            prior = iv._predict(p, *args)
            specialize(p)
            self.assertTrue(torch.equal(prior, iv._predict(p, *args)))
            self.assertTrue(iv.precheck(handle, *args)["restored"])
            handle.restore()

    @torch.inference_mode()
    def test_rejected_and_restore_after_failure(self):
        p, scene, args = build(1)
        support, words = scene.support.clone(), scene.words.clone()
        with self.assertRaises(ValueError):
            iv.install(p, "no_arms")
        handle = iv.install(p, "no_memory")
        with self.assertRaises(ValueError):
            iv.install(p, "full")
        # Exercise the post-capture comparator with an intentionally stale result.
        stale = SimpleNamespace(policy=p, compiled=lambda *a: torch.zeros(1, 10, 7))
        with self.assertRaisesRegex(ValueError, "capture mismatch"):
            iv.check_graph(handle, stale, *args)
        self.assertTrue(torch.equal(scene.support, support) and torch.equal(scene.words, words))
        handle.restore()
        handle.phase.use_memory = False
        with self.assertRaises(ValueError):
            iv.install(p, "no_memory")


if __name__ == "__main__":
    unittest.main()
