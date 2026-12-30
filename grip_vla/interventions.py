"""Paired controls for the reference paths, phase memory and visual projection."""

import hashlib
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

MODES = ("full", "no_memory", "raw_both", "raw_camera", "raw_value", "no_projection")
ROUTES = ("unsupported", "single_exact", "single_diff", "multi_exact", "multi_diff")
TAPS = ("3", "6", "9", "12")


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _zero_read(x, slots, prior):
    # Preserve the current action features all the way through the separate heads.
    return x, slots.new_zeros((len(x), x.shape[1] - 4, slots.shape[-1]))


def _raw_attention(forward, context):
    def raw(*args, **kwargs):
        step, goal, active = context.get()
        token = context.set((step, goal, torch.zeros_like(active)))
        try:
            return forward(*args, **kwargs)
        finally:
            context.reset(token)

    return raw


class _Handle:
    def __init__(self, p, mode):
        from phase.export import FixedSchedule
        from phase.model import PhasePolicy, PhaseRead

        from .attention import _READ, GroundedValues, ValueAttention, ValuePolicy

        _require(mode in MODES, "unknown ablation")
        inner = p.model.inner_model
        policy = inner.network if isinstance(inner, FixedSchedule) else inner
        _require(
            type(policy) is ValuePolicy
            and not p.training
            and not policy.training
            and policy.enabled
            and type(policy.scene) is GroundedValues,
            "expected the frozen grounded-value policy",
        )
        scene = policy.scene
        phase = policy.phase
        _require(
            scene.size == scene.capacity == 1
            and type(phase) is PhasePolicy
            and phase.use_memory
            and phase.retrieve == scene.retrieve
            and tuple(phase.reads) == TAPS
            and len(phase.blocks) == 12
            and all(type(read) is PhaseRead for read in phase.reads.values())
            and all(type(b.attn) is ValueAttention for b in phase.blocks),
            "expected four phase reads and twelve language-value blocks",
        )
        _require(
            "denoise" in vars(p) and "encode" in vars(p) and len(p.sigmas) == 6,
            "attach the camera and readout first",
        )
        self.policy, self.mode = p, mode
        self.scene, self.phase, self.context = scene, phase, _READ
        self._stack = None
        self._apply()

    def _apply(self):
        _require(
            self._stack is None and not hasattr(self.scene, "_grip_intervention"),
            "cannot stack interventions",
        )
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(self.scene, "_grip_intervention", self.mode, create=True)
            )
            if self.mode == "no_memory":
                for read in self.phase.reads.values():
                    stack.enter_context(patch.object(read, "forward", _zero_read))
            if self.mode in ("raw_both", "raw_value"):
                for block in self.phase.blocks:
                    attn = block.attn
                    raw = _raw_attention(attn.forward, self.context)
                    stack.enter_context(patch.object(attn, "forward", raw))
            if self.mode in ("raw_camera", "raw_both", "no_projection"):
                original = self.scene.views

                def views(raw, alternate, g):
                    _, allowed, multi = self.scene.keys(g)
                    use_raw = multi if self.mode == "no_projection" else allowed & ~multi
                    return torch.where(use_raw[:, None, None], raw, original(raw, alternate, g))

                stack.enter_context(patch.object(self.scene, "views", views))
            self._stack = stack.pop_all()

    def restore(self):
        if self._stack is not None:
            self._stack.close()
            self._stack = None


def install(p, mode):
    """Set the ablation before graph capture and return a handle for restoration."""
    return _Handle(p, mode)


def _state_digest(model):
    # Same byte order as stitch.check.fingerprint, on the model as currently deployed.
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(memoryview(tensor.detach().cpu().contiguous().numpy()))
    return h.hexdigest()


@contextmanager
def _probes(handle, g):
    """Construct five routing cases from the supplied camera and language features."""
    scene = handle.scene
    _require(handle._stack is not None and g.shape == (1, 1, 512), "inactive or wrong batch")
    saved = scene.support.clone(), scene.words.clone()
    key = scene.original(g)
    ref = scene.span.goals[key]
    _require(torch.equal(scene.original(ref), key), "reference identity")
    other = scene.span.goals[(key + 1) % 10]
    changed = ref + (other - ref) / 8
    _require(
        not torch.equal(changed, ref) and torch.equal(scene.original(changed), key),
        "distinct probe with unchanged reference required",
    )
    empty = torch.zeros_like(scene.support)
    single = empty.scatter(1, key[:, None], True)
    multi = single.scatter(1, ((key + 1) % 10)[:, None], True)
    inputs = [(empty, changed), (single, ref), (single, changed), (multi, ref), (multi, changed)]
    try:
        yield key, dict(zip(ROUTES, inputs))
    finally:
        scene.set_scene(*saved)


def _predict(p, x, w, g, noise):
    y = p.denoise(p.encode(x, w, g), g, noise)
    _require(y.shape == (1, 10, 7) and torch.isfinite(y).all(), "invalid action")
    return y


def _trace(handle, name, key, x, w, g, noise):
    """Trace actual branch inputs and outputs during one eager ten-action prediction."""
    p, scene, phase = handle.policy, handle.scene, handle.phase
    mode = handle.mode
    single = name == "single_diff"
    value = single and mode not in ("raw_both", "raw_value")
    segmented = name == "multi_exact"
    camera = (
        "reference"
        if single and mode not in ("raw_both", "raw_camera")
        else "projection"
        if name == "multi_diff" and mode != "no_projection"
        else "raw"
    )
    calls, language, heads, masks, cameras, targets = [], [], [], [], [], []
    orig_views, orig_sample, orig_retrieve = scene.views, scene.readout.sample, phase.retrieve

    def retrieve(goal):
        selected = orig_retrieve(goal)
        targets.append(selected)
        return selected

    def views(raw, alt, goal):
        features = orig_views(raw, alt, goal)
        expected = {"reference": alt, "projection": scene.project(raw, alt, goal), "raw": raw}
        _require(torch.equal(features, expected[camera]), "camera condition")
        cameras.append(camera)
        return features

    def sample(net, features, goal, z, sigmas, mask):
        masks.append(mask)
        action, raw, segment = orig_sample(net, features, goal, z, sigmas, mask)
        _require(torch.equal(action, segment if segmented else raw), "conditional readout")
        return action, raw, segment

    def read_hook(tap):
        def observe(module, args, out):
            calls.append(tap)
            if mode == "no_memory":
                _require(out[0] is args[0] and not out[1].count_nonzero(), "memory leak")

        return observe

    def head_hook(label):
        def observe(module, args):
            heads.append(label)
            if mode == "no_memory":
                _require(not args[0][..., phase.base.embed_dim :].count_nonzero(), "terminal hint")

        return observe

    def query_hook(module, args):
        # Inside ValueAttention.forward, downstream of the V-only override.
        language.append(handle.context.get())

    with ExitStack() as hooks:
        hooks.enter_context(patch.object(scene, "views", views))
        hooks.enter_context(patch.object(scene.readout, "sample", sample))
        hooks.enter_context(patch.object(phase, "retrieve", retrieve))
        for tap, layer in phase.reads.items():
            hooks.callback(layer.register_forward_hook(read_hook(tap)).remove)
        for label, head in [("arm", phase.arm), ("grasp", phase.grasp)]:
            hooks.callback(head.register_forward_pre_hook(head_hook(label)).remove)
        for block in phase.blocks:
            hooks.callback(block.attn.layer.query.register_forward_pre_hook(query_hook).remove)
        out = _predict(p, x, w, g, noise)
    _require(
        calls == list(TAPS) * 5 and heads == ["arm", "grasp"] * 5, "missing phase read or head"
    )
    _require(len(masks) == 1 and masks[0].item() == segmented and cameras == [camera], "decision")
    _require(len(targets) == 5 and torch.equal(torch.cat(targets), key.expand(5)), "phase index")
    _require(len(language) == 60 and all(v is not None for v in language), "language path missing")
    levels, indices, values = [torch.cat(tensors) for tensors in zip(*language)]
    _require(
        torch.equal(levels, torch.arange(5, device=g.device).repeat_interleave(12))
        and torch.equal(indices, key.expand(60))
        and torch.equal(values, torch.full_like(values, value)),
        "language routing",
    )
    return out, {
        "camera": camera,
        "value_active": value,
        "segmented": segmented,
        "reads": len(calls),
        "arm": heads.count("arm"),
        "grasp": heads.count("grasp"),
        "language_reads": len(language),
        "selected": int(key.item()),
    }


@torch.inference_mode()
def precheck(handle, x, w, g, noise):
    """Before capture, compare full → intervention → restored full on all five routes."""
    p, scene = handle.policy, handle.scene
    x, w = x.to(g.device), w.to(g.device)
    digest = _state_digest(p.model)
    identities = tuple(map(id, p.model.parameters()))
    stats = {}
    with _probes(handle, g) as (key, probes):

        def native():
            result = {}
            handle.restore()
            try:
                for name, (support, goal) in probes.items():
                    scene.set_scene(support, key)
                    result[name] = _predict(p, x, w, goal, noise)
            finally:
                handle._apply()
            return result

        original = native()
        for name, (support, goal) in probes.items():
            scene.set_scene(support, key)
            out, row = _trace(handle, name, key, x, w, goal, noise)
            row["changed"] = not torch.equal(original[name], out)
            row["max_abs_delta"] = (original[name] - out).abs().max().item()
            if handle.mode != "no_memory":
                affected = (
                    "multi_diff"
                    if handle.mode == "no_projection"
                    else None
                    if handle.mode == "full"
                    else "single_diff"
                )
                _require(not row["changed"] or name == affected, "bypass prediction changed")
            stats[name] = row
        restored = native()
        _require(all(torch.equal(restored[k], original[k]) for k in probes), "failed to restore")
    _require(
        tuple(map(id, p.model.parameters())) == identities and digest == _state_digest(p.model),
        "changed deployment weights",
    )
    return {
        "mode": handle.mode,
        "routes": stats,
        "restored": True,
        "weights_unchanged": True,
        "deployed_sha256": digest,
    }


@torch.inference_mode()
def check_graph(handle, predictor, x, w, g, noise):
    """After capture, replay on dynamic route buffers and restore the episode inputs."""
    _require(
        predictor.policy is handle.policy and predictor.compiled is not None,
        "missing capture or wrong policy",
    )
    x, w = x.to(g.device), w.to(g.device)

    def compare(goal):
        eager = _predict(handle.policy, x, w, goal, noise)
        _require(torch.equal(predictor.compiled(x, w, goal, noise), eager), "capture mismatch")

    with _probes(handle, g) as (key, probes):
        for support, goal in probes.values():
            handle.scene.set_scene(support, key)
            compare(goal)
    compare(g)
    return {"mode": handle.mode, "routes": list(ROUTES), "restored": True, "eager_equal": True}
