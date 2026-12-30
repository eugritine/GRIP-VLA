"""Couple a shared denoising trajectory to the language residual and scene support."""

from .attention import GroundedValues


def binding(scene, g):
    key, _, multi = scene.keys(g)
    reference = scene.span.goals[key]
    if reference.shape != g.shape or g.ndim != 3 or g.shape[1:] != (1, 512):
        raise ValueError("Expected one raw embedding per scene")
    return multi & g.eq(reference).flatten(1).all(1)


def decode(scene, net, features, g, z, sigmas):
    active = binding(scene, g)
    # Both readouts share all five denoising steps. The full action, including
    # the gripper, uses the same path throughout a ten-step chunk.
    out, last, segment = scene.readout.sample(net, features, g, z, sigmas, active[:, None, None])
    return out, last, segment, active


def install(net, sigmas, seed, batch=1):
    params = tuple(map(id, net.parameters()))
    scene = GroundedValues(net, sigmas, batch, seed=seed)
    attach = scene.attach_camera

    def connect(p):
        if p.model is not net:
            raise ValueError("Readout and trunk must use the same checkpoint")
        p = attach(p)

        def denoise(features, g, z):
            return decode(scene, p.model, features, g, z, p.sigmas)[0]

        p.denoise = denoise
        return p

    scene.attach_camera = connect
    assert params == tuple(map(id, net.parameters()))
    return scene
