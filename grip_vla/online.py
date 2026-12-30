"""Online actor. The resolver takes only the first RGB pair and text embedding."""

import torch

from .decoder import binding, install
from .retrieval import Gate, WordBank, common, encode


def decide(support, word, nearest, exact):
    if type(word) != int or type(nearest) != int or not (0 <= word < 10 and 0 <= nearest < 10):
        raise ValueError("Invalid retrieved goal")
    k = word if int(support.sum()) == 1 and bool(support[word]) else nearest
    a = bool(support[k])
    m = a and int(support.sum()) > 1
    return {
        "chosen": k,
        "allowed": a,
        "multi": m,
        "value_read": a and not m,
        "segmented": m and exact,
    }


class Online:
    name = "goal_segment"
    core = "phase"
    graph = False

    def __init__(self, seed):
        self.seed = seed
        self.word = None

    def prepare(self, p):
        self.gate = Gate()
        self.policy = install(p.model, p.sigmas, self.seed)
        tokens = []
        for i in range(10):
            feat = torch.load(
                f"data/features/{i:02}.pt", weights_only=True, mmap=True, map_location="cpu"
            )
            g, t = encode(p.language_goal.clip_rn50, feat["text"])
            assert torch.equal(g, self.policy.span.goals[i : i + 1])
            tokens.append(t)
        self.words = WordBank(tokens).eval()
        return self.policy.attach_camera(p)

    def encode_instruction(self, p, text):
        assert self.word is None
        g, tokens = encode(p.language_goal.clip_rn50, text)
        assert torch.equal(g, p.text([text]))
        self.word = int(self.words(tokens).argmax())
        return g

    def resolve(self, x, w, g):
        vote = self.gate(x, w)
        word, self.word = self.word, None
        support = common(self.gate, vote)
        self.policy.set_scene(support[None], torch.tensor([word]))
        nearest = int(self.policy.original(g)[0])
        key, allow, multi = self.policy.keys(g)
        exact = torch.equal(g, self.policy.span.goals[key])
        flags = decide(support, word, nearest, exact)
        assert (flags["chosen"], flags["allowed"], flags["multi"], flags["segmented"]) == (
            int(key.item()),
            bool(allow.item()),
            bool(multi.item()),
            bool(binding(self.policy, g)[0]),
        )
        return g, dict(vote=vote, word=word, nearest=nearest, exact=exact, **flags)
