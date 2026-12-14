import torch
from torch import nn
from torch.nn import functional as F


LATENT = 128
WIDTH = 96


def mlp(din, hidden, dout):
    return nn.Sequential(
        nn.Linear(din, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.SiLU(),
        nn.Linear(hidden, dout),
    )


class ContactTDModel(nn.Module):
    def __init__(self):
        super().__init__()

        # Shared object encoder.
        self.node = mlp(20, WIDTH, 48)

        # Pairwise relational features.
        self.edge = mlp(
            48 * 2 + 3,
            WIDTH,
            48,
        )

        self.encoder = mlp(
            4 * 96 + 28,
            192,
            LATENT,
        )

        self.dynamics = mlp(
            LATENT + 4,
            192,
            LATENT,
        )

        # Local peak logits, endpoint count logits,
        # and manipulation duration.
        self.reward = mlp(
            LATENT + 4, 128, 11
        )

        # Two critics, each predicting categorical
        # future peak and final-count distributions.
        self.critics = nn.ModuleList([
            mlp(LATENT + 4, 128, 10)
            for _ in range(2)
        ])

        self.physical = mlp(
            LATENT, 192, 108
        )

    @staticmethod
    def normalize(z):
        return F.layer_norm(
            z, (z.shape[-1],)
        )

    def encode(self, x, g):
        h = self.node(x)

        n = len(x)

        hi = h[:, :, None, :].expand(
            n, 4, 4, 48
        )

        hj = h[:, None, :, :].expand(
            n, 4, 4, 48
        )

        relative = (
            x[:, :, None, :3]
            - x[:, None, :, :3]
        )

        edges = self.edge(torch.cat([
            hi, hj, relative
        ], dim=-1))

        mask = (
            1 - torch.eye(
                4, device=x.device
            )
        )[None, :, :, None]

        context = (
            edges * mask
        ).sum(dim=2) / 3

        h = torch.cat([
            h, context
        ], dim=-1)

        return self.normalize(
            self.encoder(torch.cat([
                h.reshape(n, -1), g
            ], dim=-1))
        )

    def action_input(self, z, a):
        return torch.cat([
            z,
            F.one_hot(a, 4).float(),
        ], dim=-1)

    def transition(self, z, a):
        return self.normalize(
            z + self.dynamics(
                self.action_input(z, a)
            )
        )

    def immediate(self, z, a):
        h = self.reward(
            self.action_input(z, a)
        )

        return dict(
            peak=h[:, :5],
            count=h[:, 5:10],
            duration=h[:, 10].sigmoid(),
        )

    def q(self, z, a):
        h = self.action_input(z, a)

        return torch.stack([
            net(h).reshape(-1, 2, 5)
            for net in self.critics
        ], dim=1)

    def decode(self, z):
        h = self.physical(z)

        return (
            h[:, :80].reshape(-1, 4, 20),
            h[:, 80:],
        )
