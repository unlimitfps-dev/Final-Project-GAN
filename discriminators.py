import torch
import torch.nn as nn
import integral


_EPSILON = 1e-8


class SingleNeuronD(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: Replace this placeholder with the discriminator's trainable parameters.
        self.placeholder = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # TODO: Replace this placeholder with the discriminator's forward pass.
        return torch.sigmoid(torch.zeros_like(x) + self.placeholder)


class DoubleNeuronD(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: Replace this placeholder with the discriminator's trainable parameters.
        self.placeholder = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # TODO: Replace this placeholder with the discriminator's forward pass.
        return torch.sigmoid(torch.zeros_like(x) + self.placeholder)


class TripleNeuronD(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: Replace this placeholder with the discriminator's trainable layers.
        self.placeholder = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # TODO: Replace this placeholder with the discriminator's forward pass.
        return torch.sigmoid(torch.zeros_like(x) + self.placeholder)


class DiscriminatorLoss:
    @staticmethod
    def riemann_sum(
        d_model,
        real_samples,
        p_data_train,
        fake_samples,
        p_fake_train,
        delta_real,
        delta_fake
    ):
        # TODO: Replace this placeholder with the Riemann-sum discriminator loss.
        # Hint: Use _EPSILON to avoid invalid values 
        return d_model(real_samples).sum() * 0.0

    @staticmethod
    def monte_carlo(d_model, real_samples, fake_samples):
        # TODO: Replace this placeholder with the Monte Carlo discriminator loss.
        # Hint: Use _EPSILON to avoid invalid values 
        return d_model(real_samples).sum() * 0.0
