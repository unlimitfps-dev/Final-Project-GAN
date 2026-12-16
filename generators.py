import torch
import torch.nn as nn
import integral


_EPSILON = 1e-8


class StaticSinglePeakG:
    def __init__(self, mean=0.0, std=1.2):
        self.mean = mean
        self.std = std

    def sample_fake(self, num_samples):
        # TODO: Replace this placeholder with generator-distribution sampling.
        return torch.zeros(num_samples) * self.std + self.mean

    def get_pdf(self, x):
        import data
        return data.get_pdf_1d(x, self.mean, self.std)


class DoubleNeuronG(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: Replace this placeholder with the generator's trainable layers.
        self.placeholder = nn.Parameter(torch.zeros(1))

    def forward(self, z):
        # TODO: Replace this placeholder with the generator's forward pass.
        return torch.zeros_like(z) + self.placeholder

    def sample_fake(self, num_samples):
        # TODO: Replace this placeholder with latent sampling and fake-sample generation.
        z = torch.zeros(num_samples)
        return self.forward(z)


class TripleNeuronG(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: Replace this placeholder with the generator's trainable layers.
        self.placeholder = nn.Parameter(torch.zeros(1))

    def forward(self, z):
        # TODO: Replace this placeholder with the generator's forward pass.
        return torch.zeros_like(z) + self.placeholder

    def sample_fake(self, num_samples):
        # TODO: Replace this placeholder with latent sampling and fake-sample generation.
        z = torch.zeros(num_samples)
        return self.forward(z)


class GeneratorLoss:
    @staticmethod
    def riemann_sum(g_model, d_model, z_samples, p_z_train, delta_z):
        # TODO: Replace this placeholder with the Riemann-sum generator loss.
        # Hint: Use _EPSILON to avoid invalid values 
        fake_samples = g_model(z_samples)
        return d_model(fake_samples).sum() * 0.0

    @staticmethod
    def monte_carlo(g_model, d_model, num_samples):
        # TODO: Replace this placeholder with the Monte Carlo generator loss.
        # Hint: Use _EPSILON to avoid invalid values 
        z_samples = torch.zeros(num_samples)
        fake_samples = g_model(z_samples)
        return d_model(fake_samples).sum() * 0.0
