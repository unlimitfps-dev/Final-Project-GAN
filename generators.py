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
        return torch.randn(num_samples) * self.std + self.mean

    def get_pdf(self, x):
        import data
        return data.get_pdf_1d(x, self.mean, self.std)


class DoubleNeuronG(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: Replace this placeholder with the generator's trainable layers.
        self.w_h = nn.Parameter(torch.randn(1) * 0.5)
        self.b_h = nn.Parameter(torch.randn(1) * 0.25)
        self.w_o = nn.Parameter(torch.randn(1) * 2.0)
        self.b_o = nn.Parameter(torch.randn(1) * 0.25)

    def forward(self, z):
        # TODO: Replace this placeholder with the generator's forward pass.
        y_h = torch.sigmoid(self.w_h * z + self.b_h)
        u_o = self.w_o * y_h + self.b_o
        return u_o

    def sample_fake(self, num_samples):
        # TODO: Replace this placeholder with latent sampling and fake-sample generation.
        z = torch.randn(num_samples)
        return self.forward(z)


class TripleNeuronG(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: Replace this placeholder with the generator's trainable layers.
        self.w_1h = nn.Parameter(torch.randn(1) * 0.5)
        self.b_1h = nn.Parameter(torch.randn(1) * 0.25)
        self.w_2h = nn.Parameter(torch.randn(1) * 0.5)
        self.b_2h = nn.Parameter(torch.randn(1) * 0.25)
        self.w_1o = nn.Parameter(torch.randn(1) * 2.0)
        self.w_2o = nn.Parameter(torch.randn(1) * 2.0)
        self.b_o = nn.Parameter(torch.randn(1) * 0.25)

    def forward(self, z):
        # TODO: Replace this placeholder with the generator's forward pass.
        y_1h = torch.sigmoid(self.w_1h * z + self.b_1h)
        y_2h = torch.sigmoid(self.w_2h * z + self.b_2h)
        u_o = self.w_1o * y_1h + self.w_2o * y_2h + self.b_o
        return u_o

    def sample_fake(self, num_samples):
        # TODO: Replace this placeholder with latent sampling and fake-sample generation.
        z = torch.randn(num_samples)
        return self.forward(z)


class GeneratorLoss:
    @staticmethod
    def riemann_sum(g_model, d_model, z_samples, p_z_train, delta_z):
        # TODO: Replace this placeholder with the Riemann-sum generator loss.
        # Hint: Use _EPSILON to avoid invalid values 
        fake_samples = g_model(z_samples)
        loss_G = -(integral.riemann_sum(p_z_train * torch.log(d_model(fake_samples) + _EPSILON), delta_z))
        return loss_G

    @staticmethod
    def monte_carlo(g_model, d_model, num_samples):
        # TODO: Replace this placeholder with the Monte Carlo generator loss.
        # Hint: Use _EPSILON to avoid invalid values 
        z_samples = torch.randn(num_samples)
        fake_samples = g_model(z_samples)
        loss_G = -(torch.mean(torch.log(d_model(fake_samples) + _EPSILON)))
        return loss_G
