import torch
import torch.nn as nn
import integral


_EPSILON = 1e-8


class SingleNeuronD(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: Replace this placeholder with the discriminator's trainable parameters.
        self.w = nn.Parameter(torch.randn(1)*0.5)
        self.b = nn.Parameter(torch.randn(1)*0.25)

    def forward(self, x):
        # TODO: Replace this placeholder with the discriminator's forward pass.
        return torch.sigmoid(self.w*x + self.b)


class DoubleNeuronD(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: Replace this placeholder with the discriminator's trainable parameters.
        self.w_h = nn.Parameter(torch.randn(1)*0.5)
        self.b_h = nn.Parameter(torch.randn(1)*0.25)
        self.w_o = nn.Parameter(torch.randn(1)*0.5)
        self.b_o = nn.Parameter(torch.randn(1)*0.25)

    def forward(self, x):
        # TODO: Replace this placeholder with the discriminator's forward pass.
        u_h = self.w_h*x + self.b_h
        y_h = torch.sigmoid(u_h)
        u_o = self.w_o*y_h + self.b_o
        return torch.sigmoid(u_o)


class TripleNeuronD(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: Replace this placeholder with the discriminator's trainable layers.
        self.w_1h = nn.Parameter(torch.randn(1)*0.5)
        self.b_1h = nn.Parameter(torch.randn(1)*0.25)
        self.w_2h = nn.Parameter(torch.randn(1)*0.5)
        self.b_2h = nn.Parameter(torch.randn(1)*0.25)
        self.w_1o = nn.Parameter(torch.randn(1)*0.5)
        self.w_2o = nn.Parameter(torch.randn(1)*0.5)
        self.b_o = nn.Parameter(torch.randn(1)*0.25)

    def forward(self, x):
        # TODO: Replace this placeholder with the discriminator's forward pass.
        y_1h = torch.sigmoid(self.w_1h*x + self.b_1h)
        y_2h = torch.sigmoid(self.w_2h*x + self.b_2h)
        u_o = self.w_1o*y_1h + self.w_2o*y_2h + self.b_o
        return torch.sigmoid(u_o)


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
        d_real = d_model(real_samples)
        d_fake = d_model(fake_samples)
        loss_D = -(integral.riemann_sum(p_data_train*torch.log(d_real+_EPSILON), delta_real)+\
                integral.riemann_sum(p_fake_train*torch.log(1-d_fake+_EPSILON), delta_fake))
        return loss_D

    @staticmethod
    def monte_carlo(d_model, real_samples, fake_samples):
        # TODO: Replace this placeholder with the Monte Carlo discriminator loss.
        # Hint: Use _EPSILON to avoid invalid values 
        d_real = d_model(real_samples)
        d_fake = d_model(fake_samples)
        loss_D = -(torch.mean(torch.log(d_real+_EPSILON)) + torch.mean(torch.log(1-d_fake+_EPSILON)))
        return loss_D
